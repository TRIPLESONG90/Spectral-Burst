"""Train and run two-position answer heads on the existing language backbones."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from tune_passage_answers import SQUAD, words
from wikitext_benchmark import build_model


class Example(NamedTuple):
    ids: list
    offsets: list
    boundary: int
    passage: str
    question: str
    references: list
    target: tuple


def encode_question(tokenizer, question, passage, references=()):
    prefix = f"Question: {question}\nPassage: "
    encoding = tokenizer.encode(prefix + passage)
    target = (0, 0)
    if references:
        answer = references[0]
        start = len(prefix) + answer["answer_start"]
        end = start + len(answer["text"])
        tokens = [i for i, (left, right) in enumerate(encoding.offsets)
                  if left < end and right > start and left < right]
        if not tokens:
            return None
        target = tokens[0], tokens[-1]
    return Example(encoding.ids, encoding.offsets, len(prefix), passage, question,
                   [answer["text"] for answer in references], target)


def load_examples(data, baseline, tokenizer, args):
    wanted = {(row["question"], row["reference"]) for row in baseline["after"]["examples"]}
    splits = {"train": [], "validation": [], "test": []}
    rng = random.Random(args.seed)
    for filename in ("train-v1.1.json", "dev-v1.1.json"):
        articles = json.loads((data / filename).read_text())["data"]
        rows = []
        for article in articles:
            group = hashlib.sha256(article["title"].encode()).digest()[0]
            split = "train" if filename.startswith("train") else "validation" if group % 2 == 0 else "test"
            for passage in article["paragraphs"]:
                for row in passage["qas"]:
                    rows.append((split, passage["context"], row))
        rng.shuffle(rows)
        for split, passage, row in rows:
            limit = 40_000 if split == "train" else 512
            if len(splits[split]) >= limit or not row["answers"]:
                continue
            if split == "test" and (row["question"], row["answers"][0]["text"]) not in wanted:
                continue
            example = encode_question(tokenizer, row["question"], passage, row["answers"])
            if example and len(example.ids) <= args.max_length and example.target[1] - example.target[0] < 24:
                splits[split].append(example)
    return splits


def make_batch(rows, device):
    length = max(len(row.ids) for row in rows)
    ids = torch.zeros((len(rows), length), dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for index, row in enumerate(rows):
        ids[index, :len(row.ids)] = torch.tensor(row.ids)
        valid[index, :len(row.ids)] = torch.tensor([end > row.boundary and end > start for start, end in row.offsets])
    return ids.to(device), valid.to(device), torch.tensor([row.target for row in rows], device=device)


class SpanReader(nn.Module):
    def __init__(self, name, settings):
        super().__init__()
        self.backbone, width = build_model(name, SimpleNamespace(**settings))
        self.positions = nn.Linear(width, 2)

    def forward(self, ids, valid):
        hidden = self.backbone(ids, return_hidden=True)
        return self.positions(hidden).float().masked_fill(~valid.unsqueeze(-1), float("-inf"))


@torch.inference_mode()
def read_spans(model, rows, device):
    ids, valid, _ = make_batch(rows, device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        positions = model(ids, valid)
    tokens = torch.arange(ids.size(1), device=device)
    lengths = tokens[None, :] - tokens[:, None]
    scores = positions[:, :, 0, None] + positions[:, None, :, 1]
    scores.masked_fill_((lengths < 0) | (lengths >= 24), float("-inf"))
    best = scores.flatten(1).argmax(1).tolist()
    answers = []
    for row, pair in zip(rows, best, strict=True):
        start, end = divmod(pair, ids.size(1))
        left = max(row.offsets[start][0], row.boundary) - row.boundary
        right = row.offsets[end][1] - row.boundary
        answers.append(row.passage[left:right].strip())
    return answers


def evaluate(model, examples, batch_size, device):
    model.eval()
    rows = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        for example, span in zip(batch, read_spans(model, batch, device), strict=True):
            predicted = words(span)
            targets = [words(text) for text in example.references]
            f1 = max(2 * sum((Counter(predicted) & Counter(target)).values()) / max(1, len(predicted) + len(target))
                     for target in targets)
            rows.append({"question": example.question, "evidence_span": span, "reference": example.references[0],
                         "answer": f"The answer is {span.rstrip('.!?')}.", "f1": f1, "exact": predicted in targets})
    return {"questions": len(rows), "mean_f1": sum(row["f1"] for row in rows) / len(rows),
            "exact_match": sum(row["exact"] for row in rows) / len(rows), "examples": rows}


def train(source, splits, args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    pretraining = torch.load(source, map_location="cpu", weights_only=True)
    name = pretraining["model"]
    settings = json.loads(source.with_name("settings.json").read_text())
    model = SpanReader(name, settings)
    model.backbone.load_state_dict(pretraining["state_dict"])
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    rng = random.Random(args.seed)
    checkpoint = args.output / f"{name}_span_reader.pt"
    curve, best = [], -1.0
    model.train()
    start_time = time.perf_counter()
    for step in range(1, args.steps + 1):
        ids, valid, target = make_batch(rng.choices(splits["train"], k=args.batch), device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            scores = model(ids, valid)
            loss = (F.cross_entropy(scores[:, :, 0], target[:, 0]) +
                    F.cross_entropy(scores[:, :, 1], target[:, 1])) / 2
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % args.interval and step != args.steps:
            continue
        validation = evaluate(model, splits["validation"], args.batch, device)
        row = {"step": step, "validation_f1": validation["mean_f1"],
               "validation_exact": validation["exact_match"], "seconds": time.perf_counter() - start_time}
        curve.append(row)
        print(name, row, flush=True)
        if row["validation_f1"] > best:
            best = row["validation_f1"]
            tmp = checkpoint.with_suffix(".tmp")
            torch.save({"model": name, "settings": settings, "step": step, "state_dict": model.state_dict()}, tmp)
            tmp.replace(checkpoint)
        model.train()
    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["state_dict"])
    test = evaluate(model, splits["test"], args.batch, device)
    print(name, "test", test["mean_f1"], test["exact_match"], flush=True)
    return {"model": name, "source": str(source), "checkpoint": str(checkpoint),
            "selected_step": selected["step"], "curve": curve, "test": test}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoints", type=Path, nargs="+")
    parser.add_argument("--prior-test", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--max-length", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reader", type=Path, help="Run a saved span reader")
    parser.add_argument("--question")
    parser.add_argument("--passage")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.reader:
        if not (args.question and args.question.strip() and args.passage and args.passage.strip()):
            parser.error("--reader requires --question and --passage")
        tokenizer = Tokenizer.from_file(str(args.reader.with_name("tokenizer.json")))
        checkpoint = torch.load(args.reader, map_location="cpu", weights_only=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SpanReader(checkpoint["model"], checkpoint["settings"])
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        example = encode_question(tokenizer, args.question, args.passage)
        if len(example.ids) > checkpoint["settings"]["context"]:
            parser.error("The prompt exceeds the reader context")
        span, = read_spans(model, [example], device)
        print(f"The answer is {span.rstrip('.!?')}.")
        return
    if not all((args.data, args.output, args.checkpoints, args.prior_test)):
        parser.error("Training requires --data, --output, --checkpoints and --prior-test")
    tokenizer_path = args.checkpoints[0].with_name("tokenizer.json")
    if any(path.with_name("tokenizer.json").read_bytes() != tokenizer_path.read_bytes() for path in args.checkpoints):
        parser.error("The checkpoints must share an identical tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    baseline = json.loads(args.prior_test.read_text())
    splits = load_examples(args.data, baseline, tokenizer, args)
    if not all(splits.values()):
        parser.error("Every split needs at least one question")
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.output / "tokenizer.json"))
    print({key: len(value) for key, value in splits.items()}, flush=True)
    summary = {"dataset": SQUAD, "splits": {key: len(value) for key, value in splits.items()},
               "configuration": vars(args), "models": []}
    for source in args.checkpoints:
        summary["models"].append(train(source, splits, args))
        (args.output / "summary.json").write_text(json.dumps(summary, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
