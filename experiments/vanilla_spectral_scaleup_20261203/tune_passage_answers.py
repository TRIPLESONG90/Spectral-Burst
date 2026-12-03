"""Tune saved WikiText models on human-written English passage questions."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from wikitext_benchmark import build_model, generate, save_checkpoint


DATASET = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/"
NEXT_TURN = re.compile(r"\n\s*(?:User|Assistant):")


def read_examples(path, tokenizer, max_length):
    splits = {"train": [], "validation": [], "test": []}
    stop = tokenizer.encode("\nUser:").ids
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["category"] != "closed_qa":
            continue
        context = re.sub(r"\[\d+\]", "", row["context"]).strip()
        question, answer = row["instruction"].strip(), row["response"].strip()
        if not (context and question and answer):
            continue
        prompt = f"User: Passage: {context}\nQuestion: {question}\nAssistant:"
        prefix = tokenizer.encode(prompt).ids
        completion = tokenizer.encode(" " + answer).ids
        ids = prefix + completion + stop
        if len(ids) > max_length or len(completion) > 96:
            continue
        group = hashlib.sha256(" ".join(context.lower().split()).encode()).digest()[0]
        split = "test" if group < 26 else "validation" if group < 52 else "train"
        splits[split].append((prefix, ids, question, [answer]))
    return splits


def read_squad(directory, tokenizer, max_length, seed):
    splits = {"train": [], "validation": [], "test": []}
    stop = tokenizer.encode("\nUser:").ids
    rng = random.Random(seed)
    for filename in ("train-v1.1.json", "dev-v1.1.json"):
        articles = json.loads((directory / filename).read_text(encoding="utf-8"))["data"]
        questions = []
        for article in articles:
            group = hashlib.sha256(article["title"].encode()).digest()[0]
            split = "train" if filename.startswith("train") else "validation" if group % 2 == 0 else "test"
            for passage in article["paragraphs"]:
                for row in passage["qas"]:
                    questions.append((split, passage["context"], row["question"],
                                      [answer["text"] for answer in row["answers"]]))
        rng.shuffle(questions)
        for split, context, question, references in questions:
            if len(splits[split]) >= (40_000 if split == "train" else 512):
                continue
            if not references:
                continue
            prompt = f"User: Passage: {context}\nQuestion: {question}\nAssistant:"
            prefix = tokenizer.encode(prompt).ids
            answer = references[0].strip().rstrip(".!?")
            completion = tokenizer.encode(f" The answer is {answer}.").ids
            ids = prefix + completion + stop
            if answer and len(ids) <= max_length and len(completion) <= 40:
                splits[split].append((prefix, ids, question, references))
    return splits


def batch_tensors(examples):
    length = max(len(row[1]) for row in examples) - 1
    inputs = torch.zeros((len(examples), length), dtype=torch.long)
    targets = torch.full_like(inputs, -100)
    for index, (prefix, ids, _, _) in enumerate(examples):
        inputs[index, :len(ids) - 1] = torch.tensor(ids[:-1])
        targets[index, len(prefix) - 1:len(ids) - 1] = torch.tensor(ids[len(prefix):])
    return inputs.cuda(), targets.cuda()


@torch.inference_mode()
def response_bits(model, examples, batch_size):
    model.eval()
    totals = torch.zeros((), device="cuda")
    tokens = torch.zeros((), dtype=torch.long, device="cuda")
    for start in range(0, len(examples), batch_size):
        inputs, targets = batch_tensors(examples[start:start + batch_size])
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(inputs)
            totals += F.cross_entropy(logits.transpose(1, 2), targets, reduction="sum")
        tokens += targets.ne(-100).sum()
    return (totals / tokens / math.log(2)).item()


def words(text):
    text = re.sub(r"^the answer is\b", "", text.strip(), flags=re.IGNORECASE)
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in {"a", "an", "the"}]


@torch.inference_mode()
def answer_examples(model, name, examples, tokenizer, length):
    model.eval()
    rows = []
    with torch.autocast("cuda", dtype=torch.float16):
        for prefix, _, question, references in examples:
            prompt = torch.tensor([prefix], device="cuda")
            sequence = generate(model, name, prompt, length)
            text = NEXT_TURN.split(tokenizer.decode(sequence[0].tolist()), maxsplit=1)[0].strip()
            prediction = words(text)
            targets = [words(reference) for reference in references]
            f1 = max(2 * sum((Counter(prediction) & Counter(target)).values()) / max(1, len(prediction) + len(target))
                     for target in targets)
            rows.append({"question": question, "reference": references[0], "answer": text,
                         "reference_token_f1": f1, "reference_exact_match": prediction in targets,
                         "ends_with_punctuation": text.rstrip("\"'").endswith((".", "?", "!"))})
    return {"examples": rows,
            "mean_reference_token_f1": sum(row["reference_token_f1"] for row in rows) / len(rows),
            "reference_exact_match_rate": sum(row["reference_exact_match"] for row in rows) / len(rows),
            "ends_with_punctuation_rate": sum(row["ends_with_punctuation"] for row in rows) / len(rows)}


def tune(source, destination, splits, tokenizer, args):
    snapshot = torch.load(source, map_location="cpu", weights_only=True)
    settings = json.loads(source.with_name("settings.json").read_text(encoding="utf-8"))
    name, width = snapshot["model"], snapshot["width"]
    model, _ = build_model(name, SimpleNamespace(**settings))
    model.load_state_dict(snapshot["state_dict"])
    model.cuda()
    destination.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(destination / "tokenizer.json"))
    (destination / "settings.json").write_text(json.dumps({**settings, "source_checkpoint": str(source),
                                                            "instruction_dataset": args.dataset_url}, indent=2))
    test = random.Random(args.seed + 1).sample(splits["test"], min(args.examples, len(splits["test"])))
    base_validation = response_bits(model, splits["validation"], args.batch)
    result = {
        "source": str(source), "model": name,
        "before": {"validation_response_bits": base_validation,
                   "test_response_bits": response_bits(model, splits["test"], args.batch),
                   **answer_examples(model, name, test, tokenizer, args.max_new_tokens)},
        "curve": [],
    }
    path = destination / f"{name}_{args.seed}.json"
    path.write_text(json.dumps(result, indent=2))
    print(name, "before", result["before"]["mean_reference_token_f1"], flush=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    best_checkpoint = destination / f"{name}_{args.seed}.answers.pt"
    save_checkpoint(best_checkpoint, model, name, args.seed, 0, width)
    best, best_step = base_validation, 0
    training_seconds = 0.0
    model.train()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        batch = rng.choices(splits["train"], k=args.batch)
        inputs, targets = batch_tensors(batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(inputs)
            loss = F.cross_entropy(logits.transpose(1, 2), targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % args.interval and step != args.steps:
            continue
        torch.cuda.synchronize()
        training_seconds += time.perf_counter() - started
        validation = response_bits(model, splits["validation"], args.batch)
        result["curve"].append({"step": step, "validation_response_bits": validation,
                                "training_seconds": training_seconds})
        print(name, step, validation, flush=True)
        if validation < best:
            best, best_step = validation, step
            save_checkpoint(best_checkpoint, model, name, args.seed, step, width)
        model.train()
        torch.cuda.synchronize()
        started = time.perf_counter()
    selected = torch.load(best_checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["state_dict"])
    result["after"] = {"step": best_step, "checkpoint": str(best_checkpoint), "validation_response_bits": best,
                       "test_response_bits": response_bits(model, splits["test"], args.batch),
                       **answer_examples(model, name, test, tokenizer, args.max_new_tokens)}
    path.write_text(json.dumps(result, indent=2))
    print(name, "after", result["after"]["mean_reference_token_f1"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", choices=("dolly", "squad"), default="dolly")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--examples", type=int, default=48)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.dataset_url = DATASET if args.dataset == "dolly" else SQUAD
    torch.set_num_threads(4)
    tokenizer_path = args.checkpoints[0].with_name("tokenizer.json")
    for checkpoint in args.checkpoints:
        if checkpoint.with_name("tokenizer.json").read_bytes() != tokenizer_path.read_bytes():
            parser.error("The checkpoints must share an identical tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if args.dataset == "dolly":
        splits = read_examples(args.data, tokenizer, args.max_length)
        inputs = [args.data]
    else:
        splits = read_squad(args.data, tokenizer, args.max_length, args.seed)
        inputs = [args.data / name for name in ("train-v1.1.json", "dev-v1.1.json")]
    if not all(splits.values()):
        parser.error("Every dataset split must contain at least one passage question")
    args.output.mkdir(parents=True, exist_ok=True)
    print({name: len(rows) for name, rows in splits.items()}, flush=True)
    results = [tune(path, args.output / f"model_{index}", splits, tokenizer, args)
               for index, path in enumerate(args.checkpoints)]
    summary = {
        "dataset": args.dataset_url,
        "dataset_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "splits": {name: len(rows) for name, rows in splits.items()},
        "configuration": vars(args),
        "comparison": [{**result, "before": {k: v for k, v in result["before"].items() if k != "examples"},
                         "after": {k: v for k, v in result["after"].items() if k != "examples"}}
                        for result in results],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
