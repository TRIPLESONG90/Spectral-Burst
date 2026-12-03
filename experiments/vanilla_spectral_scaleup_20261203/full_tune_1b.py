"""Full-parameter training or warm-start tuning of matched 1B models on one CUDA GPU."""

import argparse
import gc
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from wikitext_benchmark import build_model, load_data, make_windows, save_checkpoint


PARAMETERS = 1_015_615_488
MODEL_NAMES = ("spectral_causal_dense", "gpt")


def train(name, args, settings, train_tokens):
    torch.manual_seed(args.seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.device("cuda"):
        model, width = build_model(name, SimpleNamespace(**settings))
    if args.init_checkpoint is not None:
        snapshot = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if snapshot.get("model", name) != name:
            raise ValueError(f"Checkpoint belongs to {snapshot['model']}, expected {name}")
        model.load_state_dict(snapshot.get("state_dict", snapshot))
        del snapshot
    model.gradient_checkpointing = True
    model.train()
    parameters = tuple(model.parameters())
    trainable = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    if trainable != PARAMETERS or any(not parameter.requires_grad for parameter in parameters):
        raise RuntimeError(f"Expected {PARAMETERS:,} trainable parameters, found {trainable:,}")
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.95), fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    rng = torch.Generator(device="cuda").manual_seed(args.seed + 1000)
    probe = model.token.weight[0, :16].detach().clone()
    destination = args.output / name
    destination.mkdir(parents=True, exist_ok=True)
    tokenizer = args.output / "tokenizer.json"
    (destination / "tokenizer.json").write_bytes(tokenizer.read_bytes())
    (destination / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    result = {"model": name, "parameters": trainable, "training": [], "initialized_from": args.init_checkpoint}
    completed, skipped = 0, 0
    print(name, f"{trainable:,}", "trainable parameters", flush=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    while completed < args.steps:
        learning_rate = args.lr * min(1.0, (completed + 1) / max(1, args.warmup_steps))
        optimizer.param_groups[0]["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(args.accumulation):
            starts = torch.randint(train_tokens.numel() - args.sequence_length, (args.microbatch,),
                                   device="cuda", generator=rng)
            window = make_windows(train_tokens, starts, args.sequence_length + 1)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(window[:, :-1])
                loss = F.cross_entropy(logits.transpose(1, 2), window[:, 1:])
            scaler.scale(loss / args.accumulation).backward()
            losses.append(loss.detach())
            del logits, loss
        missing = sum(parameter.numel() for parameter in parameters if parameter.grad is None)
        if missing:
            raise RuntimeError(f"{missing:,} parameters did not receive gradients")
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            skipped += 1
            if skipped > 8:
                raise RuntimeError("Too many nonfinite gradient updates")
            continue
        completed += 1
        loss_value = torch.stack(losses).mean().item()
        if not math.isfinite(loss_value):
            raise RuntimeError("Nonfinite training loss")
        row = {"step": completed, "loss_nats": loss_value, "gradient_norm": norm.item(), "lr": learning_rate,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
               "elapsed_seconds": time.perf_counter() - started}
        result["training"].append(row)
        print(name, json.dumps(row), flush=True)
        (destination / "training.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    updated = sum(parameter.numel() for parameter, state in optimizer.state.items() if state["step"].item() > 0)
    if updated != trainable or torch.equal(probe, model.token.weight[0, :16]):
        raise RuntimeError("Could not verify an optimizer update covering every parameter tensor")
    result.update(optimizer_updated_parameters=updated, skipped_updates=skipped)
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    if args.save_checkpoint:
        path = destination / f"{name}_{args.seed}.final.pt"
        save_checkpoint(path, model, name, args.seed, completed, width)
        result["checkpoint"] = str(path)
    (destination / "training.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with train, validation and test parquet files")
    parser.add_argument("--tokenizer", type=Path, required=True, help="The existing 4096-token BPE tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", choices=MODEL_NAMES, nargs="+", default=list(MODEL_NAMES))
    parser.add_argument("--sequence-length", type=int, default=2055)
    parser.add_argument("--steps", type=int, default=2, help="Successful AdamW updates per model")
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.00003)
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize a single model from a matching checkpoint")
    parser.add_argument("--save-checkpoint", action="store_true", help="Save final full-precision model weights")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("This trainer requires CUDA")
    if min(args.steps, args.sequence_length, args.microbatch, args.accumulation) < 1:
        parser.error("Steps, sequence length, microbatch, and accumulation must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be positive and finite")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be nonnegative")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error("Weight decay must be finite and nonnegative, and dropout must be in [0, 1)")
    if args.init_checkpoint is not None and len(args.models) != 1:
        parser.error("--init-checkpoint requires exactly one model")
    if args.init_checkpoint is not None:
        prior_tokenizer = args.init_checkpoint.with_name("tokenizer.json")
        if prior_tokenizer.is_file() and prior_tokenizer.read_bytes() != args.tokenizer.read_bytes():
            parser.error("The checkpoint and training tokenizer must match")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    args.bpe_vocab = 4096
    data, hashes, tokenizer = load_data(args)
    if data["train"].numel() <= args.sequence_length:
        parser.error("The training split must contain more tokens than the sequence length")
    del data["validation"], data["test"]
    settings = {"vocab": tokenizer.get_vocab_size(), "width": 2048, "depth": 24,
                "context": args.sequence_length, "spectral_kernel_length": 2050,
                "gpt_width": 2048, "gpt_mlp_width": 6144, "gpt_head_dim": 64,
                "dropout": args.dropout, "gpt_dropout": args.dropout}
    summary = {"architecture": settings, "configuration": vars(args), "dataset_sha256": hashes,
               "gpu": torch.cuda.get_device_name(), "precision": "FP32 weights and AdamW state, FP16 autocast",
               "effective_batch_tokens": args.microbatch * args.accumulation * args.sequence_length,
               "models": []}
    for name in args.models:
        summary["models"].append(train(name, args, settings, data["train"]))
        gc.collect()
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
