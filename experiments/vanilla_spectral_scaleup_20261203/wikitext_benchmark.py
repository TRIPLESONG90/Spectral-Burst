"""Compare Spectral block and causal language models with GPT on WikiText-2."""

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.checkpoint import checkpoint

from causal_spectral import CausalSpectralLM
from spectral_ablation import SpectralAblation
from spectral_model import BurstLanguageModel, Config


BLOCK = 8
GENERATE = 64
HEAD_DIM = 32
ABLATIONS = {
    "spectral_readout": (True, False),
    "spectral_ar": (False, True),
    "spectral_readout_ar": (True, True),
}
CAUSAL_SPECTRAL = ("spectral_causal_block", "spectral_causal_dense")
DENSE_LOSS = ("gpt", "spectral_causal_dense")


class CausalLayer(nn.Module):
    def __init__(self, width, mlp_width=None, dropout=0.0, head_dim=HEAD_DIM):
        super().__init__()
        self.head_dim = head_dim
        self.heads = width // head_dim
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        mlp_width = mlp_width or 4 * width
        self.mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, mlp_width),
            nn.GELU(approximate="tanh"), nn.Linear(mlp_width, width),
        )
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x, rotary, cache=None, offset=0):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm(x)).view(
            batch, length, 3, self.heads, self.head_dim
        ).permute(2, 0, 3, 1, 4).unbind()
        cos, sin = (component.to(q.dtype) for component in rotary)
        q, k = (self.rotate(z, cos, sin) for z in (q, k))
        if cache is not None:
            end = offset + length
            cache[0][:, :, offset:end].copy_(k)
            cache[1][:, :, offset:end].copy_(v)
            k, v = (buffer[:, :, :end] for buffer in cache)
        attention = F.scaled_dot_product_attention(
            q.contiguous(), k, v, is_causal=length > 1
        )
        projected = self.project(attention.transpose(1, 2).reshape(batch, length, width))
        x = x + self.dropout(projected)
        return x + self.dropout(self.mlp(x))

    @staticmethod
    def rotate(x, cos, sin):
        left, right = x.chunk(2, dim=-1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


class GPT(nn.Module):
    def __init__(self, vocab, width, depth, context, mlp_width=None, dropout=0.0, head_dim=HEAD_DIM):
        super().__init__()
        self.gradient_checkpointing = False
        if head_dim <= 0 or head_dim % 2 or width % head_dim:
            raise ValueError("The head dimension must be even and divide the model width")
        mlp_widths = mlp_width if isinstance(mlp_width, (tuple, list)) else (mlp_width,) * depth
        if len(mlp_widths) != depth:
            raise ValueError("Provide one MLP width per layer")
        self.head_dim = head_dim
        self.token = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList(CausalLayer(width, hidden, dropout, head_dim) for hidden in mlp_widths)
        self.norm = nn.LayerNorm(width)
        frequencies = 10000 ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.outer(torch.arange(context + GENERATE).float(), frequencies)
        self.register_buffer("rotary_cos", angles.cos(), persistent=False)
        self.register_buffer("rotary_sin", angles.sin(), persistent=False)
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.normal_(layer.weight, std=0.02)
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)
        for layer in self.layers:
            for residual in (layer.project, layer.mlp[-1]):
                nn.init.normal_(residual.weight, std=0.02 / math.sqrt(2 * depth))

    def forward(self, ids, output=None, cache=None, offset=0, *, return_hidden=False):
        if offset and (cache is None or ids.size(1) != 1):
            raise ValueError("Cached continuation accepts one token at a time")
        end = offset + ids.size(1)
        rotary = (self.rotary_cos[offset:end], self.rotary_sin[offset:end])
        x = self.token(ids)
        for index, layer in enumerate(self.layers):
            if self.training and self.gradient_checkpointing and cache is None:
                x = checkpoint(layer, x, rotary, use_reentrant=False)
            else:
                x = layer(x, rotary, None if cache is None else cache[index], offset)
        if output is not None:
            x = x[:, output]
        x = self.norm(x)
        return x if return_hidden else F.linear(x, self.token.weight)

    def allocate_cache(self, prompt, length):
        shape = (prompt.size(0), self.layers[0].heads, length, self.head_dim)
        return [
            tuple(torch.empty(shape, device=prompt.device, dtype=torch.float16)
                  for _ in range(2))
            for _ in self.layers
        ]


def count_params(model):
    return sum(parameter.numel() for parameter in model.parameters())


def build_model(name, args):
    if name in CAUSAL_SPECTRAL:
        kernel_length = getattr(args, "spectral_kernel_length", None) or args.context + BLOCK - 1
        model = CausalSpectralLM(args.vocab, args.width, args.depth, kernel_length,
                                 dropout=getattr(args, "dropout", 0.0))
        return model, args.width
    gpt_width = getattr(args, "gpt_width", None)
    gpt_mlp_width = getattr(args, "gpt_mlp_width", None)
    gpt_dropout = getattr(args, "gpt_dropout", 0.0)
    gpt_head_dim = getattr(args, "gpt_head_dim", HEAD_DIM)
    if name.startswith("gpt") and gpt_width is not None:
        return GPT(args.vocab, gpt_width, args.depth, args.context, gpt_mlp_width, gpt_dropout, gpt_head_dim), gpt_width
    config = Config(args.vocab, args.context, BLOCK, args.width, args.depth, 2)
    if name in ABLATIONS:
        return SpectralAblation(config, *ABLATIONS[name]), args.width
    spectral = BurstLanguageModel(config)
    if name == "spectral":
        return spectral, args.width
    target = count_params(spectral)
    # Add the attention, MLP, and normalization weights to the tied embedding.
    widths = range(gpt_head_dim, args.width * 3 + gpt_head_dim, gpt_head_dim)
    width = min(widths, key=lambda d: abs(args.depth * (4*d*d + 9*d + (2*d + 1)*(gpt_mlp_width or 4*d))
                                          + (args.vocab + 2)*d - target))
    return GPT(args.vocab, width, args.depth, args.context, gpt_mlp_width, gpt_dropout, gpt_head_dim), width


def load_data(args):
    splits, hashes, tokenizer = {}, {}, None
    for split in ("train", "validation", "test"):
        path = args.data / f"{split}.parquet"
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
        if args.bpe_vocab:
            if split == "train":
                from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

                if args.tokenizer is not None:
                    tokenizer = Tokenizer.from_file(str(args.tokenizer))
                    if tokenizer.get_vocab_size() != args.bpe_vocab:
                        raise ValueError("Loaded tokenizer vocabulary differs from --bpe-vocab")
                else:
                    tokenizer = Tokenizer(models.BPE())
                    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
                    tokenizer.decoder = decoders.ByteLevel()
                    trainer = trainers.BpeTrainer(
                        vocab_size=args.bpe_vocab, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                        show_progress=False,
                    )
                    tokenizer.train_from_iterator(rows, trainer, length=len(rows))
                tokenizer.save(str(args.output / "tokenizer.json"))
            ids = []
            for start in range(0, len(rows), 1024):
                for encoded in tokenizer.encode_batch(rows[start:start + 1024]):
                    ids.extend(encoded.ids)
            values = np.array(ids, dtype=np.int16)
        else:
            values = np.frombuffer("".join(rows).encode("utf-8"), dtype=np.uint8).copy()
        splits[split] = torch.from_numpy(values).cuda()
    return splits, hashes, tokenizer


def make_windows(data, starts, length):
    return data[starts[:, None] + torch.arange(length, device=data.device)].long()


def logits_for_block(model, name, windows, context):
    if name == "spectral":
        return model(windows[:, :context])
    if name in ABLATIONS:
        previous = windows[:, context:-1] if model.autoregressive else None
        return model(windows[:, :context], previous)
    return model(windows[:, :-1], slice(context - 1, None))


def sample_segments(data, context, count, seed):
    # Keep windows within segments so comparisons can resample contiguous text.
    segment_length = 8192
    groups = data.numel() // segment_length
    generator = torch.Generator().manual_seed(seed)
    starts = torch.arange(groups)[:, None] * segment_length + torch.randint(
        segment_length - context - BLOCK + 1, (groups, count), generator=generator
    )
    return starts.cuda()


@torch.inference_mode()
def score(model, name, data, starts, args, *, fp16=True):
    model.eval()
    fields = []
    for indices in starts.flatten().split(args.batch):
        windows = make_windows(data, indices, args.context + BLOCK)
        target = windows[:, -BLOCK:]
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            logits = logits_for_block(model, name, windows, args.context)
            loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        fields.append(torch.stack((loss.mean(1), loss[:, 0],
                                   (logits.argmax(-1) == target).float().mean(1)), dim=-1))
    by_segment = torch.cat(fields).view(*starts.shape, 3).mean(1).cpu().numpy()
    nll, first_nll, accuracy = by_segment.mean(0).tolist()
    return {
        f"bits_per_{args.unit}": nll / math.log(2),
        f"first_{args.unit}_bits": first_nll / math.log(2),
        f"teacher_forced_{args.unit}_accuracy": accuracy,
        "windows": starts.numel(),
        "segment_bits": (by_segment[:, :2] / math.log(2)).tolist(),
    }


def generate(model, name, prompt, length, cache=None):
    if name == "spectral" or name in ABLATIONS:
        generated = []
        ablation = name in ABLATIONS
        weights = model.causal_weights() if ablation and model.autoregressive else None
        for _ in range(length // BLOCK):
            block = model.generate_block(prompt, weights) if ablation else model(prompt).argmax(-1)
            generated.append(block)
            prompt = torch.cat((prompt[:, BLOCK:], block), dim=1)
        return torch.cat(generated, dim=1)

    context = prompt.size(1)
    if cache is None:
        cache = model.allocate_cache(prompt, context + length)
    token = model(prompt, slice(-1, None), cache).argmax(-1)
    generated = [token]
    for offset in range(context, context + length - 1):
        token = model(token, cache=cache, offset=offset).argmax(-1)
        generated.append(token)
    return torch.cat(generated, dim=1)


def generate_full_prefix(model, prompt, length):
    for _ in range(length):
        token = model(prompt, slice(-1, None)).argmax(-1)
        prompt = torch.cat((prompt, token), dim=1)
    return prompt[:, -length:]


def graph_measurements(generate_sequence, expected):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.autocast("cuda", dtype=torch.float16):
        static_output = generate_sequence()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_output, expected)
    times = []
    for _ in range(20):
        start = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return times


@torch.inference_mode()
def measure_generation(model, name, data, starts, args, tokenizer):
    model.eval()
    windows = make_windows(data, starts.flatten()[:256], args.context + BLOCK)
    hits = []
    with torch.autocast("cuda", dtype=torch.float16):
        for window in windows.split(args.batch):
            predicted = generate(model, name, window[:, :-BLOCK], BLOCK)
            hits.append(predicted == window[:, -BLOCK:])
    hits = torch.cat(hits)
    prompt = windows[:1, :-BLOCK].contiguous()
    cache = None
    if name.startswith("gpt") or name in CAUSAL_SPECTRAL:
        cache = model.allocate_cache(prompt, args.context + GENERATE)
    end_to_end, first = [], []
    torch.cuda.synchronize()
    with torch.autocast("cuda", dtype=torch.float16):
        for _ in range(3):
            generated = generate(model, name, prompt, GENERATE, cache)
        for _ in range(20):
            torch.cuda.synchronize()
            start = time.perf_counter()
            generated = generate(model, name, prompt, GENERATE, cache)
            torch.cuda.synchronize()
            end_to_end.append((time.perf_counter() - start) * 1000)
            start = time.perf_counter()
            if name in ABLATIONS:
                model.first_output(prompt)
            elif name == "spectral":
                model(prompt).argmax(-1)
            else:
                model(prompt, slice(-1, None), cache).argmax(-1)
            torch.cuda.synchronize()
            first.append((time.perf_counter() - start) * 1000)
    ids = generated[0].tolist()
    suffix = tokenizer.decode(ids) if tokenizer is not None else bytes(ids).decode("utf-8", errors="replace")
    result = {
        f"greedy_eight_{args.unit}_accuracy": hits.float().mean().item(),
        "greedy_exact_block": hits.all(1).float().mean().item(),
        "greedy_evaluation_windows": len(hits),
        "ms_to_first_output": statistics.median(first),
        f"ms_for_64_{args.unit}s": statistics.median(end_to_end),
        "measurements_ms": end_to_end,
        "suffix_example": suffix,
    }
    if args.cuda_graph:
        try:
            graph_times = graph_measurements(lambda: generate(model, name, prompt, GENERATE, cache), generated)
            result[f"graph_ms_for_64_{args.unit}s"] = statistics.median(graph_times)
            result["graph_measurements_ms"] = graph_times
        except (RuntimeError, AssertionError) as error:
            result["graph_error"] = str(error)
        if name in CAUSAL_SPECTRAL:
            try:
                with torch.autocast("cuda", dtype=torch.float16):
                    full_prefix = generate_full_prefix(model, prompt, GENERATE)
                result["cached_matches_full_prefix"] = torch.equal(generated, full_prefix)
                full_prefix_times = graph_measurements(
                    lambda: generate_full_prefix(model, prompt, GENERATE), full_prefix
                )
                result[f"full_prefix_graph_ms_for_64_{args.unit}s"] = statistics.median(full_prefix_times)
                result["full_prefix_graph_measurements_ms"] = full_prefix_times
            except (RuntimeError, AssertionError) as error:
                result["full_prefix_graph_error"] = str(error)
    return result


@torch.inference_mode()
def verify_gpt(model):
    model.eval()
    prompt = torch.arange(24, device="cuda")[None]
    altered = prompt.clone()
    altered[:, 16:] = 100
    with torch.autocast("cuda", dtype=torch.float16):
        full = model(prompt)
        torch.testing.assert_close(full[:, :16], model(altered)[:, :16], atol=0.002, rtol=0.02)
        cache = model.allocate_cache(prompt, 24)
        prefill = model(prompt[:, :20], cache=cache)
        torch.testing.assert_close(prefill, full[:, :20], atol=0.002, rtol=0.02)
        for offset in range(20, 24):
            cached = model(prompt[:, offset:offset+1], cache=cache, offset=offset)
            torch.testing.assert_close(cached, full[:, offset:offset+1], atol=0.002, rtol=0.02)


@torch.inference_mode()
def verify_ablation(model, context):
    if not model.autoregressive:
        return
    prefix = torch.arange(context, device="cuda")[None] % model.cfg.vocab_size
    previous = torch.arange(BLOCK - 1, device="cuda")[None]
    changed = previous.clone()
    changed[:, 3:] += 20
    with torch.autocast("cuda", dtype=torch.float16):
        teacher_forced = model(prefix, previous)
        torch.testing.assert_close(teacher_forced[:, :4], model(prefix, changed)[:, :4])
        encoded, weights = model.encode(prefix), model.causal_weights()
        for position in range(BLOCK):
            partial = model.decode(encoded, previous[:, :position], weights, position)
            torch.testing.assert_close(partial, teacher_forced[:, position], atol=0.002, rtol=0.02)


@torch.inference_mode()
def verify_causal_spectral(model, context, *, fp32_only=False):
    model.eval()
    prefix_length = context - 1
    vocab = model.token.num_embeddings
    prompt = torch.arange(context + BLOCK + 2, device="cuda")[None] % vocab
    altered = prompt.clone()
    altered[:, prefix_length:] = (altered[:, prefix_length:] + 100) % vocab
    positions = slice(prefix_length - 3, prefix_length)
    max_error = {}
    for fp16, atol, rtol in ((False, 0.00005, 0.00005), (True, 0.008, 0.02)):
        if fp16 and fp32_only:
            break
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            full = model(prompt, positions)
            torch.testing.assert_close(full, model(altered, positions), atol=atol, rtol=rtol)
            torch.testing.assert_close(full, model(prompt[:, :prefix_length], positions),
                                       atol=atol, rtol=rtol)
            cache = model.allocate_cache(prompt, prompt.size(1))
            prefill = model(prompt[:, :prefix_length], positions, cache=cache)
            torch.testing.assert_close(prefill, full, atol=atol, rtol=rtol)
            remaining = model(prompt, slice(prefix_length, None))
            steps = []
            for offset in range(prefix_length, prompt.size(1)):
                steps.append(model(prompt[:, offset:offset + 1], cache=cache, offset=offset))
            cached = torch.cat(steps, dim=1)
            # Mixed precision uses different GEMM shapes for one token and a full sequence.
            torch.testing.assert_close(cached, remaining, atol=atol, rtol=rtol)
            max_error["fp16" if fp16 else "fp32"] = (cached.float() - remaining.float()).abs().max().item()
    return max_error


def evaluate_checkpoint(model, name, data, starts, args, tokenizer):
    result = {"test": score(model, name, data, starts, args)}
    if name in CAUSAL_SPECTRAL:
        try:
            result["cached_logit_max_abs_error"] = verify_causal_spectral(model, args.context)
        except AssertionError as error:
            # Confirm causality in FP32 before accepting a mixed-precision discrepancy.
            result["cached_logit_max_abs_error"] = verify_causal_spectral(model, args.context, fp32_only=True)
            result["mixed_precision_verification_error"] = str(error)
            result["test_fp32"] = score(model, name, data, starts, args, fp16=False)
    result["generation"] = measure_generation(model, name, data, starts, args, tokenizer)
    return result


def save_checkpoint(path, model, name, seed, step, width):
    temporary = path.with_suffix(".tmp")
    torch.save({"model": name, "seed": seed, "step": step, "width": width,
                "state_dict": model.state_dict()}, temporary)
    temporary.replace(path)


def train(name, seed, data, args, output, tokenizer):
    torch.manual_seed(seed)
    model, width = build_model(name, args)
    model.cuda()
    if name.startswith("gpt"):
        verify_gpt(model)
    elif name in ABLATIONS:
        verify_ablation(model, args.context)
    elif name in CAUSAL_SPECTRAL:
        verify_causal_spectral(model, args.context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                                  weight_decay=getattr(args, "weight_decay", 0.01), fused=True)
    scaler = torch.amp.GradScaler("cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed + 1000)
    validation_starts = sample_segments(data["validation"], args.context, 6, 231)
    result = {"model": name, "seed": seed, "width": width,
              "parameters": count_params(model), "curve": []}
    ema_decay = getattr(args, "ema_decay", None)
    average = None
    if ema_decay is not None:
        average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay))
        result["ema"] = {"decay": ema_decay, "curve": []}
    ema_path = output.with_suffix(".ema.best.pt")
    best_path = output.with_suffix(".best.pt")
    last_path = output.with_suffix(".last.pt")
    metric = f"bits_per_{args.unit}"
    wall_seconds = 0
    targets_per_window = args.context + BLOCK - 1 if name in DENSE_LOSS else BLOCK
    milestones = {1, args.steps, *range(args.interval, args.steps, args.interval)}
    decay_steps = args.lr_decay_steps or args.steps
    model.train()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        progress = min(1.0, (step - 1) / max(1, decay_steps - 1))
        factor = min(step / 50, 0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2)
        optimizer.param_groups[0]["lr"] = args.lr * factor
        starts = torch.randint(data["train"].numel() - args.context - BLOCK + 1,
                               (args.batch,), generator=rng, device="cuda")
        windows = make_windows(data["train"], starts, args.context + BLOCK)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            if name in DENSE_LOSS:
                logits, target = model(windows[:, :-1]), windows[:, 1:]
            else:
                logits, target = logits_for_block(model, name, windows, args.context), windows[:, -BLOCK:]
            loss = F.cross_entropy(logits.transpose(1, 2), target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if average is not None:
            average.update_parameters(model)
        milestone = step in milestones
        check_time = args.train_seconds is not None and (
            step % 16 == 0 or wall_seconds + time.perf_counter() - start >= args.train_seconds - 1
        )
        if not (milestone or check_time):
            continue
        torch.cuda.synchronize()
        elapsed = wall_seconds + time.perf_counter() - start
        time_limit = args.train_seconds is not None and elapsed >= args.train_seconds
        if not (milestone or time_limit):
            continue
        wall_seconds = elapsed
        row = score(model, name, data["validation"], validation_starts, args)
        del row["segment_bits"]
        row.update(step=step, train_seconds=wall_seconds, last_batch_loss=loss.item())
        row[f"supervised_{args.unit}s"] = step * args.batch * targets_per_window
        if not math.isfinite(row["last_batch_loss"]):
            raise RuntimeError(f"Nonfinite training loss at step {step}")
        result["curve"].append(row)
        best = result.get("best_validation")
        if args.save_checkpoints and (best is None or row[metric] < best[metric]):
            save_checkpoint(best_path, model, name, seed, step, width)
            result["best_validation"] = {**row, "checkpoint": str(best_path)}
        if average is not None:
            ema = result["ema"]
            ema_row = score(average.module, name, data["validation"], validation_starts, args)
            del ema_row["segment_bits"]
            ema_row.update(step=step, train_seconds=wall_seconds)
            ema["curve"].append(ema_row)
            ema_best = ema.get("best_validation")
            if args.save_checkpoints and (ema_best is None or ema_row[metric] < ema_best[metric]):
                save_checkpoint(ema_path, average.module, name, seed, step, width)
                ema["best_validation"] = {**ema_row, "checkpoint": str(ema_path)}
            row[f"ema_{metric}"] = ema_row[metric]
        print(name, seed, json.dumps(row), flush=True)
        output.write_text(json.dumps(result, indent=2))
        if time_limit:
            break
        model.train()
        torch.cuda.synchronize()
        start = time.perf_counter()
    last_step = result["curve"][-1]["step"]
    if args.train_seconds is not None:
        result["stop_reason"] = "time_budget" if time_limit else "step_limit"
    if args.save_checkpoints:
        best = result["best_validation"]
        if best["step"] == last_step:
            result["last_checkpoint"] = str(best_path)
        else:
            save_checkpoint(last_path, model, name, seed, last_step, width)
            result["last_checkpoint"] = str(last_path)
        output.write_text(json.dumps(result, indent=2))
    del logits, loss, optimizer
    model.zero_grad(set_to_none=True)
    test_starts = sample_segments(data["test"], args.context, 24, 418)
    final = evaluate_checkpoint(model, name, data["test"], test_starts, args, tokenizer)
    result.update(final)
    if args.save_checkpoints:
        selected = final
        if best["step"] != last_step:
            checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["state_dict"])
            selected = evaluate_checkpoint(model, name, data["test"], test_starts, args, tokenizer)
        result.update({f"best_{key}": value for key, value in selected.items()})
    if average is not None:
        ema = result["ema"]
        ema["evaluated_step"] = last_step
        if args.save_checkpoints:
            checkpoint = torch.load(ema_path, map_location="cpu", weights_only=True)
            average.module.load_state_dict(checkpoint["state_dict"])
            ema["evaluated_step"] = checkpoint["step"]
        ema.update(evaluate_checkpoint(average.module, name, data["test"], test_starts, args, tokenizer))
    output.write_text(json.dumps(result, indent=2))
    print("DONE", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--spectral-kernel-length", type=int, help="Override the causal Spectral convolution length")
    parser.add_argument("--gpt-width", type=int, help="Override the auto-matched GPT width")
    parser.add_argument("--gpt-mlp-width", type=int, help="Override the GPT MLP hidden width")
    parser.add_argument("--gpt-dropout", type=float, default=0.0, help="Residual dropout for GPT")
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--train-seconds", type=float,
                        help="Stop after this much training time, excluding validation and checkpointing")
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.0006)
    parser.add_argument("--lr-decay-steps", type=int, help="Cosine learning-rate horizon, defaults to --steps")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--dropout", type=float, default=0.0, help="Residual dropout for causal Spectral models")
    parser.add_argument("--ema-decay", type=float, help="Also evaluate an exponential moving average of the weights")
    parser.add_argument("--bpe-vocab", type=int, default=0, help="0 for raw UTF-8 bytes")
    parser.add_argument("--tokenizer", type=Path, help="Reuse a saved BPE tokenizer")
    parser.add_argument("--cuda-graph", action="store_true", help="Also time fixed-shape graph replay")
    parser.add_argument("--save-checkpoints", action="store_true",
                        help="Save the final and best-validation weights and evaluate both")
    parser.add_argument("--models", nargs="+", choices=["spectral", "gpt", "gpt_block",
                                                       *ABLATIONS, *CAUSAL_SPECTRAL],
                        default=["spectral", "gpt"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    args = parser.parse_args()
    if args.steps < 1 or args.interval < 1:
        parser.error("--steps and --interval must be positive")
    if args.lr_decay_steps is not None and args.lr_decay_steps < 1:
        parser.error("--lr-decay-steps must be positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1)")
    if not 0 <= args.gpt_dropout < 1:
        parser.error("--gpt-dropout must be in [0, 1)")
    if args.gpt_width is not None and (args.gpt_width < HEAD_DIM or args.gpt_width % HEAD_DIM):
        parser.error(f"--gpt-width must be a positive multiple of {HEAD_DIM}")
    for flag, value in (("--spectral-kernel-length", args.spectral_kernel_length),
                        ("--gpt-mlp-width", args.gpt_mlp_width)):
        if value is not None and value < 1:
            parser.error(f"{flag} must be positive")
    if args.ema_decay is not None and not 0 < args.ema_decay < 1:
        parser.error("--ema-decay must be between 0 and 1")
    if args.train_seconds is not None and (not math.isfinite(args.train_seconds) or args.train_seconds <= 0):
        parser.error("--train-seconds must be positive and finite")
    if not 24 <= args.context <= 8192 - BLOCK:
        parser.error("context must fit an evaluation segment and GPT verification")
    if args.bpe_vocab and not 256 <= args.bpe_vocab <= 32768:
        parser.error("BPE vocabulary must fit the byte alphabet and signed 16-bit IDs")
    if args.tokenizer is not None and not args.bpe_vocab:
        parser.error("--tokenizer requires --bpe-vocab")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    data, hashes, tokenizer = load_data(args)
    args.vocab = 256 if tokenizer is None else tokenizer.get_vocab_size()
    args.unit = "byte" if tokenizer is None else "token"
    metadata = {**vars(args), "dataset": "Salesforce/wikitext: wikitext-2-raw-v1@b08601e",
                "sha256": hashes, f"split_{args.unit}s": {key: value.numel() for key, value in data.items()},
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                "encoding": "UTF-8 bytes" if tokenizer is None else "train-only byte-level BPE",
                "precision": "CUDA FP16 autocast; FP32 FFT"}
    (args.output / "settings.json").write_text(json.dumps(metadata, default=str, indent=2))
    for seed in args.seeds:
        for name in args.models:
            train(name, seed, data, args, args.output / f"{name}_{seed}.json", tokenizer)


if __name__ == "__main__":
    main()
