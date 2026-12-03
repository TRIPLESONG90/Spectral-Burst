"""Chat locally with a saved Causal Spectral WikiText-2 model."""

import argparse
import json
import math
from pathlib import Path
import re
import sys

import torch

from experiments.vanilla_spectral_scaleup_20261203.causal_spectral import CausalSpectralLM


RESULTS = Path(__file__).resolve().parent / "results"
SUPPORTED_MODELS = ("spectral_causal_dense", "spectral_causal_block")
NEXT_TURN = re.compile(r"\n[ \t]*(?:User|Assistant):")


def latest_checkpoint(results):
    checkpoints = [
        path
        for name in SUPPORTED_MODELS
        for path in results.rglob(f"{name}_*.best.pt")
        if path.is_file()
        and path.with_name("settings.json").is_file()
        and path.with_name("tokenizer.json").is_file()
    ]
    if not checkpoints:
        raise FileNotFoundError(f"No Causal Spectral best checkpoint with a tokenizer in {results}")
    return max(checkpoints, key=lambda path: (path.stat().st_mtime_ns, path))


class SpectralChat:
    def __init__(self, checkpoint_path, device, max_new_tokens, temperature, seed):
        from tokenizers import Tokenizer

        settings = json.loads(checkpoint_path.with_name("settings.json").read_text(encoding="utf-8"))
        snapshot = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.name = snapshot["model"]
        self.step = snapshot["step"]
        if self.name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported checkpoint model {self.name!r}")

        self.tokenizer = Tokenizer.from_file(str(checkpoint_path.with_name("tokenizer.json")))
        state = snapshot["state_dict"]
        vocab, width = state["token.weight"].shape
        if self.tokenizer.get_vocab_size() != vocab:
            raise ValueError("The tokenizer vocabulary size differs from the checkpoint")
        self.context = settings["context"]
        if max_new_tokens >= self.context:
            raise ValueError(f"--max-new-tokens must be smaller than the {self.context}-token context")

        kernel_length = state["layers.0.kernel"].size(-1)
        self.model = CausalSpectralLM(vocab, width, settings["depth"], kernel_length)
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
        self.history = []

    def reset(self):
        self.history.clear()

    @torch.inference_mode()
    def reply(self, message):
        turn = self.tokenizer.encode(f"User: {message}\nAssistant:").ids
        prompt_budget = self.context - self.max_new_tokens
        prompt_ids = (self.history + turn)[-prompt_budget:]
        prompt = torch.tensor([prompt_ids], device=self.device)
        cache = self.model.allocate_cache(prompt, len(prompt_ids) + self.max_new_tokens)
        logits = self.model(prompt, slice(-1, None), cache)

        generated = []
        answer = ""
        for index in range(self.max_new_tokens):
            if self.temperature == 0:
                token = logits.argmax(dim=-1)
            else:
                scores, ids = logits.flatten().topk(min(40, logits.size(-1)))
                weights = ((scores - scores[0]) / self.temperature).softmax(dim=-1)
                token = ids[torch.multinomial(weights, 1, generator=self.generator)].reshape(1, 1)
            generated.append(token.item())
            decoded = self.tokenizer.decode(generated)
            next_turn = NEXT_TURN.search(decoded)
            if next_turn:
                answer = decoded[:next_turn.start()].strip()
                break
            answer = decoded.strip()
            if index + 1 < self.max_new_tokens:
                logits = self.model(token, cache=cache, offset=len(prompt_ids) + index)

        reply_ids = self.tokenizer.encode(f" {answer}\n\n").ids
        self.history = (prompt_ids + reply_ids)[-self.context:]
        return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Use a specific checkpoint instead of the newest best snapshot")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8, help="Use 0 for greedy decoding")
    parser.add_argument("--seed", type=int, help="Seed the sampler")
    parser.add_argument("--prompt", help="Generate one reply and exit")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.temperature < 0 or not math.isfinite(args.temperature):
        parser.error("--temperature must be finite and nonnegative")
    if args.prompt is not None and not args.prompt.strip():
        parser.error("--prompt must contain text")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        checkpoint = args.checkpoint or latest_checkpoint(RESULTS)
        chat = SpectralChat(checkpoint, device, args.max_new_tokens, args.temperature, args.seed)
    except ModuleNotFoundError as error:
        if error.name != "tokenizers":
            raise
        parser.error("Install the tokenizer dependency with `python3 -m pip install tokenizers==0.21.4`")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))

    print(f"{checkpoint.parent.name}/{checkpoint.name} · {chat.step:,} steps · {device}", file=sys.stderr)
    if args.prompt is not None:
        print(chat.reply(args.prompt))
        return

    print("영어 WikiText-2 기반 실험 모델입니다. /reset 대화 초기화 · /exit 종료")
    while True:
        try:
            message = input("나> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message == "/exit":
            break
        if message == "/reset":
            chat.reset()
            print("대화를 초기화했습니다.")
        elif message:
            print("Spectral>", chat.reply(message) or "(빈 응답)")


if __name__ == "__main__":
    main()
