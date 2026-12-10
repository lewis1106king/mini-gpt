"""체크포인트에서 글을 생성한다."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from minigpt.model import GPT, GPTConfig
from minigpt.tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="체크포인트 샘플")
    parser.add_argument("--ckpt", default="runs/small_char/ckpt_best.pt")
    parser.add_argument("--vocab", default="")
    parser.add_argument("--prompt", default="나는 어릴 적에")
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    ckpt_path = ROOT / args.ckpt
    vocab_path = Path(args.vocab) if args.vocab else ckpt_path.parent / "vocab.json"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    tokenizer = CharTokenizer.load(vocab_path)
    torch.manual_seed(args.seed)
    ids = tokenizer.encode(args.prompt) or [tokenizer.unk_id]
    idx = torch.tensor([ids], dtype=torch.long)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
