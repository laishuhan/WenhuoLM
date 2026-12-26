"""Sample from a trained WenhuoLM checkpoint.

Example:
    python -m wenhoulm.sample --ckpt checkpoints/ckpt.npz --prompt "To be"
"""
import argparse

import numpy as np

from .model import softmax
from .train import load_checkpoint


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/ckpt.npz")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    model, tokenizer, meta = load_checkpoint(args.ckpt)
    rng = np.random.default_rng(args.seed)
    ids = tokenizer.encode(args.prompt) if args.prompt else [0]
    out = model.generate(ids, max_new_tokens=args.tokens,
                         temperature=args.temperature, top_k=args.top_k, rng=rng)
    print(tokenizer.decode(out))
    print(f"\n[step={meta['step']} val_loss={meta['val_loss']:.4f}]")


if __name__ == "__main__":
    main()
