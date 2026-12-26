"""Train WenhuoLM on CPU from scratch.

Example:
    python -m wenhoulm.train --data data/corpus.txt --steps 2000
"""
import argparse
import json
import os
import time

import numpy as np

from .config import GPTConfig
from .data import get_batch, load_ids, split
from .model import GPT
from .optim import AdamW, clip_grads
from .tokenizer import CharTokenizer


def parse_args():
    ap = argparse.ArgumentParser(description="Train WenhuoLM (NumPy, CPU)")
    ap.add_argument("--data", required=True, help="path to a UTF-8 text corpus")
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-interval", type=int, default=100)
    ap.add_argument("--eval-iters", type=int, default=10)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    return ap.parse_args()


def lr_at(step, args):
    """Linear warmup then cosine decay."""
    if step < args.warmup:
        return args.lr * (step + 1) / max(1, args.warmup)
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    progress = min(max(progress, 0.0), 1.0)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * progress))


def evaluate(model, ids, batch_size, block_size, iters, rng):
    losses = []
    for _ in range(iters):
        x, y = get_batch(ids, batch_size, block_size, rng)
        loss, _ = model.loss_and_grads(x, y)
        losses.append(loss)
    return float(np.mean(losses))


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()
    tokenizer = CharTokenizer.from_text(text)
    ids = np.array(tokenizer.encode(text), dtype=np.int64)
    train_ids, val_ids = split(ids, args.val_frac)
    print(f"corpus: {len(text):,} chars, vocab: {tokenizer.vocab_size}, "
          f"train: {len(train_ids):,}, val: {len(val_ids):,}")

    cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        seed=args.seed,
    )
    model = GPT(cfg)
    print(f"model: {model.param_count():,} parameters")

    opt = AdamW(model.params, lr=args.lr, weight_decay=args.weight_decay)
    best_val = float("inf")
    t0 = time.time()
    running = []

    for step in range(args.steps):
        x, y = get_batch(train_ids, args.batch_size, args.block_size, rng)
        loss, grads = model.loss_and_grads(x, y)
        gnorm = clip_grads(grads, args.grad_clip)
        opt.step(grads, lr=lr_at(step, args))
        running.append(loss)

        if (step + 1) % args.log_interval == 0:
            dt = time.time() - t0
            print(f"step {step + 1:5d}/{args.steps} | loss {np.mean(running):.4f} "
                  f"| gnorm {gnorm:.2f} | lr {lr_at(step, args):.2e} "
                  f"| {dt:.1f}s")
            running = []

        if (step + 1) % args.eval_interval == 0 or step + 1 == args.steps:
            val = evaluate(model, val_ids, args.batch_size, args.block_size,
                           args.eval_iters, rng)
            print(f"          val loss {val:.4f}")
            if val < best_val:
                best_val = val
                save_checkpoint(os.path.join(args.out_dir, "ckpt.npz"),
                                model, tokenizer, cfg, step + 1, val)
                print(f"          saved checkpoint (best val {best_val:.4f})")

    sample_text = model.generate(tokenizer.encode(text[:20]), max_new_tokens=200,
                                 temperature=0.8, top_k=20, rng=rng)
    print("sample:\n" + tokenizer.decode(sample_text))
    print(f"done in {time.time() - t0:.1f}s, best val loss {best_val:.4f}")


def save_checkpoint(path, model, tokenizer, cfg, step, val_loss):
    arrays = {f"param::{k}": v for k, v in model.params.items()}
    arrays["meta"] = np.array(json.dumps({
        "config": cfg.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "step": step,
        "val_loss": val_loss,
    }, ensure_ascii=False))
    np.savez(path, **arrays)


def load_checkpoint(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    cfg = GPTConfig.from_dict(meta["config"])
    tokenizer = CharTokenizer.from_dict(meta["tokenizer"])
    model = GPT(cfg)
    for k in model.params:
        model.params[k][...] = z[f"param::{k}"]
    return model, tokenizer, meta


if __name__ == "__main__":
    main()
