"""Tiny corpus helpers: load, split, sample random training batches."""
import numpy as np


def load_ids(path, tokenizer):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return np.array(tokenizer.encode(text), dtype=np.int64)


def split(ids, val_frac=0.1):
    n = int(len(ids) * (1.0 - val_frac))
    return ids[:n], ids[n:]


def get_batch(ids, batch_size, block_size, rng):
    """Sample (x, y) pairs; y is x shifted left by one token."""
    max_start = len(ids) - block_size - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([ids[i:i + block_size] for i in starts])
    y = np.stack([ids[i + 1:i + 1 + block_size] for i in starts])
    return x, y
