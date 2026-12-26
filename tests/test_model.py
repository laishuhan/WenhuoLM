"""Smoke tests for the tokenizer and a tiny forward/backward step."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wenhoulm.config import GPTConfig
from wenhoulm.model import GPT
from wenhoulm.tokenizer import CharTokenizer


def test_tokenizer_roundtrip():
    tok = CharTokenizer.from_text("hello 世界")
    assert tok.vocab_size == len(set("hello 世界"))
    ids = tok.encode("hello 世界")
    assert tok.decode(ids) == "hello 世界"
    try:
        tok.encode("x")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_forward_shape_and_loss_moves():
    tok = CharTokenizer.from_text("to be or not to be that is the question")
    ids = np.array(tok.encode("to be or not to be"), dtype=np.int64)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=32, d_model=16,
                    n_heads=2, d_ff=32, n_layers=1)
    model = GPT(cfg)
    x = ids[:-1]
    y = ids[1:]
    logits, _ = model.forward(x[None, :])
    assert logits.shape == (1, len(x), tok.vocab_size)
    loss0, grads = model.loss_and_grads(x[None, :], y[None, :])
    lr = 0.5
    for k in model.params:
        model.params[k] -= lr * grads[k]
    loss1, _ = model.loss_and_grads(x[None, :], y[None, :])
    assert loss1 < loss0, (loss0, loss1)


if __name__ == "__main__":
    test_tokenizer_roundtrip()
    test_forward_shape_and_loss_moves()
    print("PASS")
