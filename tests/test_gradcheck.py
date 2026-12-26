"""Finite-difference gradient check for every parameter tensor.

Run:  python tests/test_gradcheck.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wenhoulm.config import GPTConfig
from wenhoulm.model import GPT


def check(tie_weights=True):
    cfg = GPTConfig(vocab_size=11, block_size=8, d_model=12, n_heads=3,
                    d_ff=16, n_layers=2, tie_weights=tie_weights, seed=0)
    model = GPT(cfg)
    # Scale up the random init: at default init the logits are near-uniform
    # and gradients are ~1e-6, too small for a meaningful finite difference.
    for k in model.params:
        if model.params[k].ndim == 2:
            model.params[k] *= 30.0
    rng = np.random.default_rng(1)
    x = rng.integers(0, cfg.vocab_size, size=(2, cfg.block_size))
    y = rng.integers(0, cfg.vocab_size, size=(2, cfg.block_size))

    loss, grads = model.loss_and_grads(x, y)
    eps = 1e-6
    worst = 0.0
    worst_name = ""
    num_checked = 0

    for name, param in model.params.items():
        flat = param.reshape(-1)
        k = min(6, flat.size)
        idxs = rng.choice(flat.size, size=k, replace=False)
        for idx in idxs:
            orig = flat[idx]
            flat[idx] = orig + eps
            lp, _ = model.loss_and_grads(x, y)
            flat[idx] = orig - eps
            lm, _ = model.loss_and_grads(x, y)
            flat[idx] = orig
            num_grad = (lp - lm) / (2 * eps)
            ana_grad = grads[name].reshape(-1)[idx]
            diff = abs(num_grad - ana_grad) / max(
                1e-8, abs(num_grad) + abs(ana_grad))
            if diff > worst:
                worst, worst_name = diff, name
            num_checked += 1

    ok = worst < 1e-5
    print(f"tie_weights={tie_weights}: checked {num_checked} entries, "
          f"worst rel err {worst:.2e} ({worst_name}) -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok, loss


if __name__ == "__main__":
    ok1, loss1 = check(tie_weights=True)
    ok2, loss2 = check(tie_weights=False)
    # loss with a scaled random init (tensors scaled inside check)
    sys.exit(0 if ok1 and ok2 else 1)
