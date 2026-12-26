"""AdamW and gradient clipping, from scratch."""
import numpy as np


class AdamW:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.1):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for k, p in self.params.items():
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            mhat = self.m[k] / bc1
            vhat = self.v[k] / bc2
            # weight decay on matrices only (not biases / LayerNorm gains)
            decay = self.wd * p if p.ndim >= 2 else 0.0
            p -= lr * (mhat / (np.sqrt(vhat) + self.eps) + decay)


def clip_grads(grads, max_norm):
    total = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
    if total > max_norm:
        scale = max_norm / (total + 1e-12)
        for k in grads:
            grads[k] = grads[k] * scale
    return total
