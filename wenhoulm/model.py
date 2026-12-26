"""A decoder-only Transformer (GPT style) written from scratch in NumPy.

Everything — forward pass, analytic backward pass, and the ops it is built
from (LayerNorm, GELU, causal multi-head attention, cross entropy) — is
implemented here with plain ndarray math. No autograd, no framework layers.

Shapes used throughout:
    B = batch size, T = sequence length, C = d_model, V = vocab_size,
    H = n_heads, hd = C // H, F = d_ff
"""
import numpy as np

from .config import GPTConfig


# --------------------------------------------------------------------------
# Primitive ops: (forward, backward) pairs
# --------------------------------------------------------------------------

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def gelu(x):
    """GELU with the tanh approximation (the one GPT-2 uses)."""
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x ** 3)
    th = np.tanh(u)
    return 0.5 * x * (1.0 + th)


def gelu_grad(x):
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x ** 3)
    th = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * x ** 2)
    return 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th ** 2) * du


def layernorm_fwd(x, g, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv
    out = xhat * g + b
    return out, (xhat, inv, g)


def layernorm_bwd(dout, cache, reduce_axes):
    xhat, inv, g = cache
    dg = (dout * xhat).sum(axis=reduce_axes)
    db = dout.sum(axis=reduce_axes)
    dxhat = dout * g
    dx = inv * (
        dxhat
        - dxhat.mean(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    )
    return dx, dg, db


def linear_fwd(x, w, b=None):
    out = x @ w
    if b is not None:
        out = out + b
    return out


def linear_bwd(dout, x, w):
    """Returns (dx, dw, db) for y = x @ w + b."""
    x2 = x.reshape(-1, x.shape[-1])
    dout2 = dout.reshape(-1, dout.shape[-1])
    dx = (dout @ w.T).reshape(x.shape)
    dw = x2.T @ dout2
    db = dout2.sum(axis=0)
    return dx, dw, db


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

class GPT:
    def __init__(self, cfg: GPTConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        C, F, V, T = cfg.d_model, cfg.d_ff, cfg.vocab_size, cfg.block_size
        std = 0.02
        resid_std = std / np.sqrt(2.0 * cfg.n_layers)

        p = {}
        p["wte"] = rng.normal(0.0, std, size=(V, C))
        p["wpe"] = rng.normal(0.0, std, size=(T, C))
        for i in range(cfg.n_layers):
            pre = f"blocks.{i}."
            p[pre + "ln1.g"] = np.ones(C)
            p[pre + "ln1.b"] = np.zeros(C)
            p[pre + "attn.wq"] = rng.normal(0.0, std, size=(C, C))
            p[pre + "attn.wk"] = rng.normal(0.0, std, size=(C, C))
            p[pre + "attn.wv"] = rng.normal(0.0, std, size=(C, C))
            p[pre + "attn.wo"] = rng.normal(0.0, resid_std, size=(C, C))
            p[pre + "ln2.g"] = np.ones(C)
            p[pre + "ln2.b"] = np.zeros(C)
            p[pre + "mlp.w1"] = rng.normal(0.0, std, size=(C, F))
            p[pre + "mlp.b1"] = np.zeros(F)
            p[pre + "mlp.w2"] = rng.normal(0.0, resid_std, size=(F, C))
            p[pre + "mlp.b2"] = np.zeros(C)
        p["ln_f.g"] = np.ones(C)
        p["ln_f.b"] = np.zeros(C)
        if not cfg.tie_weights:
            p["lm_head.w"] = rng.normal(0.0, std, size=(C, V))

        self.params = p
        # Causal mask: True where attention is forbidden (future positions).
        self._mask = np.triu(np.ones((T, T), dtype=bool), k=1)

    def param_count(self):
        return sum(v.size for v in self.params.values())

    # ---------------- forward ----------------

    def forward(self, tokens, cache=False):
        cfg = self.cfg
        p = self.params
        B, T = tokens.shape
        C, H = cfg.d_model, cfg.n_heads
        hd = C // H
        scale = 1.0 / np.sqrt(hd)

        x = p["wte"][tokens] + p["wpe"][:T]
        caches = [] if cache else None

        for i in range(cfg.n_layers):
            pre = f"blocks.{i}."

            # --- attention sub-block ---
            ln1_out, ln1_c = layernorm_fwd(x, p[pre + "ln1.g"], p[pre + "ln1.b"])
            q = linear_fwd(ln1_out, p[pre + "attn.wq"])
            k = linear_fwd(ln1_out, p[pre + "attn.wk"])
            v = linear_fwd(ln1_out, p[pre + "attn.wv"])

            def split_heads(a):
                return a.reshape(B, T, H, hd).transpose(0, 2, 1, 3)

            qh, kh, vh = split_heads(q), split_heads(k), split_heads(v)  # (B,H,T,hd)
            scores = (qh @ kh.transpose(0, 1, 3, 2)) * scale             # (B,H,T,T)
            scores = scores - self._mask[:T, :T] * 1e9
            att = softmax(scores, axis=-1)
            yh = att @ vh                                               # (B,H,T,hd)
            y = yh.transpose(0, 2, 1, 3).reshape(B, T, C)
            attn_out = linear_fwd(y, p[pre + "attn.wo"])
            x = x + attn_out

            # --- MLP sub-block ---
            ln2_out, ln2_c = layernorm_fwd(x, p[pre + "ln2.g"], p[pre + "ln2.b"])
            h1 = linear_fwd(ln2_out, p[pre + "mlp.w1"], p[pre + "mlp.b1"])
            a = gelu(h1)
            mlp_out = linear_fwd(a, p[pre + "mlp.w2"], p[pre + "mlp.b2"])
            x = x + mlp_out

            if cache:
                caches.append(dict(
                    ln1_out=ln1_out, ln1_c=ln1_c, qh=qh, kh=kh, vh=vh,
                    att=att, y=y,
                    ln2_out=ln2_out, ln2_c=ln2_c, h1=h1, a=a,
                ))

        h, lnf_c = layernorm_fwd(x, p["ln_f.g"], p["ln_f.b"])
        if cfg.tie_weights:
            logits = h @ p["wte"].T
        else:
            logits = h @ p["lm_head.w"]
        return logits, (tokens, h, lnf_c, caches) if cache else None

    # ---------------- loss + backward ----------------

    def loss_and_grads(self, tokens, targets):
        """Cross-entropy loss and gradients for every parameter."""
        cfg = self.cfg
        p = self.params
        B, T = tokens.shape
        C, H = cfg.d_model, cfg.n_heads
        hd = C // H
        scale = 1.0 / np.sqrt(hd)

        logits, (tokens, h, lnf_c, caches) = self.forward(tokens, cache=True)

        # --- cross entropy ---
        flat_logits = logits.reshape(-1, cfg.vocab_size)
        probs = softmax(flat_logits, axis=-1)
        n = flat_logits.shape[0]
        correct = probs[np.arange(n), targets.reshape(-1)]
        loss = float(-np.log(correct + 1e-12).mean())

        dlogits = probs.copy()
        dlogits[np.arange(n), targets.reshape(-1)] -= 1.0
        dlogits /= n
        dlogits = dlogits.reshape(B, T, cfg.vocab_size)

        grads = {}
        if cfg.tie_weights:
            # logits = h @ wte.T  =>  dh = dlogits @ wte
            grads["wte"] = dlogits.reshape(-1, cfg.vocab_size).T @ h.reshape(-1, C)
            dh = dlogits @ p["wte"]
        else:
            grads["lm_head.w"] = h.reshape(-1, C).T @ dlogits.reshape(-1, cfg.vocab_size)
            dh = dlogits @ p["lm_head.w"].T
        dx, grads["ln_f.g"], grads["ln_f.b"] = layernorm_bwd(
            dh, lnf_c, reduce_axes=(0, 1)
        )

        for i in reversed(range(cfg.n_layers)):
            pre = f"blocks.{i}."
            c = caches[i]

            # --- MLP backward ---
            dmlp = dx  # residual connection passes gradient straight through
            da, dw2, db2 = linear_bwd(dmlp, c["a"], p[pre + "mlp.w2"])
            grads[pre + "mlp.w2"], grads[pre + "mlp.b2"] = dw2, db2
            dh1 = da * gelu_grad(c["h1"])
            dln2, dw1, db1 = linear_bwd(dh1, c["ln2_out"], p[pre + "mlp.w1"])
            grads[pre + "mlp.w1"], grads[pre + "mlp.b1"] = dw1, db1
            dx_ln2, dg2, db_ln2 = layernorm_bwd(dln2, c["ln2_c"], reduce_axes=(0, 1))
            grads[pre + "ln2.g"], grads[pre + "ln2.b"] = dg2, db_ln2
            dx = dx + dx_ln2

            # --- attention backward ---
            dattn_out = dx
            dy, dwo, _ = linear_bwd(dattn_out, c["y"], p[pre + "attn.wo"])
            grads[pre + "attn.wo"] = dwo

            dyh = dy.reshape(B, T, H, hd).transpose(0, 2, 1, 3)   # (B,H,T,hd)
            d_att = dyh @ c["vh"].transpose(0, 1, 3, 2)           # (B,H,T,T)
            d_vh = c["att"].transpose(0, 1, 3, 2) @ dyh           # (B,H,T,hd)
            # softmax backward: att * (d_att - sum(d_att * att))
            d_scores = c["att"] * (d_att - (d_att * c["att"]).sum(axis=-1, keepdims=True))
            d_scores *= scale
            d_qh = d_scores @ c["kh"]
            d_kh = d_scores.transpose(0, 1, 3, 2) @ c["qh"]

            def merge_heads(a):
                return a.transpose(0, 2, 1, 3).reshape(B, T, C)

            dq, dk, dv = merge_heads(d_qh), merge_heads(d_kh), merge_heads(d_vh)
            dln1 = np.zeros_like(c["ln1_out"])
            for name, dqkv in (("wq", dq), ("wk", dk), ("wv", dv)):
                d_ln, dw, _ = linear_bwd(dqkv, c["ln1_out"], p[pre + "attn." + name])
                grads[pre + "attn." + name] = dw
                dln1 += d_ln
            dx_ln1, dg1, db_ln1 = layernorm_bwd(dln1, c["ln1_c"], reduce_axes=(0, 1))
            grads[pre + "ln1.g"], grads[pre + "ln1.b"] = dg1, db_ln1
            dx = dx + dx_ln1

        # --- embedding backward ---
        if cfg.tie_weights:
            grads["wte"] = grads["wte"] + self._embed_bwd(dx, tokens)
        else:
            grads["wte"] = self._embed_bwd(dx, tokens)
        grads["wpe"] = np.zeros_like(p["wpe"])
        grads["wpe"][:T] = dx.sum(axis=0)

        # keep dict key order aligned with params
        grads = {k: grads[k] for k in p}
        return loss, grads

    def _embed_bwd(self, dx, tokens):
        g = np.zeros_like(self.params["wte"])
        np.add.at(g, tokens, dx)
        return g

    # ---------------- generation ----------------

    def generate(self, tokens, max_new_tokens=100, temperature=1.0, top_k=None,
                 rng=None):
        rng = rng or np.random.default_rng()
        ids = list(tokens)
        for _ in range(max_new_tokens):
            ctx = np.array([ids[-self.cfg.block_size:]], dtype=np.int64)
            logits, _ = self.forward(ctx)
            last = logits[0, -1] / max(temperature, 1e-8)
            if top_k is not None:
                kth = np.partition(last, -top_k)[-top_k]
                last = np.where(last < kth, -np.inf, last)
            p = softmax(last)
            ids.append(int(rng.choice(len(p), p=p)))
        return ids

    # ---------------- (de)serialisation ----------------

    def state_dict(self):
        return {k: v.copy() for k, v in self.params.items()}

    def load_state_dict(self, state):
        for k in self.params:
            if k in state:
                self.params[k][...] = state[k]
