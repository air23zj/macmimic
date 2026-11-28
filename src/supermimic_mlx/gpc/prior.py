# SPDX-License-Identifier: Apache-2.0
"""Stage 2 prior: a causal transformer over the 4 FSQ code tokens of one control step, in MLX.

Ported from super-gpc (https://github.com/DollhouseRobotics/super-gpc, commit b5639f0, Apache-2.0): ``RunningObsNorm``,
``CodePrior``, ``nucleus_keep`` and ``nucleus_sample`` from ``src/super_gpc/rl/prior.py``. Changes: torch to MLX; the
PyTorch ``TransformerEncoderLayer`` is a hand-written post-LN layer with the same four dropout sites, PyTorch's default
initialization and identical starting weights in the layers; the observation statistics live in NumPy float64 outside
``parameters()`` (no data-parallel all-reduce); ``generate`` computes position k from the prefix 0..k only (equal to the
full recompute under the causal mask) and returns tokens only; bf16 for the feed-forward, head and observation-encoder
matmuls is a module switch taken only by ``logits(train=True)``, so evaluation and generation are always fp32 (the bf16
path adds the bias in fp32; super-gpc adds it in bf16); no ONNX export path.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map

from .tokens import NUM_TOKENS, VOCAB

# bf16 matmuls of the feed-forward, head and observation encoder, taken only by logits(train=True). Read at trace time
# under mx.compile: set it once per process, before compiling.
_BF16_LINEARS = False


def set_bf16_linears(on: bool) -> None:
    global _BF16_LINEARS
    _BF16_LINEARS = bool(on)


def _linear(layer: nn.Linear, x: mx.array, train: bool) -> mx.array:
    if train and _BF16_LINEARS:
        y = (x.astype(mx.bfloat16) @ layer.weight.astype(mx.bfloat16).T).astype(mx.float32)
        return y + layer.bias
    return layer(x)


class ObsNorm:
    """EMA mean / variance (float64, NumPy), applied as clip((x - mean) / sqrt(var + eps), -clamp, clamp)."""

    def __init__(self, dim: int, decay: float = 0.999, clamp: float = 5.0, eps: float = 1e-5):
        self.decay, self.clamp, self.eps = decay, clamp, eps
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.updates = 0
        # float32 copies read by __call__ (derived from the float64 statistics); a compiled function lists
        # ``arrays`` in inputs= so it sees updates instead of baking the statistics in as trace-time constants
        self.arrays: dict = {}
        self._refresh()

    def _refresh(self) -> None:
        self.arrays["mean"] = mx.array(self.mean.astype(np.float32))
        self.arrays["std"] = mx.array(np.sqrt(self.var.astype(np.float32) + np.float32(self.eps)))

    def update(self, x: np.ndarray) -> None:
        dim = self.mean.shape[0]
        assert np.shape(x)[-1] == dim, (
            f"ObsNorm.update: observations of width {np.shape(x)[-1]}, the normalizer has {dim}"
        )
        x = np.asarray(x, np.float64).reshape(-1, dim)
        d = self.decay
        self.mean = d * self.mean + (1 - d) * x.mean(0)
        self.var = d * self.var + (1 - d) * x.var(0)  # population variance
        self.updates += 1
        self._refresh()

    def __call__(self, x: mx.array) -> mx.array:
        return mx.clip((x - self.arrays["mean"]) / self.arrays["std"], -self.clamp, self.clamp)

    def state(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "updates": int(self.updates)}

    def load(self, state: dict) -> None:
        self.mean = np.asarray(state["mean"], np.float64).copy()
        self.var = np.asarray(state["var"], np.float64).copy()
        self.updates = int(state["updates"])
        self._refresh()


class _Layer(nn.Module):
    """PyTorch TransformerEncoderLayer (post-LN, GELU, batch_first): dropout on the attention weights, after the
    attention, after the GELU and after the second linear."""

    def __init__(self, d: int, ff: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        bound = math.sqrt(6.0 / (d + 3 * d))  # xavier_uniform on the (3d, d) in-projection
        self.q, self.k, self.v = (nn.Linear(d, d) for _ in range(3))
        for lin in (self.q, self.k, self.v):
            lin.weight = mx.random.uniform(-bound, bound, (d, d))
            lin.bias = mx.zeros((d,))
        self.out = nn.Linear(d, d)
        self.out.bias = mx.zeros((d,))
        self.ln1, self.ln2 = nn.LayerNorm(d, eps=1e-5), nn.LayerNorm(d, eps=1e-5)
        self.ff1, self.ff2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.drop = nn.Dropout(dropout)

    def __call__(self, x: mx.array, mask: mx.array, train: bool) -> mx.array:
        b, n, d = x.shape
        h = self.heads

        def split(t):
            return t.reshape(b, n, h, d // h).transpose(0, 2, 1, 3)

        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        att = mx.softmax((q @ k.transpose(0, 1, 3, 2)) / math.sqrt(d // h) + mask, axis=-1)
        if train:
            att = self.drop(att)
        a = (att @ v).transpose(0, 2, 1, 3).reshape(b, n, d)
        a = self.out(a)
        if train:
            a = self.drop(a)
        x = self.ln1(x + a)
        f = nn.gelu(_linear(self.ff1, x, train))
        if train:
            f = self.drop(f)
        f = _linear(self.ff2, f, train)
        if train:
            f = self.drop(f)
        return self.ln2(x + f)


class CodePrior(nn.Module):
    def __init__(
        self,
        obs_dim: int = 93,
        d_model: int = 1024,
        ff: int = 4096,
        layers: int = 3,
        heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.obs_norm = ObsNorm(obs_dim)  # plain Python object: not part of parameters()
        self.enc1, self.enc2 = nn.Linear(obs_dim, d_model), nn.Linear(d_model, d_model)
        emb = nn.Linear(VOCAB, d_model)  # PyTorch Linear(2401, d) init, used as a gather
        self.tok_weight, self.tok_bias = emb.weight.T, emb.bias  # (2401, d), (d,)
        self.pos = mx.random.normal((1, NUM_TOKENS, d_model))
        first = _Layer(d_model, ff, heads, dropout)
        self.layers = [first]
        for _ in range(layers - 1):
            copy = _Layer(d_model, ff, heads, dropout)
            copy.update(tree_map(lambda a: a, first.parameters()))
            self.layers.append(copy)
        self.head = nn.Linear(d_model, VOCAB)

    def logits(self, obs: mx.array, tokens: mx.array, train: bool = False) -> mx.array:
        """Causal logits (B, L, 2401), L = 1 + number of given tokens (at most 4): position k sees the observation and
        tokens[:, :k]; tokens beyond the first L - 1 are never read."""
        n = min(tokens.shape[1] + 1, NUM_TOKENS)
        ctx = _linear(self.enc2, nn.gelu(_linear(self.enc1, self.obs_norm(obs), train)), train)
        emb = self.tok_weight[tokens[:, : n - 1]] + self.tok_bias
        x = mx.concatenate([ctx[:, None], emb], axis=1) + self.pos[:, :n]
        i = mx.arange(n)
        mask = mx.where(i[None, :] > i[:, None], -mx.inf, 0.0)
        for layer in self.layers:
            x = layer(x, mask, train)
        return _linear(self.head, x, train)

    def loss(self, obs: mx.array, tokens: mx.array, label_smoothing: float = 0.01):
        """Teacher-forced label-smoothed cross-entropy over the 4 positions, training mode.
        Returns (loss, (cross-entropy without smoothing, per-position accuracy (4,)))."""
        lg = self.logits(obs, tokens, train=True)
        lse = mx.logsumexp(lg, axis=-1)
        tgt = mx.take_along_axis(lg, tokens[..., None], axis=-1)[..., 0]
        nll = lse - tgt
        loss = mx.mean(lse - (1 - label_smoothing) * tgt - label_smoothing * mx.mean(lg, axis=-1))
        acc = mx.mean((mx.argmax(lg, axis=-1) == tokens).astype(mx.float32), axis=0)
        return loss, (mx.mean(nll), acc)

    def generate(self, obs: mx.array, uniforms: mx.array, top_p: float = 0.9, temperature: float = 1.0) -> mx.array:
        """Sample the 4 tokens of one control step with uniforms (B, 4), fp32, no dropout. Position k is computed from
        the prefix 0..k only, which equals the full 4-position recompute under the causal mask."""
        tokens = mx.zeros((obs.shape[0], 0), mx.int32)
        for k in range(NUM_TOKENS):
            lg = self.logits(obs, tokens, train=False)[:, k]
            tok = nucleus_sample(lg, uniforms[:, k], top_p, temperature)
            tokens = mx.concatenate([tokens, tok[:, None]], axis=1)
        return tokens


def nucleus_sample(logits: mx.array, u: mx.array, top_p: float = 0.9, temperature: float = 1.0) -> mx.array:
    """Draw from the temperature-scaled top-p nucleus by inverting the kept CDF (vocabulary order) at ``u``.

    A token is kept when the mass ranked strictly before it (stable descending sort, ties to the lower index) is at
    most top_p (the top token is always kept)."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    probs = mx.softmax(logits.astype(mx.float32) / temperature, axis=-1)
    order = mx.argsort(-probs, axis=-1)  # stable
    sp = mx.take_along_axis(probs, order, axis=-1)
    cum = mx.cumsum(sp, axis=-1)
    before = mx.concatenate([mx.zeros_like(cum[..., :1]), cum[..., :-1]], axis=-1)
    keep_sorted = (before <= top_p) | (mx.arange(probs.shape[-1]) == 0)
    keep = mx.take_along_axis(keep_sorted, mx.argsort(order, axis=-1), axis=-1)
    kept = probs * keep
    cdf = mx.cumsum(kept, axis=-1) / mx.sum(kept, axis=-1, keepdims=True)
    pos = mx.sum(cdf <= u.astype(mx.float32)[..., None], axis=-1)
    last = mx.max(keep * mx.arange(probs.shape[-1]), axis=-1)
    return mx.minimum(pos, last).astype(mx.int32)
