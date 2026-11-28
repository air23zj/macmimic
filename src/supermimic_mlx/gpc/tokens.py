# SPDX-License-Identifier: Apache-2.0
"""Packing of the 16 x 7 FSQ motion code into 4 tokens of 2401 values, and code statistics, in MLX / NumPy.

Ported from super-gpc (https://github.com/DollhouseRobotics/super-gpc, commit b5639f0, Apache-2.0):
``codes_to_tokens`` and ``tokens_to_codes`` from ``src/super_gpc/rl/prior.py`` (lines 28-56), ``code_stats`` from
``src/super_gpc/tasks/tracking/rl/stage2.py`` (lines 110-140). Changes: torch to MLX (packing) and NumPy (statistics);
the token unpacking uses integer division and remainder instead of float floors (its ONNX export trick); the statistics
are reduced to the numbers MacMimic logs (token perplexities, entropy ratio, distinct codes, extreme share, levels used)
instead of super-gpc's per-token and per-level breakdown.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

HALF_LEVELS = 3
LEVELS = 2 * HALF_LEVELS + 1  # 7
GROUP = 4  # FSQ scalars per token
NUM_TOKENS = 4  # 16 scalars
VOCAB = LEVELS**GROUP  # 2401


def codes_to_tokens(codes: mx.array) -> mx.array:
    """(..., 16) integer-valued FSQ codes in -3..3 -> (..., 4) int32 tokens in 0..2400.

    Scalar ``4 g + i`` contributes ``(code + 3) * 7**i`` to token ``g`` (little endian within a group)."""
    idx = (mx.round(codes).astype(mx.int32) + HALF_LEVELS).reshape(*codes.shape[:-1], NUM_TOKENS, GROUP)
    basis = mx.array([LEVELS**i for i in range(GROUP)], dtype=mx.int32)
    return (idx * basis).sum(-1)


def tokens_to_codes(tokens: mx.array) -> mx.array:
    """Inverse of ``codes_to_tokens``: (..., 4) tokens -> (..., 16) float32 codes."""
    basis = mx.array([LEVELS**i for i in range(GROUP)], dtype=mx.int32)
    digits = (tokens.astype(mx.int32)[..., None] // basis) % LEVELS
    return (digits - HALF_LEVELS).astype(mx.float32).reshape(*tokens.shape[:-1], NUM_TOKENS * GROUP)


def code_stats(codes: np.ndarray) -> dict:
    """Usage statistics of a batch of (N, 16) FSQ codes.

    ``tok_ppl``: mean over the 4 tokens of exp(entropy) of the token histogram (1 = collapsed, 2401 = uniform);
    ``tok_ppl_min``: the smallest of the 4; ``tok_ppl_each``: the 4 (a list); ``tok_entropy_ratio``: mean of
    entropy / log(VOCAB); ``code_distinct``: distinct 4-token rows / rows; ``extreme_frac``: share of codes at +-3;
    ``levels_used``: mean over the 16 scalars of the number of the 7 levels that occur;
    ``level_entropy_ratio``: mean over the scalars of the level entropy / log 7 (super-gpc's stage2.py)."""
    codes = np.asarray(codes)
    idx = (np.round(codes).astype(np.int64) + HALF_LEVELS).reshape(len(codes), NUM_TOKENS, GROUP)
    tokens = (idx * LEVELS ** np.arange(GROUP)).sum(-1)
    ent = []
    for k in range(NUM_TOKENS):
        p = np.bincount(tokens[:, k], minlength=VOCAB).astype(np.float64)
        p = p[p > 0] / len(tokens)
        ent.append(float(-(p * np.log(p)).sum()))
    ppl = np.exp(ent)
    hist = np.stack([np.bincount(c, minlength=LEVELS) for c in idx.reshape(len(codes), -1).T]) / len(codes)  # (16, 7)
    lev_ent = -(hist * np.log(np.where(hist > 0, hist, 1.0))).sum(-1) / math.log(LEVELS)
    return {
        "tok_ppl": float(ppl.mean()),
        "tok_ppl_min": float(ppl.min()),
        "tok_ppl_each": [float(x) for x in ppl],
        "tok_entropy_ratio": float(np.mean(ent) / math.log(VOCAB)),
        "code_distinct": len(np.unique(tokens, axis=0)) / len(tokens),
        "extreme_frac": float((np.abs(codes) == HALF_LEVELS).mean()),
        "levels_used": float((hist > 0).sum(-1).mean()),
        "level_entropy_ratio": float(lev_ent.mean()),
    }
