"""Networks of the dexterous-hand SuperMimic variant (MLX): actor, world model, termination head, critic.

Architecture as Dex-Supermimic documents it (its notes and released checkpoints): an actor on a 3-frame observation
history, a world model that predicts only the physical state change and contacts, a learned real-termination head
and a critic on privileged task context. Matmul precision follows supermimic_mlx.networks (bf16 where the GPU is
faster, fp32 heads and normalizers).
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..networks import MLP, RunningNorm
from ..rotations import T, mv3
from .mdp import DELTA_DIM, STATE_DIM, integrate, unpack

# per-dimension floors of the world model's error normalization: q, qd, cube position, rotation, v, w
ERROR_FLOOR = np.array([0.003] * 20 + [0.05] * 20 + [0.001] * 3 + [0.005] * 3 + [0.02] * 3 + [0.05] * 3, np.float32)
# the delta's channels that integrate velocities: dq, dp and the body-frame rotation vector
INTEGRATED = np.zeros(DELTA_DIM, bool)
INTEGRATED[np.r_[0:20, 40:46]] = True


def kinematic_delta(x: mx.array, d: mx.array, dt: float, substeps: int) -> mx.array:
    """The delta d with its integrated channels replaced by the kinematic integral of the old velocities (x) and the
    new ones (x + d's velocity channels) over one control step. The palm is fixed within an episode, so in the palm
    frame dq/dt = qd, dp/dt = v and dR/dt = [w]x R (w palm-frame: the body-frame increment is R^T w dt). The simulator's
    semi-implicit substeps each move the positions by their new velocity: with the velocity changing linearly over n
    substeps the step moves by dt (v0 + (v1 - v0) (n + 1) / (2n))."""
    q, qd, p, R, v, w = unpack(x)
    a = (substeps + 1) / (2 * substeps)
    mix = lambda old, dv: dt * (old + a * dv)  # noqa: E731
    w_mean = mix(w, d[..., 49:52])
    rot = mv3(T(R), w_mean)
    return mx.concatenate((mix(qd, d[..., 20:40]), d[..., 20:40], mix(v, d[..., 46:49]), rot, d[..., 46:]), -1)


class EmpiricalNorm(nn.Module):
    """rsl-rl's empirical normalization, (x - mean) / (std + eps): the actor's input normalizer."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.mean, self.var, self.count = mx.zeros((dim,)), mx.ones((dim,)), mx.zeros(())
        self.eps = eps
        self.freeze()

    def update(self, x: mx.array):
        x = mx.stop_gradient(x.reshape(-1, x.shape[-1]).astype(mx.float32))
        n = x.shape[0]
        count = self.count + n
        rate = n / count
        m, v = x.mean(0), x.var(0)
        delta = m - self.mean
        mean = self.mean + rate * delta
        self.var = self.var + rate * (v - self.var + delta * (m - mean))
        self.mean, self.count = mean, count

    def __call__(self, x):
        return (x - self.mean) / (mx.sqrt(self.var) + self.eps)


class Actor(nn.Module):
    """Input normalization as the released checkpoints were trained: (x - mean) / sqrt(var + 1e-4) (a running
    normalizer; Dex-Supermimic's later, untested PPO commit 9a64a62 switched it to rsl-rl's (x - mean) / (std + 0.01),
    kept here as EmpiricalNorm)."""

    def __init__(self, obs_dim: int = 207, act_dim: int = 20, hidden=(512, 256, 128)):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.net = MLP(obs_dim, list(hidden), act_dim, act="elu")
        last = self.net.layers[-1]
        last.weight = _orthogonal(last.weight.shape, 0.01)
        last.bias = mx.zeros_like(last.bias)

    def __call__(self, obs):
        return mx.tanh(self.net(self.norm(obs)))


class WorldModel(nn.Module):
    """(state, simulator context, disturbance cache, executed joint target) -> next state, contact logits.

    delta_dim, error_floor and integrate_fn describe the predicted state change: its size, the per-dimension floors of
    its error normalization (error_std) and the map (state, change) -> next state. The defaults are the reorient and
    pen tasks' 52-value change of dex.mdp; another task passes its own (DexGO: reward.DELTA_DIM, reward.integrate)."""

    def __init__(self, inp_dim: int, contact_dim: int, hidden=(2048, 2048, 2048), kin_prior: tuple | None = None, *,
                 delta_dim: int = DELTA_DIM, error_floor=ERROR_FLOOR, integrate_fn=integrate):  # fmt: skip
        super().__init__()
        if kin_prior is not None and (delta_dim != DELTA_DIM or integrate_fn is not integrate):
            raise ValueError(f"kin_prior integrates dex.mdp's {DELTA_DIM}-value state change (dex.mdp.integrate), not "
                             f"a {delta_dim}-value one or another integrate_fn")  # fmt: skip
        error_floor = np.asarray(error_floor, np.float32)
        if error_floor.shape != (delta_dim,):
            raise ValueError(f"error_floor has shape {error_floor.shape}, expected ({delta_dim},)")
        self.contact_dim, self.delta_dim, self.integrate_fn = contact_dim, delta_dim, integrate_fn
        # --wm_kin_prior: (control dt, physics substeps); the integrated channels become the kinematic integral of the
        # predicted velocities plus a residual (the network's output times the delta's std, no mean)
        self.kin_prior = kin_prior
        self.norm = RunningNorm(inp_dim)
        self.delta_norm = RunningNorm(delta_dim, eps=1e-4)
        self.net = MLP(inp_dim, list(hidden), delta_dim + contact_dim, act="silu", layer_norm=True)
        last = self.net.layers[-1]
        last.weight = mx.zeros_like(last.weight)
        last.bias = mx.concatenate((mx.zeros((delta_dim,)), mx.full((contact_dim,), -3.0)))
        self.error_floor = mx.array(error_floor)
        # a constant (upstream: a registered buffer); trainable, Adam raises it until the loss ignores a dimension
        self.freeze(keys=["error_floor"], recurse=False)

    def __call__(self, x, inputs):
        y = self.net(self.norm(inputs))
        d, c = y[..., : self.delta_dim], y[..., self.delta_dim :]
        if self.kin_prior is None:
            return self.integrate_fn(x, d * self.delta_norm.std() + self.delta_norm.mean), c
        mask = mx.array(INTEGRATED)
        d = d * self.delta_norm.std() + mx.where(mask, 0.0, self.delta_norm.mean)
        return integrate(x, d + mx.where(mask, kinematic_delta(x, d, *self.kin_prior), 0.0)), c

    def error_std(self):
        return mx.maximum(self.delta_norm.std(), self.error_floor)


class FailureHead(nn.Module):
    """P(the real simulator terminates on entering this state), from the post-transition state and its context."""

    def __init__(self, context_dim: int, hidden=(256, 128), *, state_dim: int = STATE_DIM):
        """Input: the state (state_dim; default dex.mdp's 58) then its context (context_dim)."""
        super().__init__()
        self.norm = RunningNorm(state_dim + context_dim)
        self.net = MLP(state_dim + context_dim, list(hidden), 1, act="elu")

    def __call__(self, features):
        return self.net(self.norm(features))[..., 0]


class Critic(nn.Module):
    def __init__(self, dim: int, hidden=(512, 512, 256, 128)):
        super().__init__()
        self.norm = RunningNorm(dim)
        self.net = MLP(dim, list(hidden), 1, act="elu")

    def __call__(self, x):
        return self.net(self.norm(x))[..., 0]


def _orthogonal(shape, gain: float) -> mx.array:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(max(shape), min(shape)))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    q = q if shape[0] >= shape[1] else q.T
    return mx.array((gain * q[: shape[0], : shape[1]]).astype(np.float32))


def load_upstream_actor(path: str) -> tuple[Actor, dict]:
    """A released Dex-Supermimic actor converted by tools/convert_dex_checkpoint.py (same normalizer as Actor's).
    Returns the actor and the checkpoint's metadata (training config)."""
    import json

    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    obs_dim, act_dim = z["layer0_weight"].shape[1], z["layer3_weight"].shape[0]
    actor = Actor(obs_dim, act_dim)
    for i, layer in enumerate(actor.net.layers):
        layer.weight, layer.bias = mx.array(z[f"layer{i}_weight"]), mx.array(z[f"layer{i}_bias"])
    actor.norm.mean = mx.array(z["norm_mean"])
    actor.norm.var = mx.array(z["norm_var"].astype(np.float32))
    actor.norm.count = mx.array(float(z["norm_count"]))
    return actor, meta


def load_actor_checkpoint(path: str) -> Actor:
    """The actor of a supermimic_mlx.dex.train checkpoint (ckpt_NNNNNN)."""
    from ..checkpoint import load_tree
    from ..optim import unflat

    ck = load_tree(path)
    w = ck["pi"]
    obs_dim, act_dim = w["net.layers.0.weight"].shape[1], w["net.layers.3.weight"].shape[0]
    actor = Actor(obs_dim, act_dim)
    actor.update(unflat(w))
    return actor
