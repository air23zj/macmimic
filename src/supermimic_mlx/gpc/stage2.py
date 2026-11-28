# SPDX-License-Identifier: Apache-2.0
"""GPC Stage 2 trainer: the code prior learns, teacher-forced, the 4 code tokens a frozen Stage 1 GPC tracker emits,
from one noisy proprioception frame, on rollouts of that tracker in the simulator.

  python -m supermimic_mlx.gpc.stage2 --teacher logs/gpc/<run> --preset supergpc_prior --log_dir logs/gpc_prior/<run>
  python -m supermimic_mlx.gpc.stage2 --resume logs/gpc_prior/<run> --log_dir logs/gpc_prior/<run> [--iterations N]

Each iteration collects ``--rollout_steps`` steps of ``--num_envs`` worlds with the teacher, then makes one shuffled
pass of ``--minibatch`` minibatches over the (frame, tokens) pairs: the observation normalizer is updated on the
minibatch, then the label-smoothed cross-entropy of the 4 positions is minimized by AdamW with a global-norm clip.
Collection and training run one after the other.

Ported from super-gpc (https://github.com/DollhouseRobotics/super-gpc, commit b5639f0, Apache-2.0): ``load_teacher``,
the frozen teacher (``Teacher``, shared with gpc/evaluate_prior.py), ``Collector`` and ``Stage2Trainer`` (``collect``,
``optimize``, ``train_iteration``, the checkpoint and resume state) from ``src/super_gpc/tasks/tracking/rl/stage2.py``,
the settings of ``Stage2Cfg`` from ``src/super_gpc/tasks/tracking/rl/stage2_cfg.py``. Changes: torch to MLX and
MacMimic's CPU MuJoCo simulator; the teacher is a MacMimic Stage 1 checkpoint's EMA policy (``"pi"``) run in fp32,
refused unless trained with ``--pi_fsq 16x7 --pi_proprio_only``; its observation history, goal window and action clip
(+-20) follow MacMimic's Stage 1 collection (train.py), with frames 93 wide (29 joints) instead of 87; ``TrackingSim``
in training mode gives MacMimic's domain randomization (foot friction and torso CoM per world, joint offsets per
episode; none of super-gpc's added mass, motor strength, PD gain or armature terms), the reset perturbation, the 0.25 m
/ 0.8 failures (numpy termination, no reward), the 10 s timeout and auto-reset, with uniform 1 s bins over the training
clips (MacMimic's ``ceil(len / 50)`` bins per clip); the numbers of ``Stage2Cfg`` are command-line flags and the presets
``supergpc_prior`` / ``gpc_prior``; AdamW is MLX's with bias correction; bf16 for the feed-forward, head and
observation-encoder matmuls (``prior.set_bf16_linears``) replaces torch autocast; no TF32, CUDA graphs, data-parallel
ranks, in-training evaluation (gpc/evaluate_prior.py evaluates the checkpoints) or Miniverse logging; the diagnostics
are a subset written to a CSV; one checkpoint (``ckpt_NNNNNN``, MacMimic's safetensors + JSON pair) holds the prior, its
normalizer (float64 statistics in the JSON), the optimizer, the iteration, the cumulative wall time, the arguments and
the teacher's path, file sha256 and array digest, instead of super-gpc's policy and resume files with a copy of the
teacher's weights. ``--resume`` restores all of that, the arguments included (the flags given on its command line
override the saved values, except the architecture, preset, seed, held-out share and teacher, which must not change);
the live episodes restart (as super-gpc's) and the random streams (simulator, observation and action noise, minibatch
order, dropout) restart from a seed derived from (seed, iteration) (``stream_seed``) instead of restoring torch's
generator states.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

from .. import networks
from ..checkpoint import checkpoint_paths, load_tree, save_tree
from ..evaluate import run_options
from ..kinematics import Kinematics
from ..mdp import MDP, unflatten_state
from ..motion import MotionLib
from ..networks import policy_from_args
from ..optim import flat, unflat
from ..robots import g1
from ..sim import TrackingSim, XiLayout
from .prior import CodePrior, set_bf16_linears
from .tokens import NUM_TOKENS, code_stats, codes_to_tokens, tokens_to_codes

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ACTION_CLIP = 20.0  # the Stage 1 tracker's action clip (train.py's collection)
# --resume: the saved arguments are the defaults under the command line's flags; these must keep their saved values (the
# teacher too: the same file, by sha256), the rest may be overridden (e.g. --iterations, --log_dir, --ckpt_every)
LOCKED = ("d_model", "ff", "layers", "heads", "preset", "seed", "val_percent")
CODE_COLS = ("tok_ppl", "tok_ppl_min", "tok_entropy_ratio", "code_distinct", "extreme_frac", "levels_used")
LOG_COLS = ("iteration", "wall_h", "examples", "loss", "ce", "ppl", "acc", "acc0", "acc1", "acc2", "acc3", "grad_norm",
            "grad_clipped", "nonfinite") + CODE_COLS + ("fail_rate", "term_frac", "episodes", "ep_len", "ms_collect", "ms_train",
                                           "it_per_s", "gpu_peak_gb")  # fmt: skip

PRESETS = {
    # super-gpc's Stage 2 (Stage2Cfg): the parser's defaults
    "supergpc_prior": {},
}
# MacMimic's Stage 2: super-gpc's until the hill-climb (docs/gpc_hillclimb.md) changes it
PRESETS["gpc_prior"] = dict(PRESETS["supergpc_prior"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GPC Stage 2: train the code prior on a frozen GPC tracker's rollouts")
    a = p.add_argument
    a("--preset", type=str, default="supergpc_prior", choices=sorted(PRESETS))
    a("--teacher", type=str, default="",
      help="the Stage 1 GPC tracker: a run directory (its newest ckpt_NNNNNN) or a checkpoint; with --resume the "
           "resumed run's by default")  # fmt: skip
    a("--log_dir", type=str, default=os.path.join(REPO, "logs", "gpc_prior"))
    a("--resume", type=str, default=None,
      help="a Stage 2 run directory (its newest checkpoint) or checkpoint to continue, with its saved arguments under "
           "the flags given (e.g. --iterations, --log_dir)")  # fmt: skip
    a("--iterations", type=int, default=6000, help="stop after this iteration (super-gpc has no default budget)")
    a("--seed", type=int, default=1)
    # collection
    a("--num_envs", type=int, default=1024, help="simulator worlds")
    a("--rollout_steps", type=int, default=64, help="steps per world and iteration (fresh data, used once)")
    a("--action_noise", type=float, default=1e-4, help="std of the Gaussian noise added to the teacher's actions")
    a("--episode_steps", type=int, default=500, help="episode timeout in control steps (10 s)")
    a("--val_percent", type=int, default=10, help="share of the clips held out (sha256 of the name mod 100)")
    a("--sim_threads", type=int, default=None, help="default: all CPU cores")
    # the prior
    a("--d_model", type=int, default=1024)
    a("--ff", type=int, default=4096, help="feed-forward width")
    a("--layers", type=int, default=3)
    a("--heads", type=int, default=8)
    a("--dropout", type=float, default=0.1)
    # optimization
    a("--minibatch", type=int, default=1024, help="examples per update (one shuffled pass per iteration)")
    a("--lr", type=float, default=1e-4, help="AdamW step size (constant)")
    a("--beta1", type=float, default=0.9)
    a("--beta2", type=float, default=0.999)
    a("--adam_eps", type=float, default=1e-8)
    a("--weight_decay", type=float, default=0.01, help="AdamW decoupled weight decay, on every parameter")
    a("--grad_clip", type=float, default=100.0, help="global gradient norm clip")
    a("--label_smoothing", type=float, default=0.01)
    a("--bf16_linears", action=argparse.BooleanOptionalAction, default=True,
      help="bf16 matmuls of the feed-forward, head and observation encoder in training (fp32 elsewhere)")  # fmt: skip
    # logging and checkpoints
    a("--ckpt_every", type=int, default=500)
    a("--code_stats_every", type=int, default=10, help="teacher code statistics every this many iterations")
    return p


def parse_args(argv=None, saved: dict | None = None):
    """``saved`` (--resume): the resumed run's arguments, which replace the preset's as the defaults, so that only the
    flags given on the command line change; a LOCKED flag given with another value than the saved one is an error."""
    p = build_parser()
    pre, _ = p.parse_known_args(argv)
    p.set_defaults(**PRESETS[pre.preset])
    if saved is not None:
        dests = set(vars(p.parse_args([])))
        p.set_defaults(**{k: v for k, v in saved.items() if k in dests and k != "resume"})
    args = p.parse_args(argv)
    if saved is not None:
        cur = vars(args)
        bad = [f"--{k} {cur[k]} (saved: {saved[k]})" for k in LOCKED if k in saved and cur[k] != saved[k]]
        if bad:
            p.error(f"--resume {args.resume}: these must keep the resumed run's values: {', '.join(bad)}")
    if not args.teacher and not args.resume:
        p.error("--teacher is required (a Stage 1 GPC tracker run or checkpoint), unless --resume")
    if args.d_model % args.heads:
        p.error(f"--d_model {args.d_model} is not a multiple of --heads {args.heads}")
    return args


def stream_seed(seed: int, iteration: int) -> int:
    """The seed of the run's random streams: ``seed`` at iteration 0, a seed derived from (seed, iteration) on
    --resume."""
    if iteration == 0:
        return seed
    return int(np.random.SeedSequence([seed, iteration]).generate_state(1)[0])


def arrays_digest(arrays: dict) -> str:
    """sha256 of a flat {path: array} dict: every array, keys sorted (key, dtype, shape, raw bytes)."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = arrays[k]
        v = np.ascontiguousarray(np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a))
        h.update(f"{k}|{a.dtype}|{v.shape}|".encode())
        h.update(v.tobytes())
    return h.hexdigest()


def resolve_checkpoint(path: str, flag: str) -> str:
    """A run directory's newest ckpt_NNNNNN, or the given checkpoint (with or without the extension), absolute."""
    if os.path.isdir(path):
        found = checkpoint_paths(path)
        if not found:
            raise SystemExit(f"stage2: {flag} {path}: no ckpt_NNNNNN checkpoint in this directory")
        path = found[-1]
    path = path.removesuffix(".safetensors").removesuffix(".json")
    if not (os.path.exists(path + ".safetensors") and os.path.exists(path + ".json")):
        raise SystemExit(f"stage2: {flag} {path}: no such checkpoint (.safetensors + .json)")
    return os.path.abspath(path)


def load_teacher(path: str) -> tuple[str, dict, dict]:
    """(checkpoint path, checkpoint, teacher info) of a Stage 1 GPC tracker; exits with a clear message unless its
    run had ``--pi_fsq 16x7`` and ``--pi_proprio_only`` (the prior's tokens and frames) and no ``--pi_ref_skip``."""
    path = resolve_checkpoint(path, "--teacher")
    ck = load_tree(path)
    a_ = ck["meta"].get("args", {})
    fsq, proprio = a_.get("pi_fsq", ""), bool(a_.get("pi_proprio_only", False))
    if fsq != "16x7" or not proprio:
        raise SystemExit(f"stage2: --teacher {path} is not a GPC tracker (pi_fsq {fsq!r}, pi_proprio_only {proprio}): "
                         "Stage 2 needs a Stage 1 checkpoint trained with --pi_fsq 16x7 --pi_proprio_only (--preset "
                         "gpc_tracker or supergpc_tracker)")  # fmt: skip
    if a_.get("pi_ref_skip"):
        raise SystemExit(f"stage2: --teacher {path} was trained with --pi_ref_skip: its decoder adds the reference's "
                         "joint positions, which the prior cannot give it")  # fmt: skip
    if "pi" not in ck:
        raise SystemExit(f"stage2: --teacher {path} holds no policy ('pi'): use a ckpt_NNNNNN checkpoint")
    with open(path + ".safetensors", "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    info = {"path": path, "sha256": sha, "digest": arrays_digest(ck["pi"]), "iteration": ck["meta"].get("iteration"),
            "preset": a_.get("preset")}  # fmt: skip
    return path, ck, info


def corpus_fingerprint(motion) -> str:
    """sha256[:12] of the motion corpus: the sorted clip names with their frame counts."""
    pairs = sorted((n, int(motion.clip_len_np[c])) for c, n in enumerate(motion.names))
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()[:12]


def pin_teacher(path: str, log_dir: str) -> str:
    """Copy (not link) a teacher checkpoint's .safetensors and .json into ``<log_dir>/teacher/``; returns the copy's
    path (no extension). Already there: nothing to copy."""
    dst = os.path.join(os.path.abspath(log_dir), "teacher")
    os.makedirs(dst, exist_ok=True)
    base = os.path.join(dst, os.path.basename(path))
    if os.path.abspath(path) != base:
        for ext in (".safetensors", ".json"):
            shutil.copyfile(path + ext, base + ".tmp")
            os.replace(base + ".tmp", base + ext)
    return base


def find_teacher(info: dict, ckpt_dir: str) -> str:
    """Where to load a checkpoint's teacher from: the pinned copy beside the checkpoint (``<ckpt_dir>/teacher/``), the
    pinned path in the meta, else the original path (older runs, or a pinned copy that is missing); the sha256 check of
    the caller applies to whichever is used."""
    name = os.path.basename(info["path"])
    for c in (os.path.join(ckpt_dir, "teacher", name), info.get("pinned"), info["path"]):
        if c and os.path.exists(c + ".safetensors") and os.path.exists(c + ".json"):
            return c
    return info["path"]  # resolve_checkpoint then gives the clear "no such checkpoint" error


class Teacher:
    """A frozen Stage 1 GPC tracker (a ``load_teacher`` checkpoint): the MDP of its run's options, its policy (the
    saved EMA arrays, normalizers included, never updated; fp32 when ``networks.COMPUTE_DTYPE`` is None, the caller's
    setting), its goal frames ``K`` and history length ``H``. Building it sets ``motion.goal_stride`` to the run's.
    Shared by the collection (``Collector``) and the prior evaluator (gpc/evaluate_prior.py)."""

    def __init__(self, teacher: dict, motion: MotionLib, kin: Kinematics, layout: XiLayout):
        a_ = teacher["meta"]["args"]
        proprio_only, robot_relative, self.self_collision = run_options(a_)
        self.mdp = MDP(kin, motion, layout.dim, proprio_only=proprio_only, goal_robot_relative=robot_relative)
        motion.goal_stride = a_.get("goal_stride", 1)
        self.K, self.H = a_["goal_frames"], a_["hist"]
        self.gamma = a_.get("gamma", 0.99)
        self.pi = policy_from_args(a_, self.mdp.obs_dim, motion.goal_dim(self.K), len(g1.JOINT_NAMES))
        if set(flat(self.pi.parameters())) != set(teacher["pi"]):
            raise SystemExit("stage2: the teacher's arrays do not match the policy its arguments build")
        try:  # strict: a missing, extra or wrongly shaped array is an error, not a silent partial load
            self.pi.load_weights(list(teacher["pi"].items()), strict=True)
        except ValueError as e:
            raise SystemExit(f"stage2: the teacher's arrays do not fit the policy its arguments build: {e}") from e
        mx.eval(self.pi.parameters())

    def frame(self, s, a_prev, xi, f, fresh, hist, key):
        """(state, the newest noisy frame, the history with it): the 10-frame history is reset to 10 copies of the
        frame where ``fresh`` (an episode start), the frame is shifted in otherwise."""
        S = unflatten_state(s)
        o = self.mdp.add_noise(self.mdp.obs(S, a_prev, xi, f), key=key)
        hist = mx.where(fresh[:, None, None], mx.broadcast_to(o[:, None], hist.shape),
                        mx.concatenate((hist[:, 1:], o[:, None]), 1))  # fmt: skip
        return S, o, hist

    def decode(self, hist, codes):
        """The decoder's action on integer FSQ codes (..., 16), clipped to +-20."""
        return mx.clip(self.pi(hist, None, z=codes / self.pi.fsq_half_levels), -ACTION_CLIP, ACTION_CLIP)

    def act(self, s, a_prev, xi, f, fresh, hist, k1, k2, action_noise: float):
        """The tracker's own step: (action of the decoder on its encoder's codes + ``action_noise`` N(0, 1), clipped
        to +-20; history; newest noisy frame; the codes' 4 tokens)."""
        S, o, hist = self.frame(s, a_prev, xi, f, fresh, hist, k1)
        codes = self.pi.codes(self.mdp.goal(S, f, self.K))
        a = self.pi(hist, None, z=codes / self.pi.fsq_half_levels)
        a = mx.clip(a + action_noise * mx.random.normal(a.shape, key=k2), -ACTION_CLIP, ACTION_CLIP)
        return a, hist, o, codes_to_tokens(codes)


class Collector:
    """The frozen teacher in ``TrackingSim``'s training mode, resetting uniformly over the 1 s bins of the training
    clips. Per step: the noisy observation (the 10-frame history reset to 10 copies at an episode start), the goal
    window, the teacher's codes and tokens, the action of its decoder on those codes (+ ``action_noise`` N(0, 1),
    clipped to +-20). The teacher's normalizers are never updated; it runs in fp32 when ``networks.COMPUTE_DTYPE`` is
    None (the caller's setting). Episodes continue across ``collect`` calls."""

    def __init__(self, teacher: dict, motion: MotionLib, kin: Kinematics, layout: XiLayout, train_ids: np.ndarray,
                 num_envs: int, seed: int, sim_threads: int | None = None, action_noise: float = 1e-4,
                 episode_steps: int = 500):  # fmt: skip
        self.teacher = Teacher(teacher, motion, kin, layout)
        self.mdp, self.pi, self.K, self.H = self.teacher.mdp, self.teacher.pi, self.teacher.K, self.teacher.H
        self.action_noise = action_noise
        self.env = TrackingSim(num_envs, motion, self.mdp, layout, gamma=self.teacher.gamma,
                               max_episode_steps=episode_steps, seed=seed, nthread=sim_threads,
                               self_collision=self.teacher.self_collision, uniform_bins=True,
                               clip_subset=train_ids)  # fmt: skip
        self.env.term_only = True  # termination in numpy: collection needs no reward
        self.hist = mx.zeros((num_envs, self.H, self.mdp.obs_dim))
        self.key = mx.random.key(seed + 1)
        self._act_c = mx.compile(self._act)

    def _act(self, s, a_prev, xi, f, fresh, hist, k1, k2):
        return self.teacher.act(s, a_prev, xi, f, fresh, hist, k1, k2, self.action_noise)

    def _keys(self):
        ks = mx.random.split(self.key, 3)
        self.key = ks[0]
        return ks[1], ks[2]

    def step(self) -> dict:
        """One collection step: {"obs": the newest noisy frame (N, 93), "tokens": (N, 4) int32, "action": (N, J),
        "out": the simulator's step record}."""
        env = self.env
        s = env.state_flat()
        a, self.hist, o, tok = self._act_c(mx.array(s), mx.array(env.a_prev), mx.array(env.xi),
                                           mx.array(env.f.astype(np.int32)), mx.array(env.ep_step == 0), self.hist,
                                           *self._keys())  # fmt: skip
        mx.eval(a, self.hist, o, tok)
        a = np.array(a)
        out = env.step_tail(env.step_core(a, s))
        return {"obs": np.array(o), "tokens": np.array(tok).astype(np.int32), "action": a, "out": out}

    def collect(self, steps: int) -> tuple[np.ndarray, np.ndarray, dict]:
        """(steps, N, 93) float32 frames, (steps, N, 4) int32 tokens and the rollout's episode statistics."""
        N = self.env.N
        obs = np.empty((steps, N, self.mdp.obs_dim), np.float32)
        tok = np.empty((steps, N, NUM_TOKENS), np.int32)
        fails = ends = 0
        lens = []
        for t in range(steps):
            r = self.step()
            obs[t], tok[t] = r["obs"], r["tokens"]
            out = r["out"]
            fails += int(out["term"].sum())
            ends += int(out["done"].sum())
            if "ep_len" in out:
                lens.append(out["ep_len"])
        lens = np.concatenate(lens) if lens else np.zeros(0)
        stats = {"fail_rate": fails / (steps * N), "term_frac": fails / max(ends, 1), "episodes": ends,
                 "ep_len": float(lens.mean()) if len(lens) else float("nan")}  # fmt: skip
        return obs, tok, stats


def _keep_if(new, old, finite) -> None:
    """In place on a tree of dicts and lists of arrays: ``new`` where ``finite``, else ``old``."""
    for k in new if isinstance(new, dict) else range(len(new)):
        if isinstance(new[k], mx.array):
            new[k] = mx.where(finite, new[k], old[k])
        else:
            _keep_if(new[k], old[k], finite)


class Learner:
    """AdamW (bias-corrected, decoupled weight decay on every parameter) on the prior's teacher-forced, label-smoothed
    cross-entropy, with a global gradient-norm clip; the update is one compiled call that reads the normalizer's
    current statistics (``prior.obs_norm.arrays``). ``opt_state``: a flat optimizer state to continue from (moments
    and step count; the step size is ``lr``)."""

    def __init__(self, prior: CodePrior, lr: float, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01,
                 grad_clip: float = 100.0, label_smoothing: float = 0.01, opt_state: dict | None = None):  # fmt: skip
        self.prior = prior
        self.opt = optim.AdamW(learning_rate=lr, betas=list(betas), eps=eps, weight_decay=weight_decay,
                               bias_correction=True)  # fmt: skip
        if opt_state is not None:
            self.opt.state = unflat(dict(opt_state))
            self.opt.learning_rate = lr
        self.opt.init(prior.trainable_parameters())
        loss_grad = nn.value_and_grad(prior, lambda x, y: prior.loss(x, y, label_smoothing))

        def step(x, y, ok):
            (loss, (ce, acc)), grads = loss_grad(x, y)
            grads, gn = optim.clip_grad_norm(grads, grad_clip)
            finite = ok & mx.isfinite(gn) & mx.isfinite(loss)  # ok: the minibatch's observations are finite
            old_p, old_s = tree_map(lambda a: a, prior.trainable_parameters()), tree_map(lambda a: a, self.opt.state)
            self.opt.update(prior, grads)
            # a non-finite update is skipped (train.py's pattern): parameters and optimizer state keep their values
            prior.update(tree_map(lambda n, o: mx.where(finite, n, o), prior.trainable_parameters(), old_p))
            _keep_if(self.opt.state, old_s, finite)  # in place: the compiled function holds this state
            return mx.concatenate((mx.stack((loss, ce, gn, (~finite).astype(mx.float32))), acc))

        state = [prior.state, self.opt.state, mx.random.state]  # mx.random.state: the dropout masks
        self._step = mx.compile(step, inputs=state + [prior.obs_norm.arrays], outputs=state)

    def train_pass(self, x: np.ndarray, y: np.ndarray, rng: np.random.Generator, minibatch: int) -> np.ndarray:
        """One shuffled pass over (M, obs_dim) frames and (M, 4) tokens. Returns (minibatches, 8): loss, cross-entropy,
        gradient norm before the clip, 1 where the update was skipped (non-finite gradient norm or loss, or a
        non-finite observation: then the normalizer is not updated either), accuracy at the 4 positions."""
        perm, norm, rows = rng.permutation(len(x)), self.prior.obs_norm, []
        for i in range(0, len(x), minibatch):
            idx = perm[i : i + minibatch]
            xb = x[idx]
            ok = bool(np.isfinite(xb).all())
            if ok:  # a NaN would poison the statistics for good
                norm.update(xb)  # the statistics first, then this minibatch is normalized with them (super-gpc's order)
            rows.append(self._step(mx.array(xb), mx.array(y[idx]), mx.array(ok)))
            mx.async_eval(rows[-1], self.prior.state, self.opt.state)
        mx.eval(rows, self.prior.state, self.opt.state)
        return np.array(mx.stack(rows))


def summarize(table: np.ndarray, grad_clip: float) -> dict:
    """The pass's means over the updates that were made; ``nonfinite`` counts the skipped ones (all skipped: NaN)."""
    n_bad = int(table[:, 3].sum())
    t = table[table[:, 3] == 0]
    if not len(t):
        t = np.full((1, table.shape[1]), np.nan)
    acc = t[:, 4:].mean(0)
    ce = float(t[:, 1].mean())
    out = {"loss": float(t[:, 0].mean()), "ce": ce, "ppl": math.exp(ce) if math.isfinite(ce) else float("nan"),
           "acc": float(acc.mean())}  # fmt: skip
    out.update({f"acc{k}": float(acc[k]) for k in range(NUM_TOKENS)})
    out.update(grad_norm=float(t[:, 2].mean()), grad_clipped=float((t[:, 2] > grad_clip).mean()), nonfinite=n_bad)
    return out


def save_checkpoint(args, it: int, wall: float, examples: int, prior: CodePrior, learner: Learner, col: Collector,
                    teacher_info: dict, corpus_fp: str) -> None:  # fmt: skip
    if arrays_digest(flat(col.pi.parameters())) != teacher_info["digest"]:
        raise RuntimeError("stage2: the teacher's arrays changed during collection (it must stay frozen)")
    n = prior.obs_norm
    meta = {"stage": 2, "iteration": it, "wall_time": wall, "examples": examples, "args": vars(args),
            "teacher": teacher_info, "corpus_fp": corpus_fp, "obs_norm": {"mean": n.mean.tolist(), "var": n.var.tolist(), "updates": n.updates},
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
    tree = {"prior": flat(prior.parameters()), "opt": flat(learner.opt.state), "meta": meta}
    save_tree(os.path.join(args.log_dir, f"ckpt_{it:06d}"), tree)


def main(argv=None) -> None:
    pre, _ = build_parser().parse_known_args(argv)
    ck = None
    if pre.resume:
        ck = load_tree(resolve_checkpoint(pre.resume, "--resume"))
        if ck["meta"].get("stage") != 2:
            raise SystemExit(f"stage2: --resume {pre.resume} is not a Stage 2 checkpoint")
    ckpt_dir = os.path.dirname(resolve_checkpoint(pre.resume, "--resume")) if ck is not None else None
    saved = ck["meta"]["args"] if ck is not None else None
    args = parse_args(argv, saved)
    if saved is not None:
        changed = [f"{k} {saved[k]} -> {v}" for k, v in vars(args).items() if k != "resume" and saved.get(k, v) != v]
        print(f"--resume: the saved arguments, changed by the command line: {', '.join(changed) or 'none'}", flush=True)
    # on --resume the saved teacher unless --teacher is given: its pinned copy, else the original path
    resumed_teacher = ck["meta"]["teacher"] if ck is not None and not pre.teacher else None
    t_path, teacher, t_info = load_teacher(find_teacher(resumed_teacher, ckpt_dir) if resumed_teacher else args.teacher)
    if ck is not None and ck["meta"]["teacher"]["sha256"] != t_info["sha256"]:
        raise SystemExit(f"stage2: --resume {args.resume} was trained on another teacher than {t_path}")
    t_info["pinned"] = pin_teacher(t_path, args.log_dir)  # a copy in the run directory: the run's teacher for life
    if resumed_teacher:  # the original path stays the one the run started from
        t_path = t_info["path"] = resumed_teacher["path"]
    args.teacher = t_path
    start_it = int(ck["meta"]["iteration"]) if ck is not None else 0
    wall_offset = float(ck["meta"]["wall_time"]) if ck is not None else 0.0
    examples = int(ck["meta"]["examples"]) if ck is not None else 0
    seed = stream_seed(args.seed, start_it)
    mx.random.seed(seed)
    networks.set_compute_dtype(None)  # the teacher in fp32
    set_bf16_linears(args.bf16_linears)  # read at trace time: before the update is compiled
    os.makedirs(args.log_dir, exist_ok=True)
    done_path = os.path.join(args.log_dir, "done")
    if os.path.exists(done_path):
        os.remove(done_path)

    kin = Kinematics()
    motion = MotionLib.from_dir(g1.MOTION_DIR, kin, g1.load_motion)
    layout = XiLayout()
    corpus_fp = corpus_fingerprint(motion)
    if ck is not None and ck["meta"].get("corpus_fp", corpus_fp) != corpus_fp:
        raise SystemExit(
            f"stage2: --resume {args.resume} was trained on the motion corpus {ck['meta']['corpus_fp']}, "
            f"this one is {corpus_fp} (clip names and frame counts differ)"
        )
    train_ids, val_ids = motion.split(args.val_percent)
    val_names = [motion.names[c] for c in val_ids]
    with open(os.path.join(args.log_dir, "args.json"), "w") as f:
        json.dump(dict(vars(args), teacher_info=t_info, val_clips=val_names), f, indent=2)
    print("args:", json.dumps(vars(args)), flush=True)
    print(f"teacher {t_path} (iteration {t_info['iteration']}, {t_info['preset']}) | clips: {len(train_ids)} training, "
          f"{len(val_ids)} held out {val_names}", flush=True)  # fmt: skip
    col = Collector(teacher, motion, kin, layout, train_ids, args.num_envs, seed, args.sim_threads, args.action_noise,
                    args.episode_steps)  # fmt: skip
    del teacher
    prior = CodePrior(col.mdp.obs_dim, args.d_model, args.ff, args.layers, args.heads, args.dropout)
    if ck is not None:
        prior.update(unflat(ck["prior"]))
        prior.obs_norm.load(ck["meta"]["obs_norm"])
    mx.eval(prior.parameters())
    learner = Learner(prior, args.lr, (args.beta1, args.beta2), args.adam_eps, args.weight_decay, args.grad_clip,
                      args.label_smoothing, opt_state=ck["opt"] if ck is not None else None)  # fmt: skip
    if ck is not None:
        print(f"--resume: iteration {start_it}, {wall_offset / 3600:.3f} h, {prior.obs_norm.updates} normalizer and "
              f"{int(learner.opt.state['step'].item())} optimizer updates", flush=True)  # fmt: skip
    del ck
    n_par = sum(v.size for v in flat(prior.trainable_parameters()).values())
    print(f"prior {n_par / 1e6:.2f} M params | {args.num_envs} worlds x {args.rollout_steps} steps, minibatches of "
          f"{args.minibatch} | bf16 linears {args.bf16_linears}", flush=True)  # fmt: skip
    perm_rng = np.random.default_rng(seed + 2)

    log_path = os.path.join(args.log_dir, "train_log.csv")
    append = start_it > 0 and os.path.exists(log_path)
    if append:  # rows of iterations past the restored one (a crash after the last checkpoint) are redone below
        with open(log_path) as f:
            lines = f.read().splitlines()
        head = lines[0].split(",")
        keep = [x for x in lines[1:] if x.split(",")[0].isdigit() and int(x.split(",")[0]) <= start_it]
        if head != list(LOG_COLS):  # a log of an older format: start a new one
            append = False
        else:
            with open(log_path, "w") as f:
                f.write("\n".join([lines[0], *keep]) + "\n")
    log_f = open(log_path, "a" if append else "w")
    if not append:
        log_f.write(",".join(LOG_COLS) + "\n")
        log_f.flush()
    t_start = time.time() - wall_offset
    last_saved = None
    for it in range(start_it, args.iterations):
        t0 = time.time()
        obs, tok, cst = col.collect(args.rollout_steps)
        t1 = time.time()
        x, y = obs.reshape(-1, obs.shape[-1]), tok.reshape(-1, NUM_TOKENS)
        tr = summarize(learner.train_pass(x, y, perm_rng, args.minibatch), args.grad_clip)
        t2 = time.time()
        examples += len(x)
        cs = code_stats(np.array(tokens_to_codes(mx.array(y)))) if it % args.code_stats_every == 0 else {}
        wall = time.time() - t_start
        ips = 1.0 / max(time.time() - t0, 1e-9)
        row = dict(iteration=it + 1, wall_h=wall / 3600, examples=examples, **tr, **cst, ms_collect=1000 * (t1 - t0),
                   ms_train=1000 * (t2 - t1), it_per_s=ips, gpu_peak_gb=mx.get_peak_memory() / 2**30)  # fmt: skip
        row.update({k: cs.get(k, float("nan")) for k in CODE_COLS})
        log_f.write(",".join(f"{row[k]:.6g}" if isinstance(row[k], float) else str(row[k]) for k in LOG_COLS) + "\n")
        log_f.flush()
        accs = " ".join(f"{tr[f'acc{k}']:.3f}" for k in range(NUM_TOKENS))
        codes = (f" | tok_ppl {cs['tok_ppl']:.1f} tok_ppl_min {cs['tok_ppl_min']:.1f} code_distinct "
                 f"{cs['code_distinct']:.3f} levels_used {cs['levels_used']:.2f}" if cs else "")  # fmt: skip
        print(f"it {it + 1} | {wall / 3600:.3f} h | loss {tr['loss']:.4f} ce {tr['ce']:.4f} ppl {tr['ppl']:.1f} "
              f"acc {tr['acc']:.3f} ({accs}) gn {tr['grad_norm']:.2f} | fail {cst['fail_rate']:.4f} ep_len "
              f"{cst['ep_len']:.1f} | {ips:.3f} it/s (collect {row['ms_collect']:.0f} train {row['ms_train']:.0f} "
              f"ms) | gpu peak {row['gpu_peak_gb']:.1f} GB{codes}", flush=True)  # fmt: skip
        if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
            save_checkpoint(args, it + 1, time.time() - t_start, examples, prior, learner, col, t_info, corpus_fp)
            last_saved = it + 1
    final = max(start_it, args.iterations)
    if last_saved != final:  # nothing left to train after --resume: the restored state, saved again
        save_checkpoint(args, final, time.time() - t_start, examples, prior, learner, col, t_info, corpus_fp)
    log_f.close()
    with open(done_path, "w") as f:
        f.write(f"{final}\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
