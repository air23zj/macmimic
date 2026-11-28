# SPDX-License-Identifier: Apache-2.0
"""GPC Stage 2 prior evaluation: the held-out cross-entropy of the frozen tracker's tokens and super-gpc's closed-loop
quality protocol (the prior samples the codes, the tracker's decoder acts on them, with pushes), giving the Stage 2
pass bar.

  python -m supermimic_mlx.gpc.evaluate_prior --run_dir logs/gpc_prior/<run> [--watch] [--every N]
  python -m supermimic_mlx.gpc.evaluate_prior --ckpt logs/gpc_prior/<run>/ckpt_000500

Each evaluated checkpoint gets ``ckpt_NNNNNN_quality.json`` (``quality.summarize``'s keys averaged over the seeds,
``passes_bar`` and ``bar``, the held-out ``heldout_{val,train}/*`` and ``teacher_{val,train}/*`` keys, the protocol,
the teacher, and each seed's summary under ``seeds``) and a row of ``quality.csv`` (iteration, the checkpoint's
training wall time in hours, the two bar metrics, pass, protocol). The JSON holds no timings: the same seeds give the same file.
The protocol's fingerprint (``protocol_fp``: sha256[:12] of the protocol's JSON, sorted keys, without the clip lists;
the CSV's ``protocol``) tells the official evaluation (the default protocol, ``DEFAULT_PROTOCOL_FP``) from any other:
only official rows count as done, enter the bar scores or rank for pruning, and a non-default evaluation writes
``ckpt_NNNNNN_quality_<fp>.json`` (never the official file), appends its row with its fingerprint and never prunes; a
``--run_dir`` pass with a non-default protocol evaluates the checkpoints without a row of its own fingerprint. An old
quality.csv without the column gets it, empty (non-default) on its rows: those are evaluated again. A checkpoint's
teacher is loaded from the copy pinned in the run directory (``teacher/``; older runs: the original path), and a
checkpoint trained on another motion corpus (``corpus_fp``) is refused.
``--run_dir`` evaluates the run's checkpoints that have no row yet, every ``--every``-th by iteration (a multiple of
``every`` x the run's ``ckpt_every``, and the run's final checkpoint); ``--watch`` keeps polling until the run's
``done`` file exists and nothing is left. ``--ckpt`` evaluates one checkpoint and appends its row (a re-evaluation
appends another; readers take the last row of an iteration). After each ``--run_dir`` evaluation, unless
``--keep_all_ckpts``, the weights (.safetensors) of every checkpoint are deleted except the newest, the best by the bar
(passing first, then the lower ``push_2.4mps/all/full/fall_stuck_rate``, then the higher
``free/upright/full/survival_rate``, then the later) and every checkpoint without a row; the .json and
``_quality.json`` files stay.

Held-out cross-entropy: the teacher drives ``TrackingSim``'s evaluation mode (nominal physics, no reset perturbation,
no auto-reset) from frame 0 of up to ``--heldout_clips`` validation and as many training clips (clips of more than
50 frames, sorted, strided), with sensor noise and the collection's action (its decoder on its own codes + the run's
``action_noise`` N(0, 1), clipped to +-20), for up to ``--heldout_steps`` steps; a world's (newest noisy frame, tokens)
pairs are recorded until its first failure (the 0.25 m / 0.8 terminations) or the clip's end; the prior's eval-mode
logits give per split the token cross-entropy, perplexity and accuracy (per position and mean).

Quality (per seed): ``--starts`` start clips (all clips of more than 50 frames, sorted, stride ``len // starts``),
``--samples`` samples each, 3 conditions (free, pushes of 2.4 and 9.8 m/s): S x N x 3 worlds in one simulator,
``--steps`` steps from frame 0 in evaluation mode (nominal physics: friction 1, no joint calibration offset, no CoM
offset; no reset perturbation; no auto-reset; the frame clamps at the clip's last frame), sensor noise on. At step
``--push_step``, before that step's action, the push adds speed (cos a, sin a) to the root's world linear velocity
xy, a ~ U[0, 2 pi) per (start, sample) from the seed's generator, shared by the conditions. Per step: 4 tokens from
``prior.generate`` (top-p 0.9, temperature 1, uniforms from the seed's NumPy generator) on the newest noisy frame,
the action of the teacher's decoder on their codes and its 10-frame noisy history, clipped to +-20; the sensor noise
comes from an MLX key chain seeded with the seed. Recorded after each step, float32: pelvis height and xy,
uprightness R[2, 2], the tracked bodies in the world and in the pelvis's yaw-only heading frame
(``quality.summarize``'s record; floor starts: pelvis < 0.45 m or uprightness < 0.6 at frame 0).

Ported from super-gpc (https://github.com/DollhouseRobotics/super-gpc, commit b5639f0, Apache-2.0): ``start_clips``,
``heading_pose`` and ``rollouts`` of ``src/super_gpc/tasks/tracking/rl/stage2_quality.py`` (lines 43-144),
``Stage2Trainer._eval_quality`` and ``_eval_teacher_labels`` of ``src/super_gpc/tasks/tracking/rl/stage2.py`` (lines
639-720), ``evaluation_clips`` of ``src/super_gpc/tasks/tracking/rl/stage1.py`` (lines 64-75) and the report of
``src/super_gpc/scripts/evaluate_stage2_quality.py``. Changes: torch to MLX and MacMimic's CPU MuJoCo simulator
(``TrackingSim(eval_mode=True)``: MacMimic's nominal physics); the push adds to the free joint's world linear velocity
(``TrackingSim.push``) instead of writing the root link velocity; the seed's NumPy generator draws the push angles and
the sampling uniforms and an MLX key chain the sensor noise (instead of a torch generator and torch's global seed);
the record is laid out per condition, time-first and reduced by gpc/quality.py; the held-out rollouts run in
evaluation mode (super-gpc's keep the training randomization) with the collection's action noise and +-20 clip (its:
no noise, its +-5 clip), seed 12345 (its ``eval_seed``); the closed-loop generation diagnostics
(``_eval_generation``), the training-state fingerprints, the git revision and the checkpoint sha256 are not ported;
the seeds default to 0 and 1 (its CLI: 0; its training: 0 and 1) and are averaged over the seeds that define a key; the
pass bar (super-gpc has none), ``quality.csv``, ``--watch`` and the pruning are MacMimic's.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time

import mlx.core as mx
import numpy as np

from .. import networks
from ..checkpoint import checkpoint_paths, load_tree
from ..kinematics import Kinematics
from ..mdp import unflatten_state
from ..motion import BIN_FRAMES, MotionLib
from ..optim import flat, unflat
from ..robots import g1
from ..rotations import T, mv3, yaw_mat
from ..sim import TrackingSim, XiLayout
from .prior import CodePrior
from .quality import (FALL_HEIGHT_M, FALL_STUCK_KEY, FALL_UPRIGHT, SURVIVAL_KEY, condition_name, passes_bar,
                      summarize)  # fmt: skip
from .stage2 import Teacher, corpus_fingerprint, find_teacher, load_teacher, resolve_checkpoint
from .tokens import NUM_TOKENS, tokens_to_codes

HELDOUT_SEED = 12345  # super-gpc's eval_seed
CE_BATCH = 4096
CSV_NAME = "quality.csv"
CSV_COLS = ("iteration", "train_wall_h", SURVIVAL_KEY, FALL_STUCK_KEY, "passes_bar", "protocol")
CLIP_LISTS = ("start_clips", "floor_starts", "heldout_val_clips", "heldout_train_clips")
RECORD_KEYS = ("pelvis_z", "upright", "pelvis_xy", "body_world", "body_heading")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GPC Stage 2: held-out cross-entropy and the closed-loop quality protocol")
    a = p.add_argument
    a("--run_dir", type=str, default=None, help="a Stage 2 run directory: its checkpoints without a quality.csv row")
    a("--ckpt", type=str, default=None, help="evaluate this one checkpoint (always; its row is appended)")
    a("--watch", action="store_true", help="keep evaluating new checkpoints until the run writes its done file")
    a("--every", type=int, default=1,
      help="evaluate the checkpoints whose iteration is a multiple of every x the run's ckpt_every, and its "
           "final one")  # fmt: skip
    a("--poll", type=float, default=30.0, help="--watch: seconds between looks at the run directory")
    a("--seeds", type=int, nargs="+", default=[0, 1], help="quality seeds, averaged into the bar")
    a("--keep_all_ckpts", action="store_true",
      help="do not prune (default: after each evaluation, delete the weights of all but the newest, the best by the "
           "bar and the not yet evaluated checkpoints)")  # fmt: skip
    # the quality protocol (super-gpc's defaults)
    a("--starts", type=int, default=32)
    a("--samples", type=int, default=8, help="samples per start")
    a("--steps", type=int, default=1000, help="control steps (20 s)")
    a("--push_step", type=int, default=200, help="the push, before this step's action (4 s)")
    a("--pushes", type=float, nargs="+", default=[2.4, 9.8], help="push speeds (m/s), one condition each")
    a("--top_p", type=float, default=0.9)
    a("--temperature", type=float, default=1.0)
    # the held-out cross-entropy
    a("--heldout_clips", type=int, default=32, help="clips per split (validation, training)")
    a("--heldout_steps", type=int, default=500)
    a("--threads", type=int, default=4, help="simulator threads")
    return p


def parse_args(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if not args.run_dir and not args.ckpt:
        p.error("--run_dir or --ckpt is required")
    if args.watch and not args.run_dir:
        p.error("--watch needs --run_dir")
    if min(args.starts, args.samples, args.steps, args.every, args.heldout_clips, args.heldout_steps) < 1:
        p.error("--starts, --samples, --steps, --every, --heldout_clips and --heldout_steps must be positive")
    if not 0 <= args.push_step < args.steps:
        p.error(f"--push_step {args.push_step} must lie in [0, --steps {args.steps})")
    if min(args.pushes) <= 0 or len(set(args.pushes)) != len(args.pushes):
        p.error("--pushes must be distinct positive speeds")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("--seeds must be distinct")
    if not 0 < args.top_p <= 1 or args.temperature <= 0:
        p.error("--top_p must lie in (0, 1] and --temperature be positive")
    return args


# ---------------------------------------------------------------------------------------------------- the protocol
def protocol_dict(args) -> dict:
    """The evaluation protocol's settings (no clip lists: they follow from the corpus and these)."""
    return {"starts": args.starts, "samples": args.samples, "steps": args.steps, "push_step": args.push_step,
            "pushes": list(args.pushes), "seeds": list(args.seeds), "top_p": args.top_p,
            "temperature": args.temperature, "nominal_physics": True, "heldout_clips": args.heldout_clips,
            "heldout_steps": args.heldout_steps}  # fmt: skip


def protocol_fingerprint(protocol: dict) -> str:
    """sha256[:12] of the protocol's JSON (sorted keys) without its clip lists."""
    p = {k: v for k, v in protocol.items() if k not in CLIP_LISTS}
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]


# The fingerprint of the default protocol (the CLI defaults): only evaluations with it are official, i.e. count as done,
# enter bar_scores and rank for pruning (evaluate.py's _prunes: a non-standard evaluation never prunes).
DEFAULT_PROTOCOL_FP = protocol_fingerprint(protocol_dict(build_parser().parse_args(["--ckpt", "x"])))


# ---------------------------------------------------------------------------------------------------- clip choice
def spread(names, count: int) -> list[str]:
    """``count`` names spread over the sorted names: stride ``len // count`` (at least 1), the first ``count``."""
    names = sorted(names)
    return names[:: max(1, len(names) // max(count, 1))][:count]


def _long(motion, ids) -> list[str]:
    """The names of clips ``ids`` with more than 50 frames (one second at 50 Hz)."""
    return [motion.names[c] for c in ids if motion.clip_len_np[c] > BIN_FRAMES]


def start_clips(motion, count: int) -> list[str]:
    """The quality protocol's starts: ``count`` clips spread over all clips of more than 50 frames (no split)."""
    return spread(_long(motion, range(len(motion.names))), count)


def heldout_clips(motion, val_ids, train_ids, count: int) -> tuple[list[str], list[str]]:
    """(validation, training) clips of the held-out cross-entropy: up to ``count`` of each split, spread over its clips
    of more than 50 frames."""
    return spread(_long(motion, val_ids), count), spread(_long(motion, train_ids), count)


# ---------------------------------------------------------------------------------------------------- models
def load_prior(path: str) -> tuple[dict, CodePrior]:
    """(meta, prior) of a Stage 2 checkpoint: the prior's arrays and its float64 normalizer statistics (``meta``)."""
    path = resolve_checkpoint(path, "--ckpt")
    ck = load_tree(path)
    meta = ck["meta"]
    if meta.get("stage") != 2 or "prior" not in ck:
        raise SystemExit(f"evaluate_prior: {path} is not a Stage 2 checkpoint")
    a_ = meta["args"]
    obs_dim = ck["prior"]["enc1.weight"].shape[1]
    prior = CodePrior(obs_dim, a_["d_model"], a_["ff"], a_["layers"], a_["heads"], a_["dropout"])
    if set(flat(prior.parameters())) != set(ck["prior"]):
        raise SystemExit(f"evaluate_prior: {path}: the prior's arrays do not match the architecture of its arguments")
    prior.update(unflat(ck["prior"]))
    prior.obs_norm.load(meta["obs_norm"])
    mx.eval(prior.parameters())
    return meta, prior


class Context:
    """The motion library, kinematics and the frozen teacher (rebuilt only when a checkpoint's teacher differs), built
    once for the checkpoints of a run."""

    def __init__(self, threads: int | None):
        networks.set_compute_dtype(None)  # the teacher in fp32 (the prior's evaluation is always fp32)
        self.threads = threads
        self.kin = Kinematics()
        self.motion = MotionLib.from_dir(g1.MOTION_DIR, self.kin, g1.load_motion)
        self.layout = XiLayout()
        self.corpus_fp = corpus_fingerprint(self.motion)
        self.teacher, self.teacher_sha = None, None

    def teacher_for(self, meta: dict, ckpt_dir: str) -> Teacher:
        """The checkpoint's teacher: the pinned copy in the run directory (older runs: the original path)."""
        info = meta["teacher"]
        if info["sha256"] != self.teacher_sha:
            path, ck, t_info = load_teacher(find_teacher(info, ckpt_dir))
            if t_info["sha256"] != info["sha256"]:
                raise SystemExit(f"evaluate_prior: the teacher {path} changed since the prior was trained on it")
            self.teacher, self.teacher_sha = Teacher(ck, self.motion, self.kin, self.layout), info["sha256"]
        return self.teacher


# ---------------------------------------------------------------------------------------------------- held-out
def heldout(prior: CodePrior, teacher: Teacher, motion: MotionLib, layout: XiLayout, splits: dict[str, list[str]],
            steps: int, action_noise: float, nthread: int | None = None, seed: int = HELDOUT_SEED) -> dict:  # fmt: skip
    """The prior's eval-mode token cross-entropy, perplexity and accuracy on the teacher's own rollouts from frame 0 of
    each split's clips (``splits``: split name to clip names), with the teacher's success rate and episode length."""
    names = [n for ns in splits.values() for n in ns]
    if not names:
        return {}
    ids = np.array([motion.names.index(n) for n in names])
    n = len(ids)
    env = TrackingSim(n, motion, teacher.mdp, layout, gamma=teacher.gamma, eval_mode=True, seed=seed, nthread=nthread,
                      self_collision=teacher.self_collision)  # fmt: skip
    env.term_only = True  # the 0.25 m / 0.8 terminations in numpy (as in collection); no reward needed
    env.reset(np.arange(n), motion.clip_start_np[ids].copy())
    clip_end = motion.clip_end_np[ids]
    act = mx.compile(lambda *x: teacher.act(*x, action_noise))
    hist = mx.zeros((n, teacher.H, teacher.mdp.obs_dim))
    key = mx.random.key(seed)
    xs, ys, ws = [], [], []
    alive_steps = np.zeros(n)
    for _ in range(steps):
        alive = ~env.done_eval
        if not alive.any():
            break
        ks = mx.random.split(key, 3)
        key = ks[0]
        f, fresh = mx.array(env.f.astype(np.int32)), mx.array(env.ep_step == 0)
        a, hist, o, tok = act(mx.array(env.state_flat()), mx.array(env.a_prev), mx.array(env.xi), f, fresh, hist,
                              ks[1], ks[2])  # fmt: skip
        mx.eval(a, hist, o, tok)
        xs.append(np.array(o)[alive]), ys.append(np.array(tok)[alive]), ws.append(np.nonzero(alive)[0])
        env.step(np.array(a))  # evaluation mode: failures and clip ends mark done_eval, no reset
        alive_steps += alive
        env.f = np.minimum(env.f, clip_end - 1)  # ended worlds keep stepping: keep f + 1 inside the clip
    X, Y, Wd = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    out: dict[str, float] = {}
    first = 0
    for split, ns in splits.items():
        worlds = np.arange(first, first + len(ns))
        first += len(ns)
        if not len(ns):
            continue
        sel = np.isin(Wd, worlds)
        x, y = X[sel], Y[sel]
        nll, hits = 0.0, np.zeros(NUM_TOKENS)
        for i in range(0, len(x), CE_BATCH):
            yb = mx.array(y[i : i + CE_BATCH])
            lg = prior.logits(mx.array(x[i : i + CE_BATCH]), yb, train=False)
            ce = mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, yb[..., None], axis=-1)[..., 0]
            nll += float(np.array(ce).astype(np.float64).sum())
            hits += np.array(mx.sum(mx.argmax(lg, axis=-1) == yb, axis=0))
        ce = nll / (len(x) * NUM_TOKENS)
        out[f"heldout_{split}/token_cross_entropy"] = ce
        out[f"heldout_{split}/token_perplexity"] = math.exp(ce)
        out[f"heldout_{split}/token_accuracy"] = float(hits.sum() / (len(x) * NUM_TOKENS))
        out.update({f"heldout_{split}/token{k}_accuracy": float(hits[k] / len(x)) for k in range(NUM_TOKENS)})
        out[f"heldout_{split}/examples"] = float(len(x))
        out[f"teacher_{split}/success_rate"] = float((~env.failed_eval[worlds]).mean())
        out[f"teacher_{split}/episode_length_s"] = float(alive_steps[worlds].mean() / 50)
    return out


# ---------------------------------------------------------------------------------------------------- quality
def quality_rollouts(prior: CodePrior, teacher: Teacher, motion: MotionLib, layout: XiLayout, starts: list[str],
                     samples: int, seed: int, steps: int = 1000, push_step: int = 200, pushes=(2.4, 9.8),
                     top_p: float = 0.9, temperature: float = 1.0, nthread: int | None = None):  # fmt: skip
    """One seed of the quality protocol. Returns (record, groups, floor): ``quality.summarize``'s record (per
    condition, (steps, S x N) start-major, float32; frame t is the state after step t), the start groups and the
    floor-start mask (S,)."""
    if not 0 <= push_step < steps:
        raise ValueError(f"push_step {push_step} outside [0, {steps})")
    S, N = len(starts), samples
    speeds = (0.0, *pushes)
    C, W = len(speeds), S * N
    clips = np.array([motion.names.index(n) for n in starts])
    env = TrackingSim(C * W, motion, teacher.mdp, layout, gamma=teacher.gamma, eval_mode=True, seed=seed,
                      nthread=nthread, self_collision=teacher.self_collision)  # fmt: skip
    env.reset(np.arange(C * W), np.tile(np.repeat(motion.clip_start_np[clips], N), C))
    s0 = env.state_flat()[:W:N]  # one world per start: its samples start equal (no reset perturbation)
    up0 = 1 - 2 * (s0[:, 4] ** 2 + s0[:, 5] ** 2)  # R[2, 2] of the unit wxyz quaternion
    floor = (s0[:, 2] < FALL_HEIGHT_M) | (up0 < FALL_UPRIGHT)
    rng = np.random.default_rng(seed)
    angle = rng.random((S, N)) * 2 * math.pi  # shared by the conditions
    dirs = np.stack((np.cos(angle), np.sin(angle)), -1).reshape(W, 2)
    push_ids = np.arange(W, C * W)
    push_dv = np.concatenate([v * dirs for v in pushes]) if pushes else np.zeros((0, 2))
    kin = teacher.mdp.kin

    def generate(s, a_prev, xi, f, fresh, hist, key, u):
        _, o, hist = teacher.frame(s, a_prev, xi, f, fresh, hist, key)
        tokens = prior.generate(o, u, top_p, temperature)
        return teacher.decode(hist, tokens_to_codes(tokens)), hist

    def observe(s1):
        S1 = unflatten_state(s1)
        p, R = S1[0], S1[1]
        bp = kin.forward(*S1)[0]  # tracked bodies, world frame; body 0 is the pelvis (the root)
        heading = mv3(mx.expand_dims(T(yaw_mat(R)), 1), bp - bp[:, :1])
        return p[:, 2], R[:, 2, 2], p[:, :2], bp, heading

    gen_c, obs_c = mx.compile(generate), mx.compile(observe)
    B = len(kin.tracked_idx)
    shapes = {"pelvis_z": (), "upright": (), "pelvis_xy": (2,), "body_world": (B, 3), "body_heading": (B, 3)}
    record = {condition_name(v): {k: np.empty((steps, W, *shapes[k]), np.float32) for k in RECORD_KEYS}
              for v in speeds}  # fmt: skip
    hist = mx.zeros((C * W, teacher.H, teacher.mdp.obs_dim))
    key = mx.random.key(seed)
    for t in range(steps):
        if t == push_step and len(push_ids):
            env.push(push_ids, push_dv)
        ks = mx.random.split(key)
        key = ks[0]
        u = mx.array(rng.random((C * W, NUM_TOKENS)).astype(np.float32))
        a, hist = gen_c(mx.array(env.state_flat()), mx.array(env.a_prev), mx.array(env.xi),
                        mx.array(env.f.astype(np.int32)), mx.array(env.ep_step == 0), hist, ks[1], u)  # fmt: skip
        mx.eval(a, hist)
        out = env.step(np.array(a), reward=False)  # no reward, no reference termination, the frame clamps
        vals = [np.array(x, dtype=np.float32) for x in obs_c(mx.array(out["s1"]))]
        for c, v in enumerate(speeds):
            rec = record[condition_name(v)]
            for k, x in zip(RECORD_KEYS, vals):
                rec[k][t] = x[c * W : (c + 1) * W]
    groups = {"all": np.ones(S, bool), "upright": ~floor, "floor": floor}
    return record, groups, floor


def average_seeds(summaries: list[dict]) -> dict:
    """Each numeric key's mean over the seeds whose summary defines it (finite); lists stay per seed."""
    out = {}
    for k in dict.fromkeys(k for s in summaries for k in s):
        vals = [s[k] for s in summaries if k in s and isinstance(s[k], (int, float)) and not isinstance(s[k], bool)]
        vals = [float(v) for v in vals if math.isfinite(v)]
        if vals:
            out[k] = sum(vals) / len(vals)
    return out


# ---------------------------------------------------------------------------------------------------- a checkpoint
def evaluate_checkpoint(path: str, args, ctx: Context) -> dict:
    meta, prior = load_prior(path)
    if meta.get("corpus_fp", ctx.corpus_fp) != ctx.corpus_fp:
        raise SystemExit(
            f"evaluate_prior: {path} was trained on the motion corpus {meta['corpus_fp']}, this one is "
            f"{ctx.corpus_fp} (clip names and frame counts differ)"
        )
    teacher = ctx.teacher_for(meta, os.path.dirname(resolve_checkpoint(path, "--ckpt")))
    if prior.enc1.weight.shape[1] != teacher.mdp.obs_dim:
        raise SystemExit(f"evaluate_prior: {path}: the prior's frames are not the teacher's ({teacher.mdp.obs_dim})")
    m, layout, run_args = ctx.motion, ctx.layout, meta["args"]
    train_ids, val_ids = m.split(run_args["val_percent"])
    val, train = heldout_clips(m, val_ids, train_ids, args.heldout_clips)
    held = heldout(prior, teacher, m, layout, {"val": val, "train": train}, args.heldout_steps,
                   run_args["action_noise"], ctx.threads)  # fmt: skip
    starts = start_clips(m, args.starts)
    feet = [g1.TRACKED_BODIES.index(b) for b in g1.FEET]
    seeds, floor = {}, None
    for seed in args.seeds:
        record, groups, floor = quality_rollouts(prior, teacher, m, layout, starts, args.samples, seed, args.steps,
                                                 args.push_step, tuple(args.pushes), args.top_p, args.temperature,
                                                 ctx.threads)  # fmt: skip
        seeds[str(seed)] = summarize(record, groups, args.samples, feet=feet)
        del record
    avg = average_seeds(list(seeds.values()))
    ok, bar = passes_bar(avg)
    protocol = {**protocol_dict(args), "start_clips": starts, "floor_starts": [n for n, f in zip(starts, floor) if f],
                "heldout_val_clips": val, "heldout_train_clips": train}  # fmt: skip
    name = os.path.basename(resolve_checkpoint(path, "--ckpt"))
    return {"checkpoint": name, "iteration": meta["iteration"], "wall_time": meta["wall_time"], "passes_bar": ok,
            "bar": bar, **held, **avg, "protocol": protocol, "protocol_fp": protocol_fingerprint(protocol),
            "teacher": meta["teacher"], "seeds": seeds}  # fmt: skip


def write_result(path: str, res: dict) -> None:
    """``<checkpoint>_quality.json`` (atomic; ``_quality_<fp>.json`` under a non-default protocol, so that it never
    replaces the official result) and a row, with the protocol's fingerprint, appended to ``quality.csv`` in the
    checkpoint's directory. A quality.csv without the ``protocol`` column gets it, empty (non-default) on its rows."""
    path = resolve_checkpoint(path, "--ckpt")
    fp = res["protocol_fp"]
    out = path + ("_quality" if fp == DEFAULT_PROTOCOL_FP else f"_quality_{fp}")
    with open(out + ".tmp.json", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(out + ".tmp.json", out + ".json")
    csv_path = os.path.join(os.path.dirname(path), CSV_NAME)
    new = not os.path.exists(csv_path)
    if not new:
        with open(csv_path) as f:
            lines = f.read().splitlines()
        if lines and "protocol" not in lines[0].split(","):
            with open(csv_path, "w") as f:
                f.write("\n".join([lines[0] + ",protocol", *(x + "," for x in lines[1:])]) + "\n")
    fmt = lambda v: "" if v is None else f"{v:.8g}"  # noqa: E731
    bar = res["bar"]
    with open(csv_path, "a") as f:
        if new:
            f.write(",".join(CSV_COLS) + "\n")
        f.write(f"{res['iteration']},{res['wall_time'] / 3600:.8g},{fmt(bar['survival_rate'])},"
                f"{fmt(bar['fall_stuck_rate'])},{int(res['passes_bar'])},{fp}\n")  # fmt: skip


# ---------------------------------------------------------------------------------------------------- a run
def _iteration(path: str) -> int:
    return int(os.path.basename(path)[5:11])


def bar_scores(run_dir: str, fp: str | None = None) -> dict[int, tuple[bool, float | None, float | None]]:
    """{iteration: (passes, fall-stuck rate, survival rate)} from a run's quality.csv: the last row of an iteration
    evaluated with protocol ``fp`` (default: the default protocol, the only official one; a row without a protocol,
    from an older quality.csv, is non-default); an empty metric is None."""
    fp = fp or DEFAULT_PROTOCOL_FP
    path = os.path.join(run_dir, CSV_NAME)
    out = {}
    if not os.path.exists(path):
        return out
    val = lambda s: float(s) if s not in ("", None) else None  # noqa: E731
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                if row.get("protocol") != fp:
                    continue
                it = int(row["iteration"])
                out[it] = (row["passes_bar"] == "1", val(row[FALL_STUCK_KEY]), val(row[SURVIVAL_KEY]))
            except (KeyError, TypeError, ValueError):  # a line being appended
                continue
    return out


def prune(run_dir: str) -> list[str]:
    """Delete the weights of a run's checkpoints except the newest, the best by the bar among the evaluated ones
    (passing first, then the lower fall-stuck rate, then the higher survival rate, a missing metric last, then the
    later checkpoint) and every checkpoint not yet evaluated. Returns the deleted paths."""
    found = {_iteration(p): p for p in checkpoint_paths(run_dir)}
    if len(found) <= 1:
        return []
    scores = bar_scores(run_dir)
    keep = {max(found)} | {it for it in found if it not in scores}
    evaluated = [it for it in found if it in scores]
    if evaluated:

        def rank(it):
            ok, stuck, survival = scores[it]
            return (not ok, math.inf if stuck is None else stuck, math.inf if survival is None else -survival, -it)

        keep.add(min(evaluated, key=rank))
    deleted = []
    for it, p in sorted(found.items()):
        if it in keep:
            continue
        try:
            os.remove(p)
            deleted.append(p)
        except FileNotFoundError:
            pass
    return deleted


def selected(it: int, run_args: dict, every: int) -> bool:
    """--every: a multiple of every x the run's ckpt_every, or the run's final checkpoint."""
    return it % (every * run_args.get("ckpt_every", 1)) == 0 or it == run_args.get("iterations")


def _report(res: dict, seconds: float) -> None:
    bar = res["bar"]
    fmt = lambda v: "n/a" if v is None else f"{v:.4f}"  # noqa: E731
    held = " ".join(f"{s} ce {res[f'heldout_{s}/token_cross_entropy']:.4f}" for s in ("val", "train")
                    if f"heldout_{s}/token_cross_entropy" in res)  # fmt: skip
    print(f"[quality] it {res['iteration']} ({res['wall_time'] / 60:.1f} min): {SURVIVAL_KEY} "
          f"{fmt(bar['survival_rate'])}, {FALL_STUCK_KEY} {fmt(bar['fall_stuck_rate'])}, passes_bar "
          f"{res['passes_bar']} | held-out {held} | {seconds:.0f} s", flush=True)  # fmt: skip


def main(argv=None) -> None:
    args = parse_args(argv)
    fp = protocol_fingerprint(protocol_dict(args))
    ctx = None

    def run(path):
        nonlocal ctx
        ctx = ctx or Context(args.threads)
        t0 = time.time()
        res = evaluate_checkpoint(path, args, ctx)
        write_result(path, res)
        _report(res, time.time() - t0)

    if args.ckpt:
        run(args.ckpt)
        return
    if not os.path.isdir(args.run_dir):
        raise SystemExit(f"evaluate_prior: --run_dir {args.run_dir} is not a directory")
    while True:
        finished = os.path.exists(os.path.join(args.run_dir, "done"))
        done = set(bar_scores(args.run_dir, fp))  # rows of this protocol (the default one: the official rows)
        todo = []
        for p in checkpoint_paths(args.run_dir):
            c = p.removesuffix(".safetensors")
            if _iteration(c) in done or not os.path.exists(c + ".json"):  # no .json yet: still being written
                continue
            with open(c + ".json") as f:
                if selected(_iteration(c), json.load(f)["args"], args.every):
                    todo.append(c)
        for c in todo:
            run(c)
            if not args.keep_all_ckpts and fp == DEFAULT_PROTOCOL_FP:  # a non-default evaluation never prunes
                prune(args.run_dir)
        if not args.watch or (finished and not todo):
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
