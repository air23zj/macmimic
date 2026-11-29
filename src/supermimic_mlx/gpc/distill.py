"""The GPC tracker trained by on-policy distillation (DAgger) from an already trained MacMimic tracker.

  python -m supermimic_mlx.gpc.distill --teacher logs/hill/MM1_s2 --log_dir logs/gpc/dist_s0 [--seed 0]

The student is the GPC tracker (``--preset gpc_tracker``: a 16 x 7 FSQ code between an encoder of the robot-relative
reference window and a proprioception-only decoder). Instead of world-model RL it regresses its action onto the action
of a frozen tracker that needs no code bottleneck (a ``macmimic`` checkpoint, which sees the reference directly), in the
states the student itself visits: DAgger, as PULSE distils its tracker into a latent space. Each world of the training
simulator is driven by the teacher or by the student, re-drawn at each episode start with P(teacher) = beta, which falls
linearly from 1 to 0 over ``--beta_iters`` iterations; every step stores the student's (noisy observation history,
goal window) with the teacher's noise-free action (clipped to +-20) in a FIFO replay, and each iteration makes
``--updates`` Adam steps on uniform minibatches of the mean squared error between the student's mean action and that
label. The checkpoints are train.py's (the Polyak average of the student under ``"pi"``, the full gpc_tracker
arguments), so ``python -m supermimic_mlx.evaluate --run_dir`` and the time-to-target tools apply unchanged; by default
their wall time includes the teacher's training time (``--count_teacher_time``).

An experiment of docs/gpc_hillclimb.md (Stage 1, hypothesis 5). Teacher and student keep their own observation
histories (99 vs 93 channels) and their own goal stride (``motion.goal_stride`` is one attribute of the shared motion
library: each goal is computed with its policy's stride, and the student's is left in place).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .. import hw, networks
from ..checkpoint import checkpoint_paths, load_tree, save_tree
from ..evaluate import run_options
from ..kinematics import Kinematics
from ..mdp import MDP, unflatten_state
from ..motion import MotionLib
from ..networks import Policy, policy_from_args
from ..optim import MuonAdam, clip_grad_norm, flat, unflat
from ..robots import g1
from ..sim import TrackingSim, XiLayout
from ..train_args import PRESETS, REPO
from ..train_args import build_parser as train_parser
from .stage2 import arrays_digest
from .tokens import code_stats

ACTION_CLIP = 20.0  # train.py's action clip (the simulator does not clip)
J = len(g1.JOINT_NAMES)
# train.py flags whose defaults the distillation changes (they keep their meaning; --pi_ema decays once per iteration)
DISTILL_DEFAULTS = dict(num_envs=4096, lr=3e-4, action_noise=0.1, iterations=1500, ckpt_every=50, pi_ema=0.99,
                        log_every=10, log_dir=os.path.join(REPO, "logs", "gpc", "distill"))  # fmt: skip
CODE_COLS = ("tok_ppl", "tok_ppl_min", "tok_entropy_ratio", "code_distinct", "extreme_frac", "levels_used")
LOG_COLS = ("iteration", "wall_h", "sim_steps", "samples", "loss", "grad_norm", "nonfinite", "beta", "teacher_share",
            "student_eps", "student_fail", "ep_len", "ep_ret", "teacher_eps", "teacher_fail", "teacher_ret", "it_per_s",
            "ms_collect", "ms_update", "gpu_peak_gb")  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    """train.py's parser (the student's arguments, ``--preset gpc_tracker`` by default) plus the distillation flags."""
    p = train_parser()
    p.description = "GPC tracker by on-policy distillation (DAgger) from a trained MacMimic tracker"
    p.set_defaults(preset="gpc_tracker")
    g = p.add_argument_group(
        "distillation",
        "also train.py's --num_envs 4096, --lr 3e-4 (Adam, global-norm clip 1), --action_noise 0.1 (on the executed "
        "action), --iterations 1500, --ckpt_every 50, --pi_ema 0.99 (once per iteration), --log_every 10 and --seed",
    )
    a = g.add_argument
    a("--teacher", type=str, default="", help="the teacher: a run directory (its newest ckpt_NNNNNN) or a checkpoint")
    a("--rollout_steps", type=int, default=8, help="simulator steps per world and iteration")
    a("--buffer", type=int, default=1 << 20, help="FIFO replay of (student history, goal, teacher action) samples")
    a("--updates", type=int, default=8, help="Adam updates per iteration")
    a("--batch", type=int, default=4096, help="samples per update (uniform over the replay)")
    a("--beta_iters", type=int, default=100,
      help="share of teacher-driven episodes: 1 at iteration 0, linear to 0 at this iteration, then 0")  # fmt: skip
    a("--count_teacher_time", action=argparse.BooleanOptionalAction, default=True,
      help="checkpoint wall_time = the teacher checkpoint's wall_time + this run's")  # fmt: skip
    return p


def parse_args(argv=None) -> argparse.Namespace:
    p = build_parser()
    pre, _ = p.parse_known_args(argv)
    p.set_defaults(**PRESETS[pre.preset])
    p.set_defaults(**DISTILL_DEFAULTS)
    args = p.parse_args(argv)
    if not args.teacher:
        p.error("--teacher is required (a trained tracker's run directory or checkpoint)")
    if args.pi_ref_skip and args.goal_robot_relative:
        p.error("--pi_ref_skip with --goal_robot_relative: use --no-pi_ref_skip (as train.py)")
    return args


def beta_at(it: int, beta_iters: int) -> float:
    """P(teacher drives a new episode) at iteration ``it``: 1 at 0, linear to 0 at ``beta_iters``, then 0."""
    if beta_iters <= 0:
        return 0.0
    return max(0.0, 1.0 - it / beta_iters)


def redraw_drivers(teacher_drives: np.ndarray, fresh: np.ndarray, beta: float, rng: np.random.Generator) -> np.ndarray:
    """The worlds' drivers (True: the teacher) with those of the ``fresh`` worlds (an episode start) drawn anew."""
    out = teacher_drives.copy()
    n = int(fresh.sum())
    if n:
        out[fresh] = rng.random(n) < beta
    return out


def resolve_checkpoint(path: str) -> str:
    """A run directory's newest ckpt_NNNNNN, or the given checkpoint (with or without the extension), absolute."""
    if os.path.isdir(path):
        found = checkpoint_paths(path)
        if not found:
            raise SystemExit(f"distill: --teacher {path}: no ckpt_NNNNNN checkpoint in this directory")
        path = found[-1]
    path = path.removesuffix(".safetensors").removesuffix(".json")
    if not (os.path.exists(path + ".safetensors") and os.path.exists(path + ".json")):
        raise SystemExit(f"distill: --teacher {path}: no such checkpoint (.safetensors + .json)")
    return os.path.abspath(path)


def load_teacher(path: str) -> tuple[str, dict, dict]:
    """(checkpoint path, checkpoint, teacher info) of any train.py policy checkpoint ("pi" and its run's arguments);
    ``Teacher`` checks the arrays against the policy the arguments build."""
    path = resolve_checkpoint(path)
    ck = load_tree(path)
    a_ = ck["meta"].get("args")
    if "pi" not in ck or not a_:
        raise SystemExit(f"distill: --teacher {path} holds no policy ('pi') with its run's arguments: use a "
                         "ckpt_NNNNNN checkpoint of python -m supermimic_mlx.train")  # fmt: skip
    with open(path + ".safetensors", "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    wall = ck["meta"].get("wall_time")
    info = {"path": path, "sha256": sha, "digest": arrays_digest(ck["pi"]), "iteration": ck["meta"].get("iteration"),
            "preset": a_.get("preset"), "wall_time": None if wall is None else float(wall),
            "sim_steps": ck["meta"].get("sim_steps")}  # fmt: skip
    return path, ck, info


class Teacher:
    """A frozen tracker (a ``load_teacher`` checkpoint): the MDP of its run's options, its goal frames ``K``, history
    ``H`` and goal stride, its policy (the saved arrays, normalizers included, never updated) at its run's precision
    (bf16 or fp32, whatever ``networks.COMPUTE_DTYPE`` is)."""

    def __init__(self, ck: dict, motion: MotionLib, kin: Kinematics, layout: XiLayout):
        a_ = ck["meta"]["args"]
        proprio_only, robot_relative, _ = run_options(a_)
        self.mdp = MDP(kin, motion, layout.dim, proprio_only=proprio_only, goal_robot_relative=robot_relative)
        self.K, self.H, self.stride = a_["goal_frames"], a_["hist"], int(a_.get("goal_stride") or 1)
        self.pi = policy_from_args(a_, self.mdp.obs_dim, motion.goal_dim(self.K), J)
        want, got = set(flat(self.pi.parameters())), set(ck["pi"])
        if want != got:
            raise SystemExit(f"distill: the teacher's arrays do not match the policy its arguments build (missing "
                             f"{sorted(want - got)[:4]}, extra {sorted(got - want)[:4]})")  # fmt: skip
        try:  # strict: a wrongly shaped array is an error, not a silent partial load
            self.pi.load_weights(list(ck["pi"].items()), strict=True)
        except ValueError as e:
            raise SystemExit(f"distill: the teacher's arrays do not fit the policy its arguments build: {e}") from e
        self.pi.fix_compute_dtype(mx.bfloat16 if a_.get("precision") == "bf16" else None)
        mx.eval(self.pi.parameters())


def _shift(hist: mx.array, o: mx.array, fresh: mx.array) -> mx.array:
    """train.py's history: ``H`` copies of the frame where ``fresh`` (an episode start), the frame shifted in otherwise."""
    return mx.where(fresh[:, None, None], mx.broadcast_to(o[:, None], hist.shape),
                    mx.concatenate((hist[:, 1:], o[:, None]), 1))  # fmt: skip


class Replay:
    """FIFO of (student observation history, student goal, teacher action) samples: MLX arrays written in place."""

    def __init__(self, capacity: int, H: int, obs_dim: int, goal_dim: int):
        self.cap, self.ptr, self.size = capacity, 0, 0
        self.hist = mx.zeros((capacity, H, obs_dim))
        self.goal = mx.zeros((capacity, goal_dim))
        self.label = mx.zeros((capacity, J))
        mx.eval(self.hist, self.goal, self.label)

    def add(self, hist: mx.array, goal: mx.array, label: mx.array) -> None:
        n = hist.shape[0]
        if n > self.cap:  # more than fits: the newest
            hist, goal, label, n = hist[-self.cap :], goal[-self.cap :], label[-self.cap :], self.cap
        i = 0
        while i < n:
            k = min(n - i, self.cap - self.ptr)
            sl = slice(self.ptr, self.ptr + k)
            self.hist[sl], self.goal[sl], self.label[sl] = hist[i : i + k], goal[i : i + k], label[i : i + k]
            self.ptr, i = (self.ptr + k) % self.cap, i + k
        self.size = min(self.size + n, self.cap)

    def arrays(self) -> tuple[mx.array, mx.array, mx.array]:
        return self.hist, self.goal, self.label

    def newest_goals(self, n: int) -> mx.array:
        n = min(n, self.size)
        return self.goal[mx.array((np.arange(self.ptr - n, self.ptr) % self.cap).astype(np.int32))]


class Collector:
    """``TrackingSim`` in training mode, built from the student's arguments as train.py builds it, each world driven by
    the teacher or the student (re-drawn at each episode start). Per step: the teacher's clean observation, history,
    goal at its stride and action; the student's noisy observation (train.py's ``_obs_goal``), history and goal at its
    stride, its normalizers updated from them, then its action; the executed action is the driver's + ``action_noise``
    N(0, 1), clipped to +-20. Episodes continue across ``collect`` calls."""

    def __init__(self, args, teacher: Teacher, student: Policy, mdp: MDP, motion: MotionLib, layout: XiLayout):
        self.teacher, self.student, self.mdp, self.motion = teacher, student, mdp, motion
        self.K, self.stride, self.noise = args.goal_frames, args.goal_stride, args.action_noise
        self.env = TrackingSim(args.num_envs, motion, mdp, layout, gamma=args.gamma, fail_reset=args.fail_reset,
                               bin_fix=args.bin_fix, seed=args.seed, nthread=args.sim_threads, backend=args.sim_backend,
                               self_collision=args.self_collision)  # fmt: skip
        N = self.N = args.num_envs
        self.t_hist = mx.zeros((N, teacher.H, teacher.mdp.obs_dim))
        self.s_hist = mx.zeros((N, args.hist, mdp.obs_dim))
        self.teacher_drives = np.zeros(N, bool)
        self.rng = np.random.default_rng(args.seed + 3)
        self.key = mx.random.key(args.seed + 1)
        motion.goal_stride = self.stride
        self._infer_c = mx.compile(self._infer, inputs=[student.state, teacher.pi.state], outputs=[student.state])

    def _goal(self, mdp: MDP, S, f, K: int, stride: int) -> mx.array:
        """``mdp.goal`` at ``stride``; the student's stride is left in place (read when traced: a compile constant)."""
        self.motion.goal_stride = stride
        g = mdp.goal(S, f, K)
        self.motion.goal_stride = self.stride
        return g

    def _infer(self, s, a_prev, xi, f, fresh, t_hist, s_hist, t_drives, k1, k2):
        S = unflatten_state(s)
        T, pi = self.teacher, self.student
        t_hist = _shift(t_hist, T.mdp.obs(S, a_prev, xi, f), fresh)
        g_t = self._goal(T.mdp, S, f, T.K, T.stride)
        a_t = T.pi(t_hist, g_t)
        o = self.mdp.add_noise(self.mdp.obs(S, a_prev, xi, f), key=k1)
        s_hist = _shift(s_hist, o, fresh)
        g_s = self._goal(self.mdp, S, f, self.K, self.stride)
        pi.obs_norm.update(o)  # train.py's order: the normalizers see o and g before the action is taken
        pi.goal_norm.update(g_s)
        a = mx.where(t_drives[:, None], a_t, pi(s_hist, g_s))
        a = mx.clip(a + self.noise * mx.random.normal(a.shape, key=k2), -ACTION_CLIP, ACTION_CLIP)
        return a, mx.clip(a_t, -ACTION_CLIP, ACTION_CLIP), t_hist, s_hist, g_s, g_t

    def _keys(self):
        ks = mx.random.split(self.key, 3)
        self.key = ks[0]
        return ks[1], ks[2]

    def step(self, beta: float, replay: Replay | None = None) -> dict:
        """One step: {"action" (N, J) executed, "label" the teacher's action, "hist" / "goal" the student's inputs,
        "goal_teacher", "teacher_drives" (N,) the drivers of this step, "out" the simulator's step record}."""
        env = self.env
        fresh = env.ep_step == 0
        self.teacher_drives = redraw_drivers(self.teacher_drives, fresh, beta, self.rng)
        drives = self.teacher_drives.copy()
        s = env.state_flat()
        a, label, self.t_hist, self.s_hist, g_s, g_t = self._infer_c(
            mx.array(s), mx.array(env.a_prev), mx.array(env.xi), mx.array(env.f.astype(np.int32)), mx.array(fresh),
            self.t_hist, self.s_hist, mx.array(drives), *self._keys())  # fmt: skip
        self.motion.goal_stride = self.stride
        # Order matters: this eval must come before replay.add. Chaining add + async_eval with nothing evaluated in
        # between stops MLX from writing the buffer in place, and every step then copies the whole replay.
        mx.eval(a, label, self.t_hist, self.s_hist, g_s, self.student.state)
        if replay is not None:  # written on the GPU while the CPU steps the physics
            replay.add(self.s_hist, g_s, label)
            mx.async_eval(*replay.arrays())
        a = np.array(a)
        out = env.step_tail(env.step_core(a, s))
        return {"action": a, "label": label, "hist": self.s_hist, "goal": g_s, "goal_teacher": g_t,
                "teacher_drives": drives, "out": out}  # fmt: skip

    def collect(self, steps: int, beta: float, replay: Replay) -> dict:
        """``steps`` steps into ``replay``; sums of the ended episodes' statistics by driver."""
        st = dict.fromkeys(("s_eps", "s_fail", "s_len", "s_ret", "t_eps", "t_fail", "t_ret", "t_steps"), 0.0)
        for _ in range(steps):
            r = self.step(beta, replay)
            out, drv = r["out"], r["teacher_drives"]
            st["t_steps"] += float(drv.sum())
            if "ep_len" in out:
                ids = np.nonzero(out["done"])[0]
                by_t, term = drv[ids], out["term"][ids]
                for p, m in (("s", ~by_t), ("t", by_t)):
                    st[p + "_eps"] += float(m.sum())
                    st[p + "_fail"] += float((term & m).sum())
                    st[p + "_ret"] += float(out["ep_ret_norm"][m].sum())
                st["s_len"] += float(out["ep_len"][~by_t].sum())
        return st


class Learner:
    """Adam (torch semantics, constant step size) on the mean squared error between the student's mean action and the
    teacher's (mean over joints and batch), global gradient-norm clip 1; a non-finite update is skipped. The
    normalizers are read, never updated, in the loss."""

    def __init__(self, pi: Policy, lr: float, grad_clip: float = 1.0):
        self.pi = pi
        self.opt = MuonAdam(flat(pi.trainable_parameters()), (), betas=(0.9, 0.999))
        self.lr = mx.array(lr, dtype=mx.float32)
        loss_grad = nn.value_and_grad(pi, lambda h, g, y: ((pi(h, g) - y) ** 2).mean())

        def step(h, g, y, lr):
            loss, grads = loss_grad(h, g, y)
            grads, gn = clip_grad_norm(flat(grads), grad_clip)
            ok = mx.isfinite(gn) & mx.isfinite(loss)
            grads = {k: mx.where(ok, v, 0.0) for k, v in grads.items()}
            pi.update(unflat(self.opt.step(flat(pi.trainable_parameters()), grads, lr, ok=ok)))
            return mx.stack((loss, gn, (~ok).astype(mx.float32)))

        state = [pi.state, self.opt.state]
        self._step = mx.compile(step, inputs=state, outputs=state)

    def update(self, h: mx.array, g: mx.array, y: mx.array) -> mx.array:
        """One update on a minibatch; (loss before the update, gradient norm before the clip, 1 if skipped)."""
        return self._step(h, g, y, self.lr)

    def run(self, replay: Replay, idx: np.ndarray) -> np.ndarray:
        """One update per row of ``idx`` (updates, batch) replay indices; (updates, 3)."""
        H, G, Y = replay.arrays()
        rows = []
        for u in range(len(idx)):
            i = mx.array(idx[u].astype(np.int32))
            rows.append(self.update(H[i], G[i], Y[i]))
            mx.async_eval(rows[-1], self.pi.state, self.opt.state)
        mx.eval(rows, self.pi.state, self.opt.state)
        return np.array(mx.stack(rows))


class Average:
    """Polyak average of all of a policy's arrays (normalizers included), the first update a copy (train.py's)."""

    def __init__(self, pi: Policy, decay: float):
        self.decay, self.n = decay, 0
        self.p = dict(flat(pi.parameters()))

    def update(self, pi: Policy) -> None:
        live = flat(pi.parameters())
        w = 1.0 if self.n == 0 else 1.0 - self.decay
        self.p = {k: v + w * (live[k] - v) for k, v in self.p.items()}
        self.n += 1
        mx.eval(self.p)


def save_checkpoint(args, it: int, elapsed: float, sim_steps: int, arrays: dict, teacher: Teacher,
                    t_info: dict) -> None:  # fmt: skip
    """train.py's policy checkpoint ``ckpt_{it:06d}``: {"pi": the average's arrays, "meta"}."""
    if arrays_digest(flat(teacher.pi.parameters())) != t_info["digest"]:
        raise RuntimeError("distill: the teacher's arrays changed during training (it must stay frozen)")
    t_wall = t_info["wall_time"] or 0.0
    meta = {"iteration": it, "wall_time": (t_wall if args.count_teacher_time else 0.0) + elapsed,
            "sim_steps": sim_steps, "args": vars(args), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "teacher": t_info, "teacher_wall_time": t_info["wall_time"], "distill_wall_time": elapsed,
            "teacher_sim_steps": t_info.get("sim_steps"), "distill": True}  # fmt: skip
    save_tree(os.path.join(args.log_dir, f"ckpt_{it:06d}"), {"pi": arrays, "meta": meta})


def _fmt(x) -> str:
    return f"{x:.6g}" if isinstance(x, float) else str(x)


def main(argv=None) -> None:
    args = parse_args(argv)
    t_path, ck, t_info = load_teacher(args.teacher)
    if args.count_teacher_time and t_info["wall_time"] is None:
        raise SystemExit(f"distill: --teacher {t_path} has no wall_time to count (use --no-count_teacher_time)")
    args.teacher = t_path
    if args.precision == "auto":  # hw.configure's rule
        args.precision = "bf16" if hw.matmul_tflops(mx.bfloat16) >= 0.95 * hw.matmul_tflops(mx.float32) else "fp32"
    networks.set_compute_dtype(mx.bfloat16 if args.precision == "bf16" else None)  # the student's; the teacher its own
    networks.set_ln_lowp(args.ln_bf16 if args.precision == "bf16" else False)
    mx.random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.log_dir, exist_ok=True)
    done_path = os.path.join(args.log_dir, "done")
    if os.path.exists(done_path):
        os.remove(done_path)
    with open(os.path.join(args.log_dir, "args.json"), "w") as f:
        json.dump(dict(vars(args), teacher_info=t_info), f, indent=2)
    print("args:", json.dumps(vars(args)), flush=True)

    kin = Kinematics()
    motion = MotionLib.from_dir(g1.MOTION_DIR, kin, g1.load_motion)
    layout = XiLayout()
    teacher = Teacher(ck, motion, kin, layout)
    del ck
    mdp = MDP(kin, motion, layout.dim, proprio_only=args.pi_proprio_only, goal_robot_relative=args.goal_robot_relative)
    goal_dim = motion.goal_dim(args.goal_frames)
    student = policy_from_args(vars(args), mdp.obs_dim, goal_dim, J)
    mx.eval(student.parameters())
    col = Collector(args, teacher, student, mdp, motion, layout)
    replay = Replay(args.buffer, args.hist, mdp.obs_dim, goal_dim)
    learner = Learner(student, args.lr)
    avg = Average(student, args.pi_ema) if args.pi_ema > 0 else None
    fsq = bool(args.pi_fsq)
    cols = LOG_COLS + (CODE_COLS if fsq else ())
    n_par = sum(v.size for v in flat(student.trainable_parameters()).values())
    gb = sum(x.nbytes for x in replay.arrays()) / 2**30
    print(f"teacher {t_path} (iteration {t_info['iteration']}, {t_info['preset']}, {(t_info['wall_time'] or 0) / 60:.1f}"
          f" min; obs {teacher.mdp.obs_dim}, stride {teacher.stride}) | student {n_par / 1e6:.2f} M params (obs "
          f"{mdp.obs_dim}, stride {args.goal_stride}, {args.precision}) | {args.num_envs} worlds x {args.rollout_steps} "
          f"steps, replay {args.buffer} samples ({gb:.2f} GB), {args.updates} x {args.batch} updates", flush=True)  # fmt: skip
    rng = np.random.default_rng(args.seed + 2)

    log_f = open(os.path.join(args.log_dir, "train_log.csv"), "w")
    log_f.write(",".join(cols) + "\n")
    log_f.flush()
    sim_steps = 0
    win = {"st": [], "tab": [], "ms_c": 0.0, "ms_u": 0.0, "n": 0}
    t_start = t_log = time.time()
    for it in range(args.iterations):
        beta = beta_at(it, args.beta_iters)
        t0 = time.time()
        win["st"].append(col.collect(args.rollout_steps, beta, replay))
        sim_steps += args.rollout_steps * args.num_envs
        t1 = time.time()
        win["tab"].append(learner.run(replay, rng.integers(0, replay.size, (args.updates, args.batch))))
        if avg is not None:
            avg.update(student)
        t2 = time.time()
        win["ms_c"] += 1000 * (t1 - t0)
        win["ms_u"] += 1000 * (t2 - t1)
        win["n"] += 1
        if (it + 1) % args.log_every == 0:
            st = {k: sum(s[k] for s in win["st"]) for k in win["st"][0]}
            tab = np.concatenate(win["tab"])
            good = tab[tab[:, 2] == 0]
            nan = float("nan")
            div = lambda a, b: a / b if b > 0 else nan  # noqa: E731
            ips = win["n"] / max(time.time() - t_log, 1e-9)
            t_log = time.time()
            row = dict(iteration=it + 1, wall_h=(time.time() - t_start) / 3600, sim_steps=sim_steps, samples=replay.size,
                       loss=float(good[:, 0].mean()) if len(good) else nan,
                       grad_norm=float(good[:, 1].mean()) if len(good) else nan, nonfinite=int(tab[:, 2].sum()),
                       beta=float(beta), teacher_share=div(st["t_steps"], args.rollout_steps * args.num_envs * win["n"]),
                       student_eps=int(st["s_eps"]), student_fail=div(st["s_fail"], st["s_eps"]),
                       ep_len=div(st["s_len"], st["s_eps"]), ep_ret=div(st["s_ret"], st["s_eps"]),
                       teacher_eps=int(st["t_eps"]), teacher_fail=div(st["t_fail"], st["t_eps"]),
                       teacher_ret=div(st["t_ret"], st["t_eps"]), it_per_s=ips, ms_collect=win["ms_c"] / win["n"],
                       ms_update=win["ms_u"] / win["n"], gpu_peak_gb=mx.get_peak_memory() / 2**30)  # fmt: skip
            cs = ""
            if fsq:  # the live student's codes on this iteration's goals (train.py's --pi_fsq statistics)
                c = code_stats(np.array(student.codes(replay.newest_goals(args.rollout_steps * args.num_envs))))
                row.update({k: c[k] for k in CODE_COLS})
                cs = (f" | tok_ppl {c['tok_ppl']:.1f} tok_entropy_ratio {c['tok_entropy_ratio']:.3f} code_distinct "
                      f"{c['code_distinct']:.3f} extreme_frac {c['extreme_frac']:.3f} tok_ppl_min {c['tok_ppl_min']:.1f}"
                      f" levels_used {c['levels_used']:.2f}")  # fmt: skip
            log_f.write(",".join(_fmt(row[k]) for k in cols) + "\n")
            log_f.flush()
            print(f"it {it + 1} | {row['wall_h']:.3f} h | loss {row['loss']:.4f} gn {row['grad_norm']:.2f} | beta "
                  f"{beta:.2f} teacher share {row['teacher_share']:.2f} | student: fail {row['student_fail']:.3f} of "
                  f"{row['student_eps']} eps, ep_len {row['ep_len']:.1f} ep_ret {row['ep_ret']:.3f} | teacher: fail "
                  f"{row['teacher_fail']:.3f} ep_ret {row['teacher_ret']:.3f} | {ips:.2f} it/s (collect "
                  f"{row['ms_collect']:.0f} update {row['ms_update']:.0f} ms) | gpu peak {row['gpu_peak_gb']:.1f} GB"
                  + cs, flush=True)  # fmt: skip
            win = {"st": [], "tab": [], "ms_c": 0.0, "ms_u": 0.0, "n": 0}
        if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
            arrays = avg.p if avg is not None else flat(student.parameters())
            save_checkpoint(args, it + 1, time.time() - t_start, sim_steps, arrays, teacher, t_info)
    log_f.close()
    with open(done_path, "w") as f:
        f.write(f"{args.iterations}\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
