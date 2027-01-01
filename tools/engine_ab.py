"""The same hand policy on the same episodes in different physics engines (docs/engine_ab.md).

    python tools/engine_ab.py --ckpt logs/<run>/ckpt_002200 --engine mujoco --out ab.jsonl
    python tools/engine_ab.py --ckpt ... --engine superdex --contact default      (needs --extra superdex)
    python tools/engine_ab.py --ckpt ... --engine warp                            (needs mujoco-warp)
    python tools/engine_ab.py --ckpt ... --engine kamino                          (needs newton; no --randomize, no contact forces)

Initial states, goals and (with --randomize) the domain randomization and pushes come from the same seed in every
engine; after a world's first drop its episodes differ, so the first episodes are also reported on their own. Rates
carry a 95 % bootstrap interval over the worlds. Contact force and slip are read every --contact_every control steps.
"""

import argparse
import json
import time

import mlx.core as mx
import mujoco
import numpy as np

from supermimic_mlx.dex import scene as S
from supermimic_mlx.dex.mdp import angle
from supermimic_mlx.dex.networks import load_actor_checkpoint
from supermimic_mlx.dex.sdx import FIELDS
from supermimic_mlx.dex.sim import DexEnv


class ContactProbe:
    """Normal force and sliding speed of every hand geom on the cube, from the states of a MuJoCo-family engine."""

    def __init__(self, env):
        self.m, self.env = env.model.__copy__(), env
        self.d = mujoco.MjData(self.m)
        self.cube = next(b for b in range(self.m.nbody) if self.m.body(b).name.startswith("object/"))
        self.fields = {k: env.batch.expanded(k) for k in (*FIELDS, "geom_solref", "geom_solimp") if env.batch.expanded(k) is not None}

    def __call__(self):
        m, d, e, N = self.m, self.d, self.env, self.env.N
        force, slip, f6, v6 = np.zeros((N, m.ngeom)), np.zeros((N, m.ngeom)), np.zeros(6), np.zeros(6)
        for i in range(N):
            for k, v in self.fields.items():
                getattr(m, k)[:] = v[i]
            d.qpos[:], d.qvel[:], d.ctrl[:] = e.qpos[i], e.qvel[i], e.ctrl[i]
            d.mocap_pos[:], d.mocap_quat[:] = e.mocap_pos[i], e.mocap_quat[i]
            mujoco.mj_forward(m, d)
            for c in range(d.ncon):
                con = d.contact[c]
                b = m.geom_bodyid[con.geom]
                if self.cube not in b or con.efc_address < 0 or b.min() < 2:
                    continue
                g = int(con.geom[0] if b[1] == self.cube else con.geom[1])
                mujoco.mj_contactForce(m, d, c, f6)
                vel = []
                for body in b:
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, body, v6, 0)
                    vel.append(v6[3:] + np.cross(v6[:3], con.pos - d.xpos[body]))
                n = con.frame[:3]
                dv = vel[0] - vel[1]
                force[i, g] += f6[0]
                slip[i, g] += f6[0] * np.linalg.norm(dv - n * (n @ dv))
        slip[force > 0] /= force[force > 0]
        return force, slip


def boot(num, den, rng, n=2000):
    """Ratio of sums over the worlds with its 95 % bootstrap interval."""
    ix = rng.integers(0, len(num), (n, len(num)))
    r = num[ix].sum(1) / np.maximum(den[ix].sum(1), 1e-9)
    return [round(float(num.sum() / max(den.sum(), 1e-9)), 4), *(round(float(x), 4) for x in np.quantile(r, (0.025, 0.975)))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--engine", default="mujoco", choices=("mujoco", "warp", "superdex", "kamino"))
    p.add_argument("--contact", default="default", help="superdex: contact setting (supermimic_mlx.dex.sdx.CONTACT)")
    p.add_argument("--max_iter", type=int, default=100, help="superdex: Newton iterations (SuperDex's default, 4, does not converge)")
    p.add_argument("--elliptic", type=float, default=None, help="MuJoCo engines: elliptic cone with this impratio (task: pyramidal, 1)")
    p.add_argument("--substeps", type=int, default=1, help="split every 10 ms physics step")
    p.add_argument("--timeconst", type=float, default=None, help="MuJoCo engines: solref time constant of every contact [s] (task: 0.02; needs >= 2 steps)")
    p.add_argument("--condim", type=int, default=None, help="MuJoCo engines: 4 adds torsional friction (the task's coefficient, 5 mm)")
    p.add_argument("--noslip", type=int, default=0, help="MuJoCo engines: noslip iterations")
    p.add_argument("--randomize", action="store_true", help="the task's domain randomization and pushes at full level")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--contact_every", type=int, default=25)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    t0 = time.time()
    opt = S.REORIENT_OPTIONS if a.elliptic is None else S.MujocoOptions(timestep=0.01, iterations=10, ls_iterations=20,
                                                                        cone="elliptic", impratio=a.elliptic)  # fmt: skip
    kw = dict(contact=a.contact, max_iter=a.max_iter) if a.engine == "superdex" else {}
    # exact_com, stale_push: rigid-body physics and a push every engine can apply alike

    def edit(m):
        if a.timeconst:
            m.geom_solref[:, 0] = a.timeconst
        if a.condim:
            m.geom_condim[:] = a.condim
        m.opt.noslip_iterations = a.noslip

    env = DexEnv(a.envs, seed=a.seed, randomize=a.randomize, nthread=a.threads, exact_com=True, stale_push=False, options=opt,
                 engine=a.engine, engine_args=kw, substeps=a.substeps, edit=edit)  # fmt: skip
    env.events.curriculum.set_levels(success=1.0, adaptive=1.0, apply=True)
    env.step_counter = 20064
    actor, task, N = load_actor_checkpoint(a.ckpt), env.task, a.envs
    act = mx.compile(lambda h: actor(task.flatten_history(h)))
    probe = None if a.engine in ("superdex", "kamino") else ContactProbe(env)
    tips = [g for g in range(env.model.ngeom) if env.model.geom_contype[g]
            and ("link4" in env.model.geom(g).name or "tip_sensor" in env.model.geom(g).name)]  # fmt: skip
    goals, drops, invalid = np.zeros(N), np.zeros(N), 0
    first_len, first_goals, first_drop = np.full(N, a.steps), np.zeros(N), np.zeros(N, bool)
    in_first = np.ones(N, bool)
    ang, F, Ft, V, nt = [], [], [], [], []
    for t in range(a.steps):
        count0 = np.array(env.mem["count"])
        goal = env.mem["goal"]
        measure = t % a.contact_every == a.contact_every - 1
        if a.engine == "superdex":
            env.batch.track_contacts = measure
        done_before = env.step_counter
        rec, info = env.step(act(env.obs_history()))
        assert env.step_counter == done_before + 1
        ang.append(np.array(angle(mx.array(rec["x1"][:, 43:52].reshape(-1, 3, 3)), goal)))
        done = rec["done"]
        invalid += int((~rec["valid"]).sum())
        gain = np.where(done, 0, np.array(env.mem["count"]) - count0)
        if "episode_goals" in info:
            gain[done] = info["episode_goals"] - count0[done]
        goals += gain
        first_goals += gain * in_first
        dropped = done & rec["terminated"]
        drops += dropped
        end = in_first & done
        first_len[end], first_drop[end] = t + 1, dropped[end]
        in_first &= ~done
        if measure and a.engine != "kamino":  # worlds that were not just reset
            f, v = (env.batch.arr["contact_force"], env.batch.arr["contact_slip"]) if a.engine == "superdex" else probe()
            ok = ~done
            f, v = f[ok], v[ok]
            F.append(f.sum(-1)), Ft.append(f[:, tips].sum(-1)), nt.append((f[:, tips] > 0.01).sum(-1))
            V.append((f * v).sum(-1) / np.maximum(f.sum(-1), 1e-9))
    rng = np.random.default_rng(0)
    minutes = np.full(N, a.steps * task.dt / 60)
    A = np.concatenate(ang)
    q = lambda x: x and [round(float(v), 4) for v in np.quantile(np.concatenate(x), (0.5, 0.95))]  # noqa: E731
    T20 = int(20 / task.dt)
    res = dict(ckpt=a.ckpt, engine=a.engine, contact=a.contact if a.engine == "superdex" else None,
               max_iter=a.max_iter if a.engine == "superdex" else None, elliptic=a.elliptic,
               substeps=a.substeps, timeconst=a.timeconst, condim=a.condim, noslip=a.noslip,
               randomize=a.randomize, envs=N, steps=a.steps, seed=a.seed, goals_per_min=boot(goals, minutes, rng),
               drops_per_min=boot(drops, minutes, rng), drops_per_goal=boot(drops, goals, rng),
               first_drop_20s=boot((first_drop & (first_len <= T20)).astype(float), np.ones(N), rng),
               first_goals=round(float(first_goals.mean()), 2), angle_mean=round(float(A.mean()), 4),
               hand_force_N=q(F), tip_force_N=q(Ft), tips_in_contact=nt and round(float(np.concatenate(nt).mean()), 2), slip_mps=q(V),
               invalid=invalid, overflow=bool(getattr(env.batch, "overflow", False)), seconds=round(time.time() - t0, 1))  # fmt: skip
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")
    env.batch.close() if hasattr(env.batch, "close") else None


if __name__ == "__main__":
    main()
