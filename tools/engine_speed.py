"""Physics throughput of the Hand 2 cube scene per engine, by LitchiCore's protocol (benchmarks/README.md, Apache-2.0
project; protocol only, no code): the same step, substeps and controls in every engine, one process per size, setup and
compilation reported apart from the steady state, median and spread of world-steps/s over repeats.

    python tools/engine_speed.py --engine mujoco --worlds 512        (one size; run it on an otherwise idle machine)

A repeat is 25 control steps (50 physics steps of 10 ms) of small finger motions around the grasp, always from the same
settled states, so the cube stays in the hand and the contact load is comparable. mujoco: mujoco.batch on every CPU;
superdex: one worker per CPU, one scene per world; warp: the captured GPU step alone; kamino: its captured GPU substep
plus the PD torque computed on the host, as the evaluation uses it.
"""

import argparse
import json
import os
import time

import numpy as np

from supermimic_mlx.dex import scene as S
from supermimic_mlx.dex.events import ReorientEvents, ReorientEventsCfg

STEPS, DECIMATION = 25, S.REORIENT_DECIMATION


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True, choices=("mujoco", "superdex", "warp", "kamino"))
    p.add_argument("--worlds", type=int, required=True)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--max_iter", type=int, default=100, help="superdex: Newton iterations")
    p.add_argument("--substeps", type=int, default=1, help="split every 10 ms physics step")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    N = a.worlds
    m = S.build_model(exact_com=True)
    m.opt.timestep /= a.substeps
    t0 = time.perf_counter()
    if a.engine == "mujoco":
        from mujoco.batch import Batch

        b = Batch(m, N, nthread=min(a.threads, N))
    elif a.engine == "superdex":
        from supermimic_mlx.dex.sdx import HandSdxBatch

        b = HandSdxBatch(m, N, nthread=min(a.threads, N), max_iter=a.max_iter)
    elif a.engine == "warp":
        from supermimic_mlx.dex.warp import HandWarpBatch

        b = HandWarpBatch(m, N)
    else:
        from supermimic_mlx.dex.kamino import HandKaminoBatch

        b = HandKaminoBatch(m, N)
    ev = ReorientEvents(m, b, N, np.random.default_rng(0), ReorientEventsCfg(max_common_steps=1), randomize=False)
    ev.reset(np.arange(N))
    b.forward()
    setup = time.perf_counter() - t0
    ctrl, q0 = b.bind("ctrl"), ev.default_joint_pos
    phase = np.random.default_rng(1).uniform(0, 2 * np.pi, (N, 20))
    U = [q0 + 0.1 * np.sin(2 * np.pi * t / STEPS + phase) for t in range(STEPS)]
    n = DECIMATION * a.substeps
    t0 = time.perf_counter()
    ctrl[:] = q0
    b.step(nstep=n)
    first = time.perf_counter() - t0
    for _ in range(24):
        b.step(nstep=n)
    state = np.array(b.bind("qpos")).copy(), np.array(b.bind("qvel")).copy()
    if a.engine == "warp":
        wp = b.wp
        UD = [wp.array(u.astype(np.float32), dtype=b.d.ctrl.dtype, device=b.d.ctrl.device) for u in U]

    def repeat():
        b.bind("qpos")[:], b.bind("qvel")[:] = state
        ctrl[:] = U[0]
        b.step(nstep=n)  # sends the state; not timed
        t = time.perf_counter()
        for k in range(STEPS):
            if a.engine == "warp":
                wp.copy(b.d.ctrl, UD[k])
                wp.capture_launch(b._graph[n])
            else:
                ctrl[:] = U[k]
                b.step(nstep=n)
        if a.engine == "warp":
            wp.synchronize()
        dt = time.perf_counter() - t
        if a.engine == "warp":  # the host copies are stale
            b._sent = {k: None for k in b._sent}
            b.arr["qpos"][:] = b.d.qpos.numpy()
        return N * STEPS * n / dt

    repeat()
    load = os.getloadavg()[0]
    R = np.array([repeat() for _ in range(a.repeats)])
    z = np.array(b.bind("qpos"))[:, -5]
    finite = bool(np.isfinite(np.array(b.bind("qpos"))).all())
    # host peak of the main process (not superdex's workers); GPU: the high-water mark of Warp's pool
    import resource

    host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    gpu = b.wp.get_mempool_used_mem_high("cuda:0") / 2**20 if hasattr(b, "wp") else None
    res = dict(engine=a.engine, worlds=N, max_iter=a.max_iter if a.engine == "superdex" else None, substeps=a.substeps, setup_s=round(setup, 2),
               first_step_s=round(first, 2), world_steps_per_s=round(float(np.median(R))), spread=[round(float(R.min())), round(float(R.max()))],
               us_per_world_step=round(1e6 / float(np.median(R)), 3), cube_in_hand=round(float((z > 0.45).mean()), 3), finite=finite, host_peak_mb=round(host), gpu_peak_mb=gpu and round(gpu), load_before=round(load, 1))  # fmt: skip
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")
    b.close() if hasattr(b, "close") else None


if __name__ == "__main__":
    main()
