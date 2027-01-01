"""Policy-free pinch test across physics engines (docs/engine_ab.md): two fingertips squeeze the task's cube with a
known force N while it is pulled along the contact plane with rho * 2 mu N. Rigid Coulomb friction holds it still for
rho < 1 and lets it go for rho > 1, so the creep below 1 and the load at which it slips measure an engine's grasp.

    python tools/engine_grasp.py --engine mujoco | superdex | warp | newton-kamino | newton-xpbd | newton-mujoco
"""

import argparse
import json

import numpy as np

MU, N_FORCE, HALF, MASS, R = 0.7, 2.0, 0.027, 0.12, 0.0085  # the task's cube and hand friction, a fingertip's radius
RHO = (0.25, 0.5, 0.75, 0.9, 1.1, 1.5)
SQUEEZE, PULL = 0.5, 1.5  # seconds


def xml(dt, cone="pyramidal", impratio=1.0, noslip=0, iters=10, soft=(0.02, 1.5), n=1):
    pad = (f'<geom type="capsule" size="{R} 0.012" euler="90 0 0" friction="{MU} 0.005 0.0001" priority="1" '
           f'solref="{soft[0]} {soft[1]}" mass="0.02"/>')  # fmt: skip
    return f"""<mujoco><option timestep="{dt}" gravity="0 0 0" cone="{cone}" impratio="{impratio}" noslip_iterations="{noslip}"
 iterations="{iters}" ls_iterations="20" integrator="implicitfast"/>
<worldbody>
<body name="left" pos="{-HALF - R - 0.0005} 0 0"><joint name="l" type="slide" axis="1 0 0" armature="0.02" damping="2"/>{pad}</body>
<body name="right" pos="{HALF + R + 0.0005} 0 0"><joint name="r" type="slide" axis="-1 0 0" armature="0.02" damping="2"/>{pad}</body>
<body name="cube"><freejoint/><geom name="cube" type="box" size="{HALF} {HALF} {HALF}" mass="{MASS}" friction="0.3 0.005 0.0001"
 solref="0.015 1" solimp="0.85 0.85 0.001"/></body>
</worldbody>
<actuator><motor joint="l"/><motor joint="r"/></actuator></mujoco>"""  # fmt: skip


def report(name, dt, z, vz, **kw):
    """z, vz: (steps, worlds) displacement and speed of the cube along the pull from the end of the squeeze on."""
    k = len(z) // 2
    creep = (z[-1] - z[k]) / ((len(z) - 1 - k) * dt)
    print(json.dumps(dict(engine=name, dt=dt, **kw, creep_mm_per_s={r: round(1e3 * float(c), 3) for r, c in zip(RHO, creep)},
                          moved_mm={r: round(1e3 * float(v), 3) for r, v in zip(RHO, z[-1])})), flush=True)  # fmt: skip


def run_mujoco(dt, **kw):
    import mujoco

    m = mujoco.MjModel.from_xml_string(xml(dt, **kw))
    Z, V = [], []
    for rho in RHO:
        d = mujoco.MjData(m)
        z, v = [], []
        for t in range(int((SQUEEZE + PULL) / dt)):
            d.ctrl[:] = N_FORCE
            pull = t * dt >= SQUEEZE
            d.xfrc_applied[3, 2] = -rho * 2 * MU * N_FORCE if pull else 0.0
            if pull and not z:
                z0 = d.qpos[4]
            mujoco.mj_step(m, d)
            if pull:
                z.append(z0 - d.qpos[4]), v.append(-d.qvel[4])
        Z.append(z), V.append(v)
    report("mujoco", dt, np.array(Z).T, np.array(V).T, **kw)


def run_warp(dt, **kw):
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.quiet = True
    mj = mujoco.MjModel.from_xml_string(xml(dt, **kw))
    m, n = mjw.put_model(mj), len(RHO)
    d = mjw.put_data(mj, mujoco.MjData(mj), nworld=n, nconmax=32, njmax=128)
    d.ctrl.assign(np.full((n, 2), N_FORCE, np.float32))
    z = []
    for t in range(int((SQUEEZE + PULL) / dt)):
        if t == int(SQUEEZE / dt):
            f = np.zeros((n, mj.nbody, 6), np.float32)
            f[:, 3, 2] = -np.array(RHO) * 2 * MU * N_FORCE
            d.xfrc_applied.assign(f)
            z0 = d.qpos.numpy()[:, 4]
        mjw.step(m, d)
        if t >= int(SQUEEZE / dt):
            z.append(z0 - d.qpos.numpy()[:, 4])
    report("warp", dt, np.array(z), None, **kw)


def run_superdex(dt, contact="default", max_iter=100):
    import mujoco
    import superdex.physics as sdp

    from supermimic_mlx.dex.sdx import CONTACT, set_iterations, surface

    if not sdp.is_initialized():
        sdp.initialize(num_worker_threads=0)
    m = mujoco.MjModel.from_xml_string(xml(dt))
    shapes = [sdp.create_tri_mesh_shape(s.vertices.astype(np.float32).ravel(), s.faces.astype(np.int32).ravel())
              for s in (surface(m, g, m.geom_size[g], 0.004) for g in range(3))]  # fmt: skip
    Z, peak = [], []
    cp = sdp.ContactParams(coulomb_friction_coefficient=MU, **CONTACT[contact])
    for rho in RHO:
        sc = sdp.create_scene(f"g{rho}")
        sc.set_gravity([0, 0, 0])
        set_iterations(sc, max_iter)
        pads = []
        for i, sgn in ((0, 1.0), (1, -1.0)):
            I = float(m.body_inertia[i + 1].max())
            L = [sdp.ArticulatedLinkParams(name="base", parent_link=-1, mass=1.0, center_of_mass=sdp.Real3(0, 0, 0), moment_of_inertia=sdp.Real6(1, 0, 0, 1, 0, 1)),
                 sdp.ArticulatedLinkParams(name="pad", parent_link=0, mass=0.02, center_of_mass=sdp.Real3(0, 0, 0), moment_of_inertia=sdp.Real6(I, 0, 0, I, 0, I),
                                           shape=shapes[i], contact=cp, collider_type=sdp.ColliderType.SDF)]  # fmt: skip
            J = [sdp.ArticulatedJointParams(name="fix", type=sdp.ArticulatedJointType.HARD, parent_link_from_joint=sdp.TransformRT(sdp.Real3(*map(float, m.body_pos[i + 1])))),
                 sdp.ArticulatedJointParams(name="slide", type=sdp.ArticulatedJointType.PRISMATIC, axis=sdp.Real3(sgn, 0, 0), inertia=0.02)]  # fmt: skip
            a = sc.create_articulated_actor(name=f"p{i}", links=L, joints=J)
            pc = sdp.PoseControllerParams(2)
            jt = pc.joint_tracking
            jt[1] = sdp.PoseTrackingParams(stiffness=0.0, damping=2.0)
            pc.joint_tracking = jt
            a.add_articulated_pose_controller(pc)
            a.set_articulated_target_velocity(np.zeros(1, np.float32))
            a.set_external_forces_on_dofs([0], [N_FORCE])
            pads.append(a)
        I = float(m.body_inertia[3, 0])
        c = sc.create_rigid_actor(name="c", shape=shapes[2], collider_type=sdp.ColliderType.BOX, mass=MASS, contact=cp,
                                  center_of_mass=sdp.Real3(0, 0, 0), moment_of_inertia=sdp.Real6(I, 0, 0, I, 0, I))  # fmt: skip
        c.register_query(sdp.QueryType.CONTACT_POINTS)
        z, ratio = [], []
        for t in range(int((SQUEEZE + PULL) / dt)):
            if t == int(SQUEEZE / dt):
                z0 = list(c.get_root_transform().translation)[2]
                c.set_external_forces_on_dofs([2], [-rho * 2 * MU * N_FORCE])
            sc.step(dt)
            if t >= int(SQUEEZE / dt):
                z.append(z0 - list(c.get_root_transform().translation)[2])
                if t % 10 == 0:
                    fn = ft = 0.0
                    for q in c.get_contact_points_world():
                        n, f = np.array(list(q.normal)), np.array(list(q.force))
                        fn += abs(n @ f)
                        ft += np.linalg.norm(f - n * (n @ f))
                    ratio.append(ft / max(fn, 1e-9))
        Z.append(z), peak.append(round(max(ratio), 3))
    report("superdex", dt, np.array(Z).T, None, contact=contact, max_iter=max_iter, peak_friction_over_normal=peak)


def run_newton(solver, dt, **kw):
    import newton
    import warp as wp

    wp.config.quiet = True
    one = newton.ModelBuilder()
    if solver == "mujoco":
        newton.solvers.SolverMuJoCo.register_custom_attributes(one)
    one.add_mjcf(xml(dt))
    for s in range(len(one.shape_material_mu)):  # Newton has no friction priority: its pair rule on equal values
        one.shape_material_mu[s] = MU
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for _ in RHO:
        b.add_world(one)
    model = b.finalize()
    model.gravity.assign(np.zeros_like(model.gravity.numpy()))  # add_mjcf's options turn it back on
    n = len(RHO)
    S = {"kamino": lambda: newton.solvers.SolverKamino(model, **kw), "xpbd": lambda: newton.solvers.SolverXPBD(model, **kw),
         "mujoco": lambda: newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False, **kw)}[solver]()  # fmt: skip
    s0, s1, ctl = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    names = [x.split("/")[-1] for x in model.body_label]
    cube = np.array([i for i, x in enumerate(names) if x == "cube"])
    f = np.zeros((model.joint_dof_count,), np.float32).reshape(n, -1)
    f[:, :2] = N_FORCE
    ctl.joint_f.assign(f.ravel())
    z = []
    for t in range(int((SQUEEZE + PULL) / dt)):
        s0.clear_forces()
        if t >= int(SQUEEZE / dt):
            w = np.zeros((model.body_count, 6), np.float32)
            w[cube, 2] = -np.array(RHO) * 2 * MU * N_FORCE
            s0.body_f.assign(w)
            if not z:
                z0 = s0.body_q.numpy()[cube, 2]
        pipe.collide(s0, contacts)
        S.step(s0, s1, ctl, contacts, dt)
        s0, s1 = s1, s0
        if t >= int(SQUEEZE / dt):
            z.append(z0 - s0.body_q.numpy()[cube, 2])
    report(f"newton-{solver}", dt, np.array(z), None, **{k: str(v) for k, v in kw.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True)
    a = p.parse_args()
    if a.engine in ("mujoco", "warp"):
        f = run_mujoco if a.engine == "mujoco" else run_warp
        for dt in (0.01, 0.002):
            f(dt)  # the reorient task's options
            f(dt, cone="elliptic")
            f(dt, cone="elliptic", impratio=10.0)  # DexGO's
            f(dt, cone="elliptic", impratio=10.0, noslip=5)
            f(dt, cone="elliptic", impratio=100.0, iters=50)
    elif a.engine == "superdex":
        for dt in (0.01, 0.002):
            for c in ("default", "tight", "stiff"):
                for it in (4, 100):
                    run_superdex(dt, c, it)
    else:
        for dt in (0.01, 0.002):
            run_newton(a.engine.split("-")[1], dt)
