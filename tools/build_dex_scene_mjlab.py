"""Reference scenes for the Wuji hand tasks from mjlab (setup-time only), like tools/build_scene_mjlab.py for the G1.

For each task the training env cfg is taken from Wuji's registered wuji-mjlab task (Apache-2.0) and, for comparison,
from Dex-Supermimic's factory (`make_env_cfg`, control_hz=50 as all released checkpoints store). Each cfg's scene is
built with num_envs=1 through mjlab's Scene and compiled as mjlab's Simulation does it (`Scene.spec.compile()`, then
`cfg.sim.mujoco.apply(model)`: the MujocoCfg options replace the robot MJCF's own <option>, which MjSpec.attach drops).
Where an env can be built, the result is checked field by field against `ManagerBasedRlEnv(...).sim.mj_model`.
The script only calls mjlab / wuji-mjlab / Dex-Supermimic APIs; it re-implements none of their logic.

Writes, per task (hand2-reorient, hand1-reorient, hand2-pen-spin), into data/dex/:
    <task>_scene_mjlab.npz      model arrays of Wuji's scene (the port's reference), names, opt_* and sim settings
    <task>_scene_mjlab_dex.npz  the same for Dex-Supermimic's scene
    <task>_scene_mjlab.xml      Wuji's compiled model as MJCF (mujoco.mj_saveLastXML), for inspection
    <task>_task_cfg.txt         every manager term (actions, commands, observations, events, rewards, terminations,
                                curriculum, metrics), scene and sim cfg, from both cfgs, and their diff
and prints every difference between the two compiled models.

Run with the Dex-Supermimic environment's python (Dex-Supermimic 2becb73 installed by `uv sync` in
data/third_party/dex-supermimic, plus wuji-mjlab 5fcc711 installed into it with `uv pip install --no-deps -e`, its
wuji-description submodule path a symlink to data/dex/wuji-description):
    data/third_party/dex-supermimic/.venv/bin/python tools/build_dex_scene_mjlab.py [--tasks hand2-reorient ...]
The pen-spin env check needs Wuji's motion clips (`--clips_root DIR` for Dex-Supermimic, and a copy, not a symlink, at
Wuji's tasks/pen_spin/data/rawdata/clips); without them it is skipped and only the compiled scenes are compared.
"""

import argparse
import copy
import dataclasses
import difflib
import enum
import functools
import inspect
import os
import re
import warnings

import mujoco
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "data", "dex")

TASKS = ("hand2-reorient", "hand1-reorient", "hand2-pen-spin")
# Wuji's registered task per Dex-Supermimic task. The released checkpoints run at 50 Hz; Wuji registers a 50 Hz recipe
# only for Hand 2 reorient (Hand 1 reorient: 20 Hz only; pen spin: 50 Hz by construction).
WUJI_TASK_ID = {"hand2-reorient": "WujiHand2_Reorient_50Hz", "hand1-reorient": "WujiHand_Reorient",
                "hand2-pen-spin": "WujiHand2_PenSpin"}
DEX_CONTROL_HZ = 50  # every released checkpoint's stored control_hz

# the G1 tool's fields (tools/build_scene_mjlab.py), then everything with these prefixes
G1_FIELDS = ("body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_inertia", "jnt_range", "jnt_axis",
             "dof_armature", "dof_damping", "dof_frictionloss", "geom_type", "geom_size", "geom_friction",
             "geom_contype", "geom_conaffinity", "geom_solref", "geom_solimp", "geom_condim", "geom_priority",
             "geom_margin", "geom_pos", "actuator_gainprm", "actuator_biasprm", "actuator_forcerange",
             "actuator_forcelimited", "actuator_ctrllimited", "actuator_trnid", "qpos0", "key_qpos")
PREFIXES = ("body_", "jnt_", "dof_", "geom_", "site_", "actuator_", "sensor_", "pair_", "exclude_", "eq_",
            "tendon_", "key_")
SKIP = ("body_bvhadr", "body_bvhnum", "geom_rgba", "geom_matid", "site_rgba", "site_matid")
EXTRA = ("qpos0", "qpos_spring", "mesh_vertnum", "mesh_facenum", "mesh_scale", "mesh_pos", "mesh_quat")
OPT_FIELDS = ("timestep", "integrator", "cone", "solver", "iterations", "ls_iterations", "tolerance",
              "ls_tolerance", "noslip_iterations", "noslip_tolerance", "ccd_iterations", "ccd_tolerance", "impratio",
              "jacobian", "disableflags", "enableflags", "gravity", "wind", "magnetic", "density", "viscosity",
              "o_margin", "o_solref", "o_solimp", "o_friction")
NAMED = {"body": "nbody", "jnt": "njnt", "geom": "ngeom", "site": "nsite", "actuator": "nu", "sensor": "nsensor",
         "mesh": "nmesh", "pair": "npair", "exclude": "nexclude", "key": "nkey"}
NAME_FN = {"body": "body", "jnt": "joint", "geom": "geom", "site": "site", "actuator": "actuator",
           "sensor": "sensor", "mesh": "mesh", "pair": "pair", "exclude": "exclude", "key": "key"}


def wuji_cfg(task):
    import wuji_mjlab.tasks  # noqa: F401  (registers Wuji's tasks)
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(WUJI_TASK_ID[task])
    cfg.scene.num_envs = 1
    return cfg


def dex_cfg(task, control_hz=DEX_CONTROL_HZ):
    from dex_supermimic.tasks.dex_reorient.config.task import make_env_cfg

    return make_env_cfg(1, control_hz, play=False, task=task)


def compile_like_simulation(cfg):
    """mjlab's Simulation spec path: compile the Scene's spec, then apply the cfg's MujocoCfg."""
    from mjlab.scene import Scene

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scene = Scene(cfg.scene, device="cpu")
    if scene.collect_variant_info():
        raise RuntimeError("mesh variants: mjlab builds this scene with build_variant_model, not handled here")
    m = scene.spec.compile()
    cfg.sim.mujoco.apply(m)
    return scene, m


def names(m, kind):
    fn = getattr(m, NAME_FN[kind])
    return [fn(i).name for i in range(getattr(m, NAMED[kind]))]


def model_arrays(m):
    out = {f: np.array(getattr(m, f)) for f in G1_FIELDS}
    for f in dir(m):
        if f.startswith(PREFIXES) and f not in SKIP and isinstance(getattr(m, f), np.ndarray):
            out[f] = np.array(getattr(m, f))
    for f in EXTRA:
        out[f] = np.array(getattr(m, f))
    for f in OPT_FIELDS:
        out["opt_" + f] = np.array(getattr(m.opt, f))
    # the G1 tool's packed opt, for code shared with tests/test_scene.py
    out["opt"] = np.array([m.opt.timestep, m.opt.integrator, m.opt.cone, m.opt.solver, m.opt.iterations])
    for kind in NAMED:
        out[kind + "_names"] = np.array(names(m, kind))
    out["names"] = out["body_names"]  # the G1 tool's key
    for n in ("nq", "nv", "nu", "na", "nbody", "njnt", "ngeom", "nsite", "nsensor", "nsensordata", "npair",
              "nexclude", "nmesh", "nkey", "neq", "ntendon"):
        out["size_" + n] = np.array(getattr(m, n))
    return out


def sim_settings(cfg):
    s, dt = cfg.sim, cfg.sim.mujoco.timestep
    out = {"sim_nconmax": -1 if s.nconmax is None else s.nconmax, "sim_njmax": -1 if s.njmax is None else s.njmax,
           "sim_contact_sensor_maxmatch": s.contact_sensor_maxmatch, "sim_broadphase": str(s.broadphase),
           "decimation": cfg.decimation, "physics_dt": dt, "step_dt": dt * cfg.decimation,
           "control_hz": 1.0 / (dt * cfg.decimation), "episode_length_s": cfg.episode_length_s}
    return {k: np.array(v) for k, v in out.items()}


def env_check(cfg, m, clips_root=None):
    """Build the mjlab env (num_envs=1, CPU) and compare its host model to ours, field by field.

    Pen spin's command manager loads motion clips: Dex-Supermimic takes `clips_root`; Wuji reads them from its package
    (tasks/pen_spin/data/rawdata/clips) and leaves the training recipe_path to its CLI, so the check uses Wuji's
    03_continuous_multi_axis recipe (the one Dex-Supermimic trains on). Neither changes the compiled model.
    """
    from mjlab.envs import ManagerBasedRlEnv

    cfg = copy.deepcopy(cfg)
    motion = cfg.commands.get("motion")
    if motion is not None:
        if not motion.recipe_path:
            import wuji_mjlab.tasks.pen_spin as pen

            motion.recipe_path = os.path.join(os.path.dirname(pen.__file__), "data", "recipe",
                                              "03_continuous_multi_axis.json")
        if hasattr(motion, "clips_root") and clips_root:
            motion.clips_root = os.path.abspath(clips_root)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        a, b = model_arrays(m), model_arrays(env.sim.mj_model)
        bad = [k for k in a if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])]
        return "identical to ManagerBasedRlEnv.sim.mj_model" if not bad else f"DIFFERS from env.sim.mj_model: {bad}"
    finally:
        env.close()


def save_xml(scene, m, path, roots):
    """mj_saveLastXML needs a model loaded from XML: load the scene spec's XML with its assets, then save ours."""
    from mjlab.utils.xml import fix_spec_xml, strip_buffer_textures

    spec = scene.spec.copy()
    strip_buffer_textures(spec)
    xml = fix_spec_xml(spec.to_xml())
    assets = {}
    for ref in sorted(set(re.findall(r'\bfile[a-z]*="([^"]+)"', xml))):
        hit = next((v for k, v in spec.assets.items() if k == ref or k.replace("\\", "/").endswith("/" + ref)),
                   None)
        for r in roots if hit is None else ():
            for dirpath, _, files in os.walk(r, followlinks=True):
                cand = os.path.join(dirpath, os.path.basename(ref))
                if os.path.basename(ref) in files and cand.replace("\\", "/").endswith("/" + ref):
                    with open(cand, "rb") as f:
                        hit = f.read()
                    break
            if hit is not None:
                break
        if hit is None:
            raise FileNotFoundError(ref)
        assets[ref] = hit
    loaded = mujoco.MjModel.from_xml_string(xml, assets)
    if (loaded.nbody, loaded.ngeom, loaded.nsensor, loaded.nu) != (m.nbody, m.ngeom, m.nsensor, m.nu):
        raise RuntimeError("XML round trip changed the model sizes")
    mujoco.mj_saveLastXML(path, m)


# ---- cfg dump --------------------------------------------------------------------------------------------------------

def fmt(x, ind=0):
    pad, nxt = "  " * ind, "  " * (ind + 1)
    if isinstance(x, functools.partial):
        args = [fmt(a, ind + 1) for a in x.args] + [f"{k}={fmt(v, ind + 1)}" for k, v in x.keywords.items()]
        return f"partial({fmt(x.func, ind + 1)}{''.join(', ' + a for a in args)})"
    if inspect.isfunction(x) or inspect.ismethod(x) or inspect.isclass(x) or inspect.isbuiltin(x):
        return f"{getattr(x, '__module__', '?')}:{getattr(x, '__qualname__', repr(x))}"
    if isinstance(x, enum.Enum):
        return f"{type(x).__name__}.{x.name}"
    if dataclasses.is_dataclass(x):
        fields = [f"{nxt}{f.name}={fmt(getattr(x, f.name), ind + 1)}" for f in dataclasses.fields(x)]
        return f"{type(x).__name__}(\n" + ",\n".join(fields) + f"\n{pad})" if fields else f"{type(x).__name__}()"
    if isinstance(x, dict):
        if not x:
            return "{}"
        return "{\n" + ",\n".join(f"{nxt}{k!r}: {fmt(v, ind + 1)}" for k, v in x.items()) + f"\n{pad}}}"
    if isinstance(x, (list, tuple)):
        if not x:
            return "()" if isinstance(x, tuple) else "[]"
        items = [fmt(v, ind + 1) for v in x]
        o, c = ("(", ")") if isinstance(x, tuple) else ("[", "]")
        if all("\n" not in s for s in items) and sum(map(len, items)) < 100:
            return o + ", ".join(items) + ("," if isinstance(x, tuple) and len(x) == 1 else "") + c
        return o + "\n" + ",\n".join(nxt + s for s in items) + f"\n{pad}" + c
    if isinstance(x, np.ndarray):
        return f"array({x.tolist()!r})"
    if callable(x):
        return f"<{type(x).__module__}:{type(x).__qualname__} instance>"
    return repr(x)


def dump_cfg(cfg):
    top = {k: getattr(cfg, k) for k in ("decimation", "episode_length_s", "seed", "is_finite_horizon",
                                        "scale_rewards", "auto_reset") if hasattr(cfg, k)}
    scene = cfg.scene
    parts = ["## top level\n" + fmt(top), "## sim\n" + fmt(cfg.sim),
             "## scene\n" + fmt({k: getattr(scene, k) for k in ("num_envs", "env_spacing", "extent", "terrain",
                                                                "spec_fn")}),
             "## scene.sensors\n" + fmt(scene.sensors)]
    for name, ent in scene.entities.items():
        parts.append(f"## scene.entities[{name!r}]\n" + fmt(ent))
    for mgr in ("actions", "commands", "observations", "events", "rewards", "terminations", "curriculum", "metrics"):
        terms = getattr(cfg, mgr, None)
        if terms is None:
            continue
        parts.append(f"## {mgr}")
        for k, v in terms.items():
            parts.append(f"### {mgr}[{k!r}]\n" + fmt(v))
    return "\n".join(parts) + "\n"


def normalize(text):
    """Strip package paths so the two dumps diff on content, not on where each package keeps the same code."""
    text = re.sub(r"\b(wuji_mjlab|dex_supermimic)(\.[A-Za-z_0-9]+)*:", "", text)
    return re.sub(r"<(wuji_mjlab|dex_supermimic)(\.[A-Za-z_0-9]+)*:", "<", text)


# ---- comparison ------------------------------------------------------------------------------------------------------

def kind_of(field):
    return next((k for k in NAMED if field.startswith(k + "_")), None)


def compare(a, b):
    """Every difference between two model_arrays() dicts; rows of per-object fields are aligned by name."""
    diffs = []
    for kind in NAMED:
        na, nb = a[kind + "_names"].tolist(), b[kind + "_names"].tolist()
        if na != nb:
            only_a, only_b = [n for n in na if n not in nb], [n for n in nb if n not in na]
            diffs.append(f"{kind}: {len(na)} vs {len(nb)}; only Wuji {only_a}; only Dex {only_b}"
                         + ("; same names, different order" if not only_a and not only_b else ""))
    for f in sorted(set(a) | set(b)):
        if f.endswith("_names") or f == "names" or f.startswith(("size_", "dex_")):
            continue
        if f not in a or f not in b:
            diffs.append(f"{f}: only in {'Wuji' if f in a else 'Dex'}")
            continue
        x, y, k = a[f], b[f], kind_of(f)
        per_object = k and x.ndim >= 1 and x.shape[0] == len(a[k + "_names"])
        if per_object and x.shape[0] != y.shape[0]:
            na, nb = a[k + "_names"].tolist(), b[k + "_names"].tolist()
            bad = [n for n in na if n in nb and not np.array_equal(x[na.index(n)], y[nb.index(n)])]
            if bad:
                diffs.append(f"{f}: differs on {len(bad)} common {k}s, e.g. " + "; ".join(
                    f"{n}: {x[na.index(n)].tolist()} vs {y[nb.index(n)].tolist()}" for n in bad[:4]))
            continue
        if x.shape != y.shape:
            diffs.append(f"{f}: shape {x.shape} vs {y.shape}")
        elif not np.array_equal(x, y):
            if per_object:
                rows, nm = [i for i in range(x.shape[0]) if not np.array_equal(x[i], y[i])], a[k + "_names"]
                diffs.append(f"{f}: {len(rows)} {k}s differ, e.g. " + "; ".join(
                    f"{nm[i]}: {x[i].tolist()} vs {y[i].tolist()}" for i in rows[:4]))
            else:
                diffs.append(f"{f}: {x.tolist() if x.size < 20 else x.shape} vs "
                             f"{y.tolist() if y.size < 20 else y.shape}")
    return diffs


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument("--no-env-check", action="store_true", help="skip building ManagerBasedRlEnv for the field check")
    p.add_argument("--clips_root", default=None, help="pen-spin motion clips, for the pen env check (optional)")
    args = p.parse_args()
    import dex_supermimic
    import wuji_mjlab

    roots = [os.path.dirname(wuji_mjlab.__file__), os.path.dirname(dex_supermimic.__file__)]
    os.makedirs(OUT, exist_ok=True)
    for task in args.tasks:
        print(f"==== {task} (Wuji {WUJI_TASK_ID[task]} vs Dex-Supermimic make_env_cfg(control_hz={DEX_CONTROL_HZ}))")
        built = {}
        for side, make in (("wuji", wuji_cfg), ("dex", dex_cfg)):
            cfg = make(task)
            scene, m = compile_like_simulation(cfg)
            arrays = {**model_arrays(m), **sim_settings(cfg)}
            if side == "dex" and task != "hand2-pen-spin":  # Dex-Supermimic's other reorient rate (pen spin: 50 only)
                arrays["dex_decimation_20hz"] = np.array(dex_cfg(task, 20).decimation)
            check = "not run"
            if not args.no_env_check:
                try:
                    check = env_check(cfg, m, args.clips_root)
                except (FileNotFoundError, ValueError) as e:  # pen spin's command manager needs the motion clips
                    check = f"env not built ({type(e).__name__}: {str(e).splitlines()[0][:160]})"
            built[side] = (cfg, scene, m, arrays)
            path = os.path.join(OUT, f"{task}_scene_mjlab{'' if side == 'wuji' else '_dex'}.npz")
            np.savez(path, **arrays)
            print(f"  {side}: saved {os.path.relpath(path, ROOT)} ({len(arrays)} arrays); nbody {m.nbody} "
                  f"njnt {m.njnt} ngeom {m.ngeom} nu {m.nu} nsensor {m.nsensor} nsite {m.nsite} npair {m.npair} "
                  f"nexclude {m.nexclude}; timestep {m.opt.timestep} x decimation {cfg.decimation} = "
                  f"{1 / (m.opt.timestep * cfg.decimation):g} Hz; env check: {check}")
        _, scene, m, _ = built["wuji"]
        xml = os.path.join(OUT, f"{task}_scene_mjlab.xml")
        save_xml(scene, m, xml, roots)
        print(f"  wuji: saved {os.path.relpath(xml, ROOT)}")
        wuji_txt, dex_txt = dump_cfg(built["wuji"][0]), dump_cfg(built["dex"][0])
        diff = list(difflib.unified_diff(normalize(wuji_txt).splitlines(), normalize(dex_txt).splitlines(),
                                         "wuji", "dex", n=3, lineterm=""))
        txt = os.path.join(OUT, f"{task}_task_cfg.txt")
        with open(txt, "w") as f:
            f.write(f"# {task}: Wuji task {WUJI_TASK_ID[task]} and Dex-Supermimic make_env_cfg(num_envs=1, "
                    f"control_hz={DEX_CONTROL_HZ}, play=False)\n\n# ===== Wuji =====\n{wuji_txt}\n"
                    f"# ===== Dex-Supermimic =====\n{dex_txt}\n"
                    "# ===== diff (Wuji -> Dex-Supermimic, package paths stripped) =====\n" + "\n".join(diff) + "\n")
        print(f"  saved {os.path.relpath(txt, ROOT)} (cfg diff: {sum(1 for d in diff if d[:1] in '+-')} lines)")
        diffs = compare(built["wuji"][3], built["dex"][3])
        print(f"  compiled-model differences, Wuji vs Dex-Supermimic ({len(diffs)}):")
        for d in diffs:
            print("   - " + d)


if __name__ == "__main__":
    main()
