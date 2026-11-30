"""Shared helpers for the DexGO tests: an ideal grid grasp library (no physics check) and writing one to disk as
grasps.save_library does."""

from pathlib import Path

import numpy as np

from supermimic_mlx import nprot
from supermimic_mlx.dex.dexgo import grasps as G
from supermimic_mlx.dex.dexgo import objects as O


def _axial_grid(p: O.ObjectParams, end: tuple[float, float], step: float) -> np.ndarray:
    """Grasp points every `step` from the centre whose distance from the nearer end lies in end (as grasps does)."""
    k = np.arange(-int(0.5 * p.length / step) - 1, int(0.5 * p.length / step) + 2)
    z = np.round(k * step, 6) + 0.0  # + 0.0: no -0.0
    to_end = 0.5 * p.length - np.abs(z)
    return z[(to_end >= end[0] - 1e-9) & (to_end <= end[1] + 1e-9)]


def grid_library(objects, families=("pinch_across", "envelop_wrap"), step=0.01, az_step=15.0) -> dict[int, list]:
    """{oid: grasps}: for each object and family, grasp points every `step` along the axis (centred, within the
    family's end range) at azimuths every az_step, with no tilt (grasps.object_rotation). The object sits where
    grasps.candidates() places it, slid along its own axis by the < 1 mm that makes its measured coordinates
    (grasp_coords) the grid values; those are stored as axial_meas / roll_meas. finger_q is the family's closed
    pre-shape and finger_cmd = finger_q + 0.05."""
    out = {}
    for p in objects:
        gs = []
        for fam in families:
            pre = G.PRESHAPES[fam]
            place = G._envelop_pose if pre.type == "envelop" else G._pinch_pose
            for axial in _axial_grid(p, pre.end, step):
                for az in np.arange(0.0, 360.0, az_step):
                    axial, az = float(axial), float(az)
                    R = G.object_rotation(pre, axial, az, np.zeros(3))
                    q = nprot.mat_to_quat(R)
                    pos = place(pre, p, axial, R)
                    meas, _ = G.grasp_coords(fam, np.concatenate([pos, q]))
                    pos = pos + (meas - axial) * R[:, 2]
                    gs.append(G.Grasp(p.oid, pre.type, fam, axial, az, np.concatenate([pos, q]), pre.closed.copy(),
                                      pre.closed + 0.05, axial, az))  # fmt: skip
        out[p.oid] = gs
    return out


def write_library(root, split: str, library: dict[int, list], objects=None) -> Path:
    """Write library as the split's directory root/split (grasps.save_library); objects default to the split's
    generated objects (objects.train_objects / test_objects), whose fingerprints load_library checks."""
    if objects is None:
        objects = O.train_objects() if split == "train" else O.test_objects()
    path = Path(root) / split
    G.save_library(path, [g for gs in library.values() for g in gs], [o for o in objects if o.split == split])
    return path
