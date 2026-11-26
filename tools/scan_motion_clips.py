"""Scan G1 retarget CSVs (30 fps: root pos 3, root quat xyzw 4, 29 joints) for convulsion-like content: high-frequency
joint oscillation, velocity spikes, one-frame jumps, root quaternion flips, NaNs.

  python tools/scan_motion_clips.py data/lafan1_g1
"""
import glob
import os
import sys

import numpy as np

FPS = 30.0
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.csv"))):
    a = np.loadtxt(f, delimiter=",", dtype=np.float64)
    nan = int(np.isnan(a).sum())
    p, q, j = a[:, :3], a[:, 3:7], a[:, 7:]
    dq = np.diff(j, axis=0) * FPS  # rad/s
    acc = np.diff(dq, axis=0) * FPS
    # high-frequency share of joint motion: power above 5 Hz over power above 0.3 Hz, per joint, motion-weighted
    jd = j - j.mean(0)
    F = np.abs(np.fft.rfft(jd * np.hanning(len(j))[:, None], axis=0)) ** 2
    fr = np.fft.rfftfreq(len(j), 1 / FPS)
    hf = F[fr > 5].sum() / max(F[fr > 0.3].sum(), 1e-12)
    # velocity sign reversals per second with |v| > 2 rad/s on both sides (fast back-and-forth)
    fast = (np.abs(dq[1:]) > 2) & (np.abs(dq[:-1]) > 2) & (np.sign(dq[1:]) != np.sign(dq[:-1]))
    rev = fast.sum() / (len(j) / FPS)
    jumps = int((np.abs(np.diff(j, axis=0)) > 0.5).sum())  # > 15 rad/s in one frame
    qflip = int((np.abs(np.sum(q[1:] * q[:-1], 1)) < 0.9).sum())
    rootv = np.linalg.norm(np.diff(p, axis=0), axis=1).max() * FPS
    low = (p[:, 2] < 0.35).mean()  # share of frames with the pelvis near the floor
    rows.append((os.path.basename(f)[:-4], len(j) / FPS, hf, rev, np.abs(dq).max(), np.percentile(np.abs(acc), 99.9), jumps, qflip, rootv, low, nan))
print(f"{'clip':26s} {'sec':>6s} {'hf>5Hz':>7s} {'rev/s':>6s} {'vmax':>6s} {'acc99.9':>8s} {'jumps':>5s} {'qflip':>5s} {'rootv':>6s} {'floor':>6s} {'nan':>4s}")
for r in sorted(rows, key=lambda r: -r[2]):
    print(f"{r[0]:26s} {r[1]:6.1f} {r[2]:7.4f} {r[3]:6.2f} {r[4]:6.1f} {r[5]:8.0f} {r[6]:5d} {r[7]:5d} {r[8]:6.2f} {r[9]:6.2f} {r[10]:4d}")
