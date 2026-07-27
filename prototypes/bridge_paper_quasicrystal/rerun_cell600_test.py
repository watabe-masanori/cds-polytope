# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rerun the Cell600Sensor windowed occupancy test on the NOW-VERIFIED
pure-E8 icosian ring's cut-and-project physical-space points, replicating
the prior session's R=2.0 test (n~1933, raw z=4.56, triviality-corrected
z=3.16) to see whether the finding survives on confirmed-pure data.
"""
import sys
import numpy as np
sys.path.insert(0, '/home/claude/prime_gap')  # has the wcm_pl framework
from wcm_pl_v2_3_PL29_32 import Cell600Sensor

phys = np.load('/home/claude/quasicrystal/phys_points.npy')
int_norm = np.load('/home/claude/quasicrystal/int_norms.npy')
sensor = Cell600Sensor()
rng = np.random.default_rng(2026)

def occupancy_z(selected_pts, all_pts, n_trials=30):
    """hard cos_dist of selected set vs random-equal-size-subset null
    (matches the prior session's 'triviality-corrected' comparison)."""
    sel_dirs = selected_pts / np.linalg.norm(selected_pts, axis=1, keepdims=True)
    assign = sensor.assign(sel_dirs)
    obs = sensor.cos_dist(sensor.shape_vec(assign))
    n = len(selected_pts)
    null = np.empty(n_trials)
    for t in range(n_trials):
        idx = rng.choice(len(all_pts), size=n, replace=False)
        sub = all_pts[idx]
        sub_dirs = sub / np.linalg.norm(sub, axis=1, keepdims=True)
        a = sensor.assign(sub_dirs)
        null[t] = sensor.cos_dist(sensor.shape_vec(a))
    std = null.std()
    z = (obs - null.mean()) / std if std > 1e-12 else float('nan')
    return obs, null.mean(), std, z

for R in [1.5, 2.0, 2.5, 3.0]:
    mask = int_norm <= R
    sel = phys[mask]
    if len(sel) < 30:
        print(f"R={R}: n={len(sel)} too small, skip")
        continue
    obs, nmean, nstd, z = occupancy_z(sel, phys, n_trials=30)
    print(f"R={R:4.1f}  n={len(sel):5d}  obs_cosD={obs:.4f}  null_mean={nmean:.4f}  null_std={nstd:.4f}  z={z:6.2f}")
