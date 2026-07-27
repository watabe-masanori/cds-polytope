#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of the WCM-PL (Watabe-Claude Method) project.
# Copyright (C) 2026 Masanori Watabe & Kurado (Claude)

"""Step1 (redo from scratch, session8): column-shuffle synergy test,
directly reusing Bridge Paper V's Step7 method, applied fresh to the
newly-resieved gaps.npy.

Design: D5Sensor on Takens-embedded (dim=5, embed_tau=1) raw gap
sequence. Split into 20 contiguous chunks. For each chunk and each of
3 normalizations (minmax/rank/robust), compute observed hard cos_dist,
then build a null from n_trials independent-per-axis column shuffles
(destroys joint/order structure across axes while leaving each axis's
own marginal distribution exactly unchanged), and z-score the
observed value against that null.
"""
import numpy as np
import sys
sys.path.insert(0, '.')
from wcm_pl import D5Sensor, strided_window_nd, _normalize_pts
from scipy import stats

RNG_SEED = 8001
N_CHUNKS = 20
N_TRIALS = 30
DIM = 5
EMBED_TAU = 1
NORM_METHODS = ('minmax', 'rank', 'robust')

gaps = np.load('gaps.npy')
sensor = D5Sensor(axis_names=['g0', 'g1', 'g2', 'g3', 'g4'])

pts_raw_full = strided_window_nd(gaps, dim=DIM, tau=EMBED_TAU)
n_total = len(pts_raw_full)
chunk_size = n_total // N_CHUNKS
print(f"total windows={n_total:,}  chunk_size~{chunk_size:,}  n_chunks={N_CHUNKS}")

results = {nm: [] for nm in NORM_METHODS}
rng_master = np.random.default_rng(RNG_SEED)

for c in range(N_CHUNKS):
    lo = c * chunk_size
    hi = n_total if c == N_CHUNKS - 1 else (c + 1) * chunk_size
    chunk_raw = pts_raw_full[lo:hi]
    for nm in NORM_METHODS:
        pts = _normalize_pts(chunk_raw, nm)
        obs = sensor.cos_dist(sensor.shape_vec(sensor.assign(pts)))

        null_vals = np.empty(N_TRIALS)
        rng = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
        for t in range(N_TRIALS):
            shuffled = pts.copy()
            for col in range(DIM):
                rng.shuffle(shuffled[:, col])
            null_vals[t] = sensor.cos_dist(sensor.shape_vec(sensor.assign(shuffled)))

        std = null_vals.std()
        z = (obs - null_vals.mean()) / std if std > 1e-12 else float('nan')
        results[nm].append(z)
        print(f"  chunk={c:2d} norm={nm:8s} obs={obs:.5f} "
              f"null_mean={null_vals.mean():.5f} null_std={null_vals.std():.5f} z={z:8.3f}")

print()
print("=" * 70)
print("Step1 summary (20 chunks):")
for nm in NORM_METHODS:
    zs = np.array(results[nm])
    n_pos = int((zs > 0).sum())
    stouffer = zs.sum() / np.sqrt(len(zs))
    sign_p = stats.binomtest(n_pos, len(zs), 0.5, alternative='two-sided').pvalue
    print(f"  {nm:8s}: mean_z={zs.mean():8.3f}  {n_pos}/{len(zs)} positive  "
          f"stouffer_z={stouffer:8.3f}  sign_p={sign_p:.4g}")

np.savez('step1_results.npz', **{nm: np.array(results[nm]) for nm in NORM_METHODS})
