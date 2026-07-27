#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of the WCM-PL (Watabe-Claude Method) project.
# Copyright (C) 2026 Masanori Watabe & Kurado (Claude)

"""Step2 (redo from scratch, session8): SoftmaxSensor tau-sweep applied
to the SAME column-shuffle test design as Step1, but on 10 smaller
chunks of 20,000 gaps each (first 200,000 gaps of the resieved
dataset), with a 6-point tau grid and 30 shuffles/tau, per the
original design recorded in memory."""
import numpy as np
import sys
sys.path.insert(0, '.')
from wcm_pl import D5Sensor, strided_window_nd, _normalize_pts

RNG_SEED = 8002
N_CHUNKS = 10
CHUNK_LEN = 20_000
N_TRIALS = 30
DIM = 5
EMBED_TAU = 1
NORM_METHODS = ('minmax', 'rank', 'robust')
TAUS = [0.02, 0.1, 0.3, 0.5, 1.0, 2.0]

gaps = np.load('gaps.npy')
sensor = D5Sensor(axis_names=['g0', 'g1', 'g2', 'g3', 'g4'])

rng_master = np.random.default_rng(RNG_SEED)

hard_results = {nm: [] for nm in NORM_METHODS}
soft_results = {nm: [] for nm in NORM_METHODS}
taustar_results = {nm: [] for nm in NORM_METHODS}

for c in range(N_CHUNKS):
    lo = c * CHUNK_LEN
    hi = lo + CHUNK_LEN
    chunk_gaps = gaps[lo:hi]
    pts_raw = strided_window_nd(chunk_gaps, dim=DIM, tau=EMBED_TAU)

    for nm in NORM_METHODS:
        pts = _normalize_pts(pts_raw, nm)
        rng = np.random.default_rng(rng_master.integers(0, 2**32 - 1))

        # hard (tau->0 limit)
        obs_hard = sensor.cos_dist(sensor.shape_vec(sensor.assign(pts)))
        null_hard = np.empty(N_TRIALS)
        shuffles = []
        for t in range(N_TRIALS):
            shuffled = pts.copy()
            for col in range(DIM):
                rng.shuffle(shuffled[:, col])
            shuffles.append(shuffled)
            null_hard[t] = sensor.cos_dist(sensor.shape_vec(sensor.assign(shuffled)))
        std_h = null_hard.std()
        z_hard = (obs_hard - null_hard.mean()) / std_h if std_h > 1e-12 else float('nan')
        hard_results[nm].append(z_hard)

        z_by_tau = {}
        for tau in TAUS:
            obs_soft = sensor.cos_dist(sensor.soft_shape_vec(pts, tau))
            null_soft = np.array([sensor.cos_dist(sensor.soft_shape_vec(s, tau))
                                   for s in shuffles])
            std_s = null_soft.std()
            z_by_tau[tau] = (obs_soft - null_soft.mean()) / std_s if std_s > 1e-12 else float('nan')

        valid = {t: z for t, z in z_by_tau.items() if not np.isnan(z)}
        tau_star = max(valid, key=valid.get) if valid else float('nan')
        peak_z = valid[tau_star] if valid else float('nan')
        soft_results[nm].append(peak_z)
        taustar_results[nm].append(tau_star)
        print(f"  chunk={c} norm={nm:8s} hard_z={z_hard:8.3f}  "
              f"tau*={tau_star}  peak_z={peak_z:8.3f}  "
              f"z_by_tau={ {t: round(v,2) for t,v in z_by_tau.items()} }")

print()
print("=" * 70)
print("Step2 summary (10 chunks):")
for nm in NORM_METHODS:
    hz = np.array(hard_results[nm])
    sz = np.array(soft_results[nm])
    n_pos_h = int((hz > 0).sum())
    n_pos_s = int((sz > 0).sum())
    print(f"  {nm:8s}: hard mean_z={hz.mean():8.3f} ({n_pos_h}/10 pos)   "
          f"soft-peak mean_z={sz.mean():8.3f} ({n_pos_s}/10 pos)   "
          f"tau* values={taustar_results[nm]}")

np.savez('step2_results.npz',
         **{f'{nm}_hard': np.array(hard_results[nm]) for nm in NORM_METHODS},
         **{f'{nm}_soft': np.array(soft_results[nm]) for nm in NORM_METHODS})
