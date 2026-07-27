#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of the WCM-PL (Watabe-Claude Method) project.
# Copyright (C) 2026 Masanori Watabe & Kurado (Claude)

"""Step4 (redo from scratch, session8): PL-32 margin-vs-tau* cross-domain
check -- does the earthquake-domain finding ("tau*-vs-margin
relationship holds ONLY under robust normalization") replicate on
prime gaps? This claim was UNDETERMINED in session7 (non-reproducing
vs the session6 report). Redoing cleanly with the canonical API only."""
import numpy as np
import sys
sys.path.insert(0, '.')
from wcm_pl import (D5Sensor, anchored_width_scan, softmax_peak_z_tau_sweep,
                     compute_gap_statistics, strided_window_nd, _normalize_pts)
from scipy import stats as sstats

gaps = np.load('gaps.npy')
sensor = D5Sensor(axis_names=['g0', 'g1', 'g2', 'g3', 'g4'])

record_idx, record_val, best = [], [], -1.0
for i, g in enumerate(gaps):
    if g > best:
        best = g
        record_idx.append(i)
        record_val.append(g)

W = 2000
usable = [(i, v) for i, v in zip(record_idx, record_val) if i >= W]
print(f"usable anchors: {len(usable)}")

NORM_METHODS = ('minmax', 'rank', 'robust')
rows = {nm: {'mean': [], 'median': [], 'q25': [], 'tau_star': []} for nm in NORM_METHODS}

for idx, val in usable:
    sr = softmax_peak_z_tau_sweep(gaps, idx, W, sensor, norm_methods=NORM_METHODS, n_bg=40)
    anchor_window = gaps[idx - W + 1: idx + 1]
    pts_raw = strided_window_nd(anchor_window, dim=sensor.dim, tau=1)
    for r in sr:
        pts = _normalize_pts(pts_raw, r.norm_method)
        gs = compute_gap_statistics(pts, sensor)
        rows[r.norm_method]['mean'].append(gs.mean)
        rows[r.norm_method]['median'].append(gs.median)
        rows[r.norm_method]['q25'].append(gs.q25)
        rows[r.norm_method]['tau_star'].append(r.tau_star)
        print(f"  idx={idx:9d} gap={val:.0f} norm={r.norm_method:8s} "
              f"tau*={r.tau_star}  mean_margin={gs.mean:.4f} "
              f"median_margin={gs.median:.4f} q25_margin={gs.q25:.4f}")

print()
print("=" * 70)
print("Step4 summary: corr(margin_stat, tau*) per normalization")
for nm in NORM_METHODS:
    d = rows[nm]
    tau_star = np.array(d['tau_star'], dtype=float)
    valid = ~np.isnan(tau_star)
    for stat_name in ('mean', 'median', 'q25'):
        x = np.array(d[stat_name])[valid]
        y = tau_star[valid]
        if len(x) >= 3 and np.std(x) > 1e-12 and np.std(y) > 1e-12:
            r, p = sstats.pearsonr(x, y)
            print(f"  {nm:8s} {stat_name:7s}: r={r:7.3f}  p={p:.4g}  n={len(x)}")
        else:
            print(f"  {nm:8s} {stat_name:7s}: insufficient variance/n for correlation")
