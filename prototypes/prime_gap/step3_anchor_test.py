#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of the WCM-PL (Watabe-Claude Method) project.
# Copyright (C) 2026 Masanori Watabe & Kurado (Claude)

"""Step3 (redo from scratch, session8): anchor test using record/maximal
prime gaps (OEIS-style) as anchors, direct analogue of the earthquake
mainshock-window design. Uses the canonical PL-30 anchored_width_scan
API. W=2000 fixed-end lookback window, norm_methods includes minmax
explicitly (unlike the framework default) to test the hypothesized
minmax-leverage-artifact pattern from memory."""
import numpy as np
import sys
sys.path.insert(0, '.')
from wcm_pl import D5Sensor, anchored_width_scan, width_scan_summary

gaps = np.load('gaps.npy')
sensor = D5Sensor(axis_names=['g0', 'g1', 'g2', 'g3', 'g4'])

# find record gaps: positions where gaps[i] exceeds every prior gap
record_idx = []
record_val = []
best = -1.0
for i, g in enumerate(gaps):
    if g > best:
        best = g
        record_idx.append(i)
        record_val.append(g)

W = 2000
# usable anchors: need at least W points before them
usable = [(i, v) for i, v in zip(record_idx, record_val) if i >= W]
print(f"total record gaps found: {len(record_idx)}, usable (idx>={W}): {len(usable)}")
for i, v in usable:
    print(f"  idx={i:9d}  gap={v:.0f}")

all_results = []
for idx, val in usable:
    res = anchored_width_scan(gaps, idx, [W], sensor,
                               norm_methods=('minmax', 'rank', 'robust'), n_bg=40)
    for r in res:
        all_results.append((idx, val, r))
        print(f"  anchor idx={idx} gap={val:.0f} norm={r.norm_method:8s} "
              f"z={r.hard_z:8.3f} pctile={r.percentile:5.1f} n_bg={r.n_bg}")

print()
print("=" * 70)
print("Step3 summary by normalization:")
for nm in ('minmax', 'rank', 'robust'):
    zs = np.array([r.hard_z for (_, _, r) in all_results if r.norm_method == nm])
    n_pos = int((zs > 0).sum())
    print(f"  {nm:8s}: {n_pos}/{len(zs)} positive, mean_z={np.nanmean(zs):.3f}, "
          f"max_z={np.nanmax(zs):.3f}")
