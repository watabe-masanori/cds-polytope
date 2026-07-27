#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 4: replication check -- same magnitude-sequence multiscale
scan (tau=[1,3,7,15], W=1000, near-mainshock vs baseline), applied to
a SECOND, independent mainshock (Tohoku M9.0, 2011-03-11) to test
whether the Kumamoto tau=1/rank+robust-agree/minmax-flat pattern
replicates or was a one-off."""
import numpy as np
from wcm_pl import Cell24Sensor, multiscale_delay_scan, multiscale_scan_summary

d = np.load("tohoku_sequences.npz")
mag = d["mag"]
n = len(mag)

W = 1000
near_window = mag[-W:]
baseline_start = n // 3
baseline_window = mag[baseline_start:baseline_start + W]

sensor = Cell24Sensor()
TAUS = [1, 3, 7, 15]

for label, window in [("near-mainshock magnitudes (last 1000 events)", near_window),
                       ("baseline magnitudes (idx %d-%d)" % (baseline_start, baseline_start + W), baseline_window)]:
    print("=" * 70)
    print(label)
    print("=" * 70)
    for norm in ["minmax", "rank", "robust"]:
        scan = multiscale_delay_scan(window, sensor, TAUS, block_size_factor=1.0,
                                      max_depth=8, min_points=12,
                                      norm_method=norm, n_null_trials=200, seed0=97500)
        print(f"-- {norm} --")
        print(multiscale_scan_summary(scan))
    print()
