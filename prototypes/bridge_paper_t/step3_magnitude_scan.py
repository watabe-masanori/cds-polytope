#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 3: repeat the PL-28 multiscale scan with a DIFFERENT feature
(magnitude sequence, indexed by event count) instead of inter-event
time, on the same Kumamoto near-mainshock vs baseline windows --
per the user's direction to vary the feature before trying other
events. taus=[1,3,7,15] kept identical (same a priori choice) for
a clean like-for-like comparison against the inter-event-time result."""
import numpy as np
from wcm_pl import Cell24Sensor, multiscale_delay_scan, multiscale_scan_summary

d = np.load("kumamoto_sequences.npz")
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
