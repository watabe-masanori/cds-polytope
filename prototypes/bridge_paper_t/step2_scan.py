#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 2: PL-28 multiscale_delay_scan() (unmodified, scalar-sequence
case) on two W=300-epoch (=300s) RMS-envelope windows: pre-ictal
(epochs 180-480, i.e. ending exactly at seizure onset t=480s) vs
interictal baseline (epochs 1000-1300, far from both seizures at
480s and 2451s). taus=[1,4,10,30] chosen a priori (spans of
4/13/31/91 seconds -- sub-second/several-second/tens-of-seconds/
~1.5min scales), norm_method scanned across minmax/rank/robust."""
import numpy as np
from wcm_pl import Cell24Sensor, multiscale_delay_scan, multiscale_scan_summary

d = np.load("chb24_01_rms.npz")
rms = d["rms"]
onset = int(d["seizure_onset_s"])

W = 300
preictal = rms[onset - W:onset]
interictal = rms[1000:1000 + W]

sensor = Cell24Sensor()
TAUS = [1, 4, 10, 30]

for label, window in [("pre-ictal (epochs %d-%d, ending at onset)" % (onset - W, onset), preictal),
                       ("interictal baseline (epochs 1000-1300)", interictal)]:
    print("=" * 70)
    print(label)
    print("=" * 70)
    for norm in ["minmax", "rank", "robust"]:
        scan = multiscale_delay_scan(window, sensor, TAUS, block_size_factor=1.0,
                                      max_depth=8, min_points=12,
                                      norm_method=norm, n_null_trials=200, seed0=98000)
        print(f"-- {norm} --")
        print(multiscale_scan_summary(scan))
    print()
