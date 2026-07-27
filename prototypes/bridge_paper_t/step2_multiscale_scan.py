#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 2: run PL-28's multiscale_delay_scan() UNMODIFIED (as designed
for a raw scalar sequence + Takens embedding -- the case PL-27/28 were
originally built for) on two W=1000-interval windows of the
inter-event-time sequence: one ending right before the Kumamoto M7.3
mainshock (includes the Apr 14-15 2016 M6.5/M6.4 foreshock swarm), one
a same-length window far earlier in the catalog (background
seismicity baseline). Primary goal: confirm this domain does NOT
exhibit the degeneracy found for protein order-parameter frames
(since here block_shuffle() genuinely operates on a raw SCALAR
sequence before embedding, changing which values combine into each
embedded point -- unlike shuffling already-native per-event vectors).

taus=[1,3,7,15] chosen a priori (before looking at any result), per
multiscale_delay_scan's own domain guidance for catalogs ("taus
spanning one aftershock window, one sequence, one cluster") --
spans of 4/10/22/46 consecutive inter-event intervals at
Cell24Sensor's dim=4."""
import numpy as np
from wcm_pl import Cell24Sensor, multiscale_delay_scan, multiscale_scan_summary

d = np.load("kumamoto_sequences.npz")
inter = d["inter_event_sec"]
n = len(inter)

W = 1000
near_window = inter[-W:]                      # last 1000 intervals before mainshock
baseline_start = n // 3                        # ~1/3 into the catalog (well away from mainshock)
baseline_window = inter[baseline_start:baseline_start + W]

sensor = Cell24Sensor()
TAUS = [1, 3, 7, 15]

for label, window in [("near-mainshock (last 1000 intervals)", near_window),
                       ("baseline (background, idx %d-%d)" % (baseline_start, baseline_start + W), baseline_window)]:
    print("=" * 70)
    print(label)
    print("=" * 70)
    scan = multiscale_delay_scan(window, sensor, TAUS, block_size_factor=1.0,
                                  max_depth=8, min_points=12,
                                  norm_method="minmax", n_null_trials=200, seed0=97000)
    print("-- minmax --")
    print(multiscale_scan_summary(scan))

    scan_rank = multiscale_delay_scan(window, sensor, TAUS, block_size_factor=1.0,
                                       max_depth=8, min_points=12,
                                       norm_method="rank", n_null_trials=200, seed0=97000)
    print("-- rank --")
    print(multiscale_scan_summary(scan_rank))

    scan_robust = multiscale_delay_scan(window, sensor, TAUS, block_size_factor=1.0,
                                         max_depth=8, min_points=12,
                                         norm_method="robust", n_null_trials=200, seed0=97000)
    print("-- robust --")
    print(multiscale_scan_summary(scan_robust))
    print()
