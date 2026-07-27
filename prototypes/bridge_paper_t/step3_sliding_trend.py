#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 3: apply the earthquake investigation's corrected methodology
to EEG -- sliding windows (not a single baseline), an empirical
background distribution, explicit flagging of ictal-containing
windows (the EEG analogue of the earthquake foreshock/outlier
confound), and a monotonic-trend test approaching seizure onset,
rather than a single pre-ictal-vs-single-baseline comparison."""
import numpy as np
from scipy.stats import spearmanr
from wcm_pl import Cell24Sensor, multiscale_delay_scan

d = np.load("chb24_01_rms.npz")
rms = d["rms"]
n = len(rms)
onset1, end1 = 480, 505
onset2, end2 = 2451, 2476

W = 300
STEP = 50
sensor = Cell24Sensor()
TAUS = [1]

results = []
for start in range(0, n - W + 1, STEP):
    end = start + W
    window = rms[start:end]
    ictal = not (end <= onset1 or start >= end1) or not (end <= onset2 or start >= end2)
    scan_r = multiscale_delay_scan(window, sensor, TAUS, block_size_factor=1.0, max_depth=8,
                                    min_points=12, norm_method="rank", n_null_trials=150,
                                    seed0=100500 + start)
    scan_b = multiscale_delay_scan(window, sensor, TAUS, block_size_factor=1.0, max_depth=8,
                                    min_points=12, norm_method="robust", n_null_trials=150,
                                    seed0=100500 + start)
    z_r = scan_r[0].depth0_z
    z_b = scan_b[0].depth0_z
    dist_to_onset1 = onset1 - end  # >0 means window ends before seizure1 onset
    results.append((start, end, ictal, z_r, z_b, dist_to_onset1, window.max()))
    flag = " ICTAL" if ictal else ""
    print(f"[{start:4d}-{end:4d}]{flag:7s} rank_z={z_r:+7.2f} robust_z={z_b:+7.2f} "
          f"dist_to_s1_onset={dist_to_onset1:+5d} max_rms={window.max():.1f}")

np.save("eeg_sliding_results.npy", np.array(results, dtype=object))

# non-ictal background stats
nonictal = [r for r in results if not r[2]]
zr_bg = np.array([r[3] for r in nonictal])
zb_bg = np.array([r[4] for r in nonictal])
print()
print(f"non-ictal background (n={len(nonictal)}): "
      f"rank_z mean={zr_bg.mean():.2f} std={zr_bg.std():.2f} max={zr_bg.max():.2f} | "
      f"robust_z mean={zb_bg.mean():.2f} std={zb_bg.std():.2f} max={zb_bg.max():.2f}")

# trend test: windows strictly BEFORE seizure 1 onset (pre-ictal approach), non-ictal only
preictal_approach = [r for r in nonictal if r[5] >= 0 and r[5] <= 1200]  # within 1200s before onset
if len(preictal_approach) >= 5:
    dist = np.array([r[5] for r in preictal_approach])
    zr = np.array([r[3] for r in preictal_approach])
    zb = np.array([r[4] for r in preictal_approach])
    # closer to onset = smaller dist; correlate -dist (so "approaching" = increasing) with z
    rho_r, p_r = spearmanr(-dist, zr)
    rho_b, p_b = spearmanr(-dist, zb)
    print(f"\nTrend test approaching seizure-1 onset (n={len(preictal_approach)} windows, "
          f"within 1200s pre-onset, non-ictal only):")
    print(f"  rank_z vs approach: rho={rho_r:.3f} p={p_r:.4f}")
    print(f"  robust_z vs approach: rho={rho_b:.3f} p={p_b:.4f}")
