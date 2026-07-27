#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Reusable version of step1_extract_rms.py + step3_sliding_trend.py,
parameterized so the same rigorous protocol (sliding windows, ictal
flagging, empirical background distribution, monotonic-trend test
toward the NEXT seizure that has enough pre-ictal runway) can be
applied to any CHB-MIT subject/file without re-deriving it by hand."""
import sys
import numpy as np
from scipy.stats import spearmanr
from minimal_edf_reader import EdfFile
from wcm_pl import Cell24Sensor, multiscale_delay_scan

CH = "FP1-F7"
W = 300
STEP = 50
TAUS = [1]
MIN_PREICTAL_WINDOWS = 15  # need at least this many non-ictal windows before a seizure to trend-test it


def run(edf_path, seizures, label):
    """seizures: list of (onset_s, end_s) tuples."""
    f = EdfFile(edf_path)
    sig = f.get_physical_signal(CH)
    fs = f.sample_rate(CH)
    epoch_len = int(round(fs))
    n_epochs = len(sig) // epoch_len
    epochs = sig[:n_epochs * epoch_len].reshape(n_epochs, epoch_len)
    rms = np.sqrt(np.mean(epochs ** 2, axis=1))
    n = len(rms)
    print(f"=== {label} ({edf_path}) === fs={fs}Hz n_epochs={n} "
          f"({n/3600:.2f}hr) seizures={seizures}")

    sensor = Cell24Sensor()
    results = []
    for start in range(0, n - W + 1, STEP):
        end = start + W
        window = rms[start:end]
        ictal = any(not (end <= s0 or start >= s1) for s0, s1 in seizures)
        scan_r = multiscale_delay_scan(window, sensor, TAUS, block_size_factor=1.0, max_depth=8,
                                        min_points=12, norm_method="rank", n_null_trials=120,
                                        seed0=101000 + start)
        scan_b = multiscale_delay_scan(window, sensor, TAUS, block_size_factor=1.0, max_depth=8,
                                        min_points=12, norm_method="robust", n_null_trials=120,
                                        seed0=101000 + start)
        z_r = scan_r[0].depth0_z
        z_b = scan_b[0].depth0_z
        results.append((start, end, ictal, z_r, z_b))

    nonictal = [r for r in results if not r[2]]
    zr_bg = np.array([r[3] for r in nonictal if r[3] is not None])
    zb_bg = np.array([r[4] for r in nonictal if r[4] is not None])
    print(f"  non-ictal background (n={len(nonictal)}): "
          f"rank_z mean={zr_bg.mean():.2f} std={zr_bg.std():.2f} max={zr_bg.max():.2f} | "
          f"robust_z mean={zb_bg.mean():.2f} std={zb_bg.std():.2f} max={zb_bg.max():.2f}")

    for si, (onset, send) in enumerate(seizures):
        pre = [r for r in nonictal if r[1] <= onset]
        if len(pre) < MIN_PREICTAL_WINDOWS:
            print(f"  seizure {si+1} @ {onset}s: only {len(pre)} pre-ictal windows "
                  f"(<{MIN_PREICTAL_WINDOWS}), skipping trend test")
            continue
        dist = np.array([onset - r[1] for r in pre])
        zr = np.array([r[3] for r in pre])
        zb = np.array([r[4] for r in pre])
        rho_r, p_r = spearmanr(-dist, zr)
        rho_b, p_b = spearmanr(-dist, zb)
        print(f"  seizure {si+1} @ {onset}s: trend test (n={len(pre)} pre-ictal windows): "
              f"rank rho={rho_r:.3f} p={p_r:.4f} | robust rho={rho_b:.3f} p={p_b:.4f}")
        closest = sorted(pre, key=lambda r: onset - r[1])[:5]
        for r in closest:
            print(f"    closest: [{r[0]}-{r[1]}] dist={onset-r[1]:4d} "
                  f"rank_z={r[3]:+6.2f} robust_z={r[4]:+6.2f}")

    return results


if __name__ == "__main__":
    pass
