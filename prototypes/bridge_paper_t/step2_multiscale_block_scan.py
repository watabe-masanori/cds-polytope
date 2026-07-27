#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 2: apply PL-27's block-shuffle null (native-multi-axis variant)
at multiple within-window block sizes, to the alpha-synuclein
pre-commit windows, under minmax/rank/robust normalization -- testing
whether the previously-found normalization-instability (minmax vs
rank/robust disagreement) is scale-dependent, i.e. whether some
within-window block scale gives normalization-consistent results even
if others don't.

Design choices fixed BEFORE looking at any result (per PL-28's
a-priori-scale rule):
  - W_PRE = 20 frames pre-commit (keeps all 4 positive trajectories
    valid; matches the window width with the strongest prior
    cross-trajectory agreement, 4/4 paired real>null at W=20).
  - block_sizes = [1, 2, 4, 5, 10]: divisors of W_PRE=20 giving >=2
    full blocks each. block_size=1 reduces to the old PL-16a-style
    full permutation (a within-window ceiling case); block_size=10
    only randomizes the order of the window's two halves.
  - norm_methods = minmax / rank / robust (the three methods already
    established as the framework's instability axis).
  - axis variants: 'raw' (5 native D5Sensor axes) and 'ortho'
    (largest_cluster orthogonalized on n_contacts via OLS fit on the
    pooled 10 negative trajectories, same collinearity treatment used
    in the prior session's D5Sensor precursor scan).
"""
import numpy as np
import os
from wcm_pl import D5Sensor
from native_block_shuffle import multiscale_block_scan

TRAJ_DIR = "protein_order_params"
AXES = ["rg_global", "n_contacts", "largest_cluster", "mean_chain_rg", "d_rg"]
COMMITS = {"R3A": 131, "R3B": 151, "R6A": 124, "R6B": 89}
NEGATIVES = ["R1A", "R1B", "R2A", "R2B", "R4A", "R4B", "R5A", "R5B", "R7A", "R7B"]
W_PRE = 20
BLOCK_SIZES = [1, 2, 4, 5, 10]
NORM_METHODS = ["minmax", "rank", "robust"]


def load(name):
    d = np.load(os.path.join(TRAJ_DIR, f"{name}_order_params.npy"), allow_pickle=True).item()
    return np.stack([d[a] for a in AXES], axis=1)  # (n_frames, 5)


def fit_ortho_coef():
    """OLS fit of largest_cluster ~ n_contacts, pooled over the 10
    negative trajectories (same treatment as the prior session)."""
    all_contacts, all_lc = [], []
    for name in NEGATIVES:
        arr = load(name)
        all_contacts.append(arr[:, 1])
        all_lc.append(arr[:, 2])
    x = np.concatenate(all_contacts)
    y = np.concatenate(all_lc)
    A = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    return slope, intercept


def main():
    slope, intercept = fit_ortho_coef()
    print(f"ortho fit: largest_cluster ~ {slope:.4f}*n_contacts + {intercept:.4f}\n")

    sensor = D5Sensor()
    results = {}  # (traj, variant, norm) -> {block_size: (z, p, fingerprint)}

    for traj, commit in COMMITS.items():
        full = load(traj)
        window_raw = full[commit - W_PRE:commit, :].copy()
        window_ortho = window_raw.copy()
        window_ortho[:, 2] = window_raw[:, 2] - (slope * window_raw[:, 1] + intercept)

        for variant, window in [("raw", window_raw), ("ortho", window_ortho)]:
            for norm in NORM_METHODS:
                scan = multiscale_block_scan(window, sensor, BLOCK_SIZES,
                                              max_depth=8, min_points=8,
                                              norm_method=norm, n_null_trials=300,
                                              seed0=94500 + hash((traj, variant, norm)) % 1000)
                per_bs = {}
                for bs, cr in scan:
                    d0 = cr.curve[0] if cr.curve else None
                    if d0 is not None and d0.z is not None:
                        per_bs[bs] = (round(d0.z, 3), round(d0.p_value, 4), cr.fingerprint.value)
                    else:
                        per_bs[bs] = (None, None, "n/a")
                results[(traj, variant, norm)] = per_bs

    # print table: for each traj/variant, rows=norm, cols=block_size, depth0 z
    for traj in COMMITS:
        for variant in ["raw", "ortho"]:
            print(f"=== {traj} ({variant}), pre-commit window W={W_PRE}, depth-0 z-score ===")
            header = "norm     " + "  ".join(f"bs={bs:<3d}" for bs in BLOCK_SIZES)
            print(header)
            for norm in NORM_METHODS:
                row = results[(traj, variant, norm)]
                cells = []
                for bs in BLOCK_SIZES:
                    z, p, fp = row[bs]
                    cells.append(f"{z:+6.2f}" if z is not None else "  n/a ")
                print(f"{norm:8s} " + "  ".join(cells))
            print()

    np.save("step2_results.npy", results, allow_pickle=True)
    print("saved step2_results.npy")


if __name__ == "__main__":
    main()
