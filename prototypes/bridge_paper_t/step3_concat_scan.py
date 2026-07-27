#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 3: apply the FIXED native-multi-axis PL-27 extension
(frame-concatenation embedding + raw-frame block-shuffle, restoring a
genuine order-sensitive null) to the alpha-synuclein pre-commit
windows. Design choices fixed a priori:
  - W_PRE = 20 (same window used throughout this investigation,
    keeps all 4 positive trajectories valid)
  - K=2, tau=1: combine each pair of ADJACENT frames into one
    10-D point (simplest possible choice, no domain-timescale
    information available yet to justify anything larger)
  - block_sizes = [2, 4, 5]: divisors/near-divisors of the resulting
    19-point embedded sequence's natural scale, chosen before
    looking at any result
  - CrossPolytopeSensor(dim=10), same_sign_vertex_risk() audited LOW
  - norm_methods = minmax/rank/robust (all three, per the framework's
    own instability-checking rule)
"""
import numpy as np
import os
from cross_polytope_sensor import CrossPolytopeSensor
from native_concat_shuffle import depth_curve_sensor_block_shuffled_concat

TRAJ_DIR = "protein_order_params"
AXES = ["rg_global", "n_contacts", "largest_cluster", "mean_chain_rg", "d_rg"]
COMMITS = {"R3A": 131, "R3B": 151, "R6A": 124, "R6B": 89}
W_PRE = 20
K, TAU = 2, 1
BLOCK_SIZES = [2, 4, 5]
NORM_METHODS = ["minmax", "rank", "robust"]


def load(name):
    d = np.load(os.path.join(TRAJ_DIR, f"{name}_order_params.npy"), allow_pickle=True).item()
    return np.stack([d[a] for a in AXES], axis=1)


def main():
    sensor = CrossPolytopeSensor(dim=K * len(AXES))
    for traj, commit in COMMITS.items():
        window = load(traj)[commit - W_PRE:commit, :]
        print(f"=== {traj}, pre-commit window W={W_PRE} (commit@{commit}) ===")
        header = "norm     " + "  ".join(f"bs={bs:<3d}" for bs in BLOCK_SIZES)
        print(header)
        for norm in NORM_METHODS:
            cells = []
            for bs in BLOCK_SIZES:
                cr = depth_curve_sensor_block_shuffled_concat(
                    window, sensor, K, TAU, block_size=bs, max_depth=8, min_points=8,
                    norm_method=norm, n_null_trials=300,
                    seed0=96000 + hash((traj, norm, bs)) % 1000)
                d0 = cr.curve[0] if cr.curve else None
                if d0 is not None and d0.z is not None and not np.isnan(d0.z):
                    cells.append(f"{d0.z:+6.2f}")
                else:
                    cells.append("  n/a ")
            print(f"{norm:8s} " + "  ".join(cells))
        print()


if __name__ == "__main__":
    main()
