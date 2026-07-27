#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 1: reload the 14 alpha-synuclein order-parameter trajectories
and re-verify the persistence-based commit definition (largest_cluster
>= n_chains-1 sustained 20 consecutive frames), before applying
PL-27's block-shuffle null at multiple within-window scales."""
import numpy as np
import glob, os

TRAJ_DIR = "protein_order_params"
W_COMMIT = 20  # persistence window (frames), per prior session's definition

results = {}
for path in sorted(glob.glob(os.path.join(TRAJ_DIR, "*_order_params.npy"))):
    name = os.path.basename(path).replace("_order_params.npy", "")
    d = np.load(path, allow_pickle=True).item()
    lc = d["largest_cluster"]
    n_chains = d["n_chains"]
    thresh = n_chains - 1
    sustained = lc >= thresh
    commit_frame = None
    run = 0
    for i, ok in enumerate(sustained):
        run = run + 1 if ok else 0
        if run >= W_COMMIT:
            commit_frame = i - W_COMMIT + 1
            break
    results[name] = dict(n_frames=len(lc), n_chains=n_chains,
                          commit_frame=commit_frame,
                          max_largest_cluster=int(lc.max()))

print(f"{'traj':6s} {'n_frames':8s} {'n_chains':8s} {'commit':7s} {'max_lc':6s}")
for name, r in results.items():
    print(f"{name:6s} {r['n_frames']:8d} {r['n_chains']:8d} "
          f"{str(r['commit_frame']):7s} {r['max_largest_cluster']:6d}")

positives = {k: v for k, v in results.items() if v['commit_frame'] is not None}
negatives = {k: v for k, v in results.items() if v['commit_frame'] is None}
print(f"\npositives ({len(positives)}): {list(positives.keys())}")
print(f"negatives ({len(negatives)}): {list(negatives.keys())}")
