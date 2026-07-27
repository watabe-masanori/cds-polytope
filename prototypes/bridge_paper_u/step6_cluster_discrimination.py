#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 6: enlarge the sample (item 1) and test discrimination power
with a real n (item 2 groundwork) -- compute the W=2000 tau=1
rank/robust diagnostic for ALL 31 independent M6.0+ clusters found in
the Tohoku region catalog (2026-07-22 clustering: merge indices
within 300 catalog-positions), not just the 4 anecdotal cases tested
so far. For each cluster, label "escalation" = whether a LARGER event
than the cluster's own max magnitude occurred within the following
3000 events (a fixed a priori follow-window, matching the width
already used for background sampling). Then run a two-sample test
(Mann-Whitney U) comparing z in escalating vs non-escalating clusters
-- the direct test of whether the diagnostic has any prospective
discrimination power at all, now with real statistical power instead
of 4 hand-picked examples."""
import numpy as np
from scipy.stats import mannwhitneyu
from wcm_pl import Cell24Sensor, multiscale_delay_scan

W = 2000
FOLLOW = 3000
sensor = Cell24Sensor()


def cluster_z(mag, end_idx, W, norm, n_null_trials=80, seed0=200000):
    start = end_idx - W
    if start < 0:
        return None
    w = mag[start:end_idx]
    scan = multiscale_delay_scan(w, sensor, [1], block_size_factor=1.0, max_depth=8,
                                  min_points=12, norm_method=norm,
                                  n_null_trials=n_null_trials, seed0=seed0)
    return scan[0].depth0_z


def main():
    d = np.load("tohoku_sequences.npz")
    mag = d["mag"]
    n = len(mag)

    idx = np.where(mag >= 6.0)[0]
    idx = idx[idx < 240000]  # exclude the 2011 mainshock's own cluster
    clusters = []
    cur = [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= 300:
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    clusters.append(cur)

    rows = []
    for c in clusters:
        cluster_max = mag[c].max()
        end_idx = c[-1] + 500  # same relative positioning used throughout this investigation
        if end_idx - W < 0 or end_idx + FOLLOW > n:
            continue  # need room both for the window and the follow-period
        follow = mag[end_idx:end_idx + FOLLOW]
        escalates = bool(follow.max() > cluster_max) if len(follow) else None
        rz = cluster_z(mag, end_idx, W, "rank", seed0=200000 + c[0])
        bz = cluster_z(mag, end_idx, W, "robust", seed0=200000 + c[0])
        rows.append(dict(cluster_start=c[0], cluster_end=c[-1], cluster_max=cluster_max,
                          escalates=escalates, follow_max=float(follow.max()) if len(follow) else None,
                          rank_z=rz, robust_z=bz))
        print(f"cluster [{c[0]}-{c[-1]}] max={cluster_max:.1f} "
              f"escalates={escalates} (follow_max={follow.max():.1f}) "
              f"rank_z={rz:.2f} robust_z={bz:.2f}")

    np.save("tohoku_cluster_scan.npy", np.array(rows, dtype=object))

    esc = [r for r in rows if r["escalates"] is True]
    non = [r for r in rows if r["escalates"] is False]
    print(f"\nn_escalating={len(esc)}  n_non_escalating={len(non)}")

    for key in ["rank_z", "robust_z"]:
        esc_vals = np.array([r[key] for r in esc])
        non_vals = np.array([r[key] for r in non])
        print(f"\n{key}: escalating mean={esc_vals.mean():.2f} (n={len(esc_vals)}, sd={esc_vals.std():.2f})  "
              f"non-escalating mean={non_vals.mean():.2f} (n={len(non_vals)}, sd={non_vals.std():.2f})")
        if len(esc_vals) >= 3 and len(non_vals) >= 3:
            u, p = mannwhitneyu(esc_vals, non_vals, alternative="two-sided")
            print(f"  Mann-Whitney U={u:.1f}, p={p:.4f}")


if __name__ == "__main__":
    main()
