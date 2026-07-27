#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 5: window-WIDTH scan (not chronological sliding) -- fix the
window's END at the mainshock and vary how far back it reaches (W),
to see whether some particular lookback horizon reveals structure
that a single fixed W=1000 choice could have missed. For each W we
build the SAME empirical background distribution safeguard already
established this session (many same-width background windows, not
one arbitrary baseline), and flag outlier/large-event composition
per width, since that was the confound that broke both earlier leads.

W_list chosen a priori (log-spaced, before looking at any result):
30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000 events.
Feature: magnitude sequence (the one that showed action, however
ultimately debunked, earlier this session). tau=1 fixed throughout
for comparability across widths (the scale already investigated).
"""
import numpy as np
from wcm_pl import Cell24Sensor, multiscale_delay_scan

W_LIST = [30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000]
sensor = Cell24Sensor()


def scan_one(mag, label):
    n = len(mag)
    print(f"\n{'='*78}\n{label}  (n_events={n})\n{'='*78}")
    print(f"{'W':>6s} {'near_rank_z':>12s} {'near_robust_z':>14s} "
          f"{'bg_rank_mean':>13s} {'bg_robust_mean':>15s} "
          f"{'rank_pctile':>12s} {'robust_pctile':>14s} {'near_maxmag':>12s}")
    results = []
    for W in W_LIST:
        if W >= n:
            continue
        near = mag[-W:]

        # background pool: sample up to MAX_BG evenly-spaced non-overlapping
        # W-windows across the catalog (capped so small-W scans stay tractable;
        # for large W where fewer than MAX_BG fit, use all of them)
        MAX_BG = 40
        n_bg_available = (n - W) // W
        if n_bg_available < 5:
            print(f"{W:6d}  (skipped: <5 background windows available)")
            continue
        n_bg = min(MAX_BG, n_bg_available)
        bg_idx = np.linspace(0, n_bg_available - 1, n_bg, dtype=int)

        def d0z(window, norm):
            scan = multiscale_delay_scan(window, sensor, [1], block_size_factor=1.0,
                                          max_depth=8, min_points=12, norm_method=norm,
                                          n_null_trials=60, seed0=102000 + W)
            return scan[0].depth0_z

        near_rank_z = d0z(near, "rank")
        near_robust_z = d0z(near, "robust")

        bg_rank, bg_robust = [], []
        for i in bg_idx:
            w = mag[i * W:(i + 1) * W]
            bg_rank.append(d0z(w, "rank"))
            bg_robust.append(d0z(w, "robust"))
        bg_rank = np.array([z for z in bg_rank if z is not None and not np.isnan(z)])
        bg_robust = np.array([z for z in bg_robust if z is not None and not np.isnan(z)])

        rank_pct = (float(np.mean(bg_rank <= near_rank_z)) * 100
                    if len(bg_rank) and near_rank_z is not None and not np.isnan(near_rank_z) else float('nan'))
        robust_pct = (float(np.mean(bg_robust <= near_robust_z)) * 100
                      if len(bg_robust) and near_robust_z is not None and not np.isnan(near_robust_z) else float('nan'))

        print(f"{W:6d} {near_rank_z:12.2f} {near_robust_z:14.2f} "
              f"{bg_rank.mean() if len(bg_rank) else float('nan'):13.2f} "
              f"{bg_robust.mean() if len(bg_robust) else float('nan'):15.2f} "
              f"{rank_pct:11.1f}% {robust_pct:13.1f}% {near.max():12.1f}")

        results.append(dict(W=W, near_rank_z=near_rank_z, near_robust_z=near_robust_z,
                             bg_rank_mean=float(bg_rank.mean()) if len(bg_rank) else None,
                             bg_robust_mean=float(bg_robust.mean()) if len(bg_robust) else None,
                             rank_pctile=rank_pct, robust_pctile=robust_pct,
                             near_maxmag=float(near.max()), n_bg=n_bg))
    return results


if __name__ == "__main__":
    d1 = np.load("kumamoto_sequences.npz")
    r1 = scan_one(d1["mag"], "KUMAMOTO M7.3 (2016-04-16) -- magnitude sequence")
    np.save("kumamoto_width_scan.npy", np.array(r1, dtype=object))

    d2 = np.load("tohoku_sequences.npz")
    r2 = scan_one(d2["mag"], "TOHOKU M9.0 (2011-03-11) -- magnitude sequence")
    np.save("tohoku_width_scan.npy", np.array(r2, dtype=object))
