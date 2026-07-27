# Copyright (C) 2026 Watabe, Masanori and Kurado (Claude Sonnet 5)
# Part of the WCM-PL Bridge Paper V Addendum earthquake cross-domain
# SoftmaxSensor validation. Licensed under the GNU Affero General
# Public License v3.0 or later (AGPL-3.0-or-later).
# See https://www.gnu.org/licenses/agpl-3.0.html

"""
Step 3 (2026-07-25 session5): apply the SoftmaxSensor tau-sweep to the
THREE known genuine-positive windows from the original width-scan
investigation (elevated hard-assignment z, cross-normalization
agreeing, replicated across 2 mainshocks + 1 independent cluster):

  1. Tohoku mainshock (2011-03-11 M9.0), idx=246242, W=2000
  2. Tohoku independent M6-M7 cluster (2008-05-08, idx end=161522), W=2000
  3. Kumamoto mainshock (2016-04-16 M7.3), W=2000

Question: does the optimal tau (location of peak soft-z) differ
systematically between these known-genuine-structure windows and
ordinary background windows? And does soft assignment increase peak
detection strength beyond the hard-limit z, the way it did for the
causal-set decorrelation synergy?

This is NOT a formal significance test (n=3 positives) -- it is a
descriptive/percentile characterization, same spirit as the original
width-scan's "100th percentile of background distribution" framing.
"""
import sys
sys.path.insert(0, '/home/claude/quake_softmax')
import numpy as np
import pandas as pd
import json

exec(open('/home/claude/quake_softmax/wcm_pl_v2_1_PL27_28.py').read().split("def _demo()")[0])

print("=== loading catalog ===")
df = pd.read_csv('/mnt/user-data/uploads/JMA_Japan1998_2023_.csv',
                  usecols=['datetime', 'lon', 'lat', 'dep', 'mag'])
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.sort_values('datetime').reset_index(drop=True)

# --- Tohoku region (same as step1) ---
mask_t = (df['lon'] >= 140.5) & (df['lon'] <= 145.0) & \
         (df['lat'] >= 36.0) & (df['lat'] <= 40.5)
tohoku = df[mask_t].reset_index(drop=True)
mag_t = tohoku['mag'].to_numpy(dtype=float)
print(f"Tohoku n={len(mag_t)}")

# --- Kumamoto region ---
mask_k = (df['lon'] >= 130.3) & (df['lon'] <= 131.3) & \
         (df['lat'] >= 32.2) & (df['lat'] <= 33.2)
kuma = df[mask_k].reset_index(drop=True)
mag_k = kuma['mag'].to_numpy(dtype=float)
print(f"Kumamoto n={len(mag_k)}")
kuma_main_mask = (kuma['datetime'] >= '2016-04-16') & (kuma['datetime'] < '2016-04-17') & (kuma['mag'] >= 7.0)
kuma_main_idx = int(kuma.index[kuma_main_mask][0])
print(f"Kumamoto mainshock idx={kuma_main_idx}, mag={mag_k[kuma_main_idx]}, date={kuma.loc[kuma_main_idx,'datetime']}")

W = 2000
sensor = D5Sensor(axis_names=['m0', 'm1', 'm2', 'm3', 'm4'])
taus = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
norm_methods = ['minmax', 'rank', 'robust']


def window_points(mag_arr, end_idx, W, norm_method):
    raw = mag_arr[end_idx - W + 1: end_idx + 1]
    pts_raw = strided_window_nd(raw, dim=5, tau=1)
    return _normalize_pts(pts_raw, norm_method)


def hard_cosD(pts):
    assign = sensor.assign(pts)
    sv = sensor.shape_vec(assign)
    return sensor.cos_dist(sv)


def soft_cosD(pts, tau):
    sv = sensor.soft_shape_vec(pts, tau)
    return sensor.cos_dist(sv)


def background_pool(mag_arr, W, n_target=40):
    max_start = len(mag_arr) - W
    stride = max_start // n_target
    starts = [k * stride for k in range(n_target) if 0 <= k * stride <= max_start]
    return starts


def analyze_region(mag_arr, region_name, bg_starts, positive_windows):
    """positive_windows: list of (label, end_idx)"""
    out = {}
    for norm_method in norm_methods:
        bg_hard, bg_soft = [], {t: [] for t in taus}
        for s in bg_starts:
            end = s + W - 1
            pts = window_points(mag_arr, end, W, norm_method)
            bg_hard.append(hard_cosD(pts))
            for t in taus:
                bg_soft[t].append(soft_cosD(pts, t))
        bg_hard = np.array(bg_hard)
        bg_hm, bg_hs = bg_hard.mean(), bg_hard.std()
        bg_soft_arrs = {t: np.array(v) for t, v in bg_soft.items()}

        # background windows' own tau* distribution (for comparison)
        bg_tau_star = []
        for i in range(len(bg_starts)):
            zs = [(bg_soft_arrs[t][i] - bg_soft_arrs[t].mean()) /
                  (bg_soft_arrs[t].std() if bg_soft_arrs[t].std() > 1e-9 else 1.0)
                  for t in taus]
            bg_tau_star.append(taus[int(np.argmax(zs))])

        for label, end_idx in positive_windows:
            pts = window_points(mag_arr, end_idx, W, norm_method)
            hz = (hard_cosD(pts) - bg_hm) / bg_hs if bg_hs > 1e-9 else float('nan')
            hz_pct = float(np.mean(bg_hard <= hard_cosD(pts))) * 100
            soft_zs, soft_vals = [], []
            for t in taus:
                c = soft_cosD(pts, t)
                m, sd = bg_soft_arrs[t].mean(), bg_soft_arrs[t].std()
                z = (c - m) / sd if sd > 1e-9 else float('nan')
                soft_zs.append(z)
                soft_vals.append(c)
            peak_i = int(np.nanargmax(soft_zs))
            peak_z = soft_zs[peak_i]
            tau_star = taus[peak_i]
            tau_star_pct = float(np.mean(np.array(bg_tau_star) <= tau_star)) * 100
            key = f"{region_name}:{label}:{norm_method}"
            out[key] = dict(hard_z=float(hz), hard_pct=hz_pct,
                             soft_peak_z=float(peak_z), soft_peak_pct=float(np.mean(
                                 bg_soft_arrs[taus[peak_i]] <= soft_cosD(pts, taus[peak_i])) * 100),
                             tau_star=tau_star, tau_star_pct=tau_star_pct,
                             bg_tau_star_mean=float(np.mean(bg_tau_star)),
                             bg_tau_star_median=float(np.median(bg_tau_star)))
            print(f"{key}: hard_z={hz:.2f}(pct={hz_pct:.0f}) soft_peak_z={peak_z:.2f} "
                  f"tau*={tau_star} (bg tau* mean={np.mean(bg_tau_star):.3f}, pct={tau_star_pct:.0f})")
    return out


print("\n=== Tohoku background pool ===")
bg_t = background_pool(mag_t, W)
print(f"n bg windows: {len(bg_t)}")

print("\n=== Tohoku genuine-positive windows ===")
res_t = analyze_region(mag_t, "Tohoku", bg_t,
                        [("mainshock_M9.0", 246242), ("indep_cluster_2008_M7.0", 161522)])

print("\n=== Kumamoto background pool ===")
bg_k = background_pool(mag_k, W)
print(f"n bg windows: {len(bg_k)}")

print("\n=== Kumamoto genuine-positive window ===")
res_k = analyze_region(mag_k, "Kumamoto", bg_k,
                        [("mainshock_M7.3", kuma_main_idx)])

all_res = {**res_t, **res_k}
with open('/home/claude/quake_softmax/step3_results.json', 'w') as f:
    json.dump(all_res, f, indent=2)
print("\nsaved step3_results.json")
