# Copyright (C) 2026 Watabe, Masanori and Kurado (Claude Sonnet 5)
# Part of the WCM-PL Bridge Paper V Addendum earthquake cross-domain
# SoftmaxSensor validation. Licensed under the GNU Affero General
# Public License v3.0 or later (AGPL-3.0-or-later).
# See https://www.gnu.org/licenses/agpl-3.0.html

"""
Step 3b (2026-07-25 session5): broaden the tau* pattern check two ways:

  (A) Use ALL 107 Tohoku clusters (not just the 3 flagship windows) to
      directly correlate hard-assignment z (magnitude of "genuine
      structure") against tau* (optimal soft-assignment temperature),
      across the full range of signal strengths -- much more
      statistical power than the earlier n=3 comparison.

  (B) Check whether the background pool's OWN typical tau* (~0.85-1.04
      in Tohoku/Kumamoto) is a general property of "ordinary" windows,
      or specific to those two regions -- by building background pools
      for 3 more regions (Kii, Hokkaido, Yamagata; approximate boxes,
      not the exact boxes from the original hit/miss study which
      weren't preserved in memory -- flagged honestly).

Honest framing: (A) is well-powered (n=107) and directly tests the
tau*-tracks-structure hypothesis. (B) is a baseline-generality check,
descriptive only (no known genuine-positive clusters in those regions
were re-derived this session).
"""
import sys
sys.path.insert(0, '/home/claude/quake_softmax')
import numpy as np
import pandas as pd
import json
from scipy.stats import spearmanr

exec(open('/home/claude/quake_softmax/wcm_pl_v2_1_PL27_28.py').read().split("def _demo()")[0])

print("=== loading catalog ===")
df = pd.read_csv('/mnt/user-data/uploads/JMA_Japan1998_2023_.csv',
                  usecols=['datetime', 'lon', 'lat', 'dep', 'mag'])
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.sort_values('datetime').reset_index(drop=True)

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


def background_pool_starts(n_events, W, n_target=40):
    max_start = n_events - W
    stride = max_start // n_target
    return [k * stride for k in range(n_target) if 0 <= k * stride <= max_start]


# ============================================================
# (A) Tohoku: hard_z vs tau* correlation across all 107 clusters
# ============================================================
mask_t = (df['lon'] >= 140.5) & (df['lon'] <= 145.0) & \
         (df['lat'] >= 36.0) & (df['lat'] <= 40.5)
tohoku = df[mask_t].reset_index(drop=True)
mag_t = tohoku['mag'].to_numpy(dtype=float)
n_t = len(mag_t)

with open('/home/claude/quake_softmax/clusters.json') as f:
    cl = json.load(f)
records = cl['records']
print(f"loaded {len(records)} Tohoku clusters from step1")

bg_starts_t = background_pool_starts(n_t, W)
print(f"Tohoku background pool: {len(bg_starts_t)} windows")

print("\n=== (A) Tohoku: hard_z vs tau* correlation, all 107 clusters ===")
corr_results = {}
for norm_method in ['rank', 'robust']:  # trusted normalizations only
    bg_hard, bg_soft = [], {t: [] for t in taus}
    for s in bg_starts_t:
        end = s + W - 1
        pts = window_points(mag_t, end, W, norm_method)
        bg_hard.append(hard_cosD(pts))
        for t in taus:
            bg_soft[t].append(soft_cosD(pts, t))
    bg_hard = np.array(bg_hard)
    bg_hm, bg_hs = bg_hard.mean(), bg_hard.std()
    bg_soft_arrs = {t: np.array(v) for t, v in bg_soft.items()}
    bg_soft_stats = {t: (v.mean(), v.std()) for t, v in bg_soft_arrs.items()}

    hard_zs, tau_stars, soft_peak_zs = [], [], []
    for r in records:
        pts = window_points(mag_t, r['end'], W, norm_method)
        hz = (hard_cosD(pts) - bg_hm) / bg_hs if bg_hs > 1e-9 else float('nan')
        zs = []
        for t in taus:
            m, sd = bg_soft_stats[t]
            c = soft_cosD(pts, t)
            zs.append((c - m) / sd if sd > 1e-9 else float('nan'))
        peak_i = int(np.nanargmax(zs))
        hard_zs.append(hz)
        tau_stars.append(taus[peak_i])
        soft_peak_zs.append(zs[peak_i])

    rho, p = spearmanr(hard_zs, tau_stars)
    rho2, p2 = spearmanr(hard_zs, soft_peak_zs)
    print(f"[{norm_method}] hard_z vs tau*:      Spearman rho={rho:.3f}, p={p:.4g}  (n={len(records)})")
    print(f"[{norm_method}] hard_z vs soft_peak:  Spearman rho={rho2:.3f}, p={p2:.4g}")
    print(f"[{norm_method}] hard_z range=[{min(hard_zs):.2f},{max(hard_zs):.2f}]  "
          f"tau* range=[{min(tau_stars)},{max(tau_stars)}]")
    corr_results[norm_method] = dict(rho_hardz_taustar=float(rho), p_hardz_taustar=float(p),
                                      rho_hardz_softpeak=float(rho2), p_hardz_softpeak=float(p2),
                                      n=len(records))

with open('/home/claude/quake_softmax/step3b_correlation.json', 'w') as f:
    json.dump(corr_results, f, indent=2)

# ============================================================
# (B) Background tau* baseline in 3 more regions
# ============================================================
print("\n=== (B) background tau* baseline in other regions ===")
regions = {
    'Kii':      dict(lon=(135.0, 137.0), lat=(33.0, 34.5)),
    'Hokkaido': dict(lon=(141.0, 145.0), lat=(41.5, 45.0)),
    'Yamagata': dict(lon=(139.5, 140.5), lat=(38.0, 39.0)),
}
baseline_results = {}
for rname, bounds in regions.items():
    m = (df['lon'] >= bounds['lon'][0]) & (df['lon'] <= bounds['lon'][1]) & \
        (df['lat'] >= bounds['lat'][0]) & (df['lat'] <= bounds['lat'][1])
    sub = df[m].reset_index(drop=True)
    mag_r = sub['mag'].to_numpy(dtype=float)
    n_r = len(mag_r)
    if n_r < W * 3:
        print(f"{rname}: only {n_r} events, too few for W={W} background pool, skipping")
        continue
    bg_starts_r = background_pool_starts(n_r, W, n_target=30)
    print(f"{rname}: n_events={n_r}, bg windows={len(bg_starts_r)}")
    region_res = {}
    for norm_method in ['rank', 'robust']:
        bg_soft = {t: [] for t in taus}
        for s in bg_starts_r:
            end = s + W - 1
            pts = window_points(mag_r, end, W, norm_method)
            for t in taus:
                bg_soft[t].append(soft_cosD(pts, t))
        bg_soft_arrs = {t: np.array(v) for t, v in bg_soft.items()}
        tau_star_list = []
        for i in range(len(bg_starts_r)):
            zs = [(bg_soft_arrs[t][i] - bg_soft_arrs[t].mean()) /
                  (bg_soft_arrs[t].std() if bg_soft_arrs[t].std() > 1e-9 else 1.0)
                  for t in taus]
            tau_star_list.append(taus[int(np.argmax(zs))])
        mean_ts = float(np.mean(tau_star_list))
        med_ts = float(np.median(tau_star_list))
        print(f"  [{norm_method}] bg tau* mean={mean_ts:.3f} median={med_ts:.3f}")
        region_res[norm_method] = dict(mean_tau_star=mean_ts, median_tau_star=med_ts,
                                        n_bg=len(bg_starts_r))
    baseline_results[rname] = region_res

with open('/home/claude/quake_softmax/step3b_baseline.json', 'w') as f:
    json.dump(baseline_results, f, indent=2)
print("\nsaved step3b_correlation.json, step3b_baseline.json")
