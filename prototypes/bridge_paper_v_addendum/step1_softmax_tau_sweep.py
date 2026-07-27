# Copyright (C) 2026 Watabe, Masanori and Kurado (Claude Sonnet 5)
# Part of the WCM-PL Bridge Paper V Addendum earthquake cross-domain
# SoftmaxSensor validation. Licensed under the GNU Affero General
# Public License v3.0 or later (AGPL-3.0-or-later).
# See https://www.gnu.org/licenses/agpl-3.0.html

"""
Step 1 (2026-07-25 session5): SoftmaxSensor tau-sweep applied to the
n=31 escalating/non-escalating Tohoku-region M6.0+ cluster
discrimination test (originally: hard-assignment Mann-Whitney U,
NOT significant -- rank p=0.417, robust p=0.257).

Goal: re-test the SAME discrimination question using soft assignment
(soft_shape_vec / SoftmaxSensor) across a tau grid, to see whether the
earlier null result was genuine absence of signal, or a hard-argmax
detection-power ceiling.

Design choices (all fixed BEFORE looking at any result):
  - Region: Tohoku (lon 140.5-145.0E, lat 36.0-40.5N), same as prior session
  - Feature: magnitude sequence, Takens-embedded via strided_window_nd
    (dim=5, tau_embed=1) -> D5Sensor (5D, 40 vertices), matching the
    sensor used for the original magnitude-sequence PL-27/28 test
  - Window width: W=2000 (the width that showed genuine hard-assignment
    structure in the width-scan), fixed end at each cluster's last event
  - Cluster definition: identical to before -- merge M>=6.0 events within
    300 catalog-positions into one cluster; exclude the 2011 M9.0
    mainshock's own cluster; label 'escalates' if a larger event follows
    within 3000 subsequent events
  - Background pool: up to 40 non-overlapping W=2000 windows sampled
    across the full Tohoku catalog (same design as the width-scan)
  - tau grid: [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
    (log-ish spacing spanning "much harder than hard-limit-useful" to
    "washed out to uniform"), chosen a priori from the causal-set
    session's finding that the optimal tau there was ~0.10-0.15
  - All 3 normalizations (minmax/rank/robust) run in parallel; only
    cross-normalization-AGREEING results are trusted, per established rule
"""
import sys
sys.path.insert(0, '/home/claude/quake_softmax')
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

exec(open('/home/claude/quake_softmax/wcm_pl_v2_1_PL27_28.py').read().split("def _demo()")[0])
# ^ load the framework classes/functions only, skip the demo/report tail

print("=== Step 1: loading JMA catalog, Tohoku region ===")
df = pd.read_csv('/mnt/user-data/uploads/JMA_Japan1998_2023_.csv',
                  usecols=['datetime', 'lon', 'lat', 'dep', 'mag'])
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.sort_values('datetime').reset_index(drop=True)

mask = (df['lon'] >= 140.5) & (df['lon'] <= 145.0) & \
       (df['lat'] >= 36.0) & (df['lat'] <= 40.5)
region = df[mask].reset_index(drop=True)
mag = region['mag'].to_numpy(dtype=float)
n_events = len(mag)
print(f"Tohoku region events: {n_events}")

# mainshock index (2011-03-11 M9.0) for exclusion
mainshock_mask = (region['datetime'] >= '2011-03-11') & (region['datetime'] < '2011-03-12') & (region['mag'] >= 8.5)
mainshock_idx = region.index[mainshock_mask]
mainshock_idx = int(mainshock_idx[0]) if len(mainshock_idx) else None
print(f"mainshock idx: {mainshock_idx}, mag={mag[mainshock_idx] if mainshock_idx is not None else None}")

# --- cluster identification: M>=6.0 events merged within 300 positions ---
big_idx = np.where(mag >= 6.0)[0]
clusters = []
cur = [big_idx[0]]
for i in big_idx[1:]:
    if i - cur[-1] <= 300:
        cur.append(i)
    else:
        clusters.append(cur)
        cur = [i]
clusters.append(cur)
print(f"raw M6.0+ clusters found: {len(clusters)}")

# exclude the cluster containing the mainshock itself
def cluster_contains(cl, idx):
    return idx is not None and cl[0] - 300 <= idx <= cl[-1] + 300

clusters = [cl for cl in clusters if not (mainshock_idx is not None and mainshock_idx in range(cl[0], cl[-1] + 1))]
print(f"clusters after excluding mainshock's own cluster: {len(clusters)}")

W = 2000
records = []
for cl in clusters:
    end = cl[-1]
    if end - W + 1 < 0:
        continue  # not enough lookback history
    # escalation label: larger event within next 3000 events after cluster end
    cluster_max = mag[cl[0]:cl[-1] + 1].max()
    future = mag[end + 1: end + 1 + 3000]
    escalates = bool(len(future) and future.max() > cluster_max)
    records.append(dict(end=end, cluster_max=cluster_max, escalates=escalates))

print(f"usable clusters (>= W lookback available): {len(records)}")
n_esc = sum(r['escalates'] for r in records)
print(f"escalating: {n_esc}, non-escalating: {len(records) - n_esc}")

import json
recs_clean = [dict(end=int(r['end']), cluster_max=float(r['cluster_max']),
                    escalates=bool(r['escalates'])) for r in records]
with open('/home/claude/quake_softmax/clusters.json', 'w') as f:
    json.dump(dict(mainshock_idx=int(mainshock_idx), W=W, records=recs_clean), f, indent=2)
print("saved clusters.json")

# ============================================================
# Background pool: up to 40 non-overlapping W-width windows
# sampled across the full Tohoku catalog (same design as the
# earlier width-scan session)
# ============================================================
print("\n=== building background window pool ===")
max_start = n_events - W
n_bg_target = 40
bg_starts = []
stride = max_start // n_bg_target
for k in range(n_bg_target):
    s = k * stride
    if 0 <= s <= max_start:
        bg_starts.append(s)
print(f"background windows: {len(bg_starts)}")

# ============================================================
# Sensor + statistic definitions
# ============================================================
sensor = D5Sensor(axis_names=['m0', 'm1', 'm2', 'm3', 'm4'])
taus = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
norm_methods = ['minmax', 'rank', 'robust']


def window_points(end_idx, W, norm_method):
    raw = mag[end_idx - W + 1: end_idx + 1]
    pts_raw = strided_window_nd(raw, dim=5, tau=1)
    return _normalize_pts(pts_raw, norm_method)


def hard_cosD(pts):
    assign = sensor.assign(pts)
    sv = sensor.shape_vec(assign)
    return sensor.cos_dist(sv)


def soft_cosD(pts, tau):
    sv = sensor.soft_shape_vec(pts, tau)
    return sensor.cos_dist(sv)


results = {}
for norm_method in norm_methods:
    print(f"\n--- norm_method={norm_method} ---")
    bg_hard = []
    bg_soft = {t: [] for t in taus}
    for s in bg_starts:
        end = s + W - 1
        pts = window_points(end, W, norm_method)
        bg_hard.append(hard_cosD(pts))
        for t in taus:
            bg_soft[t].append(soft_cosD(pts, t))
    bg_hard = np.array(bg_hard)
    bg_hard_mean, bg_hard_std = bg_hard.mean(), bg_hard.std()
    bg_soft_stats = {t: (np.mean(v), np.std(v)) for t, v in bg_soft.items()}
    print(f"bg_hard mean={bg_hard_mean:.4f} std={bg_hard_std:.4f}")

    esc_hard_z, nonesc_hard_z = [], []
    esc_soft_peak_z, nonesc_soft_peak_z = [], []
    esc_soft_tau_star, nonesc_soft_tau_star = [], []
    for r in records:
        pts = window_points(r['end'], W, norm_method)
        hz = (hard_cosD(pts) - bg_hard_mean) / bg_hard_std if bg_hard_std > 1e-9 else float('nan')
        soft_zs = []
        for t in taus:
            m, sd = bg_soft_stats[t]
            c = soft_cosD(pts, t)
            z = (c - m) / sd if sd > 1e-9 else float('nan')
            soft_zs.append(z)
        peak_i = int(np.nanargmax(soft_zs))
        peak_z = soft_zs[peak_i]
        tau_star = taus[peak_i]
        if r['escalates']:
            esc_hard_z.append(hz)
            esc_soft_peak_z.append(peak_z)
            esc_soft_tau_star.append(tau_star)
        else:
            nonesc_hard_z.append(hz)
            nonesc_soft_peak_z.append(peak_z)
            nonesc_soft_tau_star.append(tau_star)

    u_hard, p_hard = mannwhitneyu(esc_hard_z, nonesc_hard_z, alternative='two-sided')
    u_soft, p_soft = mannwhitneyu(esc_soft_peak_z, nonesc_soft_peak_z, alternative='two-sided')
    u_tau, p_tau = mannwhitneyu(esc_soft_tau_star, nonesc_soft_tau_star, alternative='two-sided')

    print(f"HARD:      esc mean_z={np.mean(esc_hard_z):.3f}  nonesc mean_z={np.mean(nonesc_hard_z):.3f}  MWU p={p_hard:.4f}")
    print(f"SOFT peak: esc mean_z={np.mean(esc_soft_peak_z):.3f}  nonesc mean_z={np.mean(nonesc_soft_peak_z):.3f}  MWU p={p_soft:.4f}")
    print(f"tau*:      esc mean={np.mean(esc_soft_tau_star):.3f}  nonesc mean={np.mean(nonesc_soft_tau_star):.3f}  MWU p={p_tau:.4f}")

    results[norm_method] = dict(
        p_hard=float(p_hard), p_soft_peak=float(p_soft), p_tau_star=float(p_tau),
        esc_hard_mean=float(np.mean(esc_hard_z)), nonesc_hard_mean=float(np.mean(nonesc_hard_z)),
        esc_soft_mean=float(np.mean(esc_soft_peak_z)), nonesc_soft_mean=float(np.mean(nonesc_soft_peak_z)),
        esc_tau_mean=float(np.mean(esc_soft_tau_star)), nonesc_tau_mean=float(np.mean(nonesc_soft_tau_star)),
    )

with open('/home/claude/quake_softmax/step1_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("\n=== saved step1_results.json ===")
print(json.dumps(results, indent=2))
