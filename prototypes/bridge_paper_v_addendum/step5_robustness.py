# Copyright (C) 2026 Watabe, Masanori and Kurado (Claude Sonnet 5)
# Part of the WCM-PL Bridge Paper V Addendum earthquake cross-domain
# SoftmaxSensor validation. Licensed under the GNU Affero General
# Public License v3.0 or later (AGPL-3.0-or-later).
# See https://www.gnu.org/licenses/agpl-3.0.html

"""
Step 5 (2026-07-25 session5): robustness check of the tau*~gap
equation across more functional forms and gap summary statistics,
for BOTH rank and robust normalization (rank did not confirm the
mean-gap linear form; testing whether a different summary statistic
or functional form fares better, or whether rank genuinely shows no
such relationship at all).
"""
import sys
sys.path.insert(0, '/home/claude/quake_softmax')
import numpy as np
import pandas as pd
import json
from scipy.stats import spearmanr, pearsonr

exec(open('/home/claude/quake_softmax/wcm_pl_v2_1_PL27_28.py').read().split("def _demo()")[0])

df = pd.read_csv('/mnt/user-data/uploads/JMA_Japan1998_2023_.csv',
                  usecols=['datetime', 'lon', 'lat', 'dep', 'mag'])
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.sort_values('datetime').reset_index(drop=True)
mask_t = (df['lon'] >= 140.5) & (df['lon'] <= 145.0) & \
         (df['lat'] >= 36.0) & (df['lat'] <= 40.5)
tohoku = df[mask_t].reset_index(drop=True)
mag_t = tohoku['mag'].to_numpy(dtype=float)
n_t = len(mag_t)

with open('/home/claude/quake_softmax/clusters.json') as f:
    cl = json.load(f)
records = cl['records']

W = 2000
sensor = D5Sensor(axis_names=['m0', 'm1', 'm2', 'm3', 'm4'])
taus = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]


def window_points(mag_arr, end_idx, W, norm_method):
    raw = mag_arr[end_idx - W + 1: end_idx + 1]
    pts_raw = strided_window_nd(raw, dim=5, tau=1)
    return _normalize_pts(pts_raw, norm_method)


def soft_cosD(pts, tau):
    sv = sensor.soft_shape_vec(pts, tau)
    return sensor.cos_dist(sv)


def hard_cosD(pts):
    a = sensor.assign(pts); sv = sensor.shape_vec(a); return sensor.cos_dist(sv)


def gap_stats(pts):
    """returns mean, median, Q25, std of per-point top1-top2 gap,
    plus Shannon entropy of the hard occupancy distribution."""
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    unit = pts / norms
    dots = unit @ sensor.vertices().T
    sd = np.sort(dots, axis=1)[:, ::-1]
    gaps = sd[:, 0] - sd[:, 1]
    a = sensor.assign(pts)
    sv = sensor.shape_vec(a)
    p = sv[sv > 0]
    ent = float(-(p * np.log(p)).sum())
    return dict(mean=float(gaps.mean()), median=float(np.median(gaps)),
                q25=float(np.percentile(gaps, 25)), std=float(gaps.std()),
                entropy=ent)


max_start = n_t - W
bg_starts = [k * (max_start // 40) for k in range(40) if 0 <= k * (max_start // 40) <= max_start]

for norm_method in ['rank', 'robust']:
    print(f"\n============ {norm_method} ============")
    bg_soft = {t: [] for t in taus}
    for s in bg_starts:
        end = s + W - 1
        pts = window_points(mag_t, end, W, norm_method)
        for t in taus:
            bg_soft[t].append(soft_cosD(pts, t))
    bg_soft_arrs = {t: np.array(v) for t, v in bg_soft.items()}
    bg_soft_stats = {t: (v.mean(), v.std()) for t, v in bg_soft_arrs.items()}

    tau_stars, gstats_all = [], []
    for r in records:
        pts = window_points(mag_t, r['end'], W, norm_method)
        zs = []
        for t in taus:
            m, sd = bg_soft_stats[t]
            c = soft_cosD(pts, t)
            zs.append((c - m) / sd if sd > 1e-9 else float('nan'))
        peak_i = int(np.nanargmax(zs))
        tau_stars.append(taus[peak_i])
        gstats_all.append(gap_stats(pts))

    tau_stars = np.array(tau_stars)
    for key in ['mean', 'median', 'q25', 'std', 'entropy']:
        x = np.array([g[key] for g in gstats_all])
        rho, p = spearmanr(x, tau_stars)
        lin_r, lin_p = pearsonr(x, tau_stars)
        # quadratic fit R^2
        try:
            coeffs = np.polyfit(x, tau_stars, 2)
            pred = np.polyval(coeffs, x)
            ss_res = np.sum((tau_stars - pred) ** 2)
            ss_tot = np.sum((tau_stars - tau_stars.mean()) ** 2)
            r2_quad = 1 - ss_res / ss_tot
        except Exception:
            r2_quad = float('nan')
        # log-log (power law), only if x>0 and tau_stars>0
        if np.all(x > 0):
            log_r, log_p = pearsonr(np.log(x), np.log(tau_stars))
        else:
            log_r, log_p = float('nan'), float('nan')
        print(f"[{key:8s}] spearman rho={rho:+.3f} p={p:.3g} | "
              f"linear r={lin_r:+.3f}(p={lin_p:.3g}, R2={lin_r**2:.3f}) | "
              f"quad R2={r2_quad:.3f} | loglog r={log_r:+.3f}(p={log_p:.3g})")
