# Copyright (C) 2026 Watabe, Masanori and Kurado (Claude Sonnet 5)
# Part of the WCM-PL Bridge Paper V Addendum earthquake cross-domain
# SoftmaxSensor validation. Licensed under the GNU Affero General
# Public License v3.0 or later (AGPL-3.0-or-later).
# See https://www.gnu.org/licenses/agpl-3.0.html

"""
Step 4 (2026-07-25 session5): mechanistic derivation attempt for the
tau*-vs-structure-strength correlation found in step 3b.

The ACTUAL variational principle underlying SoftmaxSensor is the Gibbs
free-energy minimization (NOT literally Hamilton's least-action
principle -- flagged honestly to the user), already implicit in
soft_shape_vec()'s formula:

  p_i(v) = softmax(dot_i(v)/tau) = argmin_{p in simplex} [ E_p[-dot_i] - tau * H(p) ]

  i.e. per point i, softmax(z/tau) is exactly the minimizer of the free
  energy F[p] = <energy>_p - tau*entropy(p), with energy(v) = -dot_i(v).
  tau=0 -> minimize energy only -> hard argmax. tau->inf -> maximize
  entropy only -> uniform.

MECHANISTIC hypothesis for tau*: softmax_i(v)'s weight ratio between
the top-1 and top-2 vertex is exp(gap_i/tau), where
  gap_i = d_i(top1) - d_i(top2)  (per-point margin in dot-product units).
So tau ~ gap_i is the natural crossover scale where point i's soft
assignment starts to meaningfully deviate from hard. Testable
prediction: the WINDOW's optimal tau* should track the window's
TYPICAL per-point gap (mean or median gap over all points in the
window) -- NOT hard_z directly; hard_z vs tau* (already found,
robust-only) would then be an INDIRECT correlation, both driven by
this same underlying gap variable.
"""
import sys
sys.path.insert(0, '/home/claude/quake_softmax')
import numpy as np
import pandas as pd
import json
from scipy.stats import spearmanr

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


def hard_cosD(pts):
    assign = sensor.assign(pts)
    sv = sensor.shape_vec(assign)
    return sensor.cos_dist(sv)


def soft_cosD(pts, tau):
    sv = sensor.soft_shape_vec(pts, tau)
    return sensor.cos_dist(sv)


def mean_gap(pts):
    """mean over points of (top1 dot - top2 dot) against sensor vertices."""
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    unit = pts / norms
    dots = unit @ sensor.vertices().T
    sorted_dots = np.sort(dots, axis=1)[:, ::-1]
    gaps = sorted_dots[:, 0] - sorted_dots[:, 1]
    return float(np.mean(gaps)), float(np.median(gaps))


max_start = n_t - W
bg_starts = [k * (max_start // 40) for k in range(40) if 0 <= k * (max_start // 40) <= max_start]

results = {}
for norm_method in ['rank', 'robust']:
    bg_hard, bg_soft = [], {t: [] for t in taus}
    for s in bg_starts:
        end = s + W - 1
        pts = window_points(mag_t, end, W, norm_method)
        bg_hard.append(hard_cosD(pts))
        for t in taus:
            bg_soft[t].append(soft_cosD(pts, t))
    bg_hard = np.array(bg_hard)
    bg_hm, bg_hs = bg_hard.mean(), bg_hard.std()
    bg_soft_arrs = {t: np.array(v) for t, v in bg_soft.items()}
    bg_soft_stats = {t: (v.mean(), v.std()) for t, v in bg_soft_arrs.items()}

    hard_zs, tau_stars, mean_gaps, median_gaps = [], [], [], []
    for r in records:
        pts = window_points(mag_t, r['end'], W, norm_method)
        hz = (hard_cosD(pts) - bg_hm) / bg_hs if bg_hs > 1e-9 else float('nan')
        zs = []
        for t in taus:
            m, sd = bg_soft_stats[t]
            c = soft_cosD(pts, t)
            zs.append((c - m) / sd if sd > 1e-9 else float('nan'))
        peak_i = int(np.nanargmax(zs))
        mg, medg = mean_gap(pts)
        hard_zs.append(hz)
        tau_stars.append(taus[peak_i])
        mean_gaps.append(mg)
        median_gaps.append(medg)

    hard_zs = np.array(hard_zs); tau_stars = np.array(tau_stars)
    mean_gaps = np.array(mean_gaps); median_gaps = np.array(median_gaps)

    r1, p1 = spearmanr(mean_gaps, tau_stars)
    r2, p2 = spearmanr(mean_gaps, hard_zs)
    r3, p3 = spearmanr(median_gaps, tau_stars)

    print(f"\n[{norm_method}]")
    print(f"  mean_gap vs tau*:    rho={r1:.3f} p={p1:.4g}")
    print(f"  mean_gap vs hard_z:  rho={r2:.3f} p={p2:.4g}")
    print(f"  median_gap vs tau*:  rho={r3:.3f} p={p3:.4g}")
    print(f"  mean_gap range: [{mean_gaps.min():.4f}, {mean_gaps.max():.4f}]")

    # test candidate functional forms: tau* ~ a + b*mean_gap ; tau* ~ a / mean_gap
    from scipy.stats import pearsonr
    lin_r, lin_p = pearsonr(mean_gaps, tau_stars)
    inv_r, inv_p = pearsonr(1.0/np.maximum(mean_gaps,1e-6), tau_stars)
    log_r, log_p = pearsonr(np.log(mean_gaps+1e-6), np.log(tau_stars))
    print(f"  linear  tau* ~ a+b*gap        : Pearson r={lin_r:.3f} p={lin_p:.4g}")
    print(f"  inverse tau* ~ a+b/gap        : Pearson r={inv_r:.3f} p={inv_p:.4g}")
    print(f"  power   log(tau*) ~ a+b*log(gap): Pearson r={log_r:.3f} p={log_p:.4g}")

    results[norm_method] = dict(
        rho_gap_taustar=float(r1), p_gap_taustar=float(p1),
        rho_gap_hardz=float(r2), p_gap_hardz=float(p2),
        pearson_linear=float(lin_r), pearson_inverse=float(inv_r), pearson_logpower=float(log_r),
        mean_gap_range=[float(mean_gaps.min()), float(mean_gaps.max())],
        tau_star_range=[float(tau_stars.min()), float(tau_stars.max())],
    )

with open('/home/claude/quake_softmax/step4_gap_theory.json','w') as f:
    json.dump(results, f, indent=2)
print("\nsaved step4_gap_theory.json")
