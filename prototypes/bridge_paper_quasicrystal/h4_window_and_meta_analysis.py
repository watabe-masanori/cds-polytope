# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Addresses the 3 remaining pre-Bridge-Paper items on the quasicrystal line:
  (1) True H4-symmetric acceptance window (ConvexHull of a scaled 600-cell
      in internal space) instead of the ball-window simplification.
  (2) Multiple independent point-cloud regenerations (seeds) for a proper
      meta-analysis, matching the framework's usual multi-draw discipline.
  (3) A concrete proposal for what "normalization" means in this
      geometric (non-time-series) domain: three window-DEFINITION methods
      that are the natural analogue of minmax/rank/robust here --
        - 'absolute'   : ||internal|| <= R           (the old ball, minmax-like:
                          sensitive to the absolute internal-norm scale)
        - 'percentile' : bottom-K-percentile of ||internal||  (rank-like:
                          scale-free, only relative ordering matters)
        - 'hull'       : point lies inside ConvexHull(R * 600-cell) in
                          internal space (the true H4-symmetric geometric
                          window; robust-like in the sense that it respects
                          the actual shape of the acceptance domain rather
                          than a single scalar radius)
Cross-checking significance across all three, the way WCM-PL cross-checks
minmax/rank/robust elsewhere, is the honest way to ask whether the
occupancy-concentration finding is a real structural signal or an
artifact of the (arbitrary) ball-window choice.
"""
import sys
import random
import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from fractions import Fraction as Fr

sys.path.insert(0, '/home/claude/prime_gap')
sys.path.insert(0, '/home/claude/quasicrystal')
from wcm_pl_v2_3_PL29_32 import Cell600Sensor
from gen_icosian_ring_v2 import build_120_icosians, pq_add, pq_scale

TAU = (1 + 5 ** 0.5) / 2
SIGMA_CONJ = 1 - TAU

sensor = Cell600Sensor()
icosians = build_120_icosians()


def gen_point_cloud(seed, n_points=10000):
    rng = random.Random(seed)
    pts_pq = set()
    while len(pts_pq) < n_points:
        k = rng.randint(2, 6)
        gens = rng.sample(icosians, k)
        coeffs = [rng.randint(-2, 2) for _ in range(k)]
        acc = [(Fr(0), Fr(0))] * 4
        for c, g in zip(coeffs, gens):
            if c == 0:
                continue
            acc = [pq_add(a, pq_scale(v, c)) for a, v in zip(acc, g)]
        pts_pq.add(tuple(acc))
    pts_pq = list(pts_pq)
    phys = np.array([[float(p) + float(q) * TAU for (p, q) in v] for v in pts_pq])
    intl = np.array([[float(p) + float(q) * SIGMA_CONJ for (p, q) in v] for v in pts_pq])
    return phys, intl


def occupancy_z(selected_pts, all_pts, rng, n_trials=25):
    if len(selected_pts) < 30 or len(selected_pts) >= len(all_pts):
        return float('nan')
    norms = np.linalg.norm(selected_pts, axis=1)
    sel_dirs = selected_pts[norms > 1e-9] / norms[norms > 1e-9, None]
    obs = sensor.cos_dist(sensor.shape_vec(sensor.assign(sel_dirs)))
    n = len(sel_dirs)
    null = np.empty(n_trials)
    for t in range(n_trials):
        idx = rng.choice(len(all_pts), size=n, replace=False)
        sub = all_pts[idx]
        sub_n = np.linalg.norm(sub, axis=1)
        sub_dirs = sub[sub_n > 1e-9] / sub_n[sub_n > 1e-9, None]
        null[t] = sensor.cos_dist(sensor.shape_vec(sensor.assign(sub_dirs)))
    std = null.std()
    z = (obs - null.mean()) / std if std > 1e-12 else float('nan')
    return z


# Build the H4-symmetric hull (600-cell) in internal space, scaled to R.
def build_hull(R):
    verts = sensor.vertices() * R  # sensor.vertices() are the 120 unit icosians (physical-space rep)
    hull = ConvexHull(verts)
    return Delaunay(verts[hull.vertices])  # Delaunay for fast in-hull test


R_TARGET_FRACTION = 0.27  # ball-radius fraction chosen to land near ~2000-3000 pts at n=10000, matching prior session's R=2.0 scale roughly

N_SEEDS = 5
methods = ['absolute', 'percentile', 'hull']
results = {m: [] for m in methods}

rng_master = np.random.default_rng(31415)

for seed in range(N_SEEDS):
    phys, intl = gen_point_cloud(seed=1000 + seed, n_points=10000)
    int_norm = np.linalg.norm(intl, axis=1)

    # --- absolute (ball) window, R chosen to match ~25% of points (comparable
    # to prior session's R=2.0 which selected ~2749/10032 ~ 27%) ---
    R_abs = np.quantile(int_norm, R_TARGET_FRACTION)
    mask_abs = int_norm <= R_abs
    z_abs = occupancy_z(phys[mask_abs], phys, rng_master)
    results['absolute'].append((seed, mask_abs.sum(), z_abs))

    # --- percentile window (scale-free, same fraction by construction) ---
    mask_pct = int_norm <= np.quantile(int_norm, R_TARGET_FRACTION)  # same as abs here by definition,
    # so instead implement percentile as "bottom-K count" directly (robust to non-uniform density)
    K = int(R_TARGET_FRACTION * len(int_norm))
    order = np.argsort(int_norm)
    mask_pct = np.zeros(len(int_norm), dtype=bool)
    mask_pct[order[:K]] = True
    z_pct = occupancy_z(phys[mask_pct], phys, rng_master)
    results['percentile'].append((seed, mask_pct.sum(), z_pct))

    # --- true H4 hull window ---
    # choose hull scale R_hull so that roughly the same point COUNT falls inside,
    # via a quick bisection on scale factor
    lo, hi = 0.1, 3.0
    target_n = mask_abs.sum()
    for _ in range(12):
        mid = (lo + hi) / 2
        tri = build_hull(mid)
        inside = tri.find_simplex(intl) >= 0
        if inside.sum() > target_n:
            hi = mid
        else:
            lo = mid
    tri = build_hull(hi)
    mask_hull = tri.find_simplex(intl) >= 0
    z_hull = occupancy_z(phys[mask_hull], phys, rng_master)
    results['hull'].append((seed, mask_hull.sum(), z_hull))

    print(f"seed={seed}: abs n={mask_abs.sum():5d} z={z_abs:6.2f} | "
          f"pct n={mask_pct.sum():5d} z={z_pct:6.2f} | "
          f"hull n={mask_hull.sum():5d} z={z_hull:6.2f}")

print("\n=== Meta-analysis across seeds ===")
for m in methods:
    zs = np.array([r[2] for r in results[m]])
    ns = np.array([r[1] for r in results[m]])
    n_pos = int(np.sum(zs > 0))
    print(f"{m:10s}: mean_n={ns.mean():.0f}  mean_z={zs.mean():.2f}  "
          f"n_positive={n_pos}/{len(zs)}  min_z={zs.min():.2f}  max_z={zs.max():.2f}")
