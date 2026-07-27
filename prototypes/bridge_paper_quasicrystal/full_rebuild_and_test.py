# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Full rebuild: regenerate the icosian-ring cut-and-project quasicrystal
using the SAME construction as the prior session (random subsets of the
120 unit icosians, integer coefficients in [-2,2]) but now verify E8
purity with the CORRECTED norm formula, then rerun the Cell600Sensor
windowed occupancy test on the internal-norm-selected physical-space
points.
"""
import sys, random
sys.path.insert(0, '/home/claude/quasicrystal')
from gen_icosian_ring_v2 import build_120_icosians, euclidean_norm2_exact, pq_add, pq_scale
from fractions import Fraction as Fr
import numpy as np

TAU = (1 + 5 ** 0.5) / 2
SIGMA_CONJ = 1 - TAU  # Galois conjugate of tau

icosians = build_120_icosians()
random.seed(7)

N_POINTS = 12000
pts_pq = []
for _ in range(N_POINTS):
    k = random.randint(2, 6)
    gens = random.sample(icosians, k)
    coeffs = [random.randint(-2, 2) for _ in range(k)]
    acc = [(Fr(0), Fr(0))] * 4
    for c, g in zip(coeffs, gens):
        if c == 0:
            continue
        acc = [pq_add(a, pq_scale(v, c)) for a, v in zip(acc, g)]
    pts_pq.append(tuple(acc))

# dedupe exact duplicates (as exact fraction tuples)
pts_pq = list(set(pts_pq))
print(f"Generated {len(pts_pq)} distinct ring points")

# purity check with CORRECTED formula
norms2 = np.array([2 * float(euclidean_norm2_exact(v)) for v in pts_pq])
nonzero = norms2[norms2 > 1e-9]
is_int = np.abs(nonzero - np.round(nonzero)) < 1e-6
is_even = is_int & (np.round(nonzero).astype(int) % 2 == 0)
print(f"Nonzero points: {len(nonzero)}")
print(f"Frac integer norm^2: {is_int.mean():.4f}")
print(f"Frac EVEN integer norm^2 (E8 purity criterion): {is_even.mean():.4f}")

# physical / internal embeddings (unchanged from prior session's design)
phys = np.array([[float(p) + float(q) * TAU for (p, q) in v] for v in pts_pq])
intl = np.array([[float(p) + float(q) * SIGMA_CONJ for (p, q) in v] for v in pts_pq])
int_norm = np.linalg.norm(intl, axis=1)

print(f"\nPhysical-space point cloud shape: {phys.shape}")
print(f"Internal-norm range: [{int_norm.min():.3f}, {int_norm.max():.3f}], "
      f"mean={int_norm.mean():.3f}")

np.save('/home/claude/quasicrystal/phys_points.npy', phys)
np.save('/home/claude/quasicrystal/int_norms.npy', int_norm)
print("\nSaved phys_points.npy, int_norms.npy")
