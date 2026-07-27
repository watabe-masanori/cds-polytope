# SPDX-License-Identifier: AGPL-3.0-or-later
import sys
sys.path.insert(0, '/home/claude/quasicrystal')
from gen_icosian_ring_v2 import build_120_icosians, euclidean_norm2_exact, pq_add, pq_scale
from fractions import Fraction as Fr
from itertools import product
import numpy as np

icosians = build_120_icosians()
basis_idx = [63, 97, 57, 60, 83, 48, 100, 26]
basis8 = [icosians[i] for i in basis_idx]

coeff_range = range(-2, 3)
norm_counts = {}
all_norms = []
for coeffs in product(coeff_range, repeat=8):
    if all(c == 0 for c in coeffs):
        continue
    acc = [(Fr(0), Fr(0))] * 4
    for c, g in zip(coeffs, basis8):
        if c == 0:
            continue
        acc = [pq_add(a, pq_scale(v, c)) for a, v in zip(acc, g)]
    n2 = 2 * float(euclidean_norm2_exact(acc))
    all_norms.append(round(n2, 6))

all_norms = np.array(all_norms)
is_int = np.abs(all_norms - np.round(all_norms)) < 1e-6
rounded = np.round(all_norms).astype(int)
is_even = is_int & (rounded % 2 == 0)
print(f"Total nonzero combos: {len(all_norms)}")
print(f"Frac integer: {is_int.mean():.4f}  Frac EVEN integer: {is_even.mean():.4f}")

# distinct minimal-norm points (dedup by norm value, just census of shells)
for shell in [2, 4, 6]:
    cnt = int(np.sum(rounded == shell))
    print(f"  raw combo-count landing on norm^2={shell}: {cnt}")
print(f"  min nonzero norm^2 found: {rounded.min()}")
