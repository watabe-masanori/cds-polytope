# SPDX-License-Identifier: AGPL-3.0-or-later
import sys
sys.path.insert(0, '/home/claude/quasicrystal')
from gen_icosian_ring_v2 import build_120_icosians, euclidean_norm2_exact, pq_add, pq_scale
from fractions import Fraction as Fr
from itertools import product
import numpy as np

icosians = build_120_icosians()

# Systematic small-coefficient enumeration using a SUBSET of 8 generators
# chosen for Z-independence (heuristic: take 8 icosians spanning distinct
# "types" so their (p,q) component patterns are linearly independent).
basis8 = icosians[0:4] + icosians[8:12]  # 4 from type-A, 4 from type-B
# Verify linear independence numerically (8x8 matrix over R via (p,q)->p+q*tau flattening)
TAU = (1+5**0.5)/2
M = np.array([[float(p)+float(q)*TAU for (p,q) in g] for g in basis8])
print("basis rank:", np.linalg.matrix_rank(M), "(want 8)")

coeff_range = range(-2, 3)
seen_norms = {}
count = 0
for coeffs in product(coeff_range, repeat=8):
    if all(c == 0 for c in coeffs):
        continue
    acc = [(Fr(0), Fr(0))] * 4
    for c, g in zip(coeffs, basis8):
        if c == 0:
            continue
        acc = [pq_add(a, pq_scale(v, c)) for a, v in zip(acc, g)]
    n2 = 2 * float(euclidean_norm2_exact(acc))
    n2r = round(n2)
    seen_norms[n2r] = seen_norms.get(n2r, 0) + 1
    count += 1

print(f"Total nonzero combos tested: {count}")
for k in sorted(seen_norms)[:8]:
    print(f"  norm^2={k}: {seen_norms[k]} combos hit this shell (raw combo count, not dedup'd)")
