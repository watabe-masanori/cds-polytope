# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Fix for the E8-purity bug found in the prior session's icosian-ring
construction. Root cause (identified via Baez "From the Icosahedron to
E8" + Fang & Irwin arXiv:1511.07786): the E8-defining quadratic form on
the icosian ring is NOT ||physical||^2 + ||internal||^2 (naive sum of
squared Galois-conjugate embeddings, which the prior session used).

The correct relationship: for an icosian's quaternionic norm
|q|^2 = A + B*sqrt(5) (A,B rational), the EUCLIDEAN (E8-lattice-defining)
norm is ||q||^2 = A + B (a DIFFERENT rational combination, not 2A).

Per-coordinate, if a real quaternion component is written value = p + q*tau
(tau=(1+sqrt5)/2, p,q rational), converting to the sqrt(5) basis:
  value = (p + q/2) + (q/2)*sqrt(5)  =>  A_component = p+q/2, B_component = q/2
so summing the quaternionic norm's A,B over the 4 components and forming
A+B gives, per component: (p+q/2)+(q/2) = p+q, i.e. per-component
contribution to the correct Euclidean norm^2 is:
    (p+q)^2 + q^2        [NOT p^2 + q^2*tau^2-cross terms from phys^2+int^2]
This is verified against Fang & Irwin's explicit statement "the Euclidean
norm of q is A+B" (quaternionic norm A+B*sqrt5).
"""
import numpy as np
from fractions import Fraction as Fr
from itertools import combinations, product
import random

TAU = (1 + 5**0.5) / 2

def pq_add(u, v):
    return (u[0]+v[0], u[1]+v[1])

def pq_scale(u, n):
    return (u[0]*n, u[1]*n)

def build_120_icosians():
    """Each icosian = tuple of 4 (p,q) Fraction pairs, value_i = p+q*tau."""
    icosians = []
    H = Fr(1, 2)
    # Type A: (+-1,0,0,0) and permutations -- 8 points
    for pos in range(4):
        for s in (1, -1):
            vec = [(Fr(0), Fr(0))] * 4
            vec[pos] = (Fr(s), Fr(0))
            icosians.append(tuple(vec))
    # Type B: (+-1/2,+-1/2,+-1/2,+-1/2) -- 16 points
    for signs in product([1, -1], repeat=4):
        vec = tuple((Fr(s, 2), Fr(0)) for s in signs)
        icosians.append(vec)
    # Type C: 1/2*(+-tau,+-1,+-sigma,0) and EVEN permutations of the 4 coords
    # sigma = tau - 1  => in (p,q) form: sigma = (-1, 1)
    # tau              => (0, 1)
    # 1                => (1, 0)
    # base pattern uses positions (tau, 1, sigma, 0) in THIS order, and all
    # even permutations of the 4 slots.
    base_vals = [(Fr(0), Fr(1)), (Fr(1), Fr(0)), (Fr(-1), Fr(1)), (Fr(0), Fr(0))]  # tau,1,sigma,0
    perms = []
    from itertools import permutations
    seen = set()
    for perm in permutations(range(4)):
        # even permutation check via parity of the permutation
        # compute parity by counting inversions
        inv = sum(1 for i in range(4) for j in range(i+1, 4) if perm[i] > perm[j])
        if inv % 2 == 0:
            perms.append(perm)
    for perm in perms:
        for signs in product([1, -1], repeat=3):  # signs for tau,1,sigma slots only (0 has no sign)
            # apply signs to the 3 nonzero base values, keep 0 as is
            vals = []
            si = 0
            for bv in base_vals:
                if bv == (Fr(0), Fr(0)):
                    vals.append(bv)
                else:
                    s = signs[si]; si += 1
                    vals.append((bv[0]*s, bv[1]*s))
            reordered = [vals[perm[i]] for i in range(4)]
            vec = tuple(pq_scale(v, Fr(1,2)) for v in reordered)
            icosians.append(vec)
    return icosians


def euclidean_norm2_exact(vec):
    """Correct E8-defining norm^2 (up to the known overall x2 scale vs the
    'unit icosian'=quaternionic-norm-1 convention). Returns exact Fraction."""
    total = Fr(0)
    for (p, q) in vec:
        total += (p + q) ** 2 + q ** 2
    return total


def naive_wrong_norm2(vec):
    """The prior session's (incorrect) formula: ||phys||^2 + ||int||^2."""
    tau = TAU
    sigma_num = 1 - tau  # 1 - tau (Galois conjugate of tau)
    phys = np.array([float(p) + float(q) * tau for (p, q) in vec])
    intl = np.array([float(p) + float(q) * sigma_num for (p, q) in vec])
    return float(np.dot(phys, phys) + np.dot(intl, intl))


if __name__ == '__main__':
    icosians = build_120_icosians()
    print(f"Built {len(icosians)} icosians (expect 120)")

    # sanity: all should have quaternionic norm 1 (unit icosians)
    def quat_norm2(vec):
        # a^2+b^2+c^2+d^2 numerically
        return sum((float(p) + float(q) * TAU) ** 2 for (p, q) in vec)

    qnorms = [quat_norm2(v) for v in icosians]
    print(f"quaternionic norm^2 range: [{min(qnorms):.6f}, {max(qnorms):.6f}] (expect all ~1.0)")

    enorms = [float(euclidean_norm2_exact(v)) for v in icosians]
    print(f"corrected Euclidean norm^2 (per unit icosian) range: [{min(enorms):.6f}, {max(enorms):.6f}]")
    print(f"  unique values: {sorted(set(round(e,6) for e in enorms))}")

    wnorms = [naive_wrong_norm2(v) for v in icosians]
    print(f"prior (wrong) phys^2+int^2 norm range: [{min(wnorms):.6f}, {max(wnorms):.6f}]")

    # === Test on actual ring points (integer combinations of generators) ===
    print("\n=== Testing ring points (sums of generators) ===")
    random.seed(42)
    n_points = 3000
    correct_norms2 = []
    wrong_norms2 = []
    pts_pq = []
    for _ in range(n_points):
        k = random.randint(2, 6)
        gens = random.sample(icosians, k)
        coeffs = [random.randint(-2, 2) for _ in range(k)]
        # sum coeff*gen component-wise in (p,q) fraction space
        acc = [(Fr(0), Fr(0))] * 4
        for c, g in zip(coeffs, gens):
            acc = [pq_add(a, pq_scale(v, c)) for a, v in zip(acc, g)]
        pts_pq.append(tuple(acc))
        correct_norms2.append(2 * float(euclidean_norm2_exact(acc)))  # x2 scale to match E8 root norm=2 convention
        wrong_norms2.append(naive_wrong_norm2(acc))

    correct_norms2 = np.array(correct_norms2)
    wrong_norms2 = np.array(wrong_norms2)

    def frac_even(arr, tol=1e-6):
        rounded = np.round(arr)
        is_int = np.abs(arr - rounded) < tol
        is_even = is_int & (np.abs(rounded % 2) < tol)
        return is_int.mean(), is_even.mean()

    ci, ce = frac_even(correct_norms2)
    wi, we = frac_even(wrong_norms2)
    print(f"CORRECTED formula: frac integer={ci:.3f}, frac EVEN integer={ce:.3f}  (want both ~1.0)")
    print(f"WRONG (prior)     : frac integer={wi:.3f}, frac EVEN integer={we:.3f}")
    print(f"\nSample corrected norms (first 20): {sorted(correct_norms2)[:20]}")
