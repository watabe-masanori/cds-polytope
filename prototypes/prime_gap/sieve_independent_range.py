#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of the WCM-PL (Watabe-Claude Method) project.
# Copyright (C) 2026 Masanori Watabe & Kurado (Claude)

"""Independent-range robustness check: sieve [1e8, 1.3e8), no overlap
with the main N<=30M dataset, to verify Step1's core finding is not a
range-specific artifact."""
import numpy as np
import time

LO, HI = 100_000_000, 130_000_000

def segmented_sieve(lo, hi):
    limit = int(hi**0.5) + 1
    base_is_prime = np.ones(limit + 1, dtype=bool)
    base_is_prime[:2] = False
    for i in range(2, int(limit**0.5) + 1):
        if base_is_prime[i]:
            base_is_prime[i*i::i] = False
    base_primes = np.nonzero(base_is_prime)[0]

    size = hi - lo
    seg_is_prime = np.ones(size, dtype=bool)
    for p in base_primes:
        start = max(p * p, ((lo + p - 1) // p) * p)
        seg_is_prime[start - lo::p] = False
    return np.nonzero(seg_is_prime)[0] + lo

t0 = time.time()
primes = segmented_sieve(LO, HI)
gaps = np.diff(primes).astype(np.float64)
t1 = time.time()
print(f"range=[{LO:,},{HI:,})  primes={len(primes):,}  gaps={len(gaps):,}  time={t1-t0:.1f}s")
np.save('gaps_indep_100M_130M.npy', gaps)
print("saved gaps_indep_100M_130M.npy")
