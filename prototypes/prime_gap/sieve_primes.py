#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of the WCM-PL (Watabe-Claude Method) project.
# Copyright (C) 2026 Masanori Watabe & Kurado (Claude)

"""Sieve of Eratosthenes, N<=30,000,000. Saves prime gaps to gaps.npy.
Redo-from-scratch (session8): rebuilding the base dataset fresh rather
than trusting any surviving .npy files from prior (lost/rebuilt)
sessions, per user instruction to redo the WCM scan from scratch."""
import numpy as np
import time

N = 30_000_000

def sieve(n):
    is_prime = np.ones(n + 1, dtype=bool)
    is_prime[:2] = False
    for i in range(2, int(n**0.5) + 1):
        if is_prime[i]:
            is_prime[i*i::i] = False
    return np.nonzero(is_prime)[0]

t0 = time.time()
primes = sieve(N)
gaps = np.diff(primes).astype(np.float64)
t1 = time.time()

print(f"N={N:,}  primes found={len(primes):,}  gaps={len(gaps):,}  "
      f"time={t1-t0:.1f}s")
print(f"first 10 primes: {primes[:10]}")
print(f"last prime <= N: {primes[-1]}")
print(f"distinct gap values: {len(np.unique(gaps))}")
print(f"gap value counts (top 5): "
      f"{sorted(zip(*np.unique(gaps, return_counts=True)), key=lambda x: -x[1])[:5]}")

np.save('gaps.npy', gaps)
np.save('primes.npy', primes)
print("saved gaps.npy, primes.npy")
