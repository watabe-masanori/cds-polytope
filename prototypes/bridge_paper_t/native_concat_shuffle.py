#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""PL-27-native-v2: fixes the degeneracy found (2026-07-22) when
applying PL-27's block-shuffle null directly to already-native
multi-axis per-timestep data (protein order-parameter frames). The
root cause: Sensor.assign()/shape_vec()/cos_dist() depend only on the
SET of points, not their order, so shuffling whole native frames
(native_block_shuffle.py's block_shuffle_rows) can never change the
observed cosD -- there's nothing to combine, each frame already IS a
point.

The fix, analogous to strided_window_nd's role for scalar sequences:
concatenate K consecutive raw frames (at delay tau) into ONE combined
point of dimension K*d (d = number of native axes). NOW block-
shuffling the RAW frame sequence BEFORE this concatenation step
genuinely changes which raw frames combine into each embedded point
(except within a single block), so the resulting point SET really
does differ between the real trace and each null trial -- restoring
exactly the mechanism that made PL-27 work for audio/motion-capture's
scalar-sequence case."""
import numpy as np
from wcm_pl import greedy_descent_sensor, ClarityPoint, ClarityResult, ClaimMode, Sensor


def concat_frames(raw_points: np.ndarray, K: int, tau: int) -> np.ndarray:
    """raw_points: (N, d). Returns (N', K*d) where row i is the
    concatenation of raw_points[i], raw_points[i+tau], ...,
    raw_points[i+(K-1)*tau]. Direct frame-vector analog of
    wcm_pl.strided_window_nd (K plays tau's role there is dim; here
    dim of the OUTPUT sensor is K*d, and tau is the delay between the
    K frames combined into each point)."""
    raw = np.asarray(raw_points, dtype=float)
    n, d = raw.shape
    span = (K - 1) * tau + 1
    n_out = n - span + 1
    if n_out <= 0:
        raise ValueError(f"need >= {span} rows for K={K}, tau={tau}, got {n}")
    idx = np.arange(K) * tau
    return np.array([raw[i + idx].reshape(-1) for i in range(n_out)])


def block_shuffle_rows(raw_points: np.ndarray, block_size: int,
                        rng: np.random.Generator) -> np.ndarray:
    raw = np.asarray(raw_points, dtype=float)
    n, dim = raw.shape
    n_blocks = n // block_size
    if n_blocks < 2:
        raise ValueError(
            f"block_size={block_size} too large for {n} rows "
            f"(need at least 2 full blocks)")
    usable = n_blocks * block_size
    blocks = raw[:usable].reshape(n_blocks, block_size, dim)
    order = rng.permutation(n_blocks)
    shuffled = blocks[order].reshape(-1, dim)
    tail = raw[usable:]
    return np.concatenate([shuffled, tail], axis=0) if len(tail) else shuffled


def build_block_shuffle_noise_floor_concat(raw_points: np.ndarray, sensor: Sensor,
                                            K: int, tau: int, block_size: int,
                                            max_depth: int = 8, min_points: int = 12,
                                            norm_method: str = 'minmax',
                                            n_trials: int = 200,
                                            seed0: int = 95500):
    rng = np.random.default_rng(seed0)
    null_by_depth = {}
    for _ in range(n_trials):
        shuffled_raw = block_shuffle_rows(raw_points, block_size, rng)
        embedded = concat_frames(shuffled_raw, K, tau)
        trace = greedy_descent_sensor(embedded, sensor, max_depth, min_points, norm_method)
        for cp in trace:
            null_by_depth.setdefault(cp.depth, []).append(cp.observed_cosD)
    return null_by_depth


def depth_curve_sensor_block_shuffled_concat(raw_points: np.ndarray, sensor: Sensor,
                                              K: int, tau: int, block_size: int,
                                              max_depth: int = 8, min_points: int = 12,
                                              norm_method: str = 'minmax',
                                              n_null_trials: int = 200,
                                              seed0: int = 95500,
                                              claim_mode: ClaimMode = ClaimMode.SCREENING
                                              ) -> ClarityResult:
    embedded_real = concat_frames(raw_points, K, tau)
    trace = greedy_descent_sensor(embedded_real, sensor, max_depth, min_points, norm_method)
    null_by_depth = build_block_shuffle_noise_floor_concat(
        raw_points, sensor, K, tau, block_size, max_depth, min_points,
        norm_method, n_null_trials, seed0)
    enriched = []
    for cp in trace:
        pool = np.array(null_by_depth.get(cp.depth, []))
        if len(pool) < 5:
            enriched.append(cp)
            continue
        std = float(pool.std())
        z = float((cp.observed_cosD - pool.mean()) / std) if std > 1e-9 else float('nan')
        tail = float(np.mean(pool >= cp.observed_cosD)) if (not np.isnan(z) and z >= 0) \
            else float(np.mean(pool <= cp.observed_cosD))
        p = float(2.0 * min(tail, 1.0 - tail))
        enriched.append(ClarityPoint(depth=cp.depth, n_points=cp.n_points,
                                      observed_cosD=cp.observed_cosD,
                                      null_mean=float(pool.mean()), null_std=std,
                                      z=z, p_value=p))
    return ClarityResult(enriched, claim_mode=claim_mode, n_null_trials=n_null_trials)
