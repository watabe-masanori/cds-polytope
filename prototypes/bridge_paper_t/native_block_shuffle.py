#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""PL-27-native: row-block-shuffle null for sequences that are ALREADY
multi-axis / native-dimension (e.g. protein order-parameter frames,
one 5-vector per timestep; EEG per-epoch feature vectors) -- unlike
the music/motion-capture case, these have no scalar raw_sequence that
needs a Takens delay-embedding (strided_window_nd) step before a
Sensor can be applied; each row IS already a sensor.dim-dimensional
point.

This is a direct generalization of wcm_pl.block_shuffle() /
depth_curve_sensor_block_shuffled() to that case: instead of
permuting scalar values in contiguous blocks and then embedding, we
permute whole ROWS (each row's own cross-axis content preserved
exactly) in contiguous blocks, so only inter-block temporal order is
destroyed -- the "multiscale" lever here is block_size itself (there
is no tau/embedding-delay to scan, since dim is already fixed by the
number of native axes)."""
import numpy as np
from wcm_pl import greedy_descent_sensor, ClarityPoint, ClarityResult, ClaimMode, Sensor


def block_shuffle_rows(raw_points: np.ndarray, block_size: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Row-analog of wcm_pl.block_shuffle(): raw_points is (N, dim).
    Permutes contiguous blocks of `block_size` ROWS; within-block row
    order (and each row's own cross-axis content) preserved exactly;
    block-to-block order fully randomized. Leftover tail rows
    (N % block_size) are appended unshuffled, unmoved."""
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


def build_block_shuffle_noise_floor_native(raw_points: np.ndarray, sensor: Sensor,
                                            block_size: int, max_depth: int = 8,
                                            min_points: int = 12,
                                            norm_method: str = 'minmax',
                                            n_trials: int = 200,
                                            seed0: int = 94500):
    rng = np.random.default_rng(seed0)
    null_by_depth = {}
    for _ in range(n_trials):
        shuffled = block_shuffle_rows(raw_points, block_size, rng)
        trace = greedy_descent_sensor(shuffled, sensor, max_depth, min_points, norm_method)
        for cp in trace:
            null_by_depth.setdefault(cp.depth, []).append(cp.observed_cosD)
    return null_by_depth


def depth_curve_sensor_block_shuffled_native(raw_points: np.ndarray, sensor: Sensor,
                                              block_size: int, max_depth: int = 8,
                                              min_points: int = 12,
                                              norm_method: str = 'minmax',
                                              n_null_trials: int = 200,
                                              seed0: int = 94500,
                                              claim_mode: ClaimMode = ClaimMode.SCREENING
                                              ) -> ClarityResult:
    trace = greedy_descent_sensor(raw_points, sensor, max_depth, min_points, norm_method)
    null_by_depth = build_block_shuffle_noise_floor_native(
        raw_points, sensor, block_size, max_depth, min_points,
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


def multiscale_block_scan(raw_points: np.ndarray, sensor: Sensor,
                           block_sizes, max_depth: int = 8, min_points: int = 12,
                           norm_method: str = 'minmax', n_null_trials: int = 200,
                           seed0: int = 94500, claim_mode: ClaimMode = ClaimMode.SCREENING):
    """PL-28-native: run depth_curve_sensor_block_shuffled_native() at
    each block_size in `block_sizes` (chosen a priori from domain
    window-width knowledge). Returns a list of (block_size, ClarityResult)."""
    out = []
    for bs in block_sizes:
        cr = depth_curve_sensor_block_shuffled_native(
            raw_points, sensor, block_size=bs, max_depth=max_depth,
            min_points=min_points, norm_method=norm_method,
            n_null_trials=n_null_trials, seed0=seed0, claim_mode=claim_mode)
        out.append((bs, cr))
    return out
