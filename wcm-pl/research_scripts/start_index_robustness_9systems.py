#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe
# Part of the CDS-Polytope / WCM-PL project: https://github.com/watabe-masanori/cds-polytope
# See LICENSE (GNU Affero General Public License v3 or later) for full terms.
"""
start_index_robustness_9systems.py (2026-07-12)

Extends the offset/start_index robustness check (established 2026-07-11
in range_robustness_other_systems.py for Zeta/RandomWalk/Lorenz, and
primegaps_stage1_rank_reverification.py for PrimeGaps) to the remaining
attractor-zoo systems named in the 2026-07-11 handover's priority list:
Duffing, Henon, MackeyGlass, Torus, RandomWalk, WhiteNoise, Rossler, Chen.
(Lorenz and Zeta zeros already checked 2026-07-11; GUE checked separately
via the sawtooth investigation; PrimeGaps checked in depth already.)

Method: generate one long trajectory per system, then re-run the SAME
PL-16a windowed-shuffle-null pipeline (Cell24Sensor, width=4, matching
the original Attractor Zoo campaign's setup) on FIVE different windows
cut from different start_index offsets along that trajectory. For a
genuinely stationary/ergodic dynamical system, depth0 z should stay in
the same ballpark (same sign, comparable magnitude) across offsets --
that is the robustness bar PrimeGaps FAILED (its incr_z collapsed to
~null outside the first offset) and Lorenz/RandomWalk/Zeta(after the
diff-based fix) PASSED.
"""
import time
import numpy as np
from wcm_pl_v1_6_PL21 import (
    Cell24Sensor, depth_curve_sensor_shuffled, ClaimMode
)

WIDTH = 4
MAX_DEPTH = 4
MIN_POINTS = 12
N_NULL_TRIALS = 20
WINDOW_LEN = 3000          # length of each offset-window analyzed
N_OFFSETS = 5

cell24 = Cell24Sensor()


# ---------------------------------------------------------------------
# Generators -- each returns a long 1D float array (scalar observable)
# ---------------------------------------------------------------------

def gen_lorenz(n_total, dt=0.01, transient=2000, seed=24):
    from scipy.integrate import solve_ivp
    def f(t, s):
        x, y, z = s
        return [10.0*(y-x), x*(28.0-z)-y, x*y-(8.0/3.0)*z]
    t_eval = np.arange(0, dt*(n_total+transient), dt)[:n_total+transient]
    sol = solve_ivp(f, (0, t_eval[-1]), [1.0, 1.0, 1.0], t_eval=t_eval,
                     method='RK45', rtol=1e-8, atol=1e-8)
    return sol.y[0][transient:transient+n_total]

def gen_rossler(n_total, dt=0.05, transient=2000, seed=24):
    from scipy.integrate import solve_ivp
    a, b, c = 0.2, 0.2, 5.7
    def f(t, s):
        x, y, z = s
        return [-y-z, x+a*y, b+z*(x-c)]
    t_eval = np.arange(0, dt*(n_total+transient), dt)[:n_total+transient]
    sol = solve_ivp(f, (0, t_eval[-1]), [1.0, 1.0, 1.0], t_eval=t_eval,
                     method='RK45', rtol=1e-8, atol=1e-8)
    return sol.y[0][transient:transient+n_total]

def gen_chen(n_total, dt=0.005, transient=4000, seed=24):
    from scipy.integrate import solve_ivp
    a, b, c = 35.0, 3.0, 28.0
    def f(t, s):
        x, y, z = s
        return [a*(y-x), (c-a)*x - x*z + c*y, x*y - b*z]
    t_eval = np.arange(0, dt*(n_total+transient), dt)[:n_total+transient]
    sol = solve_ivp(f, (0, t_eval[-1]), [1.0, 1.0, 1.0], t_eval=t_eval,
                     method='RK45', rtol=1e-8, atol=1e-8)
    return sol.y[0][transient:transient+n_total]

def gen_duffing(n_total, dt=0.05, transient=2000, seed=24):
    # forced Duffing, chaotic regime (Ueda-type double-well parameters)
    from scipy.integrate import solve_ivp
    delta, alpha, beta, gamma, omega = 0.3, -1.0, 1.0, 0.5, 1.2
    def f(t, s):
        x, v = s
        return [v, -delta*v - alpha*x - beta*x**3 + gamma*np.cos(omega*t)]
    t_eval = np.arange(0, dt*(n_total+transient), dt)[:n_total+transient]
    sol = solve_ivp(f, (0, t_eval[-1]), [0.1, 0.0], t_eval=t_eval,
                     method='RK45', rtol=1e-9, atol=1e-9)
    return sol.y[0][transient:transient+n_total]

def gen_henon(n_total, transient=2000, seed=24):
    a, b = 1.4, 0.3
    x, y = 0.1, 0.1
    xs = np.empty(n_total+transient)
    for i in range(n_total+transient):
        x, y = 1.0 - a*x*x + y, b*x
        xs[i] = x
    return xs[transient:transient+n_total]

def gen_mackeyglass(n_total, transient=3000, seed=24, tau=17, dt=1.0,
                     beta=0.2, gamma=0.1, n_pow=10):
    # standard discretized Mackey-Glass (Euler, dt=1, delay=tau steps)
    total = n_total + transient
    hist_len = int(tau/dt) + 2
    x = np.empty(total + hist_len)
    x[:hist_len] = 1.2
    for t in range(hist_len, total + hist_len):
        xtau = x[t - int(tau/dt)]
        x[t] = x[t-1] + dt*(beta*xtau/(1.0+xtau**n_pow) - gamma*x[t-1])
    return x[hist_len+transient:hist_len+transient+n_total]

def gen_torus(n_total, dt=0.05, seed=24):
    # quasi-periodic flow on a torus, two incommensurate frequencies
    phi = (1+np.sqrt(5))/2.0
    f1, f2 = 1.0, phi
    t = np.arange(n_total)*dt
    return np.sin(2*np.pi*f1*t) + np.sin(2*np.pi*f2*t)

def gen_randomwalk(n_total, seed=24):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0, 1, size=n_total))

def gen_whitenoise(n_total, seed=24):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, size=n_total)


SYSTEMS = [
    ("Duffing",    gen_duffing,     30000),
    ("Henon",      gen_henon,       30000),
    ("MackeyGlass",gen_mackeyglass, 30000),
    ("Torus",      gen_torus,       30000),
    ("RandomWalk", gen_randomwalk,  30000),
    ("WhiteNoise", gen_whitenoise,  30000),
    ("Rossler",    gen_rossler,     30000),
    ("Chen",       gen_chen,        30000),
]

results = {}
t_start_all = time.time()
for name, gen_fn, n_total in SYSTEMS:
    t0 = time.time()
    seq = np.asarray(gen_fn(n_total), dtype=float)
    usable = len(seq) - WINDOW_LEN
    offsets = np.linspace(0, usable, N_OFFSETS).astype(int)
    depth0_zs = []
    depth1_zs = []
    for off in offsets:
        window = seq[off:off+WINDOW_LEN]
        cr = depth_curve_sensor_shuffled(window, cell24, width=WIDTH,
                                          max_depth=MAX_DEPTH,
                                          min_points=MIN_POINTS,
                                          n_null_trials=N_NULL_TRIALS,
                                          seed0=93000+off,
                                          claim_mode=ClaimMode.SCREENING)
        by_depth = {p.depth: p for p in cr.curve}
        z0 = by_depth[0].z if 0 in by_depth else None
        z1 = by_depth[1].z if 1 in by_depth and by_depth[1].z is not None else None
        depth0_zs.append(z0)
        depth1_zs.append(z1)
    results[name] = dict(offsets=offsets.tolist(), depth0_zs=depth0_zs,
                          depth1_zs=depth1_zs)
    elapsed = time.time()-t0
    print(f"[{name:12s}] depth0 z across offsets: "
          f"{[f'{z:.2f}' if z is not None else 'NA' for z in depth0_zs]}"
          f"   ({elapsed:.1f}s)")

print(f"\nTOTAL TIME: {time.time()-t_start_all:.1f}s")

import json
with open('start_index_robustness_9systems_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("saved -> start_index_robustness_9systems_results.json")
