# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe
# Part of the CDS-Polytope / WCM-PL project: https://github.com/watabe-masanori/cds-polytope
# See LICENSE (GNU Affero General Public License v3 or later) for full terms.
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wcm_pl_v1_7_PL22 import (Cell24Sensor, depth_curve_sensor_shuffled,
                               depth_curve_sensor_pooled_shuffled,
                               normalization_scale_sensitivity, sliding_window_nd,
                               ClaimMode)
import start_index_robustness_9systems as m
from scipy.stats import spearmanr

cell24 = Cell24Sensor()
WIDTH = 4

# --- Figure 1: Chen z-score stabilization, single-window vs pooled null ---
seq = m.gen_chen(30000)
usable = len(seq) - m.WINDOW_LEN
offsets = np.linspace(0, usable, 6).astype(int)
windows = [seq[o:o+m.WINDOW_LEN] for o in offsets]
z_single, z_pooled = [], []
ref_pool = np.concatenate(windows)
for off, w in zip(offsets, windows):
    cr1 = depth_curve_sensor_shuffled(w, cell24, width=WIDTH, max_depth=1, min_points=12,
                                       n_null_trials=30, seed0=93000+off, claim_mode=ClaimMode.SCREENING)
    z_single.append(cr1.curve[0].z)
    cr2 = depth_curve_sensor_pooled_shuffled(w, ref_pool, cell24, width=WIDTH, max_depth=1,
                                              min_points=12, n_null_trials=30, seed0=94000+off,
                                              claim_mode=ClaimMode.SCREENING)
    z_pooled.append(cr2.curve[0].z)

fig, ax = plt.subplots(figsize=(6.2, 3.6))
x = np.arange(len(offsets))
w_bar = 0.35
ax.bar(x - w_bar/2, z_single, width=w_bar, label='PL-16a single-window null', color='#c0392b')
ax.bar(x + w_bar/2, z_pooled, width=w_bar, label='PL-22 pooled-reference null', color='#2471a3')
ax.set_xticks(x)
ax.set_xticklabels([f'offset\n{o}' for o in offsets], fontsize=8)
ax.set_ylabel('depth-0 z-score')
ax.set_title('Chen: null-floor instability before/after PL-22 pooling')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig('figs/fig1_chen_stabilization.png', dpi=200)
print('fig1 saved. z_single CV=', np.std(z_single)/np.mean(z_single),
      'z_pooled CV=', np.std(z_pooled)/np.mean(z_pooled))

# --- Figure 2: leverage variability vs z-CV correlation, 7 systems ---
systems = [
    ('Duffing', m.gen_duffing, 30000), ('Henon', m.gen_henon, 30000),
    ('MackeyGlass', m.gen_mackeyglass, 30000), ('Torus', m.gen_torus, 30000),
    ('RandomWalk', m.gen_randomwalk, 30000), ('Rossler', m.gen_rossler, 30000),
    ('Chen', m.gen_chen, 30000),
]
N_OFF = 16
lev_ratios, z_cvs, names = [], [], []
for name, gen_fn, n_total in systems:
    seq2 = np.asarray(gen_fn(n_total), dtype=float)
    usable2 = len(seq2) - m.WINDOW_LEN
    offs = np.linspace(0, usable2, N_OFF).astype(int)
    levs, zs = [], []
    for off in offs:
        w2 = seq2[off:off+m.WINDOW_LEN]
        emb = sliding_window_nd(w2, width=WIDTH)
        diag = normalization_scale_sensitivity(emb)
        levs.append(diag['max_leverage'])
        cr = depth_curve_sensor_shuffled(w2, cell24, width=WIDTH, max_depth=1, min_points=12,
                                          n_null_trials=15, seed0=96000+off, claim_mode=ClaimMode.SCREENING)
        zs.append(cr.curve[0].z)
    lev_ratios.append(max(levs)/min(levs))
    z_cvs.append(float(np.std(zs)/np.mean(zs)))
    names.append(name)

lev_ratios = np.array(lev_ratios); z_cvs = np.array(z_cvs)
r_pearson = np.corrcoef(lev_ratios, z_cvs)[0,1]
rho, p = spearmanr(lev_ratios, z_cvs)

fig2, ax2 = plt.subplots(figsize=(5.8, 4.2))
ax2.scatter(lev_ratios, z_cvs, s=60, color='#1f618d', zorder=3)
for nx, xx, yy in zip(names, lev_ratios, z_cvs):
    ax2.annotate(nx, (xx, yy), fontsize=8, xytext=(4,4), textcoords='offset points')
# trend line
coef = np.polyfit(lev_ratios, z_cvs, 1)
xs = np.linspace(lev_ratios.min(), lev_ratios.max(), 20)
ax2.plot(xs, np.polyval(coef, xs), '--', color='gray', linewidth=1)
ax2.set_xlabel('outlier-leverage variability across offsets (max/min)')
ax2.set_ylabel('null-floor z-score CV')
ax2.set_title(f'Leverage variability predicts z-instability\nPearson r={r_pearson:.3f}, Spearman rho={rho:.3f} (p={p:.3f})')
fig2.tight_layout()
fig2.savefig('figs/fig2_leverage_vs_zcv.png', dpi=200)
print('fig2 saved. r=', r_pearson, 'rho=', rho, 'p=', p)

# save numbers for the report text
import json
summary = dict(
    z_single=z_single, z_pooled=z_pooled,
    z_single_cv=float(np.std(z_single)/np.mean(z_single)),
    z_pooled_cv=float(np.std(z_pooled)/np.mean(z_pooled)),
    names=names, lev_ratios=lev_ratios.tolist(), z_cvs=z_cvs.tolist(),
    pearson_r=float(r_pearson), spearman_rho=float(rho), spearman_p=float(p),
)
with open('bridgez_update_summary.json','w') as f:
    json.dump(summary, f, indent=2)
print('summary saved')
