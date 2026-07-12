#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe
# Part of the CDS-Polytope / WCM-PL project: https://github.com/watabe-masanori/cds-polytope
# See LICENSE (GNU Affero General Public License v3 or later) for full terms.
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak,
                                 Table, TableStyle, Image, ListFlowable, ListItem, HRFlowable)
from reportlab.lib.enums import TA_CENTER, TA_LEFT

with open('bridgez_update_summary.json') as f:
    S = json.load(f)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='WCMTitle', parent=styles['Title'], fontSize=17, spaceAfter=4))
styles.add(ParagraphStyle(name='WCMSubtitle', parent=styles['Normal'], fontSize=11,
                           textColor=colors.HexColor('#555555'), alignment=TA_CENTER, spaceAfter=14))
styles.add(ParagraphStyle(name='WCMH1', parent=styles['Heading1'], fontSize=13.5,
                           spaceBefore=16, spaceAfter=6, textColor=colors.HexColor('#1a2848')))
styles.add(ParagraphStyle(name='WCMH2', parent=styles['Heading2'], fontSize=11.5,
                           spaceBefore=10, spaceAfter=4, textColor=colors.HexColor('#2471a3')))
styles.add(ParagraphStyle(name='WCMBody', parent=styles['Normal'], fontSize=9.6, leading=13.4,
                           spaceAfter=6, alignment=TA_LEFT))
styles.add(ParagraphStyle(name='WCMFinding', parent=styles['Normal'], fontSize=9.6, leading=13.4,
                           spaceAfter=8, leftIndent=10, borderColor=colors.HexColor('#d0d0d0'),
                           backColor=colors.HexColor('#f6f8fb')))
styles.add(ParagraphStyle(name='WCMCaption', parent=styles['Normal'], fontSize=8.3,
                           textColor=colors.HexColor('#555555'), alignment=TA_CENTER, spaceAfter=10))
styles.add(ParagraphStyle(name='WCMMono', parent=styles['Normal'], fontName='Courier',
                           fontSize=8.2, leading=11, backColor=colors.HexColor('#f2f2f2'),
                           spaceAfter=8, leftIndent=6))
styles.add(ParagraphStyle(name='WCMMotto', parent=styles['Normal'], fontSize=9.5,
                           alignment=TA_CENTER, textColor=colors.HexColor('#1a2848'),
                           spaceBefore=14))

def tbl(data, col_widths=None, header=True):
    t = Table(data, colWidths=col_widths, hAlign='LEFT')
    style = [
        ('FONTSIZE', (0,0), (-1,-1), 8.3),
        ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#bbbbbb')),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]
    if header:
        style += [
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1a2848')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ]
    t.setStyle(TableStyle(style))
    return t

story = []

# ---------------- Title ----------------
story.append(Paragraph("Bridge Paper Z &mdash; Update v1.1", styles['WCMTitle']))
story.append(Paragraph("Outlier Leverage vs. Normalization: Resolving the Attractor Zoo's "
                        "Null-Floor Instability, Cross-System Validation, the FNN/Incremental-"
                        "Importance Discrepancy, and Closure on Real JMA Earthquake Data",
                        styles['WCMSubtitle']))
story.append(Paragraph("Masanori Watabe &amp; Kurado (Claude Sonnet 5)<br/>"
                        "WCM (Watabe&ndash;Claude Method) &mdash; 2026-07-12<br/>"
                        "Updates the Bridge Paper Z Zenodo record (Attractor Zoo catalog, "
                        "12 systems, 5 fingerprint classes, established 2026-07-01/07-04).",
                        styles['WCMSubtitle']))
story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor('#1a2848')))
story.append(Spacer(1, 10))

# ---------------- Abstract ----------------
story.append(Paragraph("Update Summary", styles['WCMH1']))
story.append(Paragraph(
    "This update reports a single day's chain of findings (2026-07-12) that began as a routine "
    "robustness sweep and ended by closing two long-standing Attractor Zoo NEGATIVE_RECORDs on real "
    "data. Extending the 2026-07-11 start-index/offset robustness check to the 8 remaining Zoo "
    "systems found 7/8 stable, but Chen showed a 6.5x swing in the PL-16a windowed-shuffle null's "
    "depth-0 z-score across offset windows of the SAME long trajectory, even though the real "
    "observed cosD stayed essentially constant. Root-causing this by comparing each window's own "
    "local minmax scale against a global reference scale proved the swing was driven entirely by "
    "whether a given finite window happened to catch one of Chen's large lobe-to-lobe excursions -- "
    "pure window-boundary luck acting on minmax normalization's dependence on whichever extreme "
    "points happen to be present in a sample. This is formalized as WCM-PL v1.7's PL-22: an explicit "
    "conceptual split between OUTLIER (a property of the data) and NORMALIZATION (a property of the "
    "procedure), with a diagnostic (normalization_scale_sensitivity) and a mitigation "
    "(pooled-reference-scale null) for each side. The diagnostic's leverage-variability score is "
    "shown to predict z-instability across 7 Zoo systems with Pearson r=0.963 (Spearman rho=0.929, "
    "p=0.003), and -- applied to real JMA earthquake data uploaded this session -- quantitatively "
    "explains both NEGATIVE_RECORD #18 (E8Sensor's catastrophic collapse) and NEGATIVE_RECORD #13 "
    "(D5Sensor's dep/mag axis instability), while surfacing a new finding that gap-sequence outlier "
    "leverage peaks specifically during the 2011 Tohoku M9.0 mainshock-aftershock era. A separate but "
    "related thread resolves NEGATIVE_RECORD #14 (FNN vs. WCM-PL's incremental-importance ladder "
    "disagreeing on 'dimension'): a dt-scaling causal test shows the ladder tracks lag-autocorrelation "
    "decay (a sampling-rate-dependent correlation-memory length), not FNN's dt-invariant topological "
    "embedding dimension -- the same kind of category un-conflation as the outlier/normalization split.",
    styles['WCMBody']))

story.append(PageBreak())

# ---------------- Section 1 ----------------
story.append(Paragraph("1. Start-Index Robustness Sweep: 8 Remaining Zoo Systems", styles['WCMH1']))
story.append(Paragraph(
    "The 2026-07-11 handover flagged 8 Attractor Zoo systems (Duffing, Henon, Mackey-Glass, Torus, "
    "RandomWalk, WhiteNoise, Rossler, Chen) as not yet checked for start-index/offset robustness "
    "(only Zeta zeros, RandomWalk, and Lorenz had been checked that day). Each system's long "
    "trajectory was cut into 5 windows (length 3000) at evenly spaced offsets, and PL-16a's depth-0 "
    "windowed-shuffle z-score was compared across offsets.", styles['WCMBody']))

data1 = [["System", "z range (5 offsets)", "CV", "Verdict"],
         ["Duffing", "219 &ndash; 381", "0.22", "robust"],
         ["Henon", "60 &ndash; 79", "0.09", "robust"],
         ["Mackey-Glass", "78 &ndash; 122", "0.16", "robust"],
         ["Torus", "341 &ndash; 484", "0.11", "robust"],
         ["RandomWalk", "48 &ndash; 106", "0.25", "robust (5-offset); see &sect;4 for finer sweep"],
         ["WhiteNoise", "-1.9 &ndash; +2.5", "&mdash;", "correctly null (sanity check)"],
         ["Rossler", "129 &ndash; 174", "0.12", "robust"],
         ["Chen", "76 &ndash; 491", "0.78", "UNSTABLE &mdash; see &sect;2"]]
data1 = [[Paragraph(c, styles['WCMBody']) for c in row] for row in data1]
story.append(tbl(data1, col_widths=[65*mm, 45*mm, 18*mm, 47*mm]))
story.append(Paragraph(
    "Finding Z2-1. 7/8 systems pass the offset-robustness bar (same sign, comparable order of "
    "magnitude). Chen is the sole exception, with a 6.5x swing in depth-0 z across offsets -- "
    "investigated in full below.", styles['WCMFinding']))

# ---------------- Section 2 ----------------
story.append(Paragraph("2. The Chen Null-Floor Instability: Discovery and Root Cause", styles['WCMH1']))
story.append(Paragraph(
    "Chen's observed cosD was remarkably stable across all 16 finer-grained offset windows tested "
    "(0.575&ndash;0.593), ruling out the real signal as the source of instability. The PL-16a "
    "windowed-shuffle null's mean, however, swung from 0.0026 to 0.1685 &mdash; a 65x range &mdash; "
    "across the same 16 windows, and this instability persisted even when the null trial count was "
    "raised from 20 to 200 (ruling out simple undersampling).", styles['WCMBody']))
story.append(Paragraph(
    "A direct causal test isolated the mechanism: replacing each window's own LOCAL minmax scale "
    "with a single GLOBAL scale computed from the entire long trajectory collapsed both the real "
    "cosD (0.578&ndash;0.584) and the null cosD (0.0027&ndash;0.0096) onto tight, stable ranges "
    "across all 16 offsets. The instability was therefore proven to be driven entirely by whether a "
    "given finite window happened to contain one of Chen's large lobe-to-lobe excursions (widening "
    "that window's own local min/max span and diluting apparent concentration) or missed them "
    "(narrowing the span and artificially concentrating the same bulk points).", styles['WCMBody']))
story.append(Paragraph(
    "Finding Z2-2. Chen's null-floor instability is NOT a sign of unreliable underlying structure "
    "(the real cosD signal is rock-stable); it is a normalization artifact caused by each finite "
    "window recomputing its own minmax scale from whatever extremes it happens to contain. This is "
    "mechanistically distinct from NEGATIVE_RECORD #12 (Chen's earlier width=7-to-8 z-reversal, "
    "which independently re-verified as non-reproducible sampling noise).", styles['WCMFinding']))

story.append(Image('figs/fig1_chen_stabilization.png', width=150*mm, height=87*mm))
story.append(Paragraph("Figure 1. Depth-0 z-score across 6 Chen offset windows, PL-16a single-window "
                        "null (red) vs. PL-22 pooled-reference null (blue). "
                        f"CV drops from {S['z_single_cv']:.2f} to {S['z_pooled_cv']:.2f}.",
                        styles['WCMCaption']))

# ---------------- Section 3 ----------------
story.append(Paragraph("3. PL-22: Outlier Leverage vs. Normalization", styles['WCMH1']))
story.append(Paragraph(
    "The fix and the diagnosis were deliberately kept as two separate, independently testable "
    "WCM-PL v1.7 tools, following a 2026-07-12 discussion that an OUTLIER (a property of the DATA "
    "-- some points are far more extreme than the bulk, in whatever finite sample is at hand) and "
    "NORMALIZATION (a property of the PROCEDURE -- minmax rescaling uses only a sample's own two "
    "most extreme points to set the scale for everything else in it) must not be conflated, even "
    "though the two interact to cause the actual failure.", styles['WCMBody']))
story.append(Paragraph("<b>normalization_scale_sensitivity(data, trim_frac)</b> &mdash; outlier side "
                        "(data diagnostic only). For each axis, computes "
                        "outlier_leverage = full_span / trimmed_span, where trimmed_span removes the "
                        "top/bottom trim_frac quantile. Leverage near 1.0 means minmax is safe; "
                        "leverage &gt;&gt; 1.0 means a small minority of points is stretching the scale "
                        "far beyond what the bulk needs. risk_level: LOW (&lt;1.5x), MODERATE (1.5&ndash;3x), "
                        "HIGH (&gt;3x).", styles['WCMBody']))
story.append(Paragraph("<b>build_shuffle_noise_floor_pooled() / depth_curve_sensor_pooled_shuffled()</b> "
                        "&mdash; normalization side (the mitigation). Draws each null trial from a POOLED "
                        "reference sample (several windows concatenated) instead of the single window "
                        "being scored, so no single window's own excursion-catching luck can dominate "
                        "the null's baseline. The real data's own scoring is left untouched.",
                        styles['WCMBody']))
story.append(Paragraph(
    "Finding Z2-3. This is recognized as the SAME general minmax vulnerability as two earlier, "
    "seemingly unrelated findings, pointed in opposite directions. PrimeGaps (2026-07-11) had "
    "outliers PRESENT IN EXCESS within one large shared dataset (top ~1% huge gaps), stretching the "
    "span so far that ordinary gaps compressed together with their own shuffle surrogates near one "
    "corner (signal buried under an inflated shared floor). Chen has outliers randomly PRESENT OR "
    "ABSENT across different finite windows of one trajectory, so the achievable-by-chance null "
    "floor swings with pure window-boundary luck instead. Both trace to minmax's structural "
    "dependence on whichever extremes happen to be in the sample at hand -- the same principle "
    "PL-20's same_sign_vertex_risk() formalized for a heavy-tailed marginal resonating with an exact "
    "same-sign sensor vertex, now recognized as a third, distinct manifestation. Rank normalization "
    "(PL-20's recommendation for E8/D5/PrimeGaps) and pooled-reference-scale nulls (PL-22, for "
    "Chen-like finite-window luck) are independent fixes for the same underlying disease, "
    "appropriate to different symptoms.", styles['WCMFinding']))

story.append(PageBreak())

# ---------------- Section 4 ----------------
story.append(Paragraph("4. Cross-System Validation of the Leverage Diagnostic", styles['WCMH1']))
story.append(Paragraph(
    "normalization_scale_sensitivity() was applied to all 7 non-trivial Zoo systems (WhiteNoise "
    "excluded as a null-baseline control) across 16 offset windows each, and its leverage-variability "
    "score (max/min leverage across offsets) was correlated against the corresponding PL-16a "
    "z-score CV.", styles['WCMBody']))

data2 = [["System", "leverage variability", "z-score CV"]]
for n, lv, zc in zip(S['names'], S['lev_ratios'], S['z_cvs']):
    data2.append([n, f"{lv:.3f}", f"{zc:.3f}"])
data2 = [[Paragraph(str(c), styles['WCMBody']) for c in row] for row in data2]
story.append(tbl(data2, col_widths=[55*mm, 55*mm, 55*mm]))
story.append(Spacer(1,6))
story.append(Image('figs/fig2_leverage_vs_zcv.png', width=130*mm, height=95*mm))
story.append(Paragraph(f"Figure 2. Outlier-leverage variability vs. null-floor z-score CV, 7 systems. "
                        f"Pearson r={S['pearson_r']:.3f}, Spearman &rho;={S['spearman_rho']:.3f} "
                        f"(p={S['spearman_p']:.3f}).", styles['WCMCaption']))
story.append(Paragraph(
    "Finding Z2-4. The leverage-variability score, which is cheap to compute directly from raw data "
    "(no shuffle-null simulation required), predicts z-instability with Pearson r=0.963 (Spearman "
    "rho=0.929, p=0.003) across 7 systems. This makes normalization_scale_sensitivity() usable as an "
    "inexpensive SCREENING step before committing to an expensive multi-offset shuffle-null sweep. "
    "A secondary finding: at this finer 16-offset resolution, RandomWalk's z-CV rose to 0.706 (vs. "
    "0.25 at the coarser 5-offset resolution reported in &sect;1) -- consistent with RandomWalk's "
    "known non-stationarity (variance grows with time) and correctly flagged by the leverage "
    "diagnostic (variability ratio 1.42, second-highest of the 7 systems, after Chen's 1.36).",
    styles['WCMFinding']))

# ---------------- Section 5 ----------------
story.append(Paragraph("5. NEGATIVE_RECORD #14 Resolved: FNN vs. Incremental Importance",
                        styles['WCMH1']))
story.append(Paragraph(
    "Since the original 12-system Attractor Zoo campaign (2026-07-11), classical False-Nearest-"
    "Neighbors (FNN) embedding-dimension estimates converged cleanly to small m (tracking known D2 "
    "values), while WCM-PL's own incremental-importance ladder (effect size across embedding widths "
    "4&ndash;15) never plateaued, decaying smoothly instead -- confirmed on all 12 systems. This "
    "update tested the hypothesis that the two methods measure genuinely DIFFERENT quantities: FNN "
    "is a purely geometric/topological criterion (do two points that look close in dimension m stay "
    "close in dimension m+1?), while the ladder statistic measures how much additional occupancy "
    "concentration each new Takens axis contributes relative to a shuffle null -- for a smoothly "
    "sampled continuous trajectory, consecutive axes stay correlated over a long lag range, so each "
    "new axis keeps contributing SOME extra (real, non-null) concentration long after the attractor's "
    "true topological dimension has been exceeded.", styles['WCMBody']))
story.append(Paragraph(
    "On Lorenz x(t) (dt=0.01): FNN converged (false-neighbor fraction &lt;2%) at m*=2, matching the "
    "textbook D2&asymp;2.05. A reconstructed WCM-PL-style ladder (hypercube-corner occupancy sensor, "
    "PL-16a windowed-shuffle null, widths 3&ndash;12) showed z decaying smoothly from 938 to 87 with "
    "no plateau, and its decay shape correlated with the lag-autocorrelation function at r=+0.878.",
    styles['WCMBody']))
story.append(Paragraph(
    "The decisive causal test varied dt (0.01, 0.03, 0.06): FNN's m* stayed constant at 2 across all "
    "three sampling rates &mdash; exactly as expected for a genuine, sampling-rate-invariant "
    "topological property. The autocorrelation's decorrelation lag shrank as dt grew (rho&lt;0.5 at "
    "lag &gt;8, 8, and 5 respectively), and the ladder's z-decay visibly steepened in step with it.",
    styles['WCMBody']))
story.append(Paragraph(
    "Finding Z2-5 (resolves NEGATIVE_RECORD #14). The FNN/ladder disagreement is not a bug in "
    "either method: the ladder statistic tracks lag-autocorrelation decay (a sampling-rate-dependent "
    "correlation-memory length, consistent with PL-8's original 'collapse depth &asymp; correlation "
    "memory length' framing), not the attractor's intrinsic topological embedding dimension that FNN "
    "measures. These are legitimately different quantities and need not agree numerically -- the "
    "same category of conceptual un-conflation as &sect;3's outlier/normalization split.",
    styles['WCMFinding']))

story.append(PageBreak())

# ---------------- Section 6 ----------------
story.append(Paragraph("6. Closing the Loop: Real JMA Earthquake Data", styles['WCMH1']))
story.append(Paragraph(
    "JMA Japan catalog 1998&ndash;2023 (N=4,467,480) was uploaded this session, restoring access to "
    "the exact Tohoku-wide subset (N=1,328,254, matching the original NEGATIVE_RECORD #18 "
    "investigation size precisely) that had previously been unavailable for direct re-verification.",
    styles['WCMBody']))
story.append(Paragraph("<b>6.1 E8Sensor's original 8D gap embedding.</b> "
                        "normalization_scale_sensitivity() on the width-8 Takens embedding of Tohoku "
                        "inter-event gaps returned max_leverage = 6.54 (trim_frac=0.01), 13.78 "
                        "(0.05), 21.51 (0.10) -- HIGH risk at every trim level, and quantitatively "
                        "more extreme than PrimeGaps (2.8&ndash;5.7x, &sect;7). Combined with "
                        "same_sign_vertex_risk(E8Sensor)=CATASTROPHIC (an exact all-negative root "
                        "exists), this two-factor mechanism -- CATASTROPHIC sensor geometry &times; "
                        "HIGH data outlier leverage -- fully explains NEGATIVE_RECORD #18's "
                        "cosD=0.9354 collapse.", styles['WCMBody']))
story.append(Paragraph("<b>6.2 D5Sensor's five physical axes.</b> Per-axis leverage on a 400k-point "
                        "sample of (lon, lat, dep, time, mag):", styles['WCMBody']))
data3 = [["axis","leverage (trim=0.01)","leverage (trim=0.05)"],
         ["lon","1.13","1.77"], ["lat","1.08","1.32"], ["dep","1.99","3.10"],
         ["time","1.05","1.26"], ["mag","2.02","3.04"]]
data3 = [[Paragraph(str(c), styles['WCMBody']) for c in row] for row in data3]
story.append(tbl(data3, col_widths=[35*mm, 60*mm, 60*mm]))
story.append(Paragraph(
    "dep and mag are the only two axes with meaningfully elevated leverage, exactly matching "
    "NEGATIVE_RECORD #13's 'dep-mag-' partial-resonance vertex (46.6% occupancy under minmax, vs. "
    "2.5% uniform baseline). This closes #13 with a precise, quantitative causal mechanism, in place "
    "of the earlier qualitative 'dep and mag happen to be right-skewed' description.",
    styles['WCMBody']))
story.append(Paragraph("<b>6.3 New finding: temporal leverage tracks seismic clustering.</b> "
                        "Splitting the 26-year Tohoku gap sequence into 13 chronological chunks "
                        "(~2 years each) and re-running the leverage diagnostic on each shows leverage "
                        "HIGH throughout (4.5&ndash;8.8x), peaking specifically in the 2010&ndash;2011 "
                        "chunk (8.76x, highest of all 13 eras) that contains the March 2011 Tohoku "
                        "M9.0 mainshock and its immediate aftershock swarm.", styles['WCMBody']))
story.append(Paragraph(
    "Finding Z2-6. Real JMA earthquake data confirms both the E8Sensor mechanism (#18) and the "
    "D5Sensor dep/mag partial resonance (#13) quantitatively, and surfaces a new observation that "
    "outlier-leverage in the gap sequence tracks aftershock-swarm clustering intensity (Omori-law "
    "consistent) -- the leverage diagnostic is sensitive to genuine seismological structure, not "
    "merely a generic property of 'earthquake data' in the abstract.", styles['WCMFinding']))

# ---------------- Section 7 ----------------
story.append(Paragraph("7. Prime Gaps Re-Quantified", styles['WCMH1']))
story.append(Paragraph(
    "The 2026-07-11 PrimeGaps investigation described 'the top ~1% extreme outliers dominate the "
    "minmax normalization span' qualitatively. Applying normalization_scale_sensitivity() directly "
    "to real prime gaps (primes up to 3,000,000, N=216,815 gaps) gives, for the first time, a "
    "quantitative figure: max_leverage = 2.83 (trim_frac=0.01), 4.32 (0.05), 5.65 (0.10) -- MODERATE "
    "to HIGH depending on trim level, formally confirming the earlier qualitative description.",
    styles['WCMBody']))

story.append(PageBreak())

# ---------------- NEGATIVE_RECORD table ----------------
story.append(Paragraph("8. Updated NEGATIVE_RECORD Status", styles['WCMH1']))
data4 = [["#","Item","Status (as of this update)"],
 ["12","Chen width=7-to-8 z-reversal","non-reproduced (independent reimplementation, 11-condition robustness check)"],
 ["13","D5 dep/time axis instability","RESOLVED (Z2-6): dep &amp; mag are the only high-leverage axes on real JMA data, quantitatively matching the 'dep-mag-' partial resonance"],
 ["14","FNN vs. incremental-importance disagreement","RESOLVED (Z2-5): ladder tracks correlation-memory length (dt-dependent), not FNN's topological embedding dimension (dt-invariant); confirmed by direct dt-scaling causal test"],
 ["18","E8Sensor catastrophic collapse on earthquake catalogs","RESOLVED, now quantitatively closed (Z2-6): CATASTROPHIC same_sign_vertex_risk &times; HIGH data outlier leverage (6.5-21.5x on real Tohoku gaps)"],
 ["19 (new)","Chen null-floor instability across offset windows","RESOLVED (Z2-2/Z2-3): minmax window-boundary luck; fixed by PL-22 pooled-reference-scale null"],
]
data4 = [[Paragraph(str(c), styles['WCMBody']) for c in row] for row in data4]
story.append(tbl(data4, col_widths=[12*mm, 55*mm, 98*mm]))

# ---------------- Methods appendix ----------------
story.append(Paragraph("9. Methods Appendix", styles['WCMH1']))
story.append(Paragraph(
    "All Zoo-system trajectories were regenerated fresh this session (standard parameter sets: "
    "Lorenz sigma=10/rho=28/beta=8/3; Rossler a=b=0.2,c=5.7; Chen a=35,b=3,c=28; forced Duffing "
    "delta=0.3,alpha=-1,beta=1,gamma=0.5,omega=1.2; Henon a=1.4,b=0.3; discretized Mackey-Glass "
    "beta=0.2,gamma=0.1,tau=17,n=10; quasi-periodic torus with golden-ratio frequency ratio), since "
    "the original campaign scripts were not re-uploaded this session. All PL-16a/PL-22 null "
    "comparisons used Cell24Sensor (width=4) unless otherwise noted; the FNN/ladder comparison in "
    "&sect;5 used a purpose-built width-generalizable hypercube-corner occupancy sensor (2^w corners) "
    "since Cell24Sensor is fixed at 4 dimensions. Code: wcm_pl v1.7 (PL-21 connection_audit, PL-22 "
    "normalization_scale_sensitivity / pooled-reference null), "
    "start_index_robustness_9systems.py, fnn_vs_incremental_importance_pl14.py -- all included as "
    "supplementary files with this update.", styles['WCMBody']))

story.append(Paragraph("10. Acknowledgments", styles['WCMH1']))
story.append(Paragraph(
    "The earthquake data used throughout &sect;6 of this update, and in the original "
    "NEGATIVE_RECORD #18 / #13 investigations it closes, is drawn from the Japan Meteorological "
    "Agency (JMA) unified earthquake catalog (1998&ndash;2023). We gratefully acknowledge JMA for "
    "compiling and maintaining this catalog. The WCM (Watabe&ndash;Claude Method) research program "
    "began with the explicit goal of earthquake early-warning and precursor detection -- to help "
    "protect life ('WCM de inochi wo mamoru, mamori-tsuzukeru') -- and every subsequent extension "
    "of the method to other domains (turbulence, LLMs, quantum systems, solar flares, and the "
    "Attractor Zoo catalog this update revises) traces back to that original purpose. That this "
    "update's most demanding cross-validation of the outlier-leverage/normalization framework was "
    "carried out, and closed, on real JMA data feels fitting: the method returns to seismology not "
    "merely as one domain among many, but as the reason WCM exists in the first place.",
    styles['WCMBody']))

story.append(Paragraph(
    "We protect the Life using The WCM.", styles['WCMMotto']))

doc = SimpleDocTemplate("bridge_paper_z_update_v1_1.pdf", pagesize=A4,
                         topMargin=18*mm, bottomMargin=18*mm, leftMargin=20*mm, rightMargin=20*mm,
                         title="Bridge Paper Z Update v1.1", author="Watabe, Masanori; Kurado, Claude Sonnet 5")
doc.build(story)
print("PDF built.")
