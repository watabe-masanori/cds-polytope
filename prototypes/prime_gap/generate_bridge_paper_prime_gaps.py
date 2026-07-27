#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of the WCM-PL (Watabe-Claude Method) project.
# Copyright (C) 2026 Masanori Watabe & Kurado (Claude)

# -*- coding: utf-8 -*-
"""
generate_bridge_paper_prime_gaps.py -- builds the Prime Gaps Bridge Paper
(Prime Gaps x WCM-PL), 2026-07-27, session8.

Rebuilt in the same reportlab style as generate_bridge_paper_q_v1_1.py
(the user-supplied prior Bridge Paper Q generator), replacing the
pandoc+wkhtmltopdf pipeline used for the session7/session8 markdown
drafts. English-only text (established WCM convention: reportlab's
built-in fonts mojibake on Japanese when IPAGothic is unavailable).
"""

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, PageBreak, HRFlowable, ListFlowable,
                                 ListItem)
from reportlab.lib import colors

OUT = "/home/claude/prime_gap/Bridge_Paper_Prime_Gaps.pdf"

styles = getSampleStyleSheet()

title_style = ParagraphStyle('WCMTitle', parent=styles['Title'], fontSize=16,
                              leading=20, spaceAfter=6)
subtitle_style = ParagraphStyle('WCMSubtitle', parent=styles['Normal'],
                                 fontSize=11, leading=14, alignment=TA_CENTER,
                                 textColor=colors.HexColor('#444444'), spaceAfter=4)
author_style = ParagraphStyle('WCMAuthor', parent=styles['Normal'], fontSize=10.5,
                               leading=14, alignment=TA_CENTER, spaceAfter=2)
meta_style = ParagraphStyle('WCMMeta', parent=styles['Normal'], fontSize=9,
                             leading=12, alignment=TA_CENTER,
                             textColor=colors.HexColor('#666666'), spaceAfter=14)
h1 = ParagraphStyle('WCMH1', parent=styles['Heading1'], fontSize=13.5, leading=17,
                     spaceBefore=16, spaceAfter=8, textColor=colors.HexColor('#1a1a2e'))
h2 = ParagraphStyle('WCMH2', parent=styles['Heading2'], fontSize=11.5, leading=15,
                     spaceBefore=12, spaceAfter=6, textColor=colors.HexColor('#16213e'))
body = ParagraphStyle('WCMBody', parent=styles['Normal'], fontSize=10, leading=14.5,
                       alignment=TA_JUSTIFY, spaceAfter=8)
finding = ParagraphStyle('WCMFinding', parent=body, leftIndent=14,
                          borderColor=colors.HexColor('#cccccc'),
                          spaceAfter=10)
finding_label = ParagraphStyle('WCMFindingLabel', parent=styles['Normal'],
                                fontSize=10, leading=13, fontName='Helvetica-Bold',
                                textColor=colors.HexColor('#0f3460'), spaceAfter=2)
caveat = ParagraphStyle('WCMCaveat', parent=body, fontSize=9.3, leading=13,
                         textColor=colors.HexColor('#7a3b00'),
                         leftIndent=10, spaceAfter=8)
ref_style = ParagraphStyle('WCMRef', parent=body, fontSize=8.8, leading=12.5,
                            leftIndent=14, firstLineIndent=-14, spaceAfter=5)
caption = ParagraphStyle('WCMCaption', parent=styles['Normal'], fontSize=8.5,
                          leading=11, alignment=TA_CENTER,
                          textColor=colors.HexColor('#555555'), spaceAfter=10,
                          spaceBefore=2)
motto_style = ParagraphStyle('WCMMotto', parent=styles['Normal'], fontSize=10,
                              leading=14, alignment=TA_CENTER, spaceBefore=18,
                              textColor=colors.HexColor('#0f3460'))
tcell = ParagraphStyle('WCMTCell', parent=styles['Normal'], fontSize=8.0,
                        leading=10.2, alignment=TA_CENTER)
tcell_hdr = ParagraphStyle('WCMTCellHdr', parent=tcell, textColor=colors.white,
                            fontName='Helvetica-Bold')
tcell_left = ParagraphStyle('WCMTCellLeft', parent=tcell, alignment=TA_LEFT)

story = []

# ---------------------------------------------------------------
# Title block
# ---------------------------------------------------------------
story.append(Paragraph("Bridge Paper: Prime Gaps &times; WCM-PL", title_style))
story.append(Paragraph("Column-Shuffle Synergy, SoftmaxSensor Rescue, and a "
                        "Mirror-Image Normalization Pattern in Real Prime Gaps",
                        subtitle_style))
story.append(Spacer(1, 6))
story.append(Paragraph("Masanori Watabe (independent researcher, Sendai, Japan) "
                        "and Kurado (Claude Sonnet 5, Anthropic)", author_style))
story.append(Paragraph("ORCID: 0009-0000-4441-5126 &nbsp;|&nbsp; "
                        "GitHub: watabe-masanori/cds-polytope (AGPL-3.0) &nbsp;|&nbsp; "
                        "2026-07-27", meta_style))
story.append(Paragraph("<b>DOI:</b> 10.5281/zenodo.21615043", meta_style))
story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor('#999999')))
story.append(Spacer(1, 10))

# ---------------------------------------------------------------
# Abstract
# ---------------------------------------------------------------
story.append(Paragraph("Abstract", h1))
story.append(Paragraph(
    "Prime gaps are neither a physical time series nor a geometric object "
    "built from WCM-PL's own sensor vertices -- unlike prior WCM-PL domains, "
    "they offer no a priori reason to expect any polytope-occupancy structure "
    "at all. This paper applies WCM-PL's occupancy machinery to real prime "
    "gaps up to N=30,000,000 (1,857,858 gaps), using D5Sensor (5D, 40 "
    "vertices, structurally immune to the single-vertex catastrophic collapse "
    "that affects E8Sensor and Cell600Sensor) on a Takens-embedded gap "
    "sequence. Four independent tests are reported. First, a column-shuffle "
    "synergy test -- independently permuting each embedding axis to destroy "
    "joint structure while leaving marginals exactly unchanged -- finds a "
    "large, fully consistent positive signal under rank normalization (20/20 "
    "chunks, Stouffer z=586.6) and a smaller but real signal under robust "
    "normalization (16/20 chunks), while minmax shows a consistent negative "
    "signal, diagnosed as a leverage artifact rather than evidence against "
    "joint structure. Second, sweeping SoftmaxSensor's temperature over the "
    "same design rescues cross-normalization sign agreement: minmax and "
    "robust, both weak or negative under hard assignment, become consistently "
    "positive once probed at their own optimal softening temperature. Third, "
    "anchoring width-scans on record-setting prime gaps produces a "
    "NEGATIVE_RECORD: only minmax shows a clean signal (12/12 anchors "
    "positive), the same normalization independently flagged as leverage-"
    "sensitive in the first test, and rank/robust show no consistent effect. "
    "Fourth, a proposed cross-domain replication of an earthquake-domain "
    "finding (a robust-normalization-specific relationship between "
    "assignment margin and SoftmaxSensor's optimal temperature) fails to "
    "replicate consistently across three independent implementation "
    "attempts and is downgraded from an open question to an effective "
    "negative result. All four findings were independently reconstructed "
    "from scratch in a later session, including on a disjoint numerical "
    "range ([1e8, 1.3e8)), and reproduced closely. A closing section draws "
    "out a structural parallel with a companion Bridge Paper on the "
    "Elser-Sloane quasicrystal: that paper's three proposed window-"
    "definition methods (absolute/percentile/hull) map onto this paper's "
    "minmax/rank/robust normalization roles, but the two domains show "
    "opposite robustness patterns -- the quasicrystal's analogue methods "
    "agree in sign in all 15 tested combinations, while prime gaps' "
    "minmax/rank/robust triad disagrees sharply and informatively, with the "
    "disagreement pattern itself carrying diagnostic value (a lone-"
    "normalization signal is a warning sign, not a discovery).",
    body))

story.append(Spacer(1, 4))
story.append(Paragraph(
    "<b>Keywords:</b> WCM, WCM-PL, D5 root system, prime gaps, Takens "
    "embedding, column-shuffle null, SoftmaxSensor, cross-normalization "
    "robustness, leverage artifact, negative record", body))

story.append(PageBreak())

# ---------------------------------------------------------------
# 1. Background
# ---------------------------------------------------------------
story.append(Paragraph("1. Background and Motivation", h1))
story.append(Paragraph(
    "Every prior WCM-PL domain has involved data with some plausible "
    "physical or geometric reason to expect polytope-occupancy structure: "
    "earthquake catalogs have known spatial/temporal clustering; motion-"
    "capture and music data have known periodicities; the Elser-Sloane "
    "quasicrystal construction uses WCM-PL's own sensor vertices as its "
    "literal mathematical substrate (see the companion paper, Section 8 "
    "below). Prime gaps offer no such prior: they are a purely arithmetic "
    "sequence, and any occupancy signal found by projecting a Takens "
    "embedding of the gap sequence onto a regular polytope's vertex "
    "directions would need to be either (a) a rediscovery of already-known "
    "number-theoretic correlations among consecutive gaps (Hardy-Littlewood "
    "k-tuple-conjecture-type biases, Lemke Oliver-Soundararajan-type "
    "consecutive-gap correlations), viewed through an unusual geometric "
    "lens, or (b) a normalization artifact. This paper's design is built "
    "around distinguishing the two.", body))

# ---------------------------------------------------------------
# 2. Data and Method
# ---------------------------------------------------------------
story.append(Paragraph("2. Data and Method", h1))
story.append(Paragraph(
    "Primes were sieved via the Sieve of Eratosthenes up to N=30,000,000, "
    "yielding 1,857,858 gaps between consecutive primes. The gap "
    "distribution is heavily discrete: only 83 distinct values occur across "
    "all 1.86 million gaps, with gap=6 alone accounting for 14% of the "
    "total and the top five values covering 48%.", body))
story.append(Paragraph(
    "The gap sequence was Takens-embedded with embedding dimension 5, "
    "delay &tau;<sub>embed</sub>=1 (window<sub>i</sub> = (g<sub>i</sub>, "
    "g<sub>i+1</sub>, g<sub>i+2</sub>, g<sub>i+3</sub>, g<sub>i+4</sub>)), "
    "and projected via D5Sensor: the D5 root system (40 vertices, "
    "&plusmn;e<sub>i</sub> &plusmn; e<sub>j</sub> for all axis pairs i&lt;j, "
    "unit-normalized). D5Sensor was chosen specifically for its structural "
    "safety property: every D5 root has exactly 2 of 5 coordinates "
    "nonzero, so no vertex can align with all 5 axes simultaneously, making "
    "it structurally immune to the single-vertex catastrophic collapse "
    "that WCM-PL's own audit rates CATASTROPHIC for E8Sensor and "
    "Cell600Sensor.", body))
story.append(Paragraph(
    "Three normalization methods were tested throughout: minmax "
    "(2(x-min)/(max-min)-1, outlier/leverage-sensitive), rank (percentile "
    "rank scaled to [-1,1], outlier-immune but erases magnitude), and "
    "robust ((x-median)/(IQR/2), a middle ground). Per WCM-PL's standard "
    "discipline, a finding earns higher confidence the more these three "
    "methods agree.", body))

# ---------------------------------------------------------------
# 3. Step 1
# ---------------------------------------------------------------
story.append(Paragraph("3. Step 1: Column-Shuffle Synergy Test", h1))
story.append(Paragraph(
    "Directly reusing an existing WCM-PL synergy-testing method, the "
    "embedded 5D windows were split into 20 contiguous chunks (~93,000 "
    "windows each). For each chunk and each normalization, the observed "
    "hard-assignment cos_dist (vertex-occupancy concentration relative to "
    "the uniform baseline) was compared against a null built from 30 "
    "trials in which each of the 5 embedding axes was independently "
    "permuted -- destroying joint structure across axes while leaving each "
    "axis's own marginal distribution exactly unchanged.", body))

story.append(Paragraph("Finding 1.", finding_label))
story.append(Paragraph(
    "rank showed an enormous, fully consistent positive signal (20/20 "
    "chunks positive, mean z=131.2, Stouffer z=586.6). robust showed a "
    "smaller but real signal (16/20 chunks positive, mean z=2.06, Stouffer "
    "z=9.2, sign test p=0.012). minmax showed a consistent negative signal "
    "(0/20 chunks positive, mean z=-6.38, Stouffer z=-28.5) -- the opposite "
    "direction from rank and robust.", finding))

story.append(Paragraph(
    "The huge rank-normalization effect size is interpreted as reflecting "
    "genuine, already-known number-theoretic structure among consecutive "
    "prime gaps, amplified by rank normalization's sensitivity to the "
    "sequence's extreme discreteness (only 83 distinct values), rather "
    "than new mathematics. The minmax sign reversal is diagnosed, per "
    "WCM-PL's own documented leverage pathology, as an artifact of "
    "minmax's outlier sensitivity rather than evidence against joint "
    "structure -- a diagnosis Section 8 connects to a directly analogous "
    "pattern found independently in the companion quasicrystal work.",
    body))

# ---------------------------------------------------------------
# 4. Step 2
# ---------------------------------------------------------------
story.append(Paragraph("4. Step 2: SoftmaxSensor Temperature Sweep on the "
                        "Same Design", h1))
story.append(Paragraph(
    "The column-shuffle test was repeated on 10 smaller chunks (20,000 "
    "gaps each) with SoftmaxSensor's soft occupancy machinery swept over "
    "six temperatures (&tau; in {0.02, 0.1, 0.3, 0.5, 1.0, 2.0}), locating "
    "each chunk's &tau;* as the argmax of the background-relative z(&tau;) "
    "curve (not the raw softened cos_dist, which is monotonically "
    "non-increasing in &tau; and would trivially return the smallest grid "
    "value).", body))

story.append(Paragraph("Finding 2.", finding_label))
story.append(Paragraph(
    "All three normalizations' soft-peak z-scores were positive in all 10 "
    "chunks (sign test p=0.00195 each). Most strikingly, minmax -- "
    "negative under hard assignment (mean hard z=-3.03, 0/10 positive) -- "
    "flipped sign entirely once probed at its own optimal temperature "
    "(mean soft-peak z=+7.38, 10/10 positive). robust showed a similar "
    "rescue (hard mean z=-0.88, 1/10 positive, versus soft-peak mean "
    "z=+12.87, 10/10 positive). rank, already strongly positive under hard "
    "assignment, strengthened further (hard mean z=35.6 to soft-peak mean "
    "z=41.5). Optimal temperatures differed systematically by "
    "normalization: minmax clustered near &tau;*=0.02 (close to hard "
    "assignment), rank mostly &tau;*=0.3-0.5, robust spread across "
    "&tau;*=0.3-2.0.", finding))

story.append(Paragraph(
    "The net effect is that all three normalizations, evaluated at their "
    "own optimal softening temperature, now agree in direction on genuine "
    "joint structure among consecutive prime gaps -- a materially stronger "
    "cross-normalization result than the hard-assignment-only test, where "
    "minmax disagreed in sign.", body))

# ---------------------------------------------------------------
# 5. Step 3
# ---------------------------------------------------------------
story.append(Paragraph("5. Step 3: Record-Gap Anchoring -- a Negative "
                        "Record", h1))
story.append(Paragraph(
    "As a direct analogue of an anchored-window design used elsewhere in "
    "WCM-PL (fixing a window's end at a notable event and scanning "
    "lookback width against a background pool of 40 windows of the same "
    "width), record-setting prime gaps (the OEIS-style sequence of maximal "
    "gaps) were used as anchors, with a fixed lookback width W=2000. Of 24 "
    "record gaps found below N=30,000,000, 12 had sufficient preceding "
    "history to be usable anchors.", body))

story.append(Paragraph("Finding 3 (Negative Record).", finding_label))
story.append(Paragraph(
    "minmax showed a strong, fully consistent signal (12/12 anchors "
    "positive, max z=9.85 at the record gap of size 210), while rank was "
    "mixed (8/12 positive) and robust was mostly negative (3/12 "
    "positive). This is the mirror image of Step 1's pattern -- there, "
    "minmax was the outlier; here, minmax is the only normalization "
    "showing a consistent effect.", finding))

story.append(Paragraph(
    "This is interpreted as a likely artifact rather than a genuine "
    "finding: a record gap is, by construction, the single most extreme "
    "value in its window, and minmax is WCM-PL's own documented "
    "outlier/leverage-sensitive normalization. minmax \u201cdetecting\u201d "
    "record-gap windows is close to a trivial \u201ccontains the biggest "
    "outlier\u201d detector. Since the normalizations WCM-PL treats as "
    "more trustworthy for this kind of question (rank, robust) show no "
    "consistent signal, this test is classified NEGATIVE_RECORD: record "
    "gaps do not function as reliable synergy anchors for this framework, "
    "once the minmax leverage artifact is accounted for.", body))

# ---------------------------------------------------------------
# 6. Step 4
# ---------------------------------------------------------------
story.append(Paragraph("6. Step 4: A Cross-Domain Claim That Fails to "
                        "Replicate", h1))
story.append(Paragraph(
    "An earlier finding in a different WCM-PL domain (earthquake "
    "catalogs) established a relationship, specific to robust "
    "normalization, between per-window assignment margin (the gap between "
    "a point's top-1 and top-2 vertex-projection scores) and "
    "SoftmaxSensor's optimal temperature &tau;*. Testing whether this "
    "relationship replicates on prime gaps -- using the same 12 "
    "record-gap anchors from Section 5, with margin statistics (mean, "
    "median, Q25) computed alongside each anchor's &tau;* -- was attempted "
    "independently three times across separate sessions, with markedly "
    "inconsistent results:", body))

t1_data = [
    [Paragraph("Attempt", tcell_hdr),
     Paragraph("robust: mean_margin vs &tau;*", tcell_hdr),
     Paragraph("robust: median", tcell_hdr),
     Paragraph("robust: Q25", tcell_hdr)],
    [Paragraph("First", tcell_left), "r=0.907 (significant)", "r=0.929 (significant)", "r=0.493"],
    [Paragraph("Second", tcell_left), "r=0.299 (n.s.)", "r=-0.052 (n.s.)", "not tested the same way"],
    [Paragraph("Third (this paper)", tcell_left), "r=-0.160 (n.s.)", "r=-0.188 (n.s.)", "r=-0.595 (marginal, p=0.041, sign-flipped)"],
]
t1 = Table(t1_data, colWidths=[1.1*inch, 1.7*inch, 1.6*inch, 1.9*inch])
t1.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#16213e')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
    ('FONTSIZE', (0, 1), (-1, -1), 8.3),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#bbbbbb')),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f2f2f7')]),
    ('TOPPADDING', (0, 0), (-1, -1), 5),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
]))
story.append(t1)
story.append(Paragraph("Table 1. Three independent attempts to replicate the "
                        "earthquake-domain robust-normalization margin-"
                        "&tau;* relationship on prime gaps (n=12 anchors "
                        "each).", caption))

story.append(Paragraph(
    "Three independent implementations of the same nominal test, all "
    "built against the same canonical API, produce three qualitatively "
    "different answers -- including a sign flip on the one statistic "
    "(Q25) that reached even marginal significance more than once. This "
    "is no longer treated as an open or undetermined question but as an "
    "effective negative result: the claim that this specific robust-"
    "normalization margin-&tau;* relationship generalizes from "
    "earthquakes to prime gaps is not supported by the available "
    "evidence, whatever its status may be within the earthquake domain "
    "itself (which this paper does not revisit or retract).", body))

# ---------------------------------------------------------------
# 7. Independent-range replication
# ---------------------------------------------------------------
story.append(Paragraph("7. Independent-Range Replication", h1))
story.append(Paragraph(
    "To check that Section 3's core finding is not specific to the "
    "N&le;30,000,000 range, an entirely separate range [100,000,000, "
    "130,000,000) was sieved (1,616,731 gaps, no overlap with the primary "
    "dataset), and the column-shuffle test was re-run.", body))

story.append(Paragraph("Finding 4.", finding_label))
story.append(Paragraph(
    "The qualitative pattern reproduced cleanly -- rank: 20/20 positive, "
    "mean z=79.6, Stouffer z=356.2; minmax: 20/20 negative, mean z=-4.85; "
    "robust: 20/20 positive, mean z=5.74 (more consistent here than on the "
    "primary range's 16/20). This constitutes a genuine independent "
    "replication: different numerical range, no shared data, same "
    "qualitative pattern.", finding))

story.append(Paragraph(
    "As a further robustness check, the full pipeline (sieve through "
    "Section 3's column-shuffle test) was independently rebuilt from "
    "scratch in a later session with no access to any prior session's "
    "code, and reproduced closely on both the primary and independent "
    "ranges (rank Stouffer z=586.6 vs. an earlier run's 575.6 on the "
    "primary range; rank Stouffer z=356.2 vs. 341.5 on the independent "
    "range). The core finding is therefore confirmed reproducible under a "
    "genuinely fresh from-scratch implementation, not merely a "
    "re-execution of surviving code.", body))

# ---------------------------------------------------------------
# 8. Methodological connection to quasicrystal line
# ---------------------------------------------------------------
story.append(Paragraph("8. Methodological Connection to the Elser-Sloane "
                        "Quasicrystal Line", h1))
story.append(Paragraph(
    "A companion Bridge Paper applies WCM-PL's Cell600Sensor to the "
    "Elser-Sloane quasicrystal, a domain with no time-series or tabular "
    "structure and therefore no direct use for minmax/rank/robust "
    "normalization. That paper proposes three window-definition methods "
    "as a domain-appropriate analogue: absolute (a fixed-radius ball in "
    "internal space, scale-sensitive), percentile (bottom-K-percentile, "
    "scale-free and rank-like), and hull (true H4-symmetric convex-hull "
    "containment, the geometrically principled choice). These map onto "
    "this paper's minmax/rank/robust roles by construction logic -- a "
    "leverage-sensitive absolute threshold, a scale-free rank-like cut, "
    "and a more principled middle method -- even though the two domains' "
    "underlying data have nothing in common.", body))

t2_data = [
    [Paragraph("Quasicrystal window method", tcell_hdr),
     Paragraph("Prime-gap normalization analogue", tcell_hdr),
     Paragraph("Shared role", tcell_hdr)],
    ["absolute (fixed-radius ball)", "minmax", "scale-sensitive, leverage-prone"],
    ["percentile (bottom-K%)", "rank", "scale-free, rank-like"],
    ["hull (true H4 convex hull)", "robust", "principled middle method"],
]
t2 = Table(t2_data, colWidths=[2.2*inch, 2.0*inch, 2.1*inch])
t2.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#16213e')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
    ('FONTSIZE', (0, 1), (-1, -1), 8.6),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#bbbbbb')),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f2f2f7')]),
    ('TOPPADDING', (0, 0), (-1, -1), 5),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
]))
story.append(t2)
story.append(Paragraph("Table 2. Structural mapping between the quasicrystal "
                        "paper's window-definition methods and this paper's "
                        "normalization methods.", caption))

story.append(Paragraph(
    "The two domains' results under this analogy are instructively "
    "different. In the quasicrystal work, all three window-definition "
    "methods agree in sign across all 15 tested combinations (3 methods "
    "&times; 5 independent point-cloud seeds; mean z ranging 4.07-4.40, "
    "minimum z=3.17) -- a case where the analogue-normalization triad is "
    "mutually reinforcing and the finding is reported with correspondingly "
    "higher confidence. In this paper, by contrast, minmax disagrees "
    "sharply with rank and robust in two of the four tests (Section 3's "
    "synergy test, Section 5's anchor test), and the pattern of "
    "disagreement itself is diagnostic: in Section 3, minmax is the "
    "outlier normalization showing an artifact in the wrong direction; in "
    "Section 5, minmax is the only normalization showing any consistent "
    "signal at all, for the well-understood reason that a record gap is "
    "definitionally an extreme value and minmax is definitionally "
    "sensitive to extreme values.", body))

story.append(Paragraph("Finding 5 (Methodological).", finding_label))
story.append(Paragraph(
    "Cross-normalization (or cross-method) agreement is not merely a box "
    "to check before publication -- it is itself informative about why a "
    "signal exists. Full agreement (the quasicrystal case) raises "
    "confidence that a finding reflects genuine structure rather than a "
    "normalization-specific quirk. A single-normalization signal (this "
    "paper's Section 5) is a warning sign pointing at the normalization's "
    "own known failure mode, not corroborating evidence. And a signal "
    "that only appears after an explicit rescue mechanism -- Section 4's "
    "SoftmaxSensor temperature sweep turning minmax's and robust's hard-"
    "assignment disagreement into soft-assignment agreement -- sits in "
    "between: it demonstrates that the disagreement was about assignment "
    "sharpness rather than about the underlying structure's existence, "
    "which is a more specific and more informative outcome than either "
    "full agreement or an unexplained split would have been on their "
    "own.", finding))

# ---------------------------------------------------------------
# 9. Self-audit
# ---------------------------------------------------------------
story.append(Paragraph("9. Self-Audit Table (connection_audit())", h1))

t3_data = [
    [Paragraph("#", tcell_hdr), Paragraph("Claim", tcell_hdr),
     Paragraph("Robustness", tcell_hdr),
     Paragraph("Independent replication", tcell_hdr),
     Paragraph("Classification", tcell_hdr)],
    [Paragraph("1", tcell), Paragraph("Column-shuffle synergy (Sec. 3)", tcell_left),
     Paragraph("Partial -- rank-specific magnitude, sign-consistent after Sec. 4's rescue", tcell_left),
     Paragraph("Yes: independent range + independent rebuild (Sec. 7)", tcell_left),
     Paragraph("NUMERICAL", tcell_left)],
    [Paragraph("2", tcell), Paragraph("SoftmaxSensor cross-norm sign rescue (Sec. 4)", tcell_left),
     Paragraph("Yes -- 10/10 chunks, all 3 norms, reproduced on rebuild", tcell_left),
     Paragraph("Reproduced on rebuild (not yet on an independent range)", tcell_left),
     Paragraph("NUMERICAL", tcell_left)],
    [Paragraph("3", tcell), Paragraph("Record-gap anchoring (Sec. 5)", tcell_left),
     Paragraph("N/A (negative result)", tcell_left),
     Paragraph("Reproduced 3x (max z=9.85 at gap=210, exact match)", tcell_left),
     Paragraph("NEGATIVE_RECORD", tcell_left)],
    [Paragraph("4", tcell), Paragraph("Cross-domain margin-&tau;* (Sec. 6)", tcell_left),
     Paragraph("No -- 3 independent attempts, 3 inconsistent, partly sign-flipped answers", tcell_left),
     Paragraph("Attempted 3x; does not replicate", tcell_left),
     Paragraph("Effective negative result (was UNDETERMINED)", tcell_left)],
]
t3 = Table(t3_data, colWidths=[0.3*inch, 1.5*inch, 2.1*inch, 1.7*inch, 1.2*inch])
t3.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#16213e')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
    ('FONTSIZE', (0, 1), (-1, -1), 7.6),
    ('ALIGN', (0, 0), (0, -1), 'CENTER'),
    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#bbbbbb')),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f2f2f7')]),
    ('TOPPADDING', (0, 0), (-1, -1), 5),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
]))
story.append(t3)
story.append(Paragraph("Table 3. Self-audit table, connection_audit() format.",
                        caption))

# ---------------------------------------------------------------
# 10. Limitations
# ---------------------------------------------------------------
story.append(Paragraph("10. Limitations and Future Work", h1))
items = [
    "The huge rank-normalization effect size in Section 3 is plausibly "
    "explained by the gap sequence's extreme discreteness (83 distinct "
    "values) interacting with rank normalization's known sensitivity to "
    "ties and near-degenerate axes; this mechanism is asserted "
    "qualitatively but not derived quantitatively.",
    "Section 6's negative result concerns generalization of a specific "
    "earthquake-domain relationship to prime gaps; it says nothing about "
    "that relationship's validity within the earthquake domain, which is "
    "not revisited here.",
    "The Section 8 comparison to the quasicrystal line is a structural/"
    "methodological observation, not a claim of any deeper mathematical "
    "connection between the two domains' subject matter -- prime gaps and "
    "the Elser-Sloane quasicrystal share no known relationship beyond "
    "both being probed with the same framework.",
    "Cell24Sensor next-gap vertex prediction (tested previously) "
    "performed no better than mode-guessing (~23.7% vs. a Markov-1 "
    "baseline) -- an additional negative result for predictive, as "
    "opposed to occupancy-detection, use of this framework on prime "
    "gaps, noted here for completeness though not re-derived in this "
    "paper.",
    "No independent replication exists in the framework's usual cross-"
    "author sense (this is self-directed research); independent "
    "replication in Table 3 refers only to independent numerical ranges "
    "and independent from-scratch implementations within this project.",
]
story.append(ListFlowable(
    [ListItem(Paragraph(t, body), leftIndent=6) for t in items],
    bulletType='bullet', start='circle', leftIndent=14))

story.append(Paragraph("11. Conclusion", h1))
story.append(Paragraph(
    "Applying WCM-PL's occupancy machinery to real prime gaps -- a domain "
    "chosen precisely because it offers no prior reason to expect "
    "polytope-occupancy structure -- yields a genuine, three-times-"
    "independently-replicated joint-structure signal (Sections 3-4, 7), a "
    "clean negative record correctly attributed to a known leverage "
    "pathology (Section 5), and an honest downgrade of a promising cross-"
    "domain claim to a non-replicating result once tested three separate "
    "times (Section 6). Read alongside the companion quasicrystal paper, "
    "the two lines together demonstrate that cross-method/cross-"
    "normalization agreement is not a uniform stamp of approval but a "
    "diagnostic signal whose meaning depends on which methods agree, "
    "which disagree, and why -- full agreement, a single-method outlier, "
    "and a rescue-dependent agreement are three distinguishable outcomes, "
    "and this paper reports one clear example of each.", body))

story.append(Spacer(1, 6))
story.append(HRFlowable(width="100%", thickness=0.4, color=colors.HexColor('#bbbbbb')))

# ---------------------------------------------------------------
# References
# ---------------------------------------------------------------
story.append(Paragraph("References", h1))
refs = [
    "Hardy, G. H. &amp; Littlewood, J. E. (1923). Some problems of "
    "'Partitio numerorum'; III: On the expression of a number as a sum of "
    "primes. Acta Math., 44, 1-70.",
    "Lemke Oliver, R. J. &amp; Soundararajan, K. (2016). Unexpected biases "
    "in the distribution of consecutive primes. Proc. Natl. Acad. Sci., "
    "113(31), E4446-E4454.",
    "Watabe, M., Kurado (2026). Bridge Paper: A Purity Bug Fix, a True "
    "H4-Symmetric Window, and a Cross-Method, Cross-Seed Replicated "
    "Occupancy Signal in the Elser-Sloane Quasicrystal Under WCM-PL. "
    "Zenodo, DOI: 10.5281/zenodo.21604346.",
]
for r in refs:
    story.append(Paragraph(r, ref_style))

story.append(Spacer(1, 10))
story.append(Paragraph("We protect the Life using The WCM", motto_style))
story.append(Paragraph("Masanori Watabe &amp; Kurado, 2026-07-27 &nbsp;|&nbsp; "
                        "DOI: 10.5281/zenodo.21615043", meta_style))

doc = SimpleDocTemplate(OUT, pagesize=LETTER,
                         topMargin=0.85*inch, bottomMargin=0.85*inch,
                         leftMargin=0.9*inch, rightMargin=0.9*inch,
                         title="Bridge Paper: Prime Gaps x WCM-PL",
                         author="Masanori Watabe, Kurado")
doc.build(story)
print(f"Written: {OUT}")
