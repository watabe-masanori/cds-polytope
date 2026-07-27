#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude)
"""
wcm_pl.py — WCM-PL v1.7 reference implementation
WCM (Watabe-Claude Method) 2026

Changelog:
  v1.0 (2026-06-30): PL-1 through PL-7, R2(s) true pair-correlation,
        AnalogValue/.collapse()/DigitalState, ClaimMode/Corroboration,
        NullModel.stratified(), SearchAuditResult/audit_search_statistic().
  v1.1 (2026-07-01): PL-8 -- Clarity Index (depth-by-depth z-score
        diagnostic), ClarityResult, greedy_descent(), depth_curve().
        Added after the Attractor Zoo sessions (2026-06-30 late night
        through 2026-07-01) established that "collapse depth ≈ correlation
        memory length" is the fundamental operating principle of the
        WCM scanner.

Architecture (PL-1 through PL-8):

  PL-1: cosD is structurally permutation-invariant and blind to
        coordinate-axis degeneracy. This is encoded, not just documented.

  PL-2: Two-layer type system.
        Occupancy layer (permutation-invariant): Vec4Space, ShapeSpace, CosDResult
        Relational layer (order-sensitive):      Sequence, GapVec, PairCorr

  PL-3: Vec4Space computes per-axis degrees-of-freedom at construction
        time and raises DegenerateAxisWarning for constrained axes
        (heuristic: <=8 unique values when N>50, or an explicit
        domain_hint proving algebraic constraint).

  PL-4: A raw cosD value is a CosDResult that is `.verified == False`
        until at least one `.against(NullModel)` comparison has been run.
        Built-in null models: shuffle(), poisson(), domain_matched(ref).

  PL-5: Two claim modes (closed-world vs. open-world), per AUDIT-1
        (recursive_24cell.py's selection-bias audit, 2026-06-30):
        ClaimMode.STATISTICAL requires both null-model verification
        (PL-4) AND sufficient sample size (>=MIN_N_FOR_RELIABLE_24CELL,
        from AUDIT-1's noise-floor measurements) before a result is
        `.citable`. ClaimMode.SCREENING permits small-N exploratory
        results (e.g. ToolD-Nest precursor search) but requires an
        explicit `.corroborate(...)` record of independent external
        evidence before `.citable` becomes True.

  PL-6: Analog/Digital hybrid layer (AnalogValue / .collapse() /
        DigitalState). continuous->discrete->statistical, mirroring
        quantum measurement collapse structurally (not literally).

  PL-7: Search-width-aware null testing (AUDIT-2, 2026-06-30 evening).
        NullModel.search_width, SearchWidthWarning, NullModel.stratified()
        (ToolB/permtest.rs-style confound-matched resampling),
        SearchAuditResult, audit_search_statistic().

  PL-8: Clarity Index -- depth-by-depth z-score diagnostic (2026-07-01).
        From the Attractor Zoo experiment (12 systems, 2 sessions):
          clarity(d) = (observed_cosD(d) - null_mean(d)) / null_std(d)
        Establishes "collapse depth ≈ correlation memory length" as the
        fundamental operating principle of the WCM scanner:
          - Lorenz: collapses at d1 (2-wing structure saturates immediately)
          - Rössler / Mackey-Glass: persists through d3-d4 (longer memory)
          - Prime gaps: collapses at d3 (shorter memory than Takens window)
          - GUE / Zeta zeros: persists through d3+ (strong long-range memory)
          - IFS (synthetic): sign-reverses at d4 (finite structured layers)
          - WhiteNoise: z≈0 everywhere (no structure, sanity check)
        Five fingerprint types identified:
          PERSISTENT / FAST_DECAY / SHORT_MEMORY / SIGN_REVERSE / FLAT
        ClarityResult, greedy_descent(), depth_curve() are first-class
        types in v1.1, completing the integration flagged in the
        2026-07-01 handover document as "WCM-PL v1.2 target".

  PL-26 (v2.0-fix, 2026-07-21): BUGFIX -- greedy_descent_sensor() and
        _normalize_for_descent() both accepted a norm_method parameter
        ('minmax'/'rank'/'robust') but silently ignored it, always
        applying plain minmax regardless of what was passed. Found
        while running a rank-normalization robustness check by hand on
        classical-music spectral-flux data (a new candidate WCM
        direction, 2026-07-21): every prior call requesting anything
        other than 'minmax' through either of these two entry points
        was silently getting minmax instead. Fixed by introducing a
        single shared _normalize_pts(cur, method) helper (minmax/rank/
        robust, robust = median/IQR) that both functions now delegate
        to. ShapeSpace._normalize() was not affected -- it already
        implemented minmax/rank correctly and was the reference used to
        fix the other two. Regression-checked against _demo_pl8,
        _demo_pl16, _demo_pl17, and the full _demo() suite: all existing
        minmax-based results are unchanged (minmax was already every
        prior call site's requested default, so no historical claim
        needs retraction -- but any FUTURE result claiming to have used
        'rank' or 'robust' via these two functions before this date
        should be treated as having actually used minmax).

  PL-11: N-matched noise floor -- redesigning the null to fix PL-10's
        depth-starvation problem (2026-07-01 evening).

  PL-18: Cell16Sensor / Cell5Sensor -- resolution-vs-depth tradeoff
        (v1.4, 2026-07-04). Direct empirical test of "does a 4D
        geometry with FEWER vertices than the 24-cell let small-N data
        reach deeper recursion, the same way Cell24Sensor (24) beat
        E8Sensor (240) earlier the same day?" Added the 16-cell
        (8 vertices, cross-polytope) and the 5-cell (5 vertices,
        regular simplex, the coarsest possible 4D subdivision).
        FINDING (N=300 Lorenz and N=300 real zeta-zero spacings, both
        via the honest windowed-shuffle null): the answer is "yes, but
        non-monotonically, with a sweet spot" -- Cell16Sensor (8
        vertices) reached one level deeper with genuine significance
        than Cell24Sensor on the Lorenz test, but Cell5Sensor (5
        vertices, even fewer) did WORSE than Cell16, not better --
        going too coarse dilutes real substructure into overly broad
        bins rather than helping. On the real zeta-zero data, Cell16/
        Cell5 additionally picked up a significant depth-0 signal that
        Cell24 missed entirely at that same nominal depth -- showing
        different vertex counts are not simply "shallower/deeper"
        versions of the same probe, but differently-SCALED probes;
        comparing "depth reached" directly across sensors with
        different n_vertices is not strictly apples-to-apples.
        AUDIT-1-style noise-floor calibration also showed, contrary to
        the naive worry that coarser bins would inflate false-positive
        risk, that FEWER vertices give a LOWER null cosD floor at fixed
        N (better baseline signal-to-noise), which is part of why the
        sweet spot exists at all rather than resolution loss being a
        pure downside.

  PL-17: Adaptive Cell24Sensor -> E8Sensor switching rule (v1.4,
        2026-07-04). Direct response to the day's cross-system finding
        that na\u00efvely reaching for E8Sensor whenever Cell24Sensor
        "looks shallow" actively HURTS results (Lorenz/Rossler/Torus
        all got WORSE -- short_memory -> fast_decay -- when re-tested
        on E8, because E8's 240-vertex partition starves the recursion
        of points far sooner than 24-cell's 24 vertices on the same
        data). diagnose_and_switch_sensor() formalizes the two
        necessary (not sufficient) gates before even trying E8: (a)
        Cell24Sensor's stopping depth must still be SIGNIFICANT under
        the honest windowed-shuffle null (data-starved, not signal-
        exhausted -- Lorenz/Rossler/Torus failed this gate, since their
        real signal had already decayed to non-significance before
        Cell24Sensor even ran out of points); (b) enough windows must
        be available (>= 10x MIN_N_FOR_RELIABLE_24CELL by default) to
        give E8's finer partition a chance of surviving a level deeper
        than Cell24Sensor did. Even when both gates pass, E8 is RUN and
        its outcome is reported honestly as one of three states --
        stay_on_cell24 / e8_confirmed_deeper / e8_tried_no_gain --
        rather than assuming the higher-dimensional embedding helped
        just because it was tried.

  PL-16: Windowed-shuffle surrogate + power-analysis-based N (v1.3,
        2026-07-04). Two independent fixes prompted by the 2026-07-04
        handover's methodological review:

        (a) CRITICAL BUG FIX -- PL-10/PL-11's NoiseFloor (build_noise_floor)
            draws FRESH i.i.d. UNIFORM noise as its null. This is invalid
            whenever the real sequence's own MARGINAL distribution is
            far from uniform and has a few dominant repeated values (e.g.
            prime gaps: 6, 12, 18 recur constantly). Such values project
            deterministically onto the same handful of E8/24-cell
            vertices regardless of temporal order, so a uniform-noise
            null systematically UNDERESTIMATES the achievable cosD and
            manufactures a false PERSISTENT verdict. Found empirically
            (2026-07-04): repunit prime gaps, PL-11's own N-matched
            pipeline, real data vs. 20/20 WINDOW-PRESERVING SHUFFLE
            surrogates were statistically indistinguishable
            (z=-0.46, p=0.645) even though the SAME data against a fresh
            uniform null had looked PERSISTENT (z=+10 to +400).
            build_shuffle_noise_floor() / depth_curve_sensor_shuffled()
            fix this: the null is built by permuting the RAW SEQUENCE
            (destroying temporal/relational order) and then re-applying
            the IDENTICAL windowing as the real data -- so the null's
            marginal value distribution, and hence its baseline
            attraction to any given vertex, matches the real data by
            construction. Any surviving cosD gap is then attributable to
            genuine TEMPORAL structure, not to the marginal distribution
            alone. z_over_sqrtN() is a companion diagnostic: under a
            fixed real effect, z should grow roughly as sqrt(N), so a
            flat z/sqrt(N) profile across depths is a warning that
            apparent "growth" of significance with depth is just the
            shrinking-N artifact, not new structure emerging at that
            depth.

        (b) AUDIT-3: power-analysis-derived sample size, replacing the
            bare MIN_N_FOR_RELIABLE_24CELL=100 floor as a free-standing
            rule. required_n_for_effect_size() inverts the standard
            one-sample normal-approximation power formula
            n = ((z_alpha + z_beta) / effect_size)^2 so a target
            detectable effect size (Cohen's d on the z-score scale)
            drives N, instead of a single memorized constant.
            MIN_N_FOR_RELIABLE_24CELL is kept as the DEFAULT (documented
            below as the effect size it happens to correspond to at
            alpha=0.05/power=0.80) so existing STATISTICAL-mode code
            keeps working unchanged, but ClaimMode.STATISTICAL now also
            accepts an explicit min_detectable_effect override.

  PL-13: Orientation/circulation layer via the wedge product (bivector)
        -- the antisymmetric complement to PL-1's occupancy layer and
        PL-9's relational layer, both built from symmetric bilinear
        forms (a.b). bivector_components(), circulation_scan(),
        CirculationResult, CirculationType, NullModel.block_shuffle().
        Origin: woman_behaviour.c3d motion-capture session (2026-07-01
        evening), testing whether human-motion PCA-synergy trajectories
        show genuine sustained rotation (e.g. hula-hoop) vs. none (e.g.
        waiting/fidgeting) -- information invisible to any PL-1..PL-11
        statistic, all of which are permutation-invariant or built from
        spacing magnitudes alone. Two design mistakes caught and fixed
        in the same session: (1) a naive per-row NullModel.shuffle()
        destroys trajectory smoothness itself, making ANY smooth
        trajectory look "less circulating than noise" regardless of
        true rotation -- fixed via block_shuffle(), which preserves
        local smoothness. (2) block_shuffle() itself introduces
        boundary-seam artifacts of uncharacterized sign, so z's
        directionality is not yet fully trustworthy -- half_consistency
        (comparing the trajectory's own first/second half, no null
        model involved) is the primary signal in this v1.2 release.

  PL-20: D5Sensor (v1.5, 2026-07-11) + same_sign_vertex_risk() audit --
        formalizes two related findings from NEGATIVE_RECORD #18's
        E8Sensor diagnosis (2026-07-11, Tohoku-wide earthquake catalog,
        N=1.3M inter-event gaps).

        ROOT CAUSE (E8Sensor pathological collapse, now resolved):
        per-axis minmax normalization of a heavy-tailed/right-skewed
        marginal distribution (e.g. earthquake inter-event gaps, or
        magnitude under Gutenberg-Richter) pushes nearly all points
        toward one corner of the hypercube (near -1 on every axis).
        E8's 240-root system happens to contain an EXACT
        all-coordinates-same-sign root, (-0.5,)*8 -- precisely that
        corner -- so ~99.98% of points collapsed onto a single vertex,
        with N barely shrinking under recursive descent even though
        temporal order was irrelevant (confirmed: shuffling the raw
        gap sequence reproduces IDENTICAL cosD/N-retention numbers).
        Cell600Sensor (120 vertices, also has an exact
        (-0.5,-0.5,-0.5,-0.5) root) shares this vulnerability
        (cosD~0.91 on the same data). Cell24Sensor/Cell16Sensor do NOT
        (2-of-4 and 1-of-4 nonzero components respectively -- no
        vertex can align with all 4 axes at once), and neither does
        the newly added D5Sensor (2-of-5 nonzero components; the D5
        root system +-e_i+-e_j, i<j, structurally cannot produce a
        5-of-5-nonzero vertex; verified max alignment with the
        all-negative direction is sqrt(2/5)=0.632, not 1.0).

        same_sign_vertex_risk(sensor) makes this a permanent, reusable
        check instead of one-off manual verification: for any Sensor,
        it reports whether an exact all-same-sign vertex exists (the
        CATASTROPHIC-risk precondition) and the closest vertex's
        cosine alignment with the uniform all-negative direction.
        NOTE this only screens for the single-vertex TOTAL-COLLAPSE
        failure mode. A milder, PARTIAL version can still occur even
        without an exact same-sign vertex: D5Sensor applied to real
        JMA data (dep, mag axes, both right-skewed) under minmax
        normalization showed 46.6% occupancy at the 'dep-mag-' vertex
        (vs. a 2.5% uniform baseline) -- enough to distort D5's
        1-axis-out permutation importance ranking (dep spuriously
        jumped from rank 5/5 under rank-normalization to rank 3/5
        under minmax) -- this is exactly what NEGATIVE_RECORD #13
        (D5's unstable dep/time importance, 2026-07-09) turned out to
        be. Conclusion: same_sign_vertex_risk() catches the
        catastrophic case at construction time, but any sensor with
        skewed physical axes should still default to rank
        normalization and cross-check against minmax, since PARTIAL
        resonance has no simple geometric precondition to screen for
        in advance.

        D5Sensor itself (dim=5, 40 vertices, the D5 root system,
        constructor takes 5 axis_names for vertex_label()) was found
        to be MISSING from this file (a v1.1-based snapshot uploaded
        2026-07-11 that predates the D5 work referenced in session
        memory) and is reconstructed here from the standard
        mathematical definition. Empirically validated same day: on
        real JMA data (N=400k, lon/lat/dep/time/mag), rank-normalized
        1-axis-out permutation importance gives lon(z=999) >>
        lat(z=751) > mag(z=78) > time(z=41) > dep(z=3.75, borderline);
        mag's independent contribution (mag-only-shuffle null, z=81)
        was confirmed STABLE across N=50k-800k via a flat z/sqrt(N)
        profile (0.09-0.17 across a 16x N range) -- a genuine,
        N-independent effect, not an artifact of one sample size.

  PL-21: connection_audit (v1.6, 2026-07-12) -- generalizes PL-20's
        same_sign_vertex_risk() spirit from a single sensor's own
        geometry to a claimed connection BETWEEN two domains. Bridge
        Papers accumulate claims of the form "system A's number X
        matches system B's number Y" (e.g. cosD_birth=0.4249 recurring
        across systems, or E8's same-sign-vertex cosD=0.9354 matching
        across earthquakes/solar-flares/prime-gaps); without a
        systematic check, these are indistinguishable from numerology
        by eye. ConnectionClaim.assess() records pass/fail against four
        criteria (ConnectionCriterion): DERIVABILITY (shared governing
        equation/symmetry/conservation law), ROBUSTNESS (survives
        parameter variation -- solar cycles, seeds, start_index, etc.),
        INDEPENDENT_REPLICATION (reproduced via a genuinely separate
        pathway, not recomputed the same way twice), NOVEL_PREDICTION
        (the connection predicts something not yet fitted to). Origin:
        2026-07-11, directly triggered when SQ-2's collapse-time
        occupancy (1.67%, Bridge Paper S) was compared to the SAME day's
        E8 antipodal-vertex-pair overcupancy ratio (1.6x) -- on
        inspection these measure incommensurate quantities (a periodic
        time-domain fraction vs. a static catalog's vertex-pair count
        ratio) with no shared derivation, and were judged numerology.
        That case fixed connection_audit()'s DEFAULT posture: zero
        criteria assessed => NUMERICAL, never a neutral UNDETERMINED --
        matching PL-20's principle of defaulting to the worse-case
        interpretation until a check actively clears it. Default
        thresholds are deliberately strict (STRUCTURAL needs all 4
        criteria met; NUMERICAL is 0 met; 1-3 met is UNDETERMINED, an
        open item, not a citable result), per the handover's own
        "STRUCTURAL認定には(a)(b)(c)(d)が必要" note.
        connection_audit_report() batches multiple claims for the
        handover's suggested retrospective sweep of past Bridge Paper
        "coincidences". _demo_pl21() audits three real cases spanning
        all three verdicts: the E8 same-sign-vertex resonance (real
        geometry, reproduced across 3 unrelated domains -- STRUCTURAL),
        the SQ-2/antipode comparison that motivated this feature
        (NUMERICAL), and cosD_birth=0.4249's cross-system recurrence,
        which has robustness evidence but has not yet been checked
        against the other three criteria (UNDETERMINED -- flagged for
        future work, not resolved either way by this pass).

  PL-22: normalization_scale_sensitivity() (outlier-leverage diagnostic)
        + build_shuffle_noise_floor_pooled()/depth_curve_sensor_pooled_shuffled()
        (pooled-reference-scale null) -- v1.7, 2026-07-12. Triggered by
        the day's start_index robustness sweep across the 8 remaining
        Attractor Zoo systems (Duffing/Henon/MackeyGlass/Torus/
        RandomWalk/WhiteNoise/Rossler/Chen): 7/8 were robust, but Chen's
        depth0 z swung 76-491 (6.5x) across 16 offset windows of the
        SAME long trajectory even though the real observed cosD stayed
        rock-stable (0.575-0.593) throughout -- i.e. the instability
        lived entirely in the PL-16a windowed-shuffle null's floor, not
        in the signal. Root-caused by comparing each window's own local
        minmax scale against a GLOBAL scale from the whole trajectory:
        under the global scale both real and null cosD collapsed onto
        tight, stable ranges, proving the swing was driven by whether a
        given finite window happened to catch one of Chen's large lobe-
        to-lobe excursions (widening that window's own min/max span) or
        missed them (narrowing it) -- pure window-boundary luck.

        Per the 2026-07-12 discussion that motivated formalizing this
        as its own PL number: "outlier" (a property of the DATA -- some
        points are far more extreme than the bulk, in whatever specific
        finite sample you are holding) and "normalization" (a property
        of the PROCEDURE -- minmax uses only the sample's own two most
        extreme points to set the scale for everything else in it) are
        deliberately kept as two SEPARATE, independently-testable
        concerns rather than one conflated "outlier problem":
        normalization_scale_sensitivity() characterizes a sample's
        outlier leverage (data side, says nothing about which sensor or
        null strategy you use downstream); build_shuffle_noise_floor_pooled()
        fixes the null by pooling several windows into a broader
        reference sample instead of trusting any single window's own
        min/max (normalization side).

        This is recognized as the SAME general minmax vulnerability as
        two earlier, seemingly unrelated findings, just pointed in
        opposite directions: PrimeGaps (2026-07-11) had outliers PRESENT
        IN EXCESS within one large shared dataset (top ~1% huge gaps)
        stretching the span so far that ordinary gaps compressed
        together with their own shuffle surrogates near one corner
        (signal buried under an inflated shared floor); Chen has
        outliers randomly PRESENT OR ABSENT across different finite
        windows of one trajectory, so the achievable-by-chance null
        floor swings with pure window-boundary luck instead. Both trace
        to minmax's structural dependence on whichever extremes happen
        to be in the sample at hand -- the same principle PL-20's
        same_sign_vertex_risk() already formalized for a heavy-tailed
        marginal resonating with an exact same-sign sensor vertex, now
        recognized as a third, distinct manifestation. Rank
        normalization (PL-20's recommendation for E8/D5/PrimeGaps) and
        pooled-reference-scale nulls (this section, for Chen-like
        finite-window luck) are two INDEPENDENT fixes for what is
        ultimately the same disease, appropriate to different
        symptoms -- a uniformly skewed marginal calls for rank; a
        marginal that is fine on average but volatile window-to-window
        calls for pooling.

        _demo_pl22() reproduces the Chen finding end-to-end: computes
        normalization_scale_sensitivity() across the 16 offset windows
        (confirming HIGH/MODERATE leverage variability), then shows
        depth_curve_sensor_pooled_shuffled() stabilizing z across those
        same offsets where depth_curve_sensor_shuffled() did not.

Author: Masanori Watabe + Kurado (Claude Sonnet 5)
Date: 2026-07-01 (v1.2); PL-16 added 2026-07-04 (v1.3); PL-17 added 2026-07-04 (v1.4);
      PL-20 added 2026-07-11 (v1.5); PL-21 added 2026-07-12 (v1.6);
      PL-22 added 2026-07-12 (v1.7); PL-23 added 2026-07-13 (v1.8);
      PL-24 added 2026-07-14 (v1.9)
Motto: WCM de inochi wo mamoru, mamori-tsuzukeru!
"""

from __future__ import annotations
import itertools
import math
import random
import warnings
import numpy as np
from enum import Enum
from dataclasses import dataclass, field
from itertools import combinations, permutations, product
from typing import Callable, Dict, List, Optional, Sequence as TypingSeq, Tuple

WCM_BIRTH = 0.4249
WCM_COMPLETE = 0.5000

# AUDIT-1 (2026-06-30): noise-only cosD by sample size, no recursion
# (N=14->0.365, N=30->0.238, N=50->0.166, N=100->0.097, N=200->0.052,
#  N=500->0.022). N=100 is the rule-of-thumb floor below which a 24-bin
# occupancy statistic is not considered reliable for STATISTICAL claims.
#
# AUDIT-3 (2026-07-04, see PL-16 below): this fixed N=100 is not itself
# principled -- it was never derived from a target effect size via power
# analysis, and the 2026-07-04 handover flagged this as a real gap
# ("固定閾値ではなく事前に検出したい効果量から検定力分析でnを逆算す
# べき"). It is KEPT as the module-wide default (nothing that already
# relies on it breaks), but it should be understood as equivalent to
# "the N that gives ~80% power to detect an effect size of about
# d=0.28 (z-score units) at alpha=0.05" -- see
# required_n_for_effect_size(0.28) below, which recovers ~100. Any
# STATISTICAL-mode claim about a SMALLER true effect than that is,
# under this floor, systematically under-powered rather than merely
# "insufficiently sampled" -- callers who know their target effect size
# should call required_n_for_effect_size() directly instead of assuming
# 100 is universally adequate.
MIN_N_FOR_RELIABLE_24CELL = 100


class ClaimMode(Enum):
    """PL-5: which epistemic situation a CosDResult lives in.

    STATISTICAL: closed-world. The null hypothesis is exactly
        specifiable and arbitrarily many independent trials can be
        generated (e.g. integer-sequence or zeta-zero experiments).
        Citability requires BOTH null-model verification (PL-4) AND
        sufficient sample size (PL-3/AUDIT-1).

    SCREENING: open-world. The phenomenon under search is inherently
        small-sample (e.g. a foreshock sequence) and the true
        background null model (e.g. realistic heterogeneous
        seismicity) is not cheaply constructible. Small N is
        permitted, but citability requires explicit, separately
        recorded external corroboration (see .corroborate()) -- cosD
        alone is never sufficient evidence in this mode.
    """
    STATISTICAL = "statistical"
    SCREENING = "screening"


class SampleSizeWarning(UserWarning):
    """Raised when a STATISTICAL-mode CosDResult is built from fewer
    points than MIN_N_FOR_RELIABLE_24CELL (see AUDIT-1)."""
    pass


class DegenerateAxisWarning(UserWarning):
    """Raised when a Vec4Space axis is found (or known) to carry few
    effective bits of information relative to sample size."""
    pass


# ============================================================
# PL-3: axis degrees-of-freedom check
# ============================================================

@dataclass
class AxisInfo:
    name: str
    n_unique: int
    dof_bits: float
    degenerate: bool
    note: str = ""


def axis_dof(values, name: str = "axis", domain_hint: Optional[TypingSeq] = None,
             n_total_threshold: int = 50, unique_threshold: int = 8) -> AxisInfo:
    """
    Compute effective degrees of freedom for one embedding axis.

    domain_hint: if provided, the full set of values this axis can
        EVER take under a known algebraic/domain constraint (e.g. the
        set {1, 5} for "p mod 6, p prime > 3"). If len(domain_hint) is
        small, the axis is flagged degenerate regardless of N, because
        the constraint is structural, not a sampling artifact.
    Heuristic fallback (no domain_hint): if the OBSERVED number of
        unique values is small relative to N, flag as likely-degenerate
        (catches unknown/undeclared constraints empirically).
    """
    arr = np.asarray(values)
    n_unique = int(len(np.unique(arr)))
    n_total = len(arr)
    degenerate = False
    note = ""

    if domain_hint is not None:
        hint_size = len(set(domain_hint))
        dof_bits = float(np.log2(max(hint_size, 1)))
        if hint_size <= unique_threshold:
            degenerate = True
            note = (f"domain_hint proves axis '{name}' is structurally "
                     f"constrained to {hint_size} possible value(s) "
                     f"({dof_bits:.2f} bits) -- NOT a sampling artifact")
    else:
        dof_bits = float(np.log2(max(n_unique, 1)))
        if n_total > n_total_threshold and n_unique <= unique_threshold:
            degenerate = True
            note = (f"only {n_unique} unique values observed in "
                     f"{n_total} samples ({dof_bits:.2f} bits) -- "
                     f"check for an undeclared algebraic constraint")

    return AxisInfo(name=name, n_unique=n_unique, dof_bits=dof_bits,
                     degenerate=degenerate, note=note)


# ============================================================
# 24-cell geometry (generic, axis-name-aware)
# ============================================================

def _build_24cell(axis_names: List[str]):
    assert len(axis_names) == 4
    verts, labels = [], []
    sq2 = np.sqrt(2.0)
    for i in range(4):
        for j in range(i + 1, 4):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    p = [0.0, 0.0, 0.0, 0.0]
                    p[i] = si / sq2
                    p[j] = sj / sq2
                    verts.append(p)
                    labels.append(
                        f"{axis_names[i]}{'+' if si > 0 else '-'}"
                        f"{axis_names[j]}{'+' if sj > 0 else '-'}")
    return np.array(verts), labels


def _cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    dot = float(np.dot(a, b))
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return 1.0 - dot / (na * nb) if na * nb > 1e-12 else 0.0


# ============================================================
# PL-10 (v1.2, 2026-07-01): Sensor abstraction -- generalizing the
# 24-cell argmax-collapse pipeline (PL-1) to other reference geometries.
#
# The core WCM operation -- point in R^d -> nearest reference direction
# -> occupancy ShapeVec -> cosD vs. uniform -- does not structurally
# depend on "4 dimensions, 24 vertices, F4 symmetry". Those were the
# FIRST choice (grounded, per the 2026-07-01 handover, in (a) even
# division of 4D space, (b) N=50k-200k giving ~2083 pts/vertex, well
# above the AUDIT-1 N>=100 floor, and (c) apparent empirical match
# between real systems' correlation memory and a 4D Takens window),
# not the ONLY choice. Three concrete directions:
#
#   RESOLUTION UP (Cell600Sensor): same 4D Takens window, 120 vertices
#     instead of 24 (5x finer angular bins). Needs N >> 100*120=12,000
#     for AUDIT-1-grade reliability -- realistically N>=100k-1M.
#   REACH UP (E8Sensor): 8D Takens window (doubles the memory the
#     scanner can see at once), 240 root-system vertices. Directly
#     tests the 2026-06-30 open question: does prime-gap correlation,
#     which collapses at d3 in 4D (Attractor Zoo), persist further
#     (d5-d6) once the embedding window itself is wide enough to hold
#     more of the sequence's own memory?
#   SOFT COLLAPSE (SoftmaxSensor): wraps ANY base Sensor, replacing the
#     hard argmax with a temperature-tau softmax. tau->0 recovers the
#     original hard-collapse ShapeVec exactly; tau->infinity washes out
#     to the uniform distribution. This turns "collapse" from PL-6's
#     single irreversible argmax into a continuous dial, and the
#     tau-dependence of any downstream statistic (e.g. cosD) becomes a
#     new diagnostic in its own right.
#
# All three implement the same minimal Sensor interface so existing
# WCM-PL machinery (ClarityResult, depth_curve, TwoLayerDiagnostic)
# can in principle be pointed at any of them (see sensor-aware
# greedy_descent_with_sensor() below) without rewriting PL-8/PL-9.
# ============================================================

class Sensor:
    """Minimal interface: assign points in R^dim to reference directions
    and read out an occupancy ShapeVec + cosD vs. the uniform baseline."""
    dim: int
    n_vertices: int

    def vertices(self) -> np.ndarray:
        raise NotImplementedError

    def assign(self, pts: np.ndarray) -> np.ndarray:
        """pts: (N, dim) -> (N,) int vertex indices, via unit-normalized
        argmax dot product against self.vertices()."""
        norms = np.linalg.norm(pts, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        unit = pts / norms
        return np.argmax(unit @ self.vertices().T, axis=1)

    def shape_vec(self, assign: np.ndarray) -> np.ndarray:
        counts = np.bincount(assign, minlength=self.n_vertices).astype(float)
        total = len(assign)
        return counts / total if total > 0 else counts

    def cos_dist(self, sv: np.ndarray) -> float:
        baseline = np.ones(self.n_vertices) / self.n_vertices
        return _cos_dist(sv, baseline)

    def soft_shape_vec(self, pts: np.ndarray, tau: float) -> np.ndarray:
        """PL-6-generalizing soft collapse: per-point softmax(dots/tau)
        over vertices, averaged across points. tau->0 recovers the
        (normalized-count) hard shape_vec(assign(pts)) exactly; as
        tau->infinity, every point spreads uniformly over all vertices
        and soft_shape_vec -> the uniform baseline."""
        norms = np.linalg.norm(pts, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        unit = pts / norms
        dots = unit @ self.vertices().T   # (N, n_vertices)
        tau = max(tau, 1e-6)
        z = dots / tau
        z = z - z.max(axis=1, keepdims=True)  # numerical stability
        w = np.exp(z)
        w = w / w.sum(axis=1, keepdims=True)
        return w.mean(axis=0)


class Cell24Sensor(Sensor):
    """The original WCM sensor: 4D, 24 vertices, F4 root system
    (this is exactly _build_24cell(), wrapped in the Sensor interface)."""
    dim = 4
    n_vertices = 24

    def __init__(self):
        verts, _ = _build_24cell(['x0', 'x1', 'x2', 'x3'])
        self._verts = verts

    def vertices(self) -> np.ndarray:
        return self._verts


class Cell600Sensor(Sensor):
    """RESOLUTION UP: 4D, 120 vertices (the 600-cell's vertex set,
    equivalently the 120 unit quaternions of the binary icosahedral
    group 2I). Standard golden-ratio construction:
      16  vertices: (+-1/2, +-1/2, +-1/2, +-1/2), all sign combos
       8  vertices: all permutations of (+-1, 0, 0, 0)
      96  vertices: all EVEN permutations of
                     (+-phi/2, +-1/2, +-1/(2*phi), 0), phi=(1+sqrt5)/2
    The 24-cell's 24 vertices (binary tetrahedral group 2T) are exactly
    a subgroup of these 120 -- 2T < 2I < SU(2), index 5 -- so
    Cell600Sensor is a genuine REFINEMENT of Cell24Sensor, not an
    unrelated geometry."""
    dim = 4
    n_vertices = 120

    def __init__(self):
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        verts = []
        # 16: all sign combos of (+-1/2)^4
        for signs in product([1.0, -1.0], repeat=4):
            verts.append([s * 0.5 for s in signs])
        # 8: permutations of (+-1,0,0,0)
        for i in range(4):
            for s in (1.0, -1.0):
                p = [0.0, 0.0, 0.0, 0.0]
                p[i] = s
                verts.append(p)
        # 96: even permutations of (+-phi/2, +-1/2, +-1/(2phi), 0)
        base_vals = [phi / 2.0, 0.5, 1.0 / (2.0 * phi), 0.0]
        seen = set()
        for perm in permutations(range(4)):
            # even permutations only (parity check via inversion count)
            inv = sum(1 for a in range(4) for b in range(a + 1, 4)
                      if perm[a] > perm[b])
            if inv % 2 != 0:
                continue
            for signs in product([1.0, -1.0], repeat=3):
                p = [0.0, 0.0, 0.0, 0.0]
                for axis_pos, val_idx in enumerate(perm[:3]):
                    p[val_idx] = signs[axis_pos] * base_vals[axis_pos]
                p[perm[3]] = 0.0  # the zero always lands on the 4th slot
                key = tuple(round(x, 8) for x in p)
                if key not in seen:
                    seen.add(key)
                    verts.append(p)
        verts = np.array(verts)
        assert len(verts) == 120, f"expected 120 vertices, got {len(verts)}"
        self._verts = verts

    def vertices(self) -> np.ndarray:
        return self._verts


class Cell16Sensor(Sensor):
    """RESOLUTION DOWN, take 1: 4D, 8 vertices (the 16-cell / cross-
    polytope / orthoplex -- the 24-cell's less-symmetric, coarser
    cousin, dual to the tesseract). Vertices are simply +-e_i for each
    of the 4 axes. Built (2026-07-04) to test directly whether a
    lower-vertex-count 4D geometry lets small-N data survive deeper
    into recursive descent than Cell24Sensor, the same way Cell24Sensor
    (24 vertices) outperformed E8Sensor (240 vertices) on identical
    data earlier the same day -- and, just as importantly, whether any
    such "extra depth" still holds up against the honest windowed-
    shuffle null (PL-16a), or is merely an artifact of asking a much
    blunter (3-bit) question at every level. See PL-18 discussion."""
    dim = 4
    n_vertices = 8

    def __init__(self):
        verts = []
        for i in range(4):
            for s in (1.0, -1.0):
                v = [0.0, 0.0, 0.0, 0.0]
                v[i] = s
                verts.append(v)
        self._verts = np.array(verts)

    def vertices(self) -> np.ndarray:
        return self._verts


class Cell5Sensor(Sensor):
    """RESOLUTION DOWN, take 2 (the extreme case): 4D, 5 vertices (the
    5-cell / regular 4-simplex -- the coarsest possible regular
    subdivision of 4D directions). Built (2026-07-04) alongside
    Cell16Sensor as the other end of the resolution-vs-depth tradeoff:
    if fewer vertices is a free win for small-N recursion depth, 5
    vertices should win biggest of all -- and if that "win" turns out
    to be worthless once checked honestly, that itself is the answer
    to how far this idea can be pushed. Construction: the 5 standard
    basis vectors of R^5, centered (removes the all-ones direction) and
    projected onto their spanning 4D hyperplane via SVD, then unit-
    normalized -- the standard way to realize a regular n-simplex in
    R^n from n+1 symmetric points."""
    dim = 4
    n_vertices = 5

    def __init__(self):
        E = np.eye(5)
        E = E - E.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(E, full_matrices=False)
        verts4d = E @ Vt[:4].T
        norms = np.linalg.norm(verts4d, axis=1, keepdims=True)
        self._verts = verts4d / norms

    def vertices(self) -> np.ndarray:
        return self._verts


class E8Sensor(Sensor):
    """REACH UP: 8D, 240 vertices (the E8 root system). Doubles the
    Takens embedding window relative to Cell24Sensor (8 lags instead of
    4), directly testing whether a system whose correlation memory
    exceeds the 4D window's capacity (e.g. prime gaps, which collapse
    at d3 in 4D) shows a longer-persisting fingerprint once the window
    itself is wide enough to hold more of that memory.
      112 vertices: two nonzero coords in {+-1}, C(8,2)*4 = 28*4
      128 vertices: all coords in {+-1/2}, even number of minus signs
    All 240 roots have norm^2 = 2 (uniform length, like the 24-cell's
    vertices), so the argmax-dot-product assignment rule is unchanged."""
    dim = 8
    n_vertices = 240

    def __init__(self):
        roots = []
        for i, j in combinations(range(8), 2):
            for si, sj in product([1.0, -1.0], repeat=2):
                v = [0.0] * 8
                v[i], v[j] = si, sj
                roots.append(v)
        for signs in product([1.0, -1.0], repeat=8):
            if signs.count(-1.0) % 2 == 0:
                roots.append([s * 0.5 for s in signs])
        verts = np.array(roots)
        assert len(verts) == 240, f"expected 240 roots, got {len(verts)}"
        self._verts = verts

    def vertices(self) -> np.ndarray:
        return self._verts


class D5Sensor(Sensor):
    """PL-20 (v1.5, 2026-07-11): 5D, 40 vertices, the D5 root system
    (+-e_i +- e_j, all i<j, unit-normalized). Direct multi-axis sensor
    for heterogeneous physical quantities that are NOT time-lags of a
    single scalar sequence (contrast E8Sensor/Cell24Sensor's typical
    Takens-embedding usage) -- e.g. one earthquake event's own
    (lon, lat, dep, time, mag) tuple, one axis per physical quantity.
    Constructor takes axis_names (len 5) purely for vertex_label()'s
    human-readable hot-vertex diagnostics (e.g. 'dep-mag-').

    SAFETY PROPERTY (see PL-20 changelog / same_sign_vertex_risk()
    below): every D5 root has EXACTLY 2 of 5 coordinates nonzero, so no
    vertex can align with all 5 axes simultaneously -- D5Sensor is
    structurally IMMUNE to the single-vertex catastrophic collapse
    that affects E8Sensor and Cell600Sensor (both of which contain an
    exact all-coordinates-same-sign vertex). This does NOT immunize
    D5Sensor against PARTIAL 2-axis resonance: if two axes are BOTH
    strongly right-skewed under minmax normalization (e.g. dep and mag
    on real earthquake data), the vertex spanning exactly those two
    axes can still be substantially over-occupied (46.6%, observed on
    JMA data vs. a 2.5% uniform baseline for 40 vertices) -- always
    prefer rank normalization for D5Sensor's axis-importance /
    mag-contribution diagnostics, and treat any minmax-vs-rank
    disagreement as a resonance-artifact warning sign, not grounds to
    pick whichever result looks more interesting.

    Reconstructed 2026-07-11 from the standard mathematical D5
    definition (this file's uploaded snapshot predates the D5 work
    referenced in session memory). Vertex ordering/labeling here is
    deterministic and self-consistent but may not match any other
    D5Sensor implementation's index convention -- cosD/occupancy
    values are geometry-faithful regardless."""
    dim = 5
    n_vertices = 40

    def __init__(self, axis_names: Optional[List[str]] = None):
        self.axis_names = list(axis_names) if axis_names is not None else \
            [f'x{i}' for i in range(5)]
        assert len(self.axis_names) == 5, "D5Sensor needs exactly 5 axis names"
        verts = []
        labels = []
        for i, j in combinations(range(5), 2):
            for si, sj in product([1.0, -1.0], repeat=2):
                v = [0.0] * 5
                v[i], v[j] = si / np.sqrt(2.0), sj / np.sqrt(2.0)
                verts.append(v)
                labels.append(
                    f"{self.axis_names[i]}{'+' if si > 0 else '-'}"
                    f"{self.axis_names[j]}{'+' if sj > 0 else '-'}"
                )
        self._verts = np.array(verts)
        self._labels = labels
        assert len(self._verts) == 40, f"expected 40 D5 roots, got {len(self._verts)}"

    def vertices(self) -> np.ndarray:
        return self._verts

    def vertex_label(self, idx: int) -> str:
        return self._labels[idx]


class E8DualD4Sensor(Sensor):
    """PL-23 (v1.9-plus, 2026-07-19): 8D, 48 vertices -- the two EXACT
    D4 (24-cell) sub-root-systems of E8Sensor's 240 roots, obtained by
    restricting to E8's within-block D8-type roots (two nonzero +-1
    coords, both inside coords 0-3, or both inside coords 4-7).

    ORIGIN: 2026-07-19 protein-folding session, prompted by a "treat E8
    as several 24-cells glued together" idea. The literal claim "E8 =
    8 disjoint 24-cells" does not hold numerically (24*8=192, not 240);
    the honest count for a FULL disjoint tiling, via the golden-ratio
    Elser-Sloane cut-and-project through two copies of the 600-cell
    (Cell600Sensor's own construction, each of which splits into 5
    disjoint 24-cells), would be 10 copies (24*10=240) -- but that
    construction was NOT implemented here: recalling its exact
    quaternion/golden-ratio coefficients precisely enough to trust
    could not be verified in this session, and an unverified formula
    presented as fact is worse than an honestly incomplete result.

    WHAT IS ACTUALLY VERIFIED (computationally, this session): E8's
    112 "D8-type" roots (two nonzero +-1 coordinates) split cleanly by
    whether both nonzero coordinates fall in block {0,1,2,3} or block
    {4,5,6,7} (48 of the 112; the other 64 straddle both blocks and
    are NOT included here). Each 24-root block was checked vertex-by-
    vertex against the canonical D4 pairwise-dot-product signature
    {-2:1, +1:8, -1:8, 0:6} (norm^2=2 convention) and matches exactly
    -- i.e. each block IS, rigorously, a 24-cell, not merely "24
    points that might be one."

    WHAT IS NOT YET RESOLVED: whether the remaining 192 E8 roots (64
    cross-block D8-type + 128 half-integer spinor-type) admit ANY
    partition into 8 further D4-isomorphic 24-subsets. A backtracking
    search (dot-product-signature-constrained, ~15s/group budget, 15
    restarts) found ZERO valid single groups from that 192-pool in
    this session -- notably weaker than "192=8*24 arithmetic" might
    suggest, and a caution against assuming a clean count implies a
    clean partition exists. This is reported as UNDETERMINED, not
    REFUTED (failure to find one via one search strategy in one
    session is not proof none exists -- the Elser-Sloane construction
    is believed to provide one, just not re-derived/verified here).

    PRACTICAL USE: this Sensor gives TWO independent, individually
    risk-audited 24-cell readings computed from disjoint halves of an
    8D embedding (e.g. an 8-lag Takens window's first 4 vs last 4
    lags), which can be combined (e.g. via depth-curve agreement or a
    same_sign_vertex_risk() check on each half) as a lower-variance,
    point-efficient alternative to the full 240-vertex E8Sensor for
    exactly the point-starvation reason documented in PL-17 --
    WITHOUT the overclaim of being "the" E8 geometry. It captures only
    2/10 of E8's true root-system structure (48 of 240 roots) and
    should not be described as an E8 sensor in any STRUCTURAL sense
    until the remaining 192-root question is resolved."""
    dim = 8
    n_vertices = 48

    def __init__(self):
        roots = []
        for block in (range(0, 4), range(4, 8)):
            for i, j in combinations(block, 2):
                for si, sj in product([1.0, -1.0], repeat=2):
                    v = [0.0] * 8
                    v[i], v[j] = si, sj
                    roots.append(v)
        verts = np.array(roots)
        assert len(verts) == 48, f"expected 48 roots (2x24), got {len(verts)}"
        self._verts = verts
        self._block_id = np.array([0]*24 + [1]*24)

    def vertices(self) -> np.ndarray:
        return self._verts

    def block_of(self, idx: int) -> int:
        return int(self._block_id[idx])


def same_sign_vertex_risk(sensor: Sensor) -> Dict[str, object]:
    """PL-20 audit (2026-07-11): permanent, reusable version of the
    manual check that diagnosed NEGATIVE_RECORD #18 (E8Sensor's
    catastrophic collapse on heavy-tailed earthquake data). For ANY
    Sensor, reports whether its vertex/root set contains an EXACT
    all-coordinates-same-sign vertex (the structural precondition for
    total single-vertex collapse when a heavy-tailed/right-skewed
    marginal is minmax-normalized across all axes -- as happens
    automatically whenever every axis is a time-lag of the SAME scalar
    sequence, e.g. a Takens embedding of gaps or of magnitude).

    Returns dict(sensor, dim, n_vertices, n_nonzero_components [None if
    not uniform across vertices], max_all_negative_alignment [cosine
    similarity of the closest vertex to the uniform all-negative
    direction; 1.0 means an exact same-sign vertex exists],
    has_exact_same_sign_vertex, risk_level).

    risk_level is 'CATASTROPHIC' (alignment==1.0 -- avoid minmax on any
    single-shared-marginal / Takens-embedded axis set entirely, or use
    rank normalization), 'MODERATE' (alignment>0.85 -- close enough
    that a sufficiently extreme skew could still cause serious partial
    concentration) or 'LOW' (no vertex comes close to the corner).

    IMPORTANT LIMITATION: this only screens for the TOTAL single-vertex
    collapse failure mode. It does NOT catch PARTIAL resonance between
    a subset of axes (e.g. D5Sensor's real 'dep-mag-' 46.6% occupancy,
    despite D5 being 'LOW' risk by this check) -- that requires
    checking real data with both rank and minmax normalization and
    comparing, since it depends on which SPECIFIC axes happen to be
    skewed in the data at hand, not on the sensor geometry alone."""
    verts = sensor.vertices()
    dim = verts.shape[1]
    # unit-normalize vertices first -- some Sensors (e.g. E8Sensor,
    # whose roots have norm^2=2 by convention) do NOT store unit
    # vectors, so a raw dot product would NOT be a true cosine
    # similarity (this bug was caught here: E8Sensor initially reported
    # an impossible max_align=1.4142 before this fix).
    vnorms = np.linalg.norm(verts, axis=1, keepdims=True)
    vnorms = np.where(vnorms < 1e-12, 1.0, vnorms)
    verts_unit = verts / vnorms
    all_neg_dir = -np.ones(dim) / np.sqrt(dim)
    alignments = verts_unit @ all_neg_dir
    max_align = float(alignments.max())
    nz_counts = np.sum(np.abs(verts) > 1e-9, axis=1)
    uniform_nz = int(nz_counts[0]) if len(set(nz_counts.tolist())) == 1 else None
    has_exact = bool(np.isclose(max_align, 1.0, atol=1e-9))
    if has_exact:
        risk = 'CATASTROPHIC'
    elif max_align > 0.85:
        risk = 'MODERATE'
    else:
        risk = 'LOW'
    return dict(sensor=sensor.__class__.__name__, dim=dim,
                n_vertices=sensor.n_vertices,
                n_nonzero_components=uniform_nz,
                max_all_negative_alignment=round(max_align, 4),
                has_exact_same_sign_vertex=has_exact,
                risk_level=risk)


class SoftmaxSensor(Sensor):
    """SOFT COLLAPSE: wraps any base Sensor, fixing a temperature tau
    and replacing shape_vec(assign(pts)) with soft_shape_vec(pts, tau)
    at .shape_vec_soft(). tau is a first-class dial: tau->0 recovers
    the base sensor's hard collapse exactly (verified in the self-test
    below); tau->infinity washes every point out to the uniform
    baseline, so cosD(tau) -> 0. The tau-dependence of cosD is itself a
    new diagnostic (handover 2026-07-01: "\u6700\u9069\u03c4\u306e\u6df1\u3055\u4f9d\u5b58\u6027")."""

    def __init__(self, base: Sensor, tau: float = 0.05):
        self.base = base
        self.dim = base.dim
        self.n_vertices = base.n_vertices
        self.tau = tau

    def vertices(self) -> np.ndarray:
        return self.base.vertices()

    def shape_vec_soft(self, pts: np.ndarray, tau: Optional[float] = None) -> np.ndarray:
        return self.base.soft_shape_vec(pts, self.tau if tau is None else tau)

    def cos_dist_soft(self, pts: np.ndarray, tau: Optional[float] = None) -> float:
        return self.base.cos_dist(self.shape_vec_soft(pts, tau))

    def tau_curve(self, pts: np.ndarray, taus: TypingSeq) -> List[float]:
        """cosD(tau) for a range of tau values -- the tau-dependence
        curve itself, from hard-collapse-like (small tau) to uniform
        (large tau)."""
        return [self.cos_dist_soft(pts, t) for t in taus]


def sliding_window_nd(values: np.ndarray, width: int) -> np.ndarray:
    """General-dimension Takens/phase-space embedding: window_i =
    (v_i, ..., v_i+width-1), returning a raw (N-width+1, width) array.
    Generalizes GapVec.sliding_window() (which is pinned to width=4 /
    Vec4Space) to any width, for use with Cell600Sensor (width=4, same
    as Cell24Sensor) or E8Sensor (width=8)."""
    g = np.asarray(values, dtype=float)
    n = len(g) - width + 1
    if n <= 0:
        raise ValueError(f"need >= {width} values, got {len(g)}")
    return np.array([g[i:i + width] for i in range(n)])


def _normalize_pts(cur: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """PL-26 (v2.0-fix, 2026-07-21): shared per-axis normalization to
    ~[-1,1], used by both greedy_descent_sensor() and
    _normalize_for_descent(). Supports the three methods referenced
    throughout WCM's own normalization-sensitivity checks (calcitonin,
    alpha-synuclein, music-spectral-flux screening):

      'minmax' : 2*(x-min)/(max-min) - 1. Sensitive to outliers/leverage
                 (the pathology behind NEGATIVE_RECORD #18, PL-22, PL-23).
      'rank'   : percentile rank scaled to [-1,1] (same formula as
                 ShapeSpace._normalize's 'rank' branch). Immune to
                 outlier magnitude but can create spurious structure
                 from ties/degenerate axes (PL-3's DegenerateAxisWarning
                 territory) and erases genuine magnitude information.
      'robust' : (x - median) / (IQR/2), IQR = P75-P25. A middle ground
                 -- less outlier-sensitive than minmax, but (unlike
                 rank) preserves relative magnitude among the bulk of
                 the data. Not scaled to a fixed [-1,1] range (points
                 outside +-1 IQR-widths from the median are expected
                 and fine, since Sensor.assign() only uses direction).

    BUGFIX NOTE: prior to this fix, greedy_descent_sensor() (and the
    original 24-cell-specific _normalize_for_descent()) both accepted a
    norm_method parameter but silently ignored it, always applying
    plain minmax regardless of what was passed. Found 2026-07-21 while
    running a rank-normalization robustness check on classical-music
    spectral-flux data by hand (external pre-transform workaround) --
    every prior WCM-PL run that requested 'rank' or any method other
    than 'minmax' via this path was silently getting minmax instead.
    """
    cur = np.asarray(cur, dtype=float)
    if method == 'minmax':
        mn, mx = cur.min(axis=0), cur.max(axis=0)
        span = np.where((mx - mn) < 1e-12, 1.0, mx - mn)
        return 2.0 * (cur - mn) / span - 1.0
    elif method == 'rank':
        out = np.zeros_like(cur)
        n = len(cur)
        for c in range(cur.shape[1]):
            order = np.argsort(cur[:, c], kind='mergesort')
            ranks = np.empty_like(order, dtype=float)
            ranks[order] = np.arange(n, dtype=float)
            out[:, c] = 2.0 * ranks / max(n - 1, 1) - 1.0
        return out
    elif method == 'robust':
        med = np.median(cur, axis=0)
        q75, q25 = np.percentile(cur, 75, axis=0), np.percentile(cur, 25, axis=0)
        iqr = q75 - q25
        scale = np.where(iqr < 1e-12, 1.0, iqr / 2.0)
        return (cur - med) / scale
    raise ValueError(f"unknown norm method: {method}")


def greedy_descent_sensor(data: np.ndarray, sensor: Sensor,
                           max_depth: int = 8, min_points: int = 12,
                           norm_method: str = 'minmax') -> List[ClarityPoint]:
    """PL-8's greedy_descent(), generalized to any Sensor (not just the
    hardcoded 24-cell). Same recursive-collapse logic: normalize the
    current subset to sensor.dim axes, assign to the hottest vertex,
    recurse into that subset."""
    cur = np.asarray(data, dtype=float)
    result = []
    for d in range(max_depth + 1):
        n = len(cur)
        if n < min_points:
            break
        pts = _normalize_pts(cur, norm_method)
        assign = sensor.assign(pts)
        sv = sensor.shape_vec(assign)
        cosD = sensor.cos_dist(sv)
        result.append(ClarityPoint(depth=d, n_points=n, observed_cosD=cosD,
                                    null_mean=None, null_std=None,
                                    z=None, p_value=None))
        hot_v = int(np.argmax(sv))
        mask = assign == hot_v
        sub = cur[mask]
        if len(sub) >= n or len(sub) < min_points:
            break
        cur = sub
    return result


def build_sensor_null(n0: int, sensor: Sensor, max_depth: int = 8,
                       min_points: int = 12, norm_method: str = 'minmax',
                       n_trials: int = 60, seed0: int = 91000) -> Dict[int, List[float]]:
    """PL-8's build_clarity_null(), generalized to any Sensor's own
    dimensionality (sensor.dim), so E8Sensor gets an 8D uniform null
    and Cell600/Cell24Sensor get a 4D uniform null."""
    rng = np.random.default_rng(seed0)
    null_by_depth: Dict[int, List[float]] = {}
    for _ in range(n_trials):
        noise = rng.uniform(0.0, 1.0, size=(n0, sensor.dim))
        trace = greedy_descent_sensor(noise, sensor, max_depth, min_points, norm_method)
        for cp in trace:
            null_by_depth.setdefault(cp.depth, []).append(cp.observed_cosD)
    return null_by_depth


def depth_curve_sensor(data: np.ndarray, sensor: Sensor,
                        null_by_depth: Optional[Dict[int, List[float]]] = None,
                        max_depth: int = 8, min_points: int = 12,
                        norm_method: str = 'minmax', n_null_trials: int = 60,
                        seed0: int = 91000,
                        claim_mode: ClaimMode = ClaimMode.SCREENING) -> ClarityResult:
    """PL-8's depth_curve(), generalized to any Sensor. Same z-score vs.
    depth-matched-null machinery; only the assignment geometry changes.

    KNOWN LIMITATION (see PL-11 below): for high-vertex-count sensors
    (E8Sensor: 240, Cell600Sensor: 120), the DEPTH-matched null starves
    -- pure uniform noise loses ~1/n_vertices of its points per level,
    so it drops below min_points after 1-2 levels regardless of max_depth,
    while real structured data can keep concentrating far deeper. This
    makes z/p unavailable (not "not significant") past that point. Use
    depth_curve_sensor_Nmatched() instead when that matters."""
    trace = greedy_descent_sensor(data, sensor, max_depth, min_points, norm_method)
    if null_by_depth is None:
        null_by_depth = build_sensor_null(len(data), sensor, max_depth,
                                           min_points, norm_method,
                                           n_null_trials, seed0)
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


# ============================================================
# PL-11 (v1.2, 2026-07-01 evening): N-matched noise floor --
# redesigning the null to fix PL-10's depth-starvation problem.
#
# ROOT CAUSE (found empirically, E8Sensor on real prime gaps, 2026-07-01):
# depth-matched nulls (PL-8/PL-10) recursively descend PURE UNIFORM
# NOISE the same way as the real data, stratifying null cosD by the
# RECURSION DEPTH INDEX. For a 24-vertex sensor this is fine (noise
# survives several levels). For a 240-vertex sensor (E8) or 120-vertex
# sensor (Cell600), uniform noise loses ~1/n_vertices of its points
# EVERY level purely by combinatorics -- e.g. E8: 60/60 null trials
# reach d1, but only 1/60 reach d2, and ZERO reach d3-d8. Meanwhile
# real prime-gap data in 8D retains 82% of its points at d3 and 37% at
# d5. The depth-matched null simply runs out before the real signal
# does -- "no z-score available" gets read as "fast_decay", which is a
# NULL-AVAILABILITY ARTIFACT, not evidence the signal actually decayed.
#
# FIX: stop indexing the null by DEPTH (an emergent, signal-dependent
# quantity). Index it by N (population size) instead -- this is exactly
# AUDIT-1's original insight (2026-06-30), "noise-only cosD by sample
# size, no recursion", generalized from the 24-cell's specific table
# (N=14->0.365 ... N=500->0.022) to any Sensor. A NoiseFloor is built
# ONCE per sensor by drawing FRESH non-recursive uniform-noise samples
# at a log-spaced grid of N values; looking up the expected cosD at any
# observed N (from a real recursive trace, at ANY depth) is then a
# simple log-N interpolation, with no risk of the null "dying" before
# the signal does -- there is no recursion on the null side at all.
# ============================================================

@dataclass
class NoiseFloor:
    """PL-11: sensor.dim-dimensional uniform-noise cosD, as a function
    of N, built directly (non-recursively) at a log-spaced grid of N
    values. `.mean_std_at(N)` gives an interpolated (mean, std) for any
    N within (or modestly beyond) the grid's range."""
    sensor: Sensor
    grid_N: np.ndarray             # sorted grid of sample sizes
    grid_mean: np.ndarray          # mean null cosD at each grid N
    grid_std: np.ndarray           # std null cosD at each grid N
    n_trials: int

    def mean_std_at(self, N: int) -> Tuple[float, float]:
        """Log-log-interpolated (mean, std) at population size N.
        Clamps to the grid's endpoints outside its covered range
        (extrapolation is NOT attempted -- results near/past the grid
        edge should be treated cautiously, same spirit as AUDIT-1's
        N>=100 floor)."""
        logN = np.log(max(N, 2))
        logG = np.log(self.grid_N)
        m = float(np.interp(logN, logG, self.grid_mean))
        s = float(np.interp(logN, logG, self.grid_std))
        return m, s


def build_noise_floor(sensor: Sensor, N_min: int, N_max: int,
                       n_grid: int = 14, n_trials: int = 200,
                       seed0: int = 92000) -> NoiseFloor:
    """PL-11: build a NoiseFloor for `sensor` covering [N_min, N_max]
    with `n_grid` log-spaced sample sizes, `n_trials` fresh (i.i.d.,
    non-recursive) uniform-noise draws per grid point. This entirely
    replaces the recursive null-descent of build_sensor_null() -- no
    starvation is possible because each grid point is an independent
    one-shot draw, not a survivor of previous levels."""
    rng = np.random.default_rng(seed0)
    N_min = max(N_min, 5)
    grid_N = np.unique(np.round(
        np.exp(np.linspace(np.log(N_min), np.log(max(N_max, N_min + 1)), n_grid))
    ).astype(int))
    means, stds = [], []
    for N in grid_N:
        cosDs = np.empty(n_trials)
        for i in range(n_trials):
            pts = rng.uniform(-1.0, 1.0, size=(int(N), sensor.dim))
            sv = sensor.shape_vec(sensor.assign(pts))
            cosDs[i] = sensor.cos_dist(sv)
        means.append(float(cosDs.mean()))
        stds.append(float(cosDs.std()))
    return NoiseFloor(sensor=sensor, grid_N=grid_N.astype(float),
                       grid_mean=np.array(means), grid_std=np.array(stds),
                       n_trials=n_trials)


def depth_curve_sensor_Nmatched(data: np.ndarray, sensor: Sensor,
                                 noise_floor: Optional[NoiseFloor] = None,
                                 max_depth: int = 8, min_points: int = 12,
                                 norm_method: str = 'minmax',
                                 n_floor_trials: int = 200,
                                 claim_mode: ClaimMode = ClaimMode.SCREENING
                                 ) -> ClarityResult:
    """PL-11 entry point: depth_curve_sensor()'s replacement. Runs the
    SAME recursive greedy_descent_sensor() on the real data (unchanged),
    but scores each depth's cosD against an N-MATCHED NoiseFloor instead
    of a depth-matched null pool -- so every depth the real recursion
    reaches gets a z-score/p-value, regardless of how quickly a
    depth-matched null would have starved.

    z is computed via a normal approximation from the NoiseFloor's
    (mean, std) at the observed N (this is an approximation, not an
    empirical quantile -- reasonable for the same reason AUDIT-1's
    N-indexed noise floor was: cosD-vs-N is a smooth, well-behaved
    curve, unlike the noisy small-sample tail of a depth-matched pool)."""
    from scipy.stats import norm as _norm
    trace = greedy_descent_sensor(data, sensor, max_depth, min_points, norm_method)
    if noise_floor is None:
        Ns = [cp.n_points for cp in trace]
        noise_floor = build_noise_floor(sensor, min(Ns), max(Ns),
                                         n_trials=n_floor_trials)
    enriched = []
    for cp in trace:
        m, s = noise_floor.mean_std_at(cp.n_points)
        z = float((cp.observed_cosD - m) / s) if s > 1e-9 else float('nan')
        p = float(1.0 - _norm.cdf(z)) if not np.isnan(z) else None
        enriched.append(ClarityPoint(depth=cp.depth, n_points=cp.n_points,
                                      observed_cosD=cp.observed_cosD,
                                      null_mean=m, null_std=s, z=z, p_value=p))
    return ClarityResult(enriched, claim_mode=claim_mode, n_null_trials=noise_floor.n_trials)


# ============================================================
# PL-16a (v1.3, 2026-07-04): windowed-shuffle surrogate --
# the correct permutation control for sequence-derived Sensors,
# replacing the fresh-uniform-noise null of build_noise_floor() /
# depth_curve_sensor_Nmatched() when the real sequence's own marginal
# distribution is non-uniform (e.g. a handful of dominant repeated
# values, as in prime gaps).
#
# ROOT CAUSE this fixes: build_noise_floor() draws i.i.d. UNIFORM
# points from scratch. If the real sequence instead has, say, 40% of
# its values equal to one of {6, 12, 18}, those values land on the
# SAME E8/24-cell vertex regardless of what order they occur in --
# the resulting cosD floor is driven by the MARGINAL distribution
# alone, with no temporal information needed at all. A uniform null
# has no such marginal skew, so it under-estimates the noise floor
# and manufactures apparent "signal" out of nothing.
#
# FIX: build the null by permuting the RAW SEQUENCE itself (so every
# value keeps its original frequency of occurrence, only its POSITION
# is randomized) and then re-running the IDENTICAL windowing +
# recursive descent pipeline used on the real data. Because the null
# now shares the real data's marginal distribution by construction,
# any surviving cosD gap between real and shuffled genuinely reflects
# TEMPORAL/RELATIONAL structure (the thing WCM-PL actually claims to
# detect), not an artifact of which values happen to be common.
#
# Empirical validation (2026-07-04, repunit prime gaps, E8Sensor,
# 8D Takens window): real data vs. 20 windowed-shuffle surrogates
# were indistinguishable (z=-0.46, p=0.645), correctly overturning the
# PERSISTENT verdict that the SAME data had received against a fresh
# uniform null (z=+10 to +400 across depths) -- i.e. the "structure"
# PL-10/PL-11 reported for this case was a null-model artifact, not a
# real finding. This does NOT mean every PL-10/PL-11 PERSISTENT result
# is invalid -- it means every one of them needs to be RE-RUN through
# this null before being treated as citable, which the Attractor Zoo
# catalog (Bridge Paper Z, all 12 systems) has not yet been.
# ============================================================

def build_shuffle_noise_floor(raw_sequence: np.ndarray, sensor: Sensor,
                               width: int, max_depth: int = 8,
                               min_points: int = 12,
                               norm_method: str = 'minmax',
                               n_trials: int = 60,
                               seed0: int = 93000) -> Dict[int, List[float]]:
    """PL-16a: depth-matched null pool built from WINDOW-PRESERVING
    SHUFFLE surrogates of `raw_sequence`, instead of fresh uniform
    noise. Each trial independently permutes the raw 1D sequence
    (`np.random.default_rng(seed).permutation`), re-applies the SAME
    `sliding_window_nd(width)` windowing used on the real data, and
    runs the SAME `greedy_descent_sensor()` recursion -- so the null's
    marginal value distribution matches the real data exactly, and any
    depth-survival differences the null shows are due to that shared
    marginal (a fair comparison), not to a mismatched distribution.

    Returns a {depth: [cosD, ...]} pool, in the same shape as
    build_sensor_null()'s output, so it is a drop-in replacement
    wherever a depth-matched null is used."""
    raw = np.asarray(raw_sequence, dtype=float)
    rng = np.random.default_rng(seed0)
    null_by_depth: Dict[int, List[float]] = {}
    for _ in range(n_trials):
        shuffled = rng.permutation(raw)
        windows = sliding_window_nd(shuffled, width=width)
        trace = greedy_descent_sensor(windows, sensor, max_depth, min_points, norm_method)
        for cp in trace:
            null_by_depth.setdefault(cp.depth, []).append(cp.observed_cosD)
    return null_by_depth


def depth_curve_sensor_shuffled(raw_sequence: np.ndarray, sensor: Sensor,
                                 width: int, max_depth: int = 8,
                                 min_points: int = 12,
                                 norm_method: str = 'minmax',
                                 n_null_trials: int = 60, seed0: int = 93000,
                                 claim_mode: ClaimMode = ClaimMode.SCREENING
                                 ) -> ClarityResult:
    """PL-16a entry point: same depth-by-depth z-score/p-value output
    as depth_curve_sensor() / depth_curve_sensor_Nmatched(), but scored
    against build_shuffle_noise_floor()'s windowed-shuffle surrogates
    -- the null appropriate whenever the real sequence's marginal
    distribution is suspected to be non-uniform (dominant repeated
    values). Use THIS, not depth_curve_sensor_Nmatched(), as the
    default for any 1D-sequence-derived Sensor result (integer
    sequences, prime gaps, gap-like statistics in general) before
    calling it PERSISTENT."""
    windows = sliding_window_nd(raw_sequence, width=width)
    trace = greedy_descent_sensor(windows, sensor, max_depth, min_points, norm_method)
    null_by_depth = build_shuffle_noise_floor(raw_sequence, sensor, width,
                                               max_depth, min_points, norm_method,
                                               n_null_trials, seed0)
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


def z_over_sqrtN(clarity_result: "ClarityResult") -> List[Tuple[int, float]]:
    """PL-16a companion diagnostic. Under a FIXED real effect (constant
    standardized difference from the null), a z-score computed from N
    samples scales as roughly z ~ effect_size * sqrt(N). So if a
    depth-by-depth z-score profile is simply riding the shrinking N of
    a greedy descent (fewer points survive each level) without any
    NEW structure emerging at depth, z/sqrt(N) should stay roughly
    FLAT across depths. A z/sqrt(N) profile that is flat is a warning
    sign that apparent "growth" of significance with depth is not
    evidence of deeper structure -- it may just be that a constant
    small mismatch, amplified by sqrt(N) at each shrinking level,
    LOOKS more dramatic. A z/sqrt(N) profile that itself GROWS with
    depth is closer to genuine evidence of depth-emergent structure.
    Returns [(depth, z/sqrt(N)), ...] for every depth with a valid z."""
    out = []
    for p in clarity_result.curve:
        if p.z is None or np.isnan(p.z) or p.n_points <= 0:
            continue
        out.append((p.depth, float(p.z) / np.sqrt(p.n_points)))
    return out


# ============================================================
# PL-27 / PL-28 (v2.1, 2026-07-21): block-shuffle null + multi-scale
# width scan -- a domain-general methodology, motivated by the
# classical-music spectral-flux screening test but NOT music-specific.
#
# MOTIVATION: PL-16a's build_shuffle_noise_floor() destroys ALL
# temporal order via a full permutation (equivalent to block_size=1).
# For any domain with HIERARCHICAL structure -- short-range/local
# correlation nested inside longer-range/global correlation -- a full
# permutation destroys both at once, so it cannot tell you WHICH scale
# of structure a "persistent" verdict is actually detecting. The music
# screening test surfaced this concretely: a width=4 Cell24Sensor
# embedding at hop=512/44100 sees only ~46ms of audio, far below a
# single note (~100ms-1s) or phrase (~seconds) -- so the framework was
# never given the chance to see musically-relevant structure at all,
# and a synthetic "atonal" control with ~100-300ms tone bursts produced
# spurious persistent structure purely from ITS OWN block length, not
# from any resemblance to music.
#
# THE FIX IS TWO ORTHOGONAL, DOMAIN-GENERAL LEVERS (not tuned per
# answer -- both must be chosen from domain knowledge of the system's
# characteristic timescales BEFORE looking at results):
#
#   PL-27 (block_shuffle / build_block_shuffle_noise_floor /
#   depth_curve_sensor_block_shuffled): generalizes PL-16a's null from
#   "destroy everything" (block_size=1) to "destroy only ordering ABOVE
#   block_size, preserve everything below it". A real effect that
#   survives against a block_size=B null is evidence of structure at
#   scales LONGER than B; a null with B set to (say) one note's typical
#   duration tests specifically whether NOTE-TO-NOTE / PHRASE-LEVEL
#   ordering matters, without being fooled by within-note/short-range
#   continuity that both real signals AND many synthetic surrogates
#   share. Applicable to any sequential domain with a natural local
#   unit: earthquake catalogs (block = one aftershock sequence),
#   EEG (block = one seizure-adjacent epoch), protein trajectories
#   (block = one metastable-state dwell), not just audio.
#
#   PL-28 (multiscale_width_scan): generalizes the fixed embedding
#   width (width=4, chosen for the original 24-cell/Vec4Space design)
#   into a SWEEP over several widths chosen a priori from the domain's
#   known characteristic scales, reporting a fingerprint PER WIDTH --
#   analogous to PL-8's "collapse depth = correlation memory length"
#   but scanned along the INPUT embedding scale instead of (or in
#   addition to) the recursion depth. A system whose real structure
#   lives at a scale the current width cannot see will falsely look
#   FLAT or artifactual; scanning several a-priori-chosen widths is the
#   fix, not widening one width until a desired answer appears post hoc.
#
# HONESTY NOTE: neither lever is a way to "make the persistent result
# come back". They exist to let genuine structure (if present) show up
# at whatever scale it actually lives at, while keeping the same
# citability discipline (screening until corroborated, distrust any
# verdict that doesn't survive rank+robust normalization) as everywhere
# else in WCM-PL.
# ============================================================

def block_shuffle(raw_sequence: np.ndarray, block_size: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Permute `raw_sequence` in contiguous non-overlapping blocks of
    `block_size` samples: within-block order is preserved exactly,
    block-to-block order is fully randomized. block_size=1 reduces to
    PL-16a's full permutation. Any leftover tail (len % block_size)
    is appended unshuffled at the end, unmoved."""
    raw = np.asarray(raw_sequence, dtype=float)
    n = len(raw)
    n_blocks = n // block_size
    if n_blocks < 2:
        raise ValueError(
            f"block_size={block_size} too large for sequence of length {n} "
            f"(need at least 2 full blocks)")
    usable = n_blocks * block_size
    blocks = raw[:usable].reshape(n_blocks, block_size)
    order = rng.permutation(n_blocks)
    shuffled = blocks[order].reshape(-1)
    tail = raw[usable:]
    return np.concatenate([shuffled, tail]) if len(tail) else shuffled


def strided_window_nd(values: np.ndarray, dim: int, tau: int) -> np.ndarray:
    """Takens delay embedding with a FIXED embedding dimension `dim` and
    a variable delay `tau`: window_i = (v_i, v_{i+tau}, v_{i+2*tau}, ...,
    v_{i+(dim-1)*tau}). tau=1 reduces exactly to sliding_window_nd(values,
    width=dim) (the original PL-8/PL-16 behavior). Increasing tau lets
    the SAME sensor (same n_vertices, same dim, e.g. Cell24Sensor's
    dim=4) look further back in time per coordinate without changing
    how many coordinates it has to work with -- this is the correct way
    to scan characteristic timescale (PL-28), since a Sensor's
    n_vertices/geometry is tied to a FIXED dim; simply changing the raw
    window length (as sliding_window_nd(width) does) would silently
    change which Sensor geometry is even valid to use."""
    v = np.asarray(values, dtype=float)
    span = (dim - 1) * tau + 1
    n = len(v) - span + 1
    if n <= 0:
        raise ValueError(f"need >= {span} values for dim={dim}, tau={tau}, "
                          f"got {len(v)}")
    idx = np.arange(dim) * tau
    return np.array([v[i + idx] for i in range(n)])


def build_block_shuffle_noise_floor(raw_sequence: np.ndarray, sensor: Sensor,
                                     tau: int, block_size: int,
                                     max_depth: int = 8, min_points: int = 12,
                                     norm_method: str = 'minmax',
                                     n_trials: int = 60,
                                     seed0: int = 94000) -> Dict[int, List[float]]:
    """PL-27: depth-matched null pool built from BLOCK-SHUFFLE
    surrogates (block_shuffle()) instead of PL-16a's full permutation.
    Same shape/contract as build_shuffle_noise_floor() -- a drop-in
    replacement wherever a depth-matched null is used -- but the null
    now only destroys ordering ABOVE `block_size`, so any surviving
    real-vs-null gap is specifically evidence of structure longer than
    one block, not merely "any temporal structure at all". Embedding
    uses strided_window_nd(dim=sensor.dim, tau) -- see PL-28 for why
    tau (not raw window length) is the scale-scanning lever."""
    raw = np.asarray(raw_sequence, dtype=float)
    rng = np.random.default_rng(seed0)
    null_by_depth: Dict[int, List[float]] = {}
    for _ in range(n_trials):
        shuffled = block_shuffle(raw, block_size, rng)
        windows = strided_window_nd(shuffled, sensor.dim, tau)
        trace = greedy_descent_sensor(windows, sensor, max_depth, min_points, norm_method)
        for cp in trace:
            null_by_depth.setdefault(cp.depth, []).append(cp.observed_cosD)
    return null_by_depth


def depth_curve_sensor_block_shuffled(raw_sequence: np.ndarray, sensor: Sensor,
                                       tau: int, block_size: int,
                                       max_depth: int = 8, min_points: int = 12,
                                       norm_method: str = 'minmax',
                                       n_null_trials: int = 60, seed0: int = 94000,
                                       claim_mode: ClaimMode = ClaimMode.SCREENING
                                       ) -> ClarityResult:
    """PL-27 entry point: same depth-by-depth z-score/p-value output as
    depth_curve_sensor_shuffled(), but scored against
    build_block_shuffle_noise_floor()'s block-preserving surrogates,
    and embedding via strided_window_nd(sensor.dim, tau) rather than a
    raw width. Use this instead of the plain windowed-shuffle version
    whenever you need to know whether structure survives ABOVE a
    specific scale (block_size), rather than whether any temporal
    structure exists at all."""
    windows = strided_window_nd(raw_sequence, sensor.dim, tau)
    trace = greedy_descent_sensor(windows, sensor, max_depth, min_points, norm_method)
    null_by_depth = build_block_shuffle_noise_floor(
        raw_sequence, sensor, tau, block_size, max_depth, min_points,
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


@dataclass
class ScaleScanPoint:
    """One entry in a multiscale_delay_scan() result: the fingerprint
    found at one embedding delay (tau), against a block-shuffle null
    whose block_size is tied to that same delay's total time span (see
    multiscale_delay_scan docstring)."""
    tau: int
    span: int
    block_size: int
    n_windows: int
    clarity: ClarityResult

    @property
    def fingerprint(self) -> "FingerprintType":
        return self.clarity.fingerprint

    @property
    def depth0_z(self) -> Optional[float]:
        if not self.clarity.curve:
            return None
        z = self.clarity.curve[0].z
        return None if (z is None or np.isnan(z)) else float(z)


def multiscale_delay_scan(raw_sequence: np.ndarray, sensor: Sensor,
                           taus: List[int],
                           block_size_factor: float = 1.0,
                           max_depth: int = 8, min_points: int = 12,
                           norm_method: str = 'minmax',
                           n_null_trials: int = 60, seed0: int = 94000,
                           claim_mode: ClaimMode = ClaimMode.SCREENING
                           ) -> List[ScaleScanPoint]:
    """PL-28: run depth_curve_sensor_block_shuffled() at each delay in
    `taus` (choose these from domain knowledge of the system's
    characteristic scales BEFORE looking at any result -- e.g. for
    audio-derived features at a known hop/samplerate, taus whose total
    span (see below) is roughly one frame, one note, one phrase; for an
    earthquake catalog, taus spanning one aftershock window, one
    sequence, one cluster). sensor.dim stays FIXED across the whole
    scan (this is what makes the scan honest -- only the timescale
    changes, not the sensor geometry).

    Each tau's total time span is (sensor.dim - 1) * tau + 1 raw
    samples. `block_size_factor` sets the null's block_size as
    round(span * block_size_factor) (default 1.0: the null at this tau
    destroys ordering above roughly one embedding window's own span,
    i.e. tests "is there structure longer than roughly one window").

    Returns one ScaleScanPoint per tau, in the same order as `taus`, so
    the fingerprint can be read off as a function of scale --
    analogous to PL-8's depth-based fingerprint curve, but scanning the
    INPUT time scale rather than the recursion depth."""
    out = []
    for tau in taus:
        span = (sensor.dim - 1) * tau + 1
        bsize = max(1, int(round(span * block_size_factor)))
        cr = depth_curve_sensor_block_shuffled(
            raw_sequence, sensor, tau=tau, block_size=bsize,
            max_depth=max_depth, min_points=min_points,
            norm_method=norm_method, n_null_trials=n_null_trials,
            seed0=seed0, claim_mode=claim_mode)
        n_windows = len(raw_sequence) - span + 1
        out.append(ScaleScanPoint(tau=tau, span=span, block_size=bsize,
                                   n_windows=n_windows, clarity=cr))
    return out


def multiscale_scan_summary(points: List[ScaleScanPoint]) -> str:
    """Human-readable one-line-per-scale summary of a
    multiscale_delay_scan() result."""
    lines = ["ScaleScan  tau  span  block_size  n_windows  fingerprint       "
             "collapse_depth  d0_z"]
    for p in points:
        d0z = p.depth0_z
        d0z_s = f"{d0z:+.2f}" if d0z is not None else "n/a"
        lines.append(f"  {p.tau:5d}  {p.span:4d}  {p.block_size:10d}  "
                     f"{p.n_windows:9d}  {p.fingerprint.value:16s}  "
                     f"{str(p.clarity.collapse_depth):14s}  {d0z_s}")
    return "\n".join(lines)


# ============================================================
# PL-22 (v1.7, 2026-07-12): outlier-leverage diagnostic (data side)
# + pooled-reference-scale null (normalization side).
#
# Origin: the day's Chen(#12)-adjacent finding that PL-16a's per-window
# windowed-shuffle null (build_shuffle_noise_floor) is itself unstable
# for finite windows of an intermittent/multistable chaotic system --
# offset-scanning Chen's trajectory in 5-16 different 3000-point
# windows gave depth0 z ranging 76 to 491 (a 6.5x swing) even though
# the REAL observed cosD stayed rock-stable (0.575-0.593) across every
# window. Root-caused empirically (not merely suspected) by comparing
# each window's own LOCAL minmax scale against a GLOBAL scale computed
# from the entire long trajectory: under the global scale, both real
# cosD (0.578-0.584) and null cosD (0.0027-0.0096) collapsed onto tight,
# stable ranges across all 16 offsets, while under each window's own
# local scale the null cosD swung from 0.0028 to 0.1685 (~60x). This
# proves the swing was driven entirely by WHICH window boundary you
# happened to draw -- specifically, whether that particular finite
# window happened to catch one of Chen's large excursions away from
# its lobe centers (widening that window's own local min/max span,
# hence DILUTING apparent concentration -> lower null floor) or missed
# them (narrowing the local span, hence artificially CONCENTRATING the
# same bulk points -> higher null floor).
#
# THE KEY CONCEPTUAL SPLIT (per 2026-07-12 discussion): "outliers" and
# "normalization" are two SEPARATE things that must not be conflated,
# even though they interact:
#   - An OUTLIER is a property of the DATA: some points are far more
#     extreme than the bulk, in whatever specific finite sample you
#     happen to be holding.
#   - NORMALIZATION is a property of the PROCEDURE: minmax rescaling
#     uses ONLY the two most extreme points (the sample's own min and
#     max) to set the scale for every other point in that sample.
#   Neither one alone is the problem. The problem is specifically
#   minmax normalization's STRUCTURAL DEPENDENCE on whichever outliers
#   (or absence of outliers) happen to be present in THIS sample --
#   i.e. an interaction, not a property of the data or the procedure
#   in isolation. This is the same interaction, seen in two different
#   guises, as:
#     - PrimeGaps (2026-07-11): outliers PRESENT IN EXCESS within one
#       large shared dataset (top ~1% huge gaps) stretch the minmax
#       span so far that the bulk of ordinary gaps get compressed into
#       a tiny sub-range near one corner -- real AND shuffled data
#       compress together, burying the real signal under an inflated
#       shared floor.
#     - Chen (2026-07-12): outliers randomly PRESENT OR ABSENT across
#       different finite windows of the SAME long trajectory -- each
#       window recomputes its own local min/max from whatever extremes
#       it happens to contain, so the achievable-by-chance null floor
#       swings depending on pure window-boundary luck, independent of
#       any real temporal structure.
#   Both are the SAME underlying vulnerability of minmax normalization,
#   pointed in opposite directions (too many extremes dominating one
#   big sample vs. too few/many extremes randomly present in one small
#   sample) -- which is why this section treats them as one general
#   principle (normalization_scale_sensitivity) with two independent
#   fixes: a downstream statistical one (pool the reference scale
#   across multiple samples -- this section) and a rank-based one
#   (already recommended by PL-20's D5Sensor docstring and by the
#   PrimeGaps 07-11 investigation, orthogonal to what is added here).
# ============================================================

def normalization_scale_sensitivity(data: np.ndarray, trim_frac: float = 0.05
                                     ) -> Dict[str, object]:
    """PL-22, OUTLIER side (data diagnostic only -- says nothing about
    which Sensor or which normalization you will use downstream). For
    a 1D or 2D (n_points, n_axes) sample, measures how much of each
    axis's minmax SPAN is attributable to a small number of extreme
    points versus the bulk of the distribution:

        outlier_leverage = full_span / trimmed_span

    where full_span = max-min over ALL points, and trimmed_span =
    max-min after removing the top and bottom `trim_frac` quantile of
    points on that axis. leverage close to 1.0 means the extremes are
    unremarkable (the bulk already spans nearly the full range on its
    own -- minmax normalization is safe). leverage >> 1.0 means a small
    minority of points is stretching the scale far beyond what the
    bulk needs -- exactly the PrimeGaps mechanism when leverage is
    measured on one large dataset, or exactly the Chen mechanism when
    leverage is measured window-by-window and COMPARED ACROSS windows
    (see _demo_pl22 below for the latter usage).

    Returns dict(n_points, n_axes, per_axis_leverage [list, one per
    axis], max_leverage, risk_level). risk_level is 'LOW' (max_leverage
    < 1.5), 'MODERATE' (1.5-3.0), or 'HIGH' (> 3.0) -- calibrated
    loosely against the observed cases: PrimeGaps' capped/uncapped
    span ratio was well above 3x (HIGH) for the raw dataset, one-shot
    Chen windows that ended up with null floors 10-60x off from the
    global-scale reference had per-window leverage typically 2-4x
    (MODERATE-to-HIGH) relative to a pooled/global reference span."""
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_points, n_axes = arr.shape
    leverages = []
    lo_q, hi_q = trim_frac, 1.0 - trim_frac
    for j in range(n_axes):
        col = arr[:, j]
        full_span = float(col.max() - col.min())
        lo, hi = np.quantile(col, [lo_q, hi_q])
        trimmed_span = float(hi - lo)
        if trimmed_span < 1e-12:
            leverages.append(float('inf') if full_span > 1e-12 else 1.0)
        else:
            leverages.append(full_span / trimmed_span)
    max_lev = max(leverages)
    if max_lev > 3.0:
        risk = 'HIGH'
    elif max_lev > 1.5:
        risk = 'MODERATE'
    else:
        risk = 'LOW'
    return dict(n_points=n_points, n_axes=n_axes,
                per_axis_leverage=[round(l, 3) for l in leverages],
                max_leverage=round(max_lev, 3), risk_level=risk)


def build_shuffle_noise_floor_pooled(reference_pool: np.ndarray,
                                      sample_length: int, sensor: Sensor,
                                      width: int, max_depth: int = 8,
                                      min_points: int = 12,
                                      norm_method: str = 'minmax',
                                      n_trials: int = 60,
                                      seed0: int = 94000) -> Dict[int, List[float]]:
    """PL-22, NORMALIZATION side (the mitigation): like PL-16a's
    build_shuffle_noise_floor(), but draws each null trial's raw
    material from a POOLED reference sample (e.g. several widely
    separated windows of the same long trajectory, concatenated) that
    is much LARGER than any single window being scored, instead of
    reusing that one window's own values. Each trial permutes the
    pooled reference and takes a `sample_length`-long contiguous slice
    from it (so N matches what greedy_descent_sensor would see for a
    real single window) -- this means each null trial's own local
    min/max is drawn from a broadly representative mix of the
    trajectory's excursion sizes, rather than being at the mercy of
    whatever one window happened to contain.

    Empirically validated 2026-07-12 on Chen: pooling 6 offset windows
    (18,000 points total) and using this null instead of a single
    window's own PL-16a shuffle collapsed depth0 z from a 76-491 (6.5x)
    swing across 16 offsets down to 60.9-62.9 (near-constant), while
    the real observed cosD (scored normally, with its OWN local
    min/max -- this function does not touch how the real data itself
    is normalized) had already been stable throughout (0.575-0.593),
    confirming the instability lived entirely in the null, not the
    signal.

    reference_pool should span enough of the underlying process's
    natural variability to be a fair "typical" sample -- pooling
    windows from only one narrow region of a non-stationary sequence
    (c.f. PrimeGaps' start_index finding) would just relocate the same
    problem rather than fixing it."""
    pool = np.asarray(reference_pool, dtype=float)
    if len(pool) < sample_length:
        raise ValueError(f"reference_pool (len={len(pool)}) must be >= "
                          f"sample_length ({sample_length}) -- pool more "
                          f"windows together")
    rng = np.random.default_rng(seed0)
    null_by_depth: Dict[int, List[float]] = {}
    for _ in range(n_trials):
        shuffled = rng.permutation(pool)
        sub = shuffled[:sample_length]
        windows = sliding_window_nd(sub, width=width)
        trace = greedy_descent_sensor(windows, sensor, max_depth, min_points, norm_method)
        for cp in trace:
            null_by_depth.setdefault(cp.depth, []).append(cp.observed_cosD)
    return null_by_depth


def depth_curve_sensor_pooled_shuffled(data: np.ndarray, reference_pool: np.ndarray,
                                        sensor: Sensor, width: int,
                                        max_depth: int = 8, min_points: int = 12,
                                        norm_method: str = 'minmax',
                                        n_null_trials: int = 60, seed0: int = 94000,
                                        claim_mode: ClaimMode = ClaimMode.SCREENING
                                        ) -> ClarityResult:
    """PL-22 entry point: same depth-by-depth z-score/p-value output as
    depth_curve_sensor_shuffled(), but scored against
    build_shuffle_noise_floor_pooled()'s pooled-reference null instead
    of a single-window shuffle. Prefer THIS over
    depth_curve_sensor_shuffled() whenever normalization_scale_sensitivity()
    reports MODERATE/HIGH leverage that varies noticeably across
    different windows of the same underlying sequence (the Chen
    signature) -- i.e. when the concern is specifically that ONE
    window's own min/max is an unreliable ruler, not that the overall
    marginal is uniformly heavy-tailed (that case is PrimeGaps/E8's,
    and rank normalization is the better fix there instead)."""
    windows = sliding_window_nd(data, width=width)
    trace = greedy_descent_sensor(windows, sensor, max_depth, min_points, norm_method)
    null_by_depth = build_shuffle_noise_floor_pooled(
        reference_pool, len(data), sensor, width, max_depth, min_points,
        norm_method, n_null_trials, seed0)
    enriched = []
    for cp in trace:
        pool_vals = np.array(null_by_depth.get(cp.depth, []))
        if len(pool_vals) < 5:
            enriched.append(cp)
            continue
        std = float(pool_vals.std())
        z = float((cp.observed_cosD - pool_vals.mean()) / std) if std > 1e-9 else float('nan')
        tail = float(np.mean(pool_vals >= cp.observed_cosD)) if (not np.isnan(z) and z >= 0) \
                else float(np.mean(pool_vals <= cp.observed_cosD))
        p = float(2.0 * min(tail, 1.0 - tail))
        enriched.append(ClarityPoint(depth=cp.depth, n_points=cp.n_points,
                                      observed_cosD=cp.observed_cosD,
                                      null_mean=float(pool_vals.mean()), null_std=std,
                                      z=z, p_value=p))
    return ClarityResult(enriched, claim_mode=claim_mode, n_null_trials=n_null_trials)



# replacing the bare MIN_N_FOR_RELIABLE_24CELL constant as a
# free-standing rule of thumb.
#
# The 2026-07-04 handover's review of AUDIT-1's "N>=100" floor (and
# the separate, possibly-mismatched "n>=100" reading of
# ClaimMode.STATISTICAL) converged on the same conclusion Cochran's
# rule-of-thumb debate did: a FIXED sample-size threshold is either
# too conservative or too lax depending on the effect size actually
# being chased, and cannot be right in general. The principled fix is
# to go the other direction -- start from the SMALLEST effect size
# worth being able to detect, and derive N from that via a standard
# power analysis, rather than memorizing one N for every use case.
# ============================================================

def required_n_for_effect_size(effect_size: float, alpha: float = 0.05,
                                power: float = 0.80,
                                two_sided: bool = True) -> int:
    """AUDIT-3: minimum sample size N needed for `power` (default 80%)
    to detect a standardized effect of size `effect_size` (Cohen's-d-
    style: (true mean - null mean) / null std, e.g. read directly off
    a ClarityPoint's z-score scale) at significance level `alpha`,
    for a one-sample z-test against a known null mean/std (the
    situation every CosDResult/ClarityPoint in this module is in,
    since PL-4/PL-8/PL-11's nulls give an explicit mean and std).

    Uses the standard normal-approximation power formula:
        n = ((z_{alpha} + z_{power}) / effect_size)^2
    with z_{alpha} = z_{alpha/2} if two_sided else z_{alpha}.

    Sanity check against AUDIT-1's own constant: this recovers
    N ~= 100 for effect_size ~= 0.28 at the defaults (alpha=0.05,
    power=0.80, two-sided) -- i.e. MIN_N_FOR_RELIABLE_24CELL was,
    whether or not it was derived this way, implicitly calibrated to
    "reliably detect an effect of about a quarter of a null standard
    deviation." Smaller true effects need a larger N than 100;
    larger true effects need fewer than 100. Always call THIS function
    with your actual target effect size rather than assuming 100 is
    the right N for every claim."""
    from scipy.stats import norm as _norm
    if effect_size <= 0:
        raise ValueError("effect_size must be > 0")
    z_a = _norm.ppf(1.0 - alpha / 2.0) if two_sided else _norm.ppf(1.0 - alpha)
    z_b = _norm.ppf(power)
    n = ((z_a + z_b) / effect_size) ** 2
    return int(np.ceil(n))


def detectable_effect_size_for_n(n: int, alpha: float = 0.05,
                                  power: float = 0.80,
                                  two_sided: bool = True) -> float:
    """AUDIT-3 inverse: given a sample size N already collected (or
    already fixed by data availability, e.g. "we only have 16
    rivalry subjects"), what is the SMALLEST standardized effect size
    that N gives 80% power to detect? Use this to state, honestly,
    what a null result actually rules out -- "we found no significant
    effect" is only informative alongside "...and we had power to
    detect anything down to d=X.XX." """
    from scipy.stats import norm as _norm
    if n <= 0:
        raise ValueError("n must be > 0")
    z_a = _norm.ppf(1.0 - alpha / 2.0) if two_sided else _norm.ppf(1.0 - alpha)
    z_b = _norm.ppf(power)
    return float((z_a + z_b) / np.sqrt(n))


def required_n_for_effect_size_two_sample(effect_size: float, alpha: float = 0.05,
                                           power: float = 0.80,
                                           two_sided: bool = True) -> int:
    """AUDIT-3 extension (2026-07-04, caught the same day as the
    one-sample version, when applying it to a GT_TKB ANTIPHASE-vs-
    SAME_ORIENTATION pitch-slope group comparison): the one-sample
    formula above (required_n_for_effect_size) is for a single sample
    measured against a KNOWN null mean/std -- exactly the CosDResult/
    ClarityPoint situation everywhere else in this module. It is NOT
    the right formula for comparing two INDEPENDENT SAMPLE GROUPS
    against each other (e.g. "do ANTIPHASE-classified files differ
    from SAME_ORIENTATION-classified files on some other measured
    feature") -- naively reusing the one-sample formula for a two-
    group Cohen's d UNDERSTATES the required N by roughly 2x, because
    both groups contribute sampling noise, not just one.

    Correct two-independent-sample, equal-N-per-group formula:
        n_per_group = 2 * ((z_alpha + z_beta) / effect_size)^2
    """
    from scipy.stats import norm as _norm
    if effect_size <= 0:
        raise ValueError("effect_size must be > 0")
    z_a = _norm.ppf(1.0 - alpha / 2.0) if two_sided else _norm.ppf(1.0 - alpha)
    z_b = _norm.ppf(power)
    n = 2.0 * ((z_a + z_b) / effect_size) ** 2
    return int(np.ceil(n))


def detectable_effect_size_two_sample(n1: int, n2: int, alpha: float = 0.05,
                                       power: float = 0.80,
                                       two_sided: bool = True) -> float:
    """Two-independent-sample inverse of the above, allowing UNEQUAL
    group sizes (n1, n2) -- e.g. today's GT_TKB case: 14 Bonferroni-
    significant ANTIPHASE files vs 7 Bonferroni-significant
    SAME_ORIENTATION files. Minimum Cohen's d detectable at `power`:
        d_min = (z_alpha + z_beta) * sqrt(1/n1 + 1/n2)
    """
    from scipy.stats import norm as _norm
    if n1 <= 0 or n2 <= 0:
        raise ValueError("n1 and n2 must be > 0")
    z_a = _norm.ppf(1.0 - alpha / 2.0) if two_sided else _norm.ppf(1.0 - alpha)
    z_b = _norm.ppf(power)
    return float((z_a + z_b) * np.sqrt(1.0 / n1 + 1.0 / n2))


# ============================================================
# PL-17 (v1.4, 2026-07-04): adaptive Cell24Sensor -> E8Sensor
# switching rule.
#
# MOTIVATION: today's cross-system audit (Lorenz/Rossler/Torus/etc.)
# showed that blindly reaching for E8Sensor (8D, 240 vertices) whenever
# Cell24Sensor (4D, 24 vertices) "looks shallow" is actively harmful,
# not just unhelpful: applying E8 to Lorenz/Rossler/Torus made their
# fingerprints WORSE (short_memory -> fast_decay), because E8's much
# finer vertex partition starves the recursion of points far sooner
# than 24-cell does, on the SAME data. E8 only paid off historically
# for prime gaps, and even that required a dedicated N-matched null
# (PL-11) to be usable at all -- "more dimensions" is not a free
# upgrade, it trades resolution for a much steeper N requirement.
#
# So "24-cell役不足" (24-cell being insufficient) must NOT be diagnosed
# just from "the recursion stopped early" -- ANY recursion stops
# eventually by construction (greedy_descent halts once a subset drops
# below min_points). The only situation where switching to a higher-
# dimensional sensor is worth trying is when BOTH of these hold at the
# depth where Cell24Sensor's recursion halted:
#
#   (a) STARVED, NOT DECAYED: the honest windowed-shuffle null (PL-16a)
#       still shows a SIGNIFICANT z at the last depth Cell24Sensor
#       reached (p < alpha) -- i.e. real structure was still present
#       when the data ran out, so there is something left to look for,
#       as opposed to the signal having already died out (Lorenz/
#       Rossler/Torus's actual situation today: already non-significant
#       by the depth 24-cell stopped, so no amount of re-embedding
#       would have found more).
#   (b) ENOUGH N TO AFFORD IT: E8Sensor's 240 vertices need roughly an
#       order of magnitude more points per level than Cell24Sensor's 24
#       vertices to avoid immediate starvation. This is checked
#       empirically (not by a fixed formula) by requiring the CURRENT
#       window count to be at least `e8_min_n_multiplier` times
#       MIN_N_FOR_RELIABLE_24CELL -- a cheap, conservative gate before
#       spending the (much higher) cost of an E8 fresh-uniform +
#       windowed-shuffle run.
#
# Even when both gates pass, this function does not silently swap
# sensors -- it RUNS E8Sensor as a confirmatory check (both nulls) and
# reports whether the switch actually found anything past Cell24Sensor's
# stopping depth, since (a) and (b) are necessary but not sufficient
# (E8's finer partition can still starve before finding anything new,
# exactly as it did on today's Lorenz/Rossler/Torus tests when they
# were re-tried on E8 despite having reasonable N).
# ============================================================

@dataclass
class SensorSwitchReport:
    """Result of diagnose_and_switch_sensor(). `recommendation` is one
    of: 'stay_on_cell24' (no evidence more dimensions would help),
    'e8_confirmed_deeper' (switching to E8 genuinely found structure
    Cell24Sensor could not reach), or 'e8_tried_no_gain' (the gates
    passed and E8 was tried, but it did not out-perform Cell24Sensor --
    a documented negative result, not silently discarded)."""
    recommendation: str
    reason: str
    cell24_result: "ClarityResult"
    cell24_stop_depth: int
    cell24_stop_significant: bool
    e8_result: Optional["ClarityResult"] = None
    e8_max_significant_depth: Optional[int] = None


def diagnose_and_switch_sensor(raw_sequence: np.ndarray, max_depth: int = 6,
                                min_points: int = 12, alpha: float = 0.05,
                                e8_min_n_multiplier: float = 10.0,
                                n_null_trials: int = 50,
                                seed0: int = 24024) -> SensorSwitchReport:
    """PL-17 entry point. Runs Cell24Sensor first (via the honest
    windowed-shuffle null, PL-16a), diagnoses whether its stopping
    point reflects genuine signal exhaustion or mere data starvation,
    and only then conditionally tries E8Sensor as a confirmatory check
    -- reporting the outcome explicitly rather than assuming a
    dimension upgrade helped."""
    cell24 = Cell24Sensor()
    cell24_result = depth_curve_sensor_shuffled(raw_sequence, cell24, width=4,
                                                 max_depth=max_depth,
                                                 min_points=min_points,
                                                 n_null_trials=n_null_trials,
                                                 seed0=seed0,
                                                 claim_mode=ClaimMode.SCREENING)
    sig_points = [p for p in cell24_result.curve if p.p_value is not None
                  and p.p_value < alpha]
    stop_depth = cell24_result.curve[-1].depth if cell24_result.curve else 0
    stop_significant = bool(sig_points) and sig_points[-1].depth == stop_depth

    n_available = sliding_window_nd(raw_sequence, width=4).shape[0]
    n_gate_ok = n_available >= e8_min_n_multiplier * MIN_N_FOR_RELIABLE_24CELL

    if not stop_significant:
        return SensorSwitchReport(
            recommendation="stay_on_cell24",
            reason=(f"Cell24Sensor's recursion ended at depth={stop_depth} with the "
                    f"honest (windowed-shuffle) null already NON-significant there "
                    f"(signal exhausted, not data-starved) -- switching to E8Sensor "
                    f"would only fragment the same already-decayed signal faster, as "
                    f"happened when this was tried on Lorenz/Rossler/Torus "
                    f"(2026-07-04). Do not switch."),
            cell24_result=cell24_result, cell24_stop_depth=stop_depth,
            cell24_stop_significant=False)

    if not n_gate_ok:
        return SensorSwitchReport(
            recommendation="stay_on_cell24",
            reason=(f"Cell24Sensor's last depth (={stop_depth}) is still significant "
                    f"(possible data starvation, not signal exhaustion), BUT only "
                    f"N={n_available} windows are available, below the "
                    f"{e8_min_n_multiplier:.0f}x-MIN_N_FOR_RELIABLE_24CELL="
                    f"{e8_min_n_multiplier * MIN_N_FOR_RELIABLE_24CELL:.0f} threshold "
                    f"E8Sensor's 240-vertex partition needs to avoid starving even "
                    f"sooner than Cell24Sensor did. Gather more data before "
                    f"attempting E8Sensor; do not switch yet."),
            cell24_result=cell24_result, cell24_stop_depth=stop_depth,
            cell24_stop_significant=True)

    # both gates passed -- actually try E8Sensor and report honestly
    e8 = E8Sensor()
    e8_result = depth_curve_sensor_shuffled(raw_sequence, e8, width=8,
                                             max_depth=max_depth,
                                             min_points=min_points,
                                             n_null_trials=n_null_trials,
                                             seed0=seed0,
                                             claim_mode=ClaimMode.SCREENING)
    e8_sig = [p for p in e8_result.curve if p.p_value is not None
              and p.p_value < alpha]
    e8_max_sig_depth = max((p.depth for p in e8_sig), default=-1)

    if e8_max_sig_depth > stop_depth:
        return SensorSwitchReport(
            recommendation="e8_confirmed_deeper",
            reason=(f"Cell24Sensor stopped (data-starved) at depth={stop_depth} while "
                    f"still significant; E8Sensor, with N={n_available} available, "
                    f"reached significant structure through depth={e8_max_sig_depth} "
                    f"-- genuinely deeper than Cell24Sensor could see. Switch "
                    f"confirmed, not assumed."),
            cell24_result=cell24_result, cell24_stop_depth=stop_depth,
            cell24_stop_significant=True, e8_result=e8_result,
            e8_max_significant_depth=e8_max_sig_depth)
    else:
        return SensorSwitchReport(
            recommendation="e8_tried_no_gain",
            reason=(f"Gates passed (signal still significant at Cell24Sensor's stop "
                    f"depth={stop_depth}, N={n_available} sufficient), so E8Sensor was "
                    f"tried -- but its own significant depth only reached "
                    f"{e8_max_sig_depth}, no deeper than Cell24Sensor. E8's finer "
                    f"240-vertex partition starved the recursion before finding "
                    f"anything new, exactly as happened on today's Lorenz/Rossler/ "
                    f"Torus re-tests despite passing this same N gate. This is a "
                    f"documented NEGATIVE result, not silently discarded -- stay on "
                    f"Cell24Sensor for this data."),
            cell24_result=cell24_result, cell24_stop_depth=stop_depth,
            cell24_stop_significant=True, e8_result=e8_result,
            e8_max_significant_depth=e8_max_sig_depth)


# ============================================================
# PL-19 (v1.4, 2026-07-04): sensor CHAINING -- a cascading ladder of
# sensors from finest to coarsest, used within a SINGLE recursive
# descent rather than picking one sensor for the whole run.
#
# MOTIVATION: PL-17 only offers a binary choice (stay on Cell24Sensor,
# or fully switch to E8Sensor). PL-18 showed something more interesting
# same day: different vertex counts are not just "more/less depth" on
# the SAME probe -- they are differently-SCALED probes, and the best
# vertex count for a given data subset can change as that subset
# shrinks during recursion. This suggests a natural design: start the
# descent with the FINEST sensor available (most discriminating, best
# used while N is still large), and every time the current sensor's
# hottest-vertex subset would starve below min_points, DROP DOWN to
# the next coarser sensor in the ladder -- at the SAME depth, not
# advancing -- and keep recursing with it instead of stopping. This
# lets a single descent get the fine sensor's resolution while data is
# abundant AND the coarse sensor's resilience once data thins out,
# rather than committing to one geometry for the entire run.
#
# HONEST NULL FOR A LADDER (subtle point): because different depths in
# a ladder run may use DIFFERENT sensors, a null trial must reuse the
# EXACT SAME per-depth sensor SCHEDULE the real data produced -- not
# let each null trial re-decide its own ladder position independently
# -- or the comparison at any given depth would silently be comparing
# cosD values from different geometries. greedy_descent_fixed_schedule()
# enforces this: it takes the real run's realized (depth -> sensor)
# schedule and applies it verbatim to a shuffled surrogate.
# ============================================================

def greedy_descent_ladder(data: np.ndarray, sensor_ladder: List[Sensor],
                           max_depth: int = 8, min_points: int = 12
                           ) -> List[Tuple[int, Sensor, "ClarityPoint"]]:
    """Cascading descent through `sensor_ladder` (ordered finest-to-
    coarsest). Whenever the CURRENT sensor's hottest-vertex subset
    would starve (< min_points), drops to the next coarser sensor in
    the ladder at the SAME depth and retries, instead of stopping.
    Returns [(depth, sensor_instance, ClarityPoint), ...]."""
    cur = np.asarray(data, dtype=float)
    result: List[Tuple[int, Sensor, "ClarityPoint"]] = []
    depth = 0
    ladder_idx = 0
    while depth <= max_depth and ladder_idx < len(sensor_ladder):
        n = len(cur)
        if n < min_points:
            break
        sensor = sensor_ladder[ladder_idx]
        mn, mx = cur.min(axis=0), cur.max(axis=0)
        span = np.where((mx - mn) < 1e-12, 1.0, mx - mn)
        pts = 2.0 * (cur - mn) / span - 1.0
        assign = sensor.assign(pts)
        sv = sensor.shape_vec(assign)
        cosD = sensor.cos_dist(sv)
        hot_v = int(np.argmax(sv))
        sub = cur[assign == hot_v]

        if len(sub) < min_points and ladder_idx + 1 < len(sensor_ladder):
            # this sensor would starve here -- drop to the next coarser
            # sensor, SAME depth, SAME cur, and retry (don't record the
            # failed finer-sensor attempt)
            ladder_idx += 1
            continue

        result.append((depth, sensor,
                        ClarityPoint(depth=depth, n_points=n, observed_cosD=cosD,
                                     null_mean=None, null_std=None, z=None,
                                     p_value=None)))
        if len(sub) >= n or len(sub) < min_points:
            break
        cur = sub
        depth += 1
    return result


def greedy_descent_fixed_schedule(data: np.ndarray,
                                   schedule: List[Tuple[int, Sensor]],
                                   min_points: int = 12) -> List[float]:
    """Replays a REALIZED (depth -> sensor) schedule (from a real
    greedy_descent_ladder() run) on `data` verbatim -- used to build an
    apples-to-apples null for a cascading ladder run: every null trial
    is forced through the SAME per-depth sensor sequence the real data
    produced, rather than re-deriving its own ladder position."""
    cur = np.asarray(data, dtype=float)
    cosDs = []
    for depth, sensor in schedule:
        n = len(cur)
        if n < min_points:
            break
        mn, mx = cur.min(axis=0), cur.max(axis=0)
        span = np.where((mx - mn) < 1e-12, 1.0, mx - mn)
        pts = 2.0 * (cur - mn) / span - 1.0
        assign = sensor.assign(pts)
        sv = sensor.shape_vec(assign)
        cosDs.append(sensor.cos_dist(sv))
        hot_v = int(np.argmax(sv))
        sub = cur[assign == hot_v]
        if len(sub) >= n or len(sub) < min_points:
            break
        cur = sub
    return cosDs


@dataclass
class LadderClarityPoint:
    depth: int
    sensor_name: str
    n_points: int
    observed_cosD: float
    null_mean: Optional[float]
    null_std: Optional[float]
    z: Optional[float]
    p_value: Optional[float]


def depth_curve_ladder_shuffled(raw_sequence: np.ndarray,
                                 sensor_ladder: List[Sensor], width: int,
                                 max_depth: int = 8, min_points: int = 12,
                                 n_null_trials: int = 100,
                                 seed0: int = 24777) -> List[LadderClarityPoint]:
    """PL-19 entry point: cascading-ladder descent on a windowed
    version of `raw_sequence`, scored against a windowed-shuffle null
    (PL-16a philosophy) that replays the REAL run's exact per-depth
    sensor schedule on each shuffled surrogate (see module docstring
    above for why this matters). All sensors in `sensor_ladder` must
    share the same `.dim` (this chains RESOLUTION within one
    embedding width, e.g. [Cell24Sensor(), Cell16Sensor(),
    Cell5Sensor()] all at width=4 -- it does not also change the
    embedding dimension; that is a separate axis PL-17 already covers
    via the Cell24Sensor<->E8Sensor switch)."""
    dims = {s.dim for s in sensor_ladder}
    if len(dims) != 1:
        raise ValueError("all sensors in a ladder must share the same .dim "
                          "(chain resolution, not embedding width)")
    windows = sliding_window_nd(raw_sequence, width=width)
    real_trace = greedy_descent_ladder(windows, sensor_ladder, max_depth, min_points)
    schedule = [(d, s) for d, s, _ in real_trace]

    null_by_depth: Dict[int, List[float]] = {d: [] for d, _, _ in real_trace}
    rng = np.random.default_rng(seed0)
    raw = np.asarray(raw_sequence, dtype=float)
    for _ in range(n_null_trials):
        shuffled = rng.permutation(raw)
        null_windows = sliding_window_nd(shuffled, width=width)
        cosDs = greedy_descent_fixed_schedule(null_windows, schedule, min_points)
        for (depth, _sensor), cosD in zip(schedule, cosDs):
            null_by_depth[depth].append(cosD)

    out = []
    for depth, sensor, cp in real_trace:
        pool = np.array(null_by_depth.get(depth, []))
        if len(pool) < 5:
            out.append(LadderClarityPoint(depth=depth, sensor_name=type(sensor).__name__,
                                           n_points=cp.n_points,
                                           observed_cosD=cp.observed_cosD,
                                           null_mean=None, null_std=None, z=None,
                                           p_value=None))
            continue
        std = float(pool.std())
        z = float((cp.observed_cosD - pool.mean()) / std) if std > 1e-9 else float('nan')
        tail = float(np.mean(pool >= cp.observed_cosD)) if (not np.isnan(z) and z >= 0) \
                else float(np.mean(pool <= cp.observed_cosD))
        p = float(2.0 * min(tail, 1.0 - tail))
        out.append(LadderClarityPoint(depth=depth, sensor_name=type(sensor).__name__,
                                       n_points=cp.n_points,
                                       observed_cosD=cp.observed_cosD,
                                       null_mean=float(pool.mean()), null_std=std,
                                       z=z, p_value=p))
    return out


# ============================================================
# PL-2 / PL-3: Occupancy layer — Vec4Space
# ============================================================

class Vec4Space:
    """
    A 4D point cloud with built-in axis-degeneracy checking.
    `columns`: dict of exactly 4 {axis_name: array-like}.
    `domain_hints`: optional dict {axis_name: iterable of all values
        the axis can ever structurally take}.
    """

    def __init__(self, columns: Dict[str, TypingSeq],
                 domain_hints: Optional[Dict[str, TypingSeq]] = None,
                 warn: bool = True):
        domain_hints = domain_hints or {}
        self.axis_names = list(columns.keys())
        if len(self.axis_names) != 4:
            raise ValueError(f"Vec4Space requires exactly 4 axes, got {len(self.axis_names)}")

        self.data = np.column_stack(
            [np.asarray(columns[n], dtype=float) for n in self.axis_names])

        self.axis_infos = [
            axis_dof(columns[n], name=n, domain_hint=domain_hints.get(n))
            for n in self.axis_names
        ]
        self.degenerate_axes = [a for a in self.axis_infos if a.degenerate]

        if warn and self.degenerate_axes:
            for a in self.degenerate_axes:
                warnings.warn(
                    f"[WCM-PL] DegenerateAxisWarning: {a.note}",
                    DegenerateAxisWarning, stacklevel=2)

    def effective_dof_bits(self) -> float:
        return float(sum(a.dof_bits for a in self.axis_infos))

    def __len__(self):
        return len(self.data)


# ============================================================
# Occupancy layer — ShapeSpace / ShapeVec / CosD
# ============================================================

class ShapeSpace:
    """Assigns a Vec4Space's points to 24-cell vertices and computes
    the occupancy ShapeVec. This is the permutation-invariant layer."""

    def __init__(self, space: Vec4Space, norm: str = 'minmax'):
        self.space = space
        self.norm_method = norm
        self.verts, self.vertex_labels = _build_24cell(space.axis_names)
        self.normalized_data = self._normalize(space.data)
        self.assign = self._assign(self.normalized_data)
        self.shape_vec = self._shape_vec(self.assign)

    def _normalize(self, pts: np.ndarray) -> np.ndarray:
        if self.norm_method == 'minmax':
            mn, mx = pts.min(axis=0), pts.max(axis=0)
            span = np.where((mx - mn) < 1e-12, 1.0, mx - mn)
            return 2.0 * (pts - mn) / span - 1.0
        elif self.norm_method == 'rank':
            out = np.zeros_like(pts)
            n = len(pts)
            for c in range(pts.shape[1]):
                order = np.argsort(pts[:, c], kind='mergesort')
                ranks = np.empty_like(order, dtype=float)
                ranks[order] = np.arange(n, dtype=float)
                out[:, c] = 2.0 * ranks / max(n - 1, 1) - 1.0
            return out
        raise ValueError(f"unknown norm method: {self.norm_method}")

    def _assign(self, pts_n: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(pts_n, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        unit = pts_n / norms
        dots = unit @ self.verts.T
        return np.argmax(dots, axis=1)

    def _shape_vec(self, assign: np.ndarray, n: int = 24) -> np.ndarray:
        counts = np.bincount(assign, minlength=n).astype(float)
        total = len(assign)
        return counts / total if total > 0 else counts

    def hot_vertex(self):
        hv = int(np.argmax(self.shape_vec))
        return hv, self.vertex_labels[hv], float(self.shape_vec[hv])

    def _cosD_value(self) -> float:
        baseline = np.ones(24) / 24.0
        return _cos_dist(self.shape_vec, baseline)

    def cosD(self, claim_mode: ClaimMode = ClaimMode.STATISTICAL) -> "CosDResult":
        return CosDResult(value=self._cosD_value(), source=self, claim_mode=claim_mode)


# ============================================================
# PL-4: Null models + mandatory-verification CosDResult
# ============================================================

class SearchWidthWarning(UserWarning):
    """PL-7: raised when .against() is called with a NullModel whose
    search_width > 1, i.e. the observed value was SELECTED as the best
    (or k-th best) of multiple candidates (e.g. ToolD-Nest's 27-path
    multi-branch search). A single-draw .against() understates what's
    required for significance in this situation -- use
    audit_search_statistic() instead (see PL-7, AUDIT-2)."""
    pass


class NullModel:
    def __init__(self, name: str, fn: Callable[[Vec4Space], np.ndarray],
                 search_width: int = 1):
        self.name = name
        self.fn = fn
        # PL-7: number of independent candidates the observed value was
        # selected as the best (or k-th best) of. search_width=1 (the
        # default) means a plain, non-selected comparison, for which
        # CosDResult.against()'s single-draw null is valid as-is.
        # search_width>1 flags that the observed value resulted from a
        # SELECTION among multiple candidates -- AUDIT-2 (2026-06-30)
        # showed this matters enormously: ToolD-Nest's "best of 27"
        # lock_score was indistinguishable from (in fact below) the
        # typical best-of-27 value under pure noise, even though no
        # single path's score alone looked suspicious. Use
        # audit_search_statistic() for a properly search-corrected test.
        self.search_width = search_width

    def generate(self, space: Vec4Space) -> np.ndarray:
        return self.fn(space)

    @staticmethod
    def shuffle(seed: int = 24, search_width: int = 1) -> "NullModel":
        """Destroys point order/correlation per-axis; keeps each axis's
        marginal distribution. Use to test whether a cosD result depends
        on relational/sequential structure (it should NOT, for ShapeSpace
        by construction -- see PL-1)."""
        rng = np.random.default_rng(seed)

        def fn(space: Vec4Space) -> np.ndarray:
            data = space.data.copy()
            for c in range(data.shape[1]):
                rng.shuffle(data[:, c])
            return data
        return NullModel('shuffle', fn, search_width=search_width)

    @staticmethod
    def poisson(seed: int = 24, search_width: int = 1) -> "NullModel":
        """Classical 'no structure' null: i.i.d. Exponential(mean=1) per axis."""
        rng = np.random.default_rng(seed)

        def fn(space: Vec4Space) -> np.ndarray:
            n, d = space.data.shape
            return rng.exponential(1.0, size=(n, d))
        return NullModel('poisson', fn, search_width=search_width)

    @staticmethod
    def domain_matched(reference_points: np.ndarray, search_width: int = 1) -> "NullModel":
        """
        Algebraic-constraint-matched control (generalizes the
        'coprime-to-6' fix from wcm_primes.py). `reference_points` must
        be a precomputed (M,4) array built with the SAME embedding
        function as the data under test, but drawn from a reference
        population that shares the same known structural constraints
        (e.g. embed(coprime-to-6 integers) when testing embed(primes)).
        """
        ref = np.asarray(reference_points, dtype=float)

        def fn(space: Vec4Space) -> np.ndarray:
            n = len(space.data)
            if len(ref) < n:
                raise ValueError(
                    f"domain_matched reference has only {len(ref)} points, "
                    f"need >= {n}")
            return ref[:n]
        return NullModel('domain_matched', fn, search_width=search_width)

    @staticmethod
    def stratified(strata_fn: Callable[[Vec4Space], np.ndarray],
                    seed: int = 24, search_width: int = 1) -> "NullModel":
        """
        PL-7: ToolB-style stratified null (read from WCM_ToolB's
        permtest.rs: Kp-geomagnetic-index and lunar-phase-matched
        resampling, 2026-06-14 ToolD-Nest origin session, 2026-06-30
        retroactive audit).

        Tests "is this observation unusual GIVEN realistic matched
        background conditions", which is a STRICTER and more honest
        null than unconditional shuffling -- unconditional nulls (like
        .shuffle()) can make real but mundane confounds (e.g. a known
        depth-distribution skew, a known geomagnetic-activity cycle)
        look like discoveries.

        `strata_fn(space)` must return an integer/hashable stratum
        label per point of `space.data` (e.g. a depth-decile index, a
        Kp-bin index, a geographic grid-cell id). Resampling draws
        replacement points only from the SAME stratum as each original
        point (with replacement), preserving the known confounding
        structure while destroying everything else.
        """
        rng = np.random.default_rng(seed)

        def fn(space: Vec4Space) -> np.ndarray:
            data = space.data
            labels = np.asarray(strata_fn(space))
            if len(labels) != len(data):
                raise ValueError("strata_fn must return one label per point")
            out = np.empty_like(data)
            for stratum in np.unique(labels):
                idx = np.where(labels == stratum)[0]
                if len(idx) == 0:
                    continue
                resample_idx = rng.choice(idx, size=len(idx), replace=True)
                out[idx] = data[resample_idx]
            return out
        return NullModel('stratified', fn, search_width=search_width)

    @staticmethod
    def block_shuffle(block_size: int, seed: int = 24,
                       search_width: int = 1) -> "NullModel":
        """PL-13 (v1.2, 2026-07-01 evening): shuffle CONTIGUOUS BLOCKS of
        rows rather than individual rows. Preserves local smoothness/
        autocorrelation WITHIN each block, but destroys any long-range
        CONSISTENT structure across blocks (e.g. a sustained rotation
        direction in an ordered trajectory).

        HONESTY NOTE (found empirically, PL-13's circulation pilot on
        real motion-capture trajectories): a plain per-row .shuffle()
        is the WRONG null for anything involving consecutive-frame
        differences (e.g. bivector/wedge-product circulation). Full
        shuffling destroys temporal smoothness itself, so EVERY smooth
        real trajectory -- rotating or not -- looks "less structured
        than the shuffled null" purely because shuffled rows are no
        longer neighbors. That produced uniformly negative z-scores
        for both a genuinely-rotating motion (hula-hoop) and a
        non-rotating one (waiting), i.e. no discriminative power at
        all. block_shuffle() controls for this: within-block order (and
        thus local smoothness) survives, only the BETWEEN-block order
        is randomized, so only genuinely long-range/sustained structure
        is tested against."""
        rng = np.random.default_rng(seed)

        def fn(space: Vec4Space) -> np.ndarray:
            data = space.data
            T = len(data)
            n_blocks = T // block_size
            if n_blocks < 2:
                raise ValueError(
                    f"block_shuffle: block_size={block_size} leaves only "
                    f"{n_blocks} block(s) for N={T} -- reduce block_size")
            blocks = [data[i * block_size:(i + 1) * block_size] for i in range(n_blocks)]
            remainder = data[n_blocks * block_size:]
            order = rng.permutation(n_blocks)
            parts = [blocks[i] for i in order]
            if len(remainder):
                parts.append(remainder)
            return np.concatenate(parts, axis=0)
        return NullModel(f'block_shuffle(block_size={block_size})', fn,
                          search_width=search_width)


@dataclass
class NullComparison:
    name: str
    cosD: float
    delta: float  # original cosD - null cosD
    search_width: int = 1  # PL-7: carried over from the NullModel used


@dataclass
class SearchAuditResult:
    """
    PL-7: result of testing an observed value that was SELECTED as the
    best (or k-th best) of `search_width` independent candidates,
    against the CORRECT order-statistic null distribution -- this
    generalizes AUDIT-2's lock_score methodology (2026-06-30) to any
    scalar statistic, not just cosD/ShapeSpace.

    A naive single-draw null (CosDResult.against()) answers "how
    unusual is this value compared to ONE random draw?" -- but if the
    value was picked as the best of `search_width` candidates, the
    right question is "how unusual is this value compared to the BEST
    of `search_width` random draws?" These can differ enormously
    (AUDIT-2: a lock_score that looked impressive in isolation was, as
    a best-of-27 value, actually BELOW the typical best-of-27 produced
    by pure noise).
    """
    observed_value: float
    search_width: int
    order_stat_rank: int          # 1 = best-of-search_width, 2 = 2nd-best, etc.
    null_samples: np.ndarray      # one order-statistic value per null trial
    n_trials: int

    @property
    def p_value(self) -> float:
        """P(null order-statistic >= observed) -- the search-corrected
        p-value. Compare against alpha directly; this already accounts
        for the multiple-comparisons effect of search_width."""
        if self.n_trials == 0:
            return float('nan')
        return float(np.mean(self.null_samples >= self.observed_value))

    def significant_at(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha

    def summary(self) -> str:
        if self.n_trials == 0:
            return "SearchAuditResult: no valid null trials"
        p = self.p_value
        verdict = "SIGNIFICANT" if p < 0.05 else "not significant"
        return (f"observed={self.observed_value:.4f}  "
                f"(rank {self.order_stat_rank} of {self.search_width} candidates, "
                f"{self.n_trials} null trials)\n"
                f"  null order-stat[{self.order_stat_rank}]: "
                f"mean={self.null_samples.mean():.4f}  "
                f"p95={np.percentile(self.null_samples, 95):.4f}\n"
                f"  p_value = {p:.4f}  [{verdict} at alpha=0.05]")


def audit_search_statistic(trial_fn: Callable[[], TypingSeq],
                            observed_value: float,
                            order_stat_rank: int = 1,
                            n_trials: int = 200) -> SearchAuditResult:
    """
    PL-7 generic search-width-aware null test (generalizes AUDIT-2,
    2026-06-30, to any scalar statistic computed over a multi-candidate
    search -- e.g. ToolD-Nest's lock_score over 27 multi-branch paths).

    `trial_fn()` must, each call, run ONE full null trial and return
    the list/array of ALL candidate statistic values from that trial
    (e.g. all 27 lock_scores from one multi_branch_scan() run on
    synthetic noise of the same N and parameters as the real search).
    This is repeated `n_trials` times; the `order_stat_rank`-th largest
    value is extracted from each trial to build the null distribution
    of that specific order statistic, and the observed value is
    compared against it.

    Example (reproducing AUDIT-2):
        def one_trial():
            data = make_synthetic_uniform(n=945120, seed=...)
            results = multi_branch_scan(data, ..., norm_method='logdep')
            return compute_lock_scores(results)   # list of 27 floats

        audit = audit_search_statistic(one_trial, observed_value=0.468,
                                        order_stat_rank=2, n_trials=200)
        print(audit.summary())
    """
    null_samples = []
    search_width = 0
    for _ in range(n_trials):
        scores = sorted(trial_fn(), reverse=True)
        search_width = max(search_width, len(scores))
        if len(scores) < order_stat_rank:
            continue
        null_samples.append(scores[order_stat_rank - 1])
    return SearchAuditResult(
        observed_value=observed_value, search_width=search_width,
        order_stat_rank=order_stat_rank,
        null_samples=np.array(null_samples), n_trials=len(null_samples))


@dataclass

class Corroboration:
    """PL-5: a record of independent EXTERNAL evidence supporting a
    SCREENING-mode result (e.g. an earthquake that actually occurred,
    or agreement with an already-published result). cosD itself is
    never sufficient evidence in SCREENING mode -- this record is
    mandatory before such a result becomes `.citable`."""
    description: str
    source: Optional[str] = None


class CosDResult:
    """
    A cosD value carrying its own citability rules (PL-4, PL-5):

    ClaimMode.STATISTICAL (default): `.citable` requires BOTH
        `.verified` (>=1 `.against(NullModel)` call) AND
        `.sample_size_sufficient` (N >= MIN_N_FOR_RELIABLE_24CELL,
        per AUDIT-1's noise-floor measurements). A SampleSizeWarning
        is raised at construction time if N is already insufficient.

    ClaimMode.SCREENING: small N is permitted without a warning, but
        `.citable` requires >=1 `.corroborate(...)` record of
        independent external evidence; null-model comparisons remain
        optional/informative but are not sufficient on their own.

    PL-16b / AUDIT-3 (2026-07-04): `.sample_size_sufficient` defaults to
    the fixed MIN_N_FOR_RELIABLE_24CELL floor (as before), but an
    explicit `min_detectable_effect` (Cohen's-d-style, z-score units)
    can be passed at construction time to derive the required N via
    required_n_for_effect_size() instead -- e.g. a claim about a small
    hypothesized effect (d=0.15) should demand a larger N than the
    d~=0.28 the bare 100-floor is implicitly calibrated to; a claim
    about an obviously large effect can honestly accept fewer than 100.
    """

    def __init__(self, value: float, source: ShapeSpace,
                 claim_mode: ClaimMode = ClaimMode.STATISTICAL,
                 min_detectable_effect: Optional[float] = None):
        self.value = value
        self.source = source
        self.comparisons: List[NullComparison] = []
        self.corroborations: List[Corroboration] = []
        self.claim_mode = claim_mode
        # PL-16b/AUDIT-3: if given, this REPLACES MIN_N_FOR_RELIABLE_24CELL
        # as the sample-size bar, via a power analysis targeted at this
        # specific effect size rather than a memorized constant.
        self.min_detectable_effect = min_detectable_effect
        self.required_n = (required_n_for_effect_size(min_detectable_effect)
                            if min_detectable_effect is not None
                            else MIN_N_FOR_RELIABLE_24CELL)

        if claim_mode == ClaimMode.STATISTICAL and not self.sample_size_sufficient:
            warnings.warn(
                f"[WCM-PL] SampleSizeWarning: N={self.n_samples} is below "
                f"required_n={self.required_n} "
                f"({'AUDIT-3 power analysis for effect_size=' + str(self.min_detectable_effect) if self.min_detectable_effect is not None else 'AUDIT-1 noise floor default'}); "
                f"this STATISTICAL-mode cosD cannot "
                f"be reliably distinguished from small-sample noise. "
                f"Either gather more data or switch to "
                f"`.as_screening()` with an explicit `.corroborate(...)`.",
                SampleSizeWarning, stacklevel=2)

    @property
    def n_samples(self) -> int:
        return len(self.source.space.data)

    @property
    def sample_size_sufficient(self) -> bool:
        return self.n_samples >= self.required_n

    @property
    def verified(self) -> bool:
        return len(self.comparisons) > 0

    @property
    def verified_against(self) -> List[str]:
        return [c.name for c in self.comparisons]

    @property
    def born(self) -> bool:
        return self.value >= WCM_BIRTH

    @property
    def complete(self) -> bool:
        return self.value >= WCM_COMPLETE

    def as_screening(self) -> "CosDResult":
        """Switch to ClaimMode.SCREENING (open-world: small N permitted,
        external corroboration required instead of null-model verification)."""
        self.claim_mode = ClaimMode.SCREENING
        return self

    def as_statistical(self) -> "CosDResult":
        """Switch to ClaimMode.STATISTICAL (closed-world: null-model
        verification + sufficient sample size required)."""
        self.claim_mode = ClaimMode.STATISTICAL
        return self

    def corroborate(self, description: str, source: Optional[str] = None) -> "CosDResult":
        """Record independent external evidence (PL-5). Only meaningful
        in ClaimMode.SCREENING; has no effect on STATISTICAL citability."""
        self.corroborations.append(Corroboration(description, source))
        return self

    @property
    def citable(self) -> bool:
        """Whether this result may be cited as a formal Finding (PL-5)."""
        if self.claim_mode == ClaimMode.STATISTICAL:
            return self.verified and self.sample_size_sufficient
        elif self.claim_mode == ClaimMode.SCREENING:
            return len(self.corroborations) > 0
        return False

    @property
    def status_tag(self) -> str:
        if self.citable:
            return "citable_finding"
        if self.claim_mode == ClaimMode.SCREENING:
            return "hypothesis_pending_external_corroboration"
        return "unverified"

    def against(self, null_model: NullModel) -> "CosDResult":
        if null_model.search_width > 1:
            warnings.warn(
                f"[WCM-PL] SearchWidthWarning: NullModel '{null_model.name}' has "
                f"search_width={null_model.search_width} (PL-7), meaning the "
                f"observed value was selected as the best of multiple candidates. "
                f"This single-draw .against() does NOT correct for that selection "
                f"-- use audit_search_statistic() for a properly search-corrected "
                f"p-value (see AUDIT-2, 2026-06-30).",
                SearchWidthWarning, stacklevel=2)
        null_pts = null_model.generate(self.source.space)
        null_cols = {name: null_pts[:, i]
                     for i, name in enumerate(self.source.space.axis_names)}
        null_space = Vec4Space(null_cols, warn=False)
        null_shape = ShapeSpace(null_space, norm=self.source.norm_method)
        null_val = null_shape._cosD_value()
        self.comparisons.append(
            NullComparison(name=null_model.name, cosD=null_val,
                            delta=self.value - null_val,
                            search_width=null_model.search_width))
        return self

    def summary(self) -> str:
        lines = [f"CosD = {self.value:.4f}  "
                 f"(born={self.born}, complete={self.complete})  "
                 f"N={self.n_samples}  mode={self.claim_mode.value}  "
                 f"status={self.status_tag}"]
        if self.claim_mode == ClaimMode.STATISTICAL:
            if not self.sample_size_sufficient:
                lines.append(f"  [SAMPLE TOO SMALL: N={self.n_samples} < "
                              f"{MIN_N_FOR_RELIABLE_24CELL} -- see AUDIT-1]")
            if not self.verified:
                lines.append("  [UNVERIFIED -- call .against(NullModel...) "
                              "before citing as a Finding]")
        else:  # SCREENING
            if not self.corroborations:
                lines.append("  [PENDING -- call .corroborate(...) with "
                              "independent external evidence before citing]")
        for c in self.comparisons:
            tag = "indistinguishable" if abs(c.delta) < 0.02 else "distinguishable"
            lines.append(f"  vs {c.name:>15}: null_cosD={c.cosD:.4f}  "
                          f"delta={c.delta:+.4f}  [{tag}]")
        for c in self.corroborations:
            src = f" (source: {c.source})" if c.source else ""
            lines.append(f"  corroboration: {c.description}{src}")
        return "\n".join(lines)


# ============================================================
# is_born / is_complete helpers (WCM-PL builtin-op equivalents)
# ============================================================

def is_born(cosD: float) -> bool:
    return cosD >= WCM_BIRTH


def is_complete(cosD: float) -> bool:
    return cosD >= WCM_COMPLETE


# ============================================================
# PL-8: Clarity Index (v1.1, 2026-07-01)
# ============================================================
#
# From the Attractor Zoo sessions (2026-06-30 late night → 2026-07-01):
#
#   clarity(d) = (observed_cosD(d) - null_mean_cosD(d)) / null_std_cosD(d)
#
# where the null distribution at depth d is built from greedy single-path
# descents on pure uniform noise of the SAME starting N, pooled across
# many independent trials and DEPTH-MATCHED (not just N-matched; see
# AUDIT-2's lesson that comparing against the wrong-depth null is a
# calibration mistake that reversed the apparent direction of a result).
#
# Operating principle established empirically across 12 systems:
#   "collapse depth ≈ correlation memory length of the system"
#
# Five fingerprint types (from the Attractor Zoo catalogue):
#   PERSISTENT   : z>+2 sustained through d3+ (Rössler, Mackey-Glass,
#                  GUE matrix, Zeta zeros)
#   FAST_DECAY   : z>+2 only at d0-d1, then drops (Lorenz)
#   SHORT_MEMORY : z>+2 through d1-d2, collapses at d3 (Prime gaps)
#   SIGN_REVERSE : z goes positive then clearly negative at deeper d
#                  (IFS synthetic: structured layers → uniform core)
#   FLAT         : z≈0 at all depths (WhiteNoise -- sanity-check null)
#
# HONESTY NOTE: fingerprint classification is based on 12 systems
# studied in two sessions. It may not generalise universally. Each new
# system should be classified empirically before the label is applied.

class FingerprintType(Enum):
    PERSISTENT    = "persistent"     # z>+2 sustained through d3+
    FAST_DECAY    = "fast_decay"     # z>+2 at d0-d1 only
    SHORT_MEMORY  = "short_memory"   # z>+2 through d1-d2, drops at d3
    SIGN_REVERSE  = "sign_reverse"   # z positive then negative
    FLAT          = "flat"           # z≈0 everywhere (no structure)
    UNKNOWN       = "unknown"        # insufficient data or ambiguous


@dataclass
class ClarityPoint:
    """z-score at one recursion depth."""
    depth: int
    n_points: int
    observed_cosD: float
    null_mean: Optional[float]
    null_std: Optional[float]
    z: Optional[float]
    p_value: Optional[float]

    @property
    def significant(self) -> bool:
        return self.p_value is not None and self.p_value < 0.05

    @property
    def tag(self) -> str:
        if self.z is None:
            return "[n/a]"
        if self.z > 5:   return "+++"
        if self.z > 2:   return " ++"
        if self.z > 0.5: return "  +"
        if self.z > -0.5: return "  ~"
        return "  -"


class ClarityResult:
    """
    PL-8: depth-indexed z-score curve for one greedy descent path,
    together with fingerprint classification and citability rule.

    `.fingerprint` is inferred automatically from the z-score pattern
    but should always be checked against domain knowledge before
    citing. All points in `.curve` carry individual p-values (vs the
    depth-matched noise null) so significance is per-depth, not global.

    `.citable` follows PL-5: STATISTICAL mode requires every cited
    depth to be significant (p<0.05) AND have sufficient N (>=
    MIN_N_FOR_RELIABLE_24CELL). SCREENING mode requires
    `.corroborate(...)` regardless of p-values.
    """

    def __init__(self, curve: List[ClarityPoint],
                 claim_mode: ClaimMode = ClaimMode.STATISTICAL,
                 n_null_trials: int = 0):
        self.curve = curve
        self.claim_mode = claim_mode
        self.n_null_trials = n_null_trials
        self.corroborations: List[Corroboration] = []

    def corroborate(self, description: str,
                    source: Optional[str] = None) -> "ClarityResult":
        self.corroborations.append(Corroboration(description, source))
        return self

    @property
    def fingerprint(self) -> FingerprintType:
        """Automatic fingerprint classification from the z-curve shape."""
        zs = [p.z for p in self.curve if p.z is not None and not np.isnan(p.z)]
        if not zs:
            return FingerprintType.UNKNOWN
        # FLAT: all |z| < 1
        if all(abs(z) < 1.0 for z in zs):
            return FingerprintType.FLAT
        # SIGN_REVERSE: at least one positive (z>2) AND one clearly negative (z<-1)
        if any(z > 2 for z in zs) and any(z < -1 for z in zs):
            return FingerprintType.SIGN_REVERSE
        # Among positive-dominant patterns:
        pos_depths = [i for i, z in enumerate(zs) if z > 2]
        if not pos_depths:
            return FingerprintType.FLAT
        max_sig_depth = max(pos_depths)
        if max_sig_depth >= 3:
            return FingerprintType.PERSISTENT
        if max_sig_depth <= 1:
            return FingerprintType.FAST_DECAY
        return FingerprintType.SHORT_MEMORY   # max_sig_depth == 2

    @property
    def collapse_depth(self) -> Optional[int]:
        """Depth at which z first drops below +2 after being >= +2.
        Returns None if no such transition exists (e.g. FLAT or PERSISTENT
        with no drop observed in the scanned range)."""
        was_positive = False
        for p in self.curve:
            if p.z is None:
                continue
            if p.z >= 2:
                was_positive = True
            elif was_positive and p.z < 2:
                return p.depth
        return None

    @property
    def citable(self) -> bool:
        if self.claim_mode == ClaimMode.SCREENING:
            return len(self.corroborations) > 0
        # STATISTICAL: every depth cited must be significant AND N-sufficient
        sig_depths = [p for p in self.curve
                      if p.significant and p.n_points >= MIN_N_FOR_RELIABLE_24CELL]
        return len(sig_depths) > 0

    def summary(self, max_depth: int = 8) -> str:
        lines = [
            f"ClarityResult  fingerprint={self.fingerprint.value}"
            f"  collapse_depth={self.collapse_depth}"
            f"  n_null_trials={self.n_null_trials}"
            f"  mode={self.claim_mode.value}  citable={self.citable}",
            f"  {'d':>4} {'N':>7} {'cosD':>7} {'null_μ':>7} {'z':>7} "
            f"{'p':>7} tag"
        ]
        for p in self.curve:
            z_s  = f"{p.z:+.2f}" if p.z is not None else "  n/a "
            p_s  = f"{p.p_value:.3f}" if p.p_value is not None else "  n/a"
            nm_s = f"{p.null_mean:.4f}" if p.null_mean is not None else "  n/a"
            lines.append(
                f"  {p.depth:>4} {p.n_points:>7} {p.observed_cosD:>7.4f} "
                f"{nm_s:>7} {z_s:>7} {p_s:>7} {p.tag}")
        if not self.corroborations and self.claim_mode == ClaimMode.SCREENING:
            lines.append("  [PENDING corroboration]")
        for c in self.corroborations:
            src = f" ({c.source})" if c.source else ""
            lines.append(f"  corroboration: {c.description}{src}")
        return "\n".join(lines)


def greedy_descent(data: np.ndarray, max_depth: int = 8,
                   min_points: int = 12,
                   norm_method: str = 'minmax') -> List[ClarityPoint]:
    """
    Pure greedy single-path descent (no branching), returning a list of
    ClarityPoint without null statistics (null_mean/std/z/p_value all
    None). Pass the result to depth_curve() to fill in the null stats.

    This is the same operation as attractor_zoo.py's greedy_trace()
    but expressed as first-class WCM-PL types, enabling PL-5
    ClaimMode and PL-4 null-model checks to be applied directly.
    """
    cur = data.copy()
    result = []
    for d in range(max_depth + 1):
        n = len(cur)
        if n < min_points:
            break
        pts4d, _ = _normalize_for_descent(cur, norm_method)
        assign = _assign_for_descent(pts4d)
        sv = _shape_for_descent(assign)
        cosD = _cos_dist_for_descent(sv)
        result.append(ClarityPoint(depth=d, n_points=n,
                                    observed_cosD=cosD,
                                    null_mean=None, null_std=None,
                                    z=None, p_value=None))
        hot_v = int(np.argmax(sv))
        mask = assign == hot_v
        sub = cur[mask]
        if len(sub) >= n or len(sub) < min_points:
            break
        cur = sub
    return result


def _normalize_for_descent(data, method='minmax'):
    """BUGFIX (2026-07-21, PL-26): previously ignored `method` and always
    applied minmax, identically to the greedy_descent_sensor() bug found
    the same day. Now delegates to the shared _normalize_pts()."""
    pts = _normalize_pts(data, method)
    mn, mx = data.min(axis=0), data.max(axis=0)
    return pts, (mn, mx)


def _assign_for_descent(pts: np.ndarray) -> np.ndarray:
    if not hasattr(_assign_for_descent, '_verts'):
        _assign_for_descent._verts, _ = _build_24cell(['x0', 'x1', 'x2', 'x3'])
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    unit = pts / norms
    return np.argmax(unit @ _assign_for_descent._verts.T, axis=1)


def _shape_for_descent(assign: np.ndarray) -> np.ndarray:
    counts = np.bincount(assign, minlength=24).astype(float)
    total = len(assign)
    return counts / total if total > 0 else counts


def _cos_dist_for_descent(sv: np.ndarray) -> float:
    baseline = np.ones(24) / 24.0
    return _cos_dist(sv, baseline)


def build_clarity_null(n0: int, max_depth: int = 8, min_points: int = 12,
                        norm_method: str = 'minmax',
                        n_trials: int = 100, seed0: int = 90000,
                        rng: Optional[np.random.Generator] = None) -> Dict[int, List[float]]:
    """
    Build depth-matched null distribution: run greedy_descent() on
    n_trials independent pure uniform-noise draws of size n0, pool
    cosD values by depth. Returns dict {depth: [cosD values]}.

    IMPORTANT (AUDIT-2 lesson, 2026-06-30): the null is stratified by
    DEPTH (not by N). Comparing an observed cosD at depth d against null
    values from a DIFFERENT depth is a calibration mistake that can
    reverse the apparent significance of a result.
    """
    if rng is None:
        rng = np.random.default_rng(seed0)
    null_by_depth: Dict[int, List[float]] = {}
    for i in range(n_trials):
        noise = rng.uniform(0.0, 1.0, size=(n0, 4))
        trace = greedy_descent(noise, max_depth, min_points, norm_method)
        for cp in trace:
            null_by_depth.setdefault(cp.depth, []).append(cp.observed_cosD)
    return null_by_depth


def depth_curve(data: np.ndarray,
                null_by_depth: Optional[Dict[int, List[float]]] = None,
                max_depth: int = 8, min_points: int = 12,
                norm_method: str = 'minmax',
                n_null_trials: int = 80, seed0: int = 90000,
                claim_mode: ClaimMode = ClaimMode.STATISTICAL) -> ClarityResult:
    """
    PL-8 entry point: compute the full clarity index depth curve for
    `data`, filling in null statistics at each depth.

    If `null_by_depth` is already available (e.g. pre-built across many
    systems in an Attractor Zoo run), pass it directly to avoid
    recomputing. Otherwise, a fresh null is built here from `n_null_trials`
    uniform-noise draws of the same N as `data`.

    Returns a ClarityResult with:
      - per-depth z-scores and p-values (depth-matched null)
      - automatic fingerprint classification
      - PL-5 ClaimMode and citability tracking
    """
    trace = greedy_descent(data, max_depth, min_points, norm_method)
    if null_by_depth is None:
        null_by_depth = build_clarity_null(
            len(data), max_depth, min_points, norm_method,
            n_null_trials, seed0)
    enriched = []
    for cp in trace:
        pool = np.array(null_by_depth.get(cp.depth, []))
        if len(pool) < 5:
            enriched.append(cp)
            continue
        std = float(pool.std())
        z = float((cp.observed_cosD - pool.mean()) / std) if std > 1e-9 \
            else float('nan')
        tail = float(np.mean(pool >= cp.observed_cosD)) if (not np.isnan(z) and z >= 0) \
                else float(np.mean(pool <= cp.observed_cosD))
        p = float(2.0 * min(tail, 1.0 - tail))
        enriched.append(ClarityPoint(
            depth=cp.depth, n_points=cp.n_points,
            observed_cosD=cp.observed_cosD,
            null_mean=float(pool.mean()), null_std=std,
            z=z, p_value=p))
    return ClarityResult(enriched, claim_mode=claim_mode,
                          n_null_trials=n_null_trials)


# ============================================================
# PL-6: Analog/Digital hybrid layer (AnalogValue / DigitalState)
# ============================================================
#
# Motivation (2026-06-30 discussion): WCM-PL's core pipeline
#   continuous Vec4 point --argmax--> 24-cell vertex --bincount--> cosD
# is structurally an analog -> digital -> analog round trip:
#   (1) AnalogValue   : a continuous quantity, pre-measurement
#                       (unitary-evolution-like; freely combinable,
#                        information-preserving)
#   (2) .collapse()   : an explicit, IRREVERSIBLE projection onto a
#                       discrete state. Information about *where within
#                       the chosen bin* the point sat is discarded here,
#                       by design -- this discarding is the WCM analogue
#                       of measurement collapse in quantum mechanics.
#   (3) DigitalState  : the discrete post-collapse state (a vertex index,
#                       or an array of them for an ensemble)
#   (4) .ensemble_statistics() : the ONLY sanctioned path back to a
#                       continuous AnalogValue once collapse has
#                       happened -- by aggregating MANY collapsed states
#                       into an occupancy distribution (ShapeVec) and
#                       its cosD. A single collapse cannot be "undone";
#                       only a population of them yields a new analog
#                       readout.
#
# HONESTY NOTE: .collapse() here is a DETERMINISTIC argmax projection,
# not a stochastic Born-rule measurement. The wave-function-collapse
# analogy is STRUCTURAL (continuous -> discrete -> statistical readout
# has the same *shape* as superposition -> measurement -> Born
# statistics), not a literal physical claim that WCM implements quantum
# measurement. Bridge Paper S's SQ-1 (collapse = D2 -> 0) is the
# closest existing WCM finding this connects to; D2 itself is not
# computed in this module. See WCM-PL_design_v1.0.md for the
# discussion of why this analogy is appropriate as geometry but not as
# physics, including the open problem of quantum gravity (GR is analog/
# continuous geometry, the other three forces are digital/quantized,
# and no consistent unification of the two is known) as a real-world
# instance of exactly this analog/digital tension.

_GENERIC_VERTS24, _ = _build_24cell(['x0', 'x1', 'x2', 'x3'])


class AnalogValue:
    """A continuous quantity that has NOT yet been collapsed to a
    discrete state. `kind='vec4'` wraps one or more 4D points (an
    (N,4) array, or a single (4,) point) that are collapsible via
    `.collapse()`. `kind='scalar'` wraps a statistical readout (e.g.
    cosD) that is the OUTPUT of an ensemble measurement and is not
    itself further collapsible -- attempting to call `.collapse()` on
    a scalar AnalogValue raises, to prevent conceptual category errors
    (a cosD value is not "a position waiting to be measured")."""

    def __init__(self, value: TypingSeq, kind: str = "vec4"):
        self.value = np.atleast_1d(np.asarray(value, dtype=float))
        self.kind = kind
        if kind not in ("vec4", "scalar"):
            raise ValueError("kind must be 'vec4' or 'scalar'")

    def collapse(self, verts: Optional[np.ndarray] = None) -> "DigitalState":
        if self.kind != "vec4":
            raise TypeError(
                "collapse() requires kind='vec4' (a continuous 4D point or "
                "point cloud). A scalar AnalogValue (e.g. cosD, D2) is "
                "already a post-ensemble READOUT, not a collapsible "
                "quantity -- collapsing it again is a category error.")
        verts = verts if verts is not None else _GENERIC_VERTS24
        pts = self.value.reshape(1, -1) if self.value.ndim == 1 else self.value
        if pts.shape[1] != verts.shape[1]:
            raise ValueError(
                f"AnalogValue has dimension {pts.shape[1]}, but vertex "
                f"geometry expects {verts.shape[1]}")
        norms = np.linalg.norm(pts, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        unit = pts / norms
        idx = np.argmax(unit @ verts.T, axis=1)
        n_states = verts.shape[0]
        return DigitalState(idx if self.value.ndim > 1 else int(idx[0]),
                             n_states=n_states)


class DigitalState:
    """A discrete, post-collapse state: either a single vertex index
    (one collapsed point) or an array of indices (an ensemble of
    independently collapsed points). Deliberately offers NO operation
    that reconstructs the original continuous position -- collapse is
    irreversible by construction in this API, mirroring the
    irreversibility of measurement in the physical analogy."""

    def __init__(self, index, n_states: int = 24):
        self.index = index
        self.n_states = n_states

    @property
    def is_ensemble(self) -> bool:
        return isinstance(self.index, np.ndarray)

    @classmethod
    def from_shapespace_assignment(cls, shape_space: "ShapeSpace") -> "DigitalState":
        """Construct directly from an existing ShapeSpace's vertex
        assignments, for consistency-checking the two pipelines
        (bulk Vec4Space->ShapeSpace vs. per-point AnalogValue.collapse())
        against each other."""
        return cls(shape_space.assign.copy(), n_states=24)

    def ensemble_statistics(self) -> "AnalogValue":
        """Aggregate one or more collapsed states into an occupancy
        ShapeVec and its cosD -- the only sanctioned route from
        DigitalState back to a (scalar) AnalogValue. A single collapsed
        point produces a degenerate, fully-concentrated ShapeVec
        (cosD undefined/maximal in a trivial sense); meaningful cosD
        requires an ensemble of independent collapses, exactly as a
        single quantum measurement yields no statistics on its own."""
        idx_arr = np.atleast_1d(np.asarray(self.index))
        counts = np.bincount(idx_arr, minlength=self.n_states).astype(float)
        total = len(idx_arr)
        shape_vec = counts / total if total > 0 else counts
        baseline = np.ones(self.n_states) / self.n_states
        cosD_val = _cos_dist(shape_vec, baseline)
        result = AnalogValue(np.array([cosD_val]), kind="scalar")
        result.shape_vec = shape_vec          # extra introspection, not part of core type
        result.hot_vertex = int(np.argmax(shape_vec))
        return result


# ============================================================
# PL-2: Relational layer — Sequence / GapVec / PairCorr
# ============================================================

class Sequence:
    """An ORDER-PRESERVING list of scalars. Order is part of the type,
    unlike Vec4Space/ShapeVec which are permutation-invariant."""

    def __init__(self, values: TypingSeq):
        self.values = np.asarray(values, dtype=float)

    def __len__(self):
        return len(self.values)

    def gaps(self) -> "GapVec":
        return GapVec(np.diff(self.values))

    def unfolded_gaps(self, density_fn: Callable[[np.ndarray], np.ndarray]) -> "GapVec":
        """unfolded_gap_n = raw_gap_n * density_fn(t_n).
        density_fn should return the LOCAL MEAN DENSITY at each point
        (e.g. for zeta zeros: log(t/2pi)/(2pi), per Riemann-von Mangoldt).
        NOTE: this is a local approximation. For genuine R2(s) pair
        correlation (v1.1, below), prefer .unfold() with the GLOBAL
        smooth counting function instead -- it accumulates less error."""
        raw = np.diff(self.values)
        t_local = self.values[:-1]
        rho = density_fn(t_local)
        return GapVec(raw * rho)

    # ------------------------------------------------------------------
    # v1.1: genuine unfolding for two-point correlation R2(s)
    # ------------------------------------------------------------------

    def unfold(self, counting_fn: Callable[[np.ndarray], np.ndarray]) -> "Sequence":
        """
        Analytic unfolding via a known SMOOTH mean counting function
        N_bar(x), mapping raw values to UNFOLDED POSITIONS with
        asymptotic unit mean spacing: u_n = N_bar(x_n).

        For Riemann zeta zeros, the standard choice (Riemann-von
        Mangoldt formula, leading terms) is:
            N_bar(t) = (t/2pi)*log(t/2pi) - t/2pi + 7/8
        This is more accurate than .unfolded_gaps()'s local-density
        approximation because it uses the GLOBAL formula rather than
        compounding local-density estimates gap-by-gap.
        """
        return Sequence(counting_fn(self.values))

    def unfold_empirical(self, bandwidth_frac: float = 0.06,
                          edge_trim_frac: float = 0.15) -> "Sequence":
        """
        Ensemble-agnostic unfolding for processes with NO simple
        closed-form mean counting function (e.g. random-matrix
        eigenvalues): estimate the smooth local density via a wide
        Gaussian KDE (bandwidth large relative to typical spacing,
        small relative to total range) and map values through its
        cumulative integral. `edge_trim_frac` discards that fraction of
        points from each end, since KDE density estimates are biased
        near the boundary of the support (e.g. near the edges of the
        Wigner semicircle for GUE eigenvalues).
        """
        from scipy.stats import gaussian_kde
        x = np.sort(self.values)
        n = len(x)
        bw = bandwidth_frac * (x[-1] - x[0])
        std = x.std(ddof=1)
        kde = gaussian_kde(x, bw_method=bw / std if std > 1e-12 else 0.1)
        grid = np.linspace(x[0] - 3 * bw, x[-1] + 3 * bw, 4000)
        dens = kde(grid) * n
        cdf = np.concatenate([[0.0],
                               np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(grid))])
        unfolded = np.interp(x, grid, cdf)
        k = int(n * edge_trim_frac)
        return Sequence(unfolded[k:n - k] if k > 0 else unfolded)

    def pair_correlation(self, s_max: float = 3.0, n_bins: int = 30) -> "PairCorr":
        """
        WCM-PL v1.1: the TRUE two-point correlation function R2(s),
        superseding GapVec.pair_correlation()'s v1.0 placeholder.

        Requires `self.values` to already be UNFOLDED positions (mean
        density 1) -- call `.unfold(...)` or `.unfold_empirical(...)`
        first. Computes ALL pairwise separations among the (sorted)
        positions, histograms them, and normalizes by the
        EDGE-CORRECTED Poisson expectation `(L - s) * ds` (density=1
        after unfolding), so that:
          R2(s) -> 1  for an uncorrelated (Poisson) process at all s
          R2(s) -> 0  as s -> 0 for a level-repelled (e.g. GUE) process
        See PairCorr.compare_to_poisson() / .compare_to_gue_theory()
        for quantitative comparison against these two reference cases.
        """
        x = np.sort(self.values)
        n = len(x)
        if n < 3:
            raise ValueError("pair_correlation needs at least 3 unfolded points")
        L = x[-1] - x[0]
        diff_matrix = x[None, :] - x[:, None]
        iu = np.triu_indices(n, k=1)
        diffs = diff_matrix[iu]
        diffs = diffs[diffs <= s_max]

        edges = np.linspace(0, s_max, n_bins + 1)
        counts, _ = np.histogram(diffs, bins=edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ds = edges[1] - edges[0]
        expected_poisson = np.maximum(L - centers, 1e-9) * ds
        R2 = counts / expected_poisson
        return PairCorr(s=centers, R2=R2, n_points=n)


class GapVec:
    """An ordered sequence of gaps. Provides the only sanctioned bridge
    from the relational layer back into the occupancy layer
    (sliding_window), making that conversion -- and its loss of
    order-sensitivity -- explicit and visible in the code."""

    def __init__(self, gaps: TypingSeq):
        self.gaps = np.asarray(gaps, dtype=float)

    def sliding_window(self, width: int = 4) -> Vec4Space:
        """Phase-space (Takens-style) embedding: vec_i = (g_i,...,g_i+width-1).
        NOTE (PL-1): once converted to a Vec4Space/ShapeSpace, the result
        is provably permutation-invariant in the WINDOW POSITIONS even
        though each window itself preserves local order. Always run
        .against(NullModel.shuffle()) on results derived this way to
        check whether the windowing actually contributed anything beyond
        the 1-D marginal gap distribution (see wcm_riemann.py finding:
        it often does not -- this is WHY v1.1 adds Sequence.pair_correlation()
        as the properly-grounded alternative for testing relational/GUE
        structure; see WCM-PL_design_v1.0.md Sec.4 and Sec.9)."""
        g = self.gaps
        n = len(g) - width + 1
        if n <= 0:
            raise ValueError(f"need >= {width} gaps, got {len(g)}")
        windows = np.array([g[i:i + width] for i in range(n)])
        cols = {f"g{i}": windows[:, i] for i in range(width)}
        return Vec4Space(cols, warn=False)

    def pair_correlation(self, s_max: float = 3.0, n_bins: int = 30) -> "PairCorr":
        """
        DEPRECATED v1.0 PLACEHOLDER -- kept only for backward
        compatibility. This returns the 1-D density histogram of gap
        VALUES, NOT a true two-point correlation function (it cannot
        detect pairwise/relational structure at all, by construction).
        Use `Sequence.unfold(...).pair_correlation(...)` (v1.1) instead,
        which computes the genuine R2(s) from unfolded LEVEL positions.
        """
        hist, edges = np.histogram(self.gaps, bins=n_bins,
                                    range=(0, s_max), density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return PairCorr(s=centers, R2=hist, n_points=len(self.gaps),
                         is_placeholder=True)


@dataclass
class PairCorr:
    """Two-point correlation function R2(s). When `is_placeholder=False`
    (the v1.1 default, from `Sequence.pair_correlation()`), `R2` is the
    genuine edge-corrected pairwise-separation statistic, normalized so
    that an uncorrelated (Poisson) process gives R2(s)=1 for all s, and
    a level-repelled process (e.g. GUE) gives R2(s)->0 as s->0."""
    s: np.ndarray
    R2: np.ndarray
    n_points: int
    is_placeholder: bool = False

    def compare_to_poisson(self) -> Dict[str, float]:
        """Poisson/uncorrelated null predicts R2(s)=1 for all s.
        `R2_at_min_s` near 0 indicates strong level repulsion (GUE-like);
        near 1 indicates no repulsion (Poisson-like)."""
        return {
            'mean_abs_deviation_from_1': float(np.mean(np.abs(self.R2 - 1.0))),
            'R2_at_min_s': float(self.R2[0]),
            's_min': float(self.s[0]),
        }

    def compare_to_gue_theory(self) -> Dict[str, np.ndarray]:
        """GUE sine-kernel prediction: R2(s) = 1 - (sin(pi s)/(pi s))^2,
        i.e. 1 - sinc(s)^2 using the normalized sinc convention."""
        theory = 1.0 - np.sinc(self.s) ** 2
        rmse = float(np.sqrt(np.mean((self.R2 - theory) ** 2)))
        return {'theory': theory, 'rmse_vs_gue_theory': rmse}


# ============================================================
# PL-9 (v1.2, 2026-07-01): Two-layer integrated diagnostic
#
# Combines the occupancy layer (PL-8 ClarityResult: permutation-
# invariant depth-curve fingerprint) with the relational layer
# (v1.1 Sequence.pair_correlation(): order-sensitive R2(s)).
#
# These two layers are STRUCTURALLY INDEPENDENT by construction --
# cosD/ShapeVec is provably permutation-invariant (PL-1), while R2(s)
# is computed directly from ordered pairwise separations. Because they
# cannot trivially agree by construction, agreement between them is
# itself evidence; disagreement flags an edge case worth investigating
# rather than a contradiction to explain away.
#
# Both layers can be derived from the SAME underlying ordered 1-D
# Sequence: .gaps().sliding_window(w) -> Vec4Space feeds the occupancy
# layer (via depth_curve on the raw Vec4Space.data), while
# .unfold(...).pair_correlation() feeds the relational layer directly.
# See from_sequence() below for this common entry point.
# ============================================================

@dataclass
class TwoLayerDiagnostic:
    """PL-9: joint occupancy + relational fingerprint for one system.

    `clarity`   : PL-8 ClarityResult (occupancy layer, depth-indexed z-curve)
    `pair_corr` : v1.1 PairCorr (relational layer, true R2(s)), optional --
                  pass None if only the occupancy layer was computed.
    """
    clarity: ClarityResult
    pair_corr: Optional[PairCorr] = None
    label: str = ""

    @classmethod
    def from_sequence(cls, seq: "Sequence", *,
                       label: str = "",
                       window_width: int = 4,
                       unfold_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                       unfold_empirical: bool = False,
                       max_depth: int = 6, min_points: int = 12,
                       norm_method: str = 'minmax',
                       null_by_depth: Optional[Dict[int, List[float]]] = None,
                       n_null_trials: int = 80,
                       claim_mode: ClaimMode = ClaimMode.STATISTICAL,
                       s_max: float = 3.0, n_bins: int = 30) -> "TwoLayerDiagnostic":
        """
        Common entry point: build BOTH layers from one ordered Sequence.

          occupancy layer  <- seq.gaps().sliding_window(window_width) -> Vec4Space
                              -> depth_curve() on the raw (N,4) array
          relational layer <- seq.unfold(unfold_fn) or .unfold_empirical()
                              -> .pair_correlation()

        Pass `unfold_fn` (e.g. Riemann-von Mangoldt N_bar for zeta zeros)
        when a closed-form counting function is known; otherwise set
        `unfold_empirical=True` for the KDE-based ensemble-agnostic
        unfolding (e.g. for random-matrix eigenvalues).
        """
        vec4 = seq.gaps().sliding_window(window_width)
        clarity = depth_curve(vec4.data, null_by_depth=null_by_depth,
                               max_depth=max_depth, min_points=min_points,
                               norm_method=norm_method,
                               n_null_trials=n_null_trials, claim_mode=claim_mode)

        pair_corr = None
        try:
            if unfold_fn is not None:
                unfolded = seq.unfold(unfold_fn)
            elif unfold_empirical:
                unfolded = seq.unfold_empirical()
            else:
                unfolded = None
            if unfolded is not None:
                pair_corr = unfolded.pair_correlation(s_max=s_max, n_bins=n_bins)
        except (ValueError, Exception):
            pair_corr = None  # relational layer optional; occupancy still valid

        return cls(clarity=clarity, pair_corr=pair_corr, label=label)

    @property
    def relational_regime(self) -> Optional[str]:
        """Coarse read of the relational layer. Uses BOTH R2_at_min_s
        (small-s suppression) AND the RMSE against the GUE sine-kernel
        theory curve -- not R2_at_min_s alone.

        HONESTY NOTE (2026-07-01, real-data field test): the first cut
        of this property used only R2_at_min_s < 0.15 to call
        "repulsion". Running it on real primes (N=3000) showed
        R2_at_min_s=0.000 (looks like textbook GUE repulsion) but the
        full curve oscillated wildly (0.00, 1.44, 0.00, 1.41, 0.00,
        2.44...) with RMSE=0.560 against GUE theory (vs 0.086-0.093 for
        real zeta zeros / real GUE eigenvalues on the same pipeline).
        That is a DISCRETENESS/BINNING ARTIFACT (primes are integers
        with minimum gap 1, so near-zero small-s counts are close to
        guaranteed for ANY strictly increasing integer sequence, not
        evidence of genuine long-range level repulsion). Now requires
        BOTH conditions before calling true GUE-like repulsion.
        """
        if self.pair_corr is None:
            return None
        stats = self.pair_corr.compare_to_poisson()
        gue_fit = self.pair_corr.compare_to_gue_theory()
        r0, rmse = stats['R2_at_min_s'], gue_fit['rmse_vs_gue_theory']
        if r0 > 0.7:
            return "no_repulsion"
        if r0 < 0.15:
            return "repulsion_gue_like" if rmse < 0.2 else \
                   "repulsion_non_gue (small-s suppression without GUE curve shape -- check for discreteness/binning artifact)"
        return "intermediate"

    @property
    def agreement(self) -> str:
        """Cross-check between the two independent layers. This is a
        DESCRIPTIVE label, not a citability rule -- always read alongside
        .clarity.citable / corroborate() before treating either layer's
        result as a finding (PL-5)."""
        occ, rel = self.clarity.fingerprint, self.relational_regime
        if rel is None:
            return "relational layer not available"
        persistent_like = occ in (FingerprintType.PERSISTENT,)
        flat_like = occ in (FingerprintType.FLAT,)
        gue_repulsion = rel == "repulsion_gue_like"
        no_repulsion = rel == "no_repulsion"
        if persistent_like and gue_repulsion:
            return "CONVERGENT: persistent occupancy + true GUE-like level repulsion"
        if flat_like and no_repulsion:
            return "CONVERGENT: no structure in either layer (true negative)"
        if persistent_like and no_repulsion:
            return "DIVERGENT: occupancy structure without pairwise repulsion"
        if flat_like and gue_repulsion:
            return "DIVERGENT: GUE-like repulsion without persistent occupancy signature"
        if rel.startswith("repulsion_non_gue"):
            return f"CAUTION: small-s suppression but NOT GUE-shaped (occupancy={occ.value}) -- check for discreteness/binning artifact before citing"
        return f"MIXED: occupancy={occ.value}, relational={rel} (inspect both curves)"

    def summary(self) -> str:
        lines = [f"TwoLayerDiagnostic (PL-9, v1.2){f' -- {self.label}' if self.label else ''}",
                 "  [Occupancy layer -- PL-8 ClarityResult]"]
        lines.append("  " + self.clarity.summary().replace("\n", "\n  "))
        if self.pair_corr is not None:
            stats = self.pair_corr.compare_to_poisson()
            lines.append("  [Relational layer -- true R2(s), v1.1]")
            lines.append(
                f"    R2_at_min_s={stats['R2_at_min_s']:.3f}  "
                f"s_min={stats['s_min']:.3f}  "
                f"mean|R2-1|={stats['mean_abs_deviation_from_1']:.3f}  "
                f"regime={self.relational_regime}")
            lines.append(f"  [Agreement] {self.agreement}")
        else:
            lines.append("  [Relational layer] not computed "
                          "(pass unfold_fn or unfold_empirical=True to enable)")
        return "\n".join(lines)


# ============================================================
# PL-13 (v1.2, 2026-07-01 evening): Orientation / circulation layer
# via the wedge product (bivector) -- the antisymmetric complement to
# PL-1's occupancy layer (symmetric, permutation-invariant cosD) and
# PL-9's relational layer (order-sensitive spacing statistics, but
# still built from scalar/magnitude comparisons).
#
# MOTIVATION (2026-07-01, woman_behaviour.c3d session): every WCM
# statistic through PL-12 is built from a SYMMETRIC bilinear form --
# cosD is (normalized) a.b, PairCorr's R2(s) is built from spacing
# MAGNITUDES. None of it can distinguish "circulating clockwise" from
# "circulating counterclockwise" or from "not circulating at all" --
# that information lives in the ANTISYMMETRIC part of a.b, i.e. the
# wedge product a^b (a bivector, Lambda^2 R^4 has dimension
# C(4,2)=6 -- one signed area per coordinate-plane pair). This is
# exactly the geometric-algebra identity ab = a.b + a^b splitting any
# vector product into its symmetric (PL-1/PL-9) and antisymmetric
# (PL-13) parts.
#
# HONESTY NOTE: the first null design tried here (per-row
# NullModel.shuffle()) was WRONG -- see block_shuffle()'s docstring
# above for the full story. All circulation significance testing MUST
# use NullModel.block_shuffle(), never .shuffle(), or the result
# conflates "is this trajectory smooth" with "does this trajectory
# circulate", collapsing all discriminative power.
# ============================================================

_BIVECTOR_PLANES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
_BIVECTOR_LABELS = ['e01', 'e02', 'e03', 'e12', 'e13', 'e23']


def bivector_components(traj: np.ndarray) -> Dict[str, float]:
    """PL-13: total signed area swept by an ORDERED (T, 4) trajectory
    in each of the 6 principal coordinate planes of R^4, via the
    discrete Green's-theorem / shoelace formula:

        A_ij = 0.5 * sum_t ( x_i[t]*x_j[t+1] - x_j[t]*x_i[t+1] )

    This is the (i,j) component of the trajectory's total bivector
    (wedge-product) accumulation -- the R^4 generalization of angular
    momentum L = r x p, restricted to axis-aligned planes. Antisymmetric
    under axis swap (A_ij = -A_ji, hence only i<j stored) and under
    time-reversal (traversing the same path backwards flips every
    sign) -- this is the key structural difference from cosD, which is
    invariant under BOTH permutation (PL-1) and time-reversal."""
    traj = np.asarray(traj, dtype=float)
    if traj.ndim != 2 or traj.shape[1] != 4:
        raise ValueError(f"bivector_components requires a (T,4) trajectory, got {traj.shape}")
    if len(traj) < 2:
        return {lab: 0.0 for lab in _BIVECTOR_LABELS}
    x0, x1 = traj[:-1], traj[1:]
    out = {}
    for (i, j), lab in zip(_BIVECTOR_PLANES, _BIVECTOR_LABELS):
        out[lab] = float(0.5 * np.sum(x0[:, i] * x1[:, j] - x0[:, j] * x1[:, i]))
    return out


def bivector_norm(areas: Dict[str, float]) -> float:
    """Frobenius norm over the 6 signed-area components -- the total
    magnitude of the trajectory's circulation, independent of WHICH
    plane(s) it lives in."""
    return float(np.sqrt(sum(v * v for v in areas.values())))


def _cos_between_area_dicts(a: Dict[str, float], b: Dict[str, float]) -> float:
    dot = sum(a[k] * b[k] for k in a)
    na = np.sqrt(sum(v * v for v in a.values()))
    nb = np.sqrt(sum(v * v for v in b.values()))
    denom = na * nb
    return float(dot / denom) if denom > 1e-12 else float('nan')


class CirculationType(Enum):
    """PL-13's fingerprint-equivalent classification.

    HONESTY NOTE v2 (2026-07-01 night, multi-seed reproducibility
    check): the v1 note below (raw half_consistency > 0.5 as a fixed
    threshold) was itself found to be UNRELIABLE -- a 15-seed check on
    synthetic random-walk data (no genuine circulation by
    construction) showed half_consistency values ranging from -0.83 to
    +0.67 by chance alone (std~0.3-0.46), meaning a single observed
    value like +0.77 (this session's catwalk finding) is NOT
    automatically evidence of sustained circulation without checking
    it against a null built FOR THAT SPECIFIC trajectory. Classification
    now uses hc_z / hc_p_value (half_consistency's own two-sided
    significance vs. its block-shuffle null, reusing the same null
    draws already computed for `z`) as the primary criterion.

    HONESTY NOTE v1 (2026-07-01, immediately after first integration,
    now superseded by v2 above but kept for the historical record):
    z (vs. block-shuffle null on total_norm) turned out NOT to have a
    consistent sign convention -- see circulation_scan()'s note on
    boundary-seam artifacts. That is why hc_z (not z) is used here."""
    SUSTAINED = "sustained"      # hc_z > 0 AND hc_p_value < 0.05 (more consistent than null)
    INCONSISTENT = "inconsistent"  # hc_z < 0 AND hc_p_value < 0.05 (less consistent than null)
    AMBIGUOUS = "ambiguous"      # hc_p_value >= 0.05 (not distinguishable from this trajectory's own noise floor)
    UNKNOWN   = "unknown"        # insufficient data (e.g. hc_null_std ~ 0)


@dataclass
class CirculationResult:
    """PL-13: circulation/orientation diagnostic for one ordered (T,4)
    trajectory. Structurally independent of ClarityResult (PL-8,
    occupancy) and PairCorr (PL-9, relational spacing) -- see the
    module-level PL-13 note for why (symmetric vs. antisymmetric
    bilinear form). `.citable` follows the same PL-5 rule as
    ClarityResult: STATISTICAL mode requires z-significance AND
    sufficient N; SCREENING mode requires .corroborate(...).
    """
    areas: Dict[str, float]
    total_norm: float
    null_mean: float
    null_std: float
    z: Optional[float]
    p_value: Optional[float]
    half1_areas: Dict[str, float]
    half2_areas: Dict[str, float]
    half_consistency: float
    hc_null_mean: Optional[float]
    hc_null_std: Optional[float]
    hc_z: Optional[float]
    hc_p_value: Optional[float]
    block_size: int
    n_points: int
    n_null_trials: int
    claim_mode: ClaimMode = ClaimMode.SCREENING
    corroborations: List[Corroboration] = field(default_factory=list)

    def corroborate(self, description: str,
                     source: Optional[str] = None) -> "CirculationResult":
        self.corroborations.append(Corroboration(description, source))
        return self

    @property
    def significant(self) -> bool:
        return self.p_value is not None and self.p_value < 0.05

    @property
    def hc_significant(self) -> bool:
        """PL-13 (v1.2 update, 2026-07-01 night): is half_consistency
        itself significantly different from its OWN block-shuffle null
        (reusing the same null draws already generated for `z` above,
        at no extra computational cost)? This directly answers the
        2026-07-01 multi-seed reproducibility check: a single
        realization's half_consistency alone (e.g. 0.77 for catwalk,
        -0.67 for waiting) is NOT interpretable without knowing its
        natural noise floor -- a 15-seed check on synthetic random-walk
        data found half_consistency has std~0.3-0.46 regardless of how
        the comparison axis was constructed (deterministic time, white
        noise, or another random walk all gave statistically
        indistinguishable distributions, paired-t p>0.19 throughout).
        Any single-realization circulation_type classification is
        UNRELIABLE until checked against this per-trajectory null."""
        return self.hc_p_value is not None and self.hc_p_value < 0.05

    @property
    def circulation_type(self) -> CirculationType:
        if self.hc_null_std is None or self.hc_null_std < 1e-9 or \
           self.hc_p_value is None or np.isnan(self.half_consistency):
            return CirculationType.UNKNOWN
        if self.hc_p_value >= 0.05:
            return CirculationType.AMBIGUOUS
        if self.hc_z is not None and self.hc_z > 0:
            return CirculationType.SUSTAINED
        return CirculationType.INCONSISTENT

    @property
    def citable(self) -> bool:
        if self.claim_mode == ClaimMode.SCREENING:
            return len(self.corroborations) > 0
        return self.significant and self.n_points >= MIN_N_FOR_RELIABLE_24CELL

    @property
    def dominant_plane(self) -> Tuple[str, float]:
        """The single (i,j) plane carrying the most swept area."""
        lab, val = max(self.areas.items(), key=lambda kv: abs(kv[1]))
        return lab, val

    def summary(self) -> str:
        dom_lab, dom_val = self.dominant_plane
        hc_z_s = f"{self.hc_z:+.2f}" if self.hc_z is not None else "n/a"
        hc_p_s = f"{self.hc_p_value:.3f}" if self.hc_p_value is not None else "n/a"
        lines = [
            f"CirculationResult (PL-13)  type={self.circulation_type.value}  "
            f"mode={self.claim_mode.value}  citable={self.citable}",
            f"  total|A|={self.total_norm:.2f}  block_null_mean={self.null_mean:.2f} "
            f"+/-{self.null_std:.2f}  z={self.z:+.2f}" if self.z is not None else
            f"  total|A|={self.total_norm:.2f}  z=n/a",
            f"  half_consistency(cos)={self.half_consistency:+.2f}  "
            f"[vs OWN block-null: mean={self.hc_null_mean:+.2f} "
            f"+/-{self.hc_null_std:.2f}  hc_z={hc_z_s}  hc_p={hc_p_s}]"
            if self.hc_null_std is not None else
            f"  half_consistency(cos)={self.half_consistency:+.2f}  [own-null: n/a]",
            f"  dominant_plane={dom_lab}({dom_val:+.2f})  "
            f"block_size={self.block_size}  N={self.n_points}  "
            f"n_null_trials={self.n_null_trials}",
            "  " + "  ".join(f"{k}:{v:+.1f}" for k, v in self.areas.items()),
        ]
        if not self.corroborations and self.claim_mode == ClaimMode.SCREENING:
            lines.append("  [PENDING corroboration]")
        for c in self.corroborations:
            src = f" ({c.source})" if c.source else ""
            lines.append(f"  corroboration: {c.description}{src}")
        return "\n".join(lines)


def circulation_scan(traj: np.ndarray, block_size: Optional[int] = None,
                      n_null_trials: int = 200, seed: int = 93000,
                      normalize: bool = True,
                      claim_mode: ClaimMode = ClaimMode.SCREENING
                      ) -> CirculationResult:
    """PL-13 entry point. `traj` must be an ORDERED (T, 4) array (e.g.
    PCA-synergy coordinates of a motion-capture recording, or any other
    genuinely time-ordered 4D embedding -- unlike ShapeSpace/CosDResult,
    row order matters here and must NOT be shuffled before calling this).

    `block_size`: null block length for NullModel.block_shuffle(). If
    None, defaults to max(5, T // 60) (~60 blocks) -- an UNTUNED
    heuristic, carried over as-is from the 2026-07-01 pilot; it has NOT
    been validated against different sampling rates or recording
    lengths and should be treated as a starting point, not a
    recommendation, for domains outside this session's mocap data.

    `normalize`: per-axis z-score the trajectory first (std=1 per
    axis) so bivector areas are comparable in scale across different
    physical units -- matches the pilot's protocol.
    """
    traj = np.asarray(traj, dtype=float)
    if traj.ndim != 2 or traj.shape[1] != 4:
        raise ValueError(f"circulation_scan requires a (T,4) trajectory, got {traj.shape}")
    T = len(traj)
    if block_size is None:
        block_size = max(5, T // 60)

    work = traj.copy()
    if normalize:
        std = work.std(axis=0, keepdims=True)
        work = work / np.where(std > 1e-9, std, 1.0)

    areas = bivector_components(work)
    total_norm = bivector_norm(areas)

    mid = T // 2
    half1_areas = bivector_components(work[:mid])
    half2_areas = bivector_components(work[mid:])
    half_consistency = _cos_between_area_dicts(half1_areas, half2_areas)

    space = Vec4Space({f'a{i}': work[:, i] for i in range(4)}, warn=False)
    null_model = NullModel.block_shuffle(block_size, seed=seed)
    null_norms = np.empty(n_null_trials)
    null_hcs = np.empty(n_null_trials)
    for k in range(n_null_trials):
        shuffled = null_model.generate(space)
        null_norms[k] = bivector_norm(bivector_components(shuffled))
        # PL-13 v1.2 update (2026-07-01 night, multi-seed reproducibility
        # check): also compute half_consistency of EACH null draw, at no
        # extra cost -- this gives a per-trajectory null distribution for
        # half_consistency itself, fixing the finding that a single raw
        # half_consistency value (e.g. +0.77) is not interpretable without
        # knowing its own noise floor (15-seed check on synthetic random
        # walks: std~0.3-0.46 regardless of comparison-axis construction).
        s_mid = len(shuffled) // 2
        h1 = bivector_components(shuffled[:s_mid])
        h2 = bivector_components(shuffled[s_mid:])
        null_hcs[k] = _cos_between_area_dicts(h1, h2)
    null_mean, null_std = float(null_norms.mean()), float(null_norms.std())
    z = (total_norm - null_mean) / null_std if null_std > 1e-9 else None

    null_hcs = null_hcs[~np.isnan(null_hcs)]
    if len(null_hcs) >= 5:
        hc_null_mean, hc_null_std = float(null_hcs.mean()), float(null_hcs.std())
        hc_z = ((half_consistency - hc_null_mean) / hc_null_std
                if hc_null_std > 1e-9 and not np.isnan(half_consistency) else None)
        if hc_z is not None:
            hc_p_low = float(np.mean(null_hcs <= half_consistency))
            hc_p_high = float(np.mean(null_hcs >= half_consistency))
            hc_p_value = float(min(1.0, 2 * min(hc_p_low, hc_p_high)))
        else:
            hc_p_value = None
    else:
        hc_null_mean, hc_null_std, hc_z, hc_p_value = None, None, None, None

    # HONESTY NOTE (found via synthetic pure-rotation vs random-walk
    # sanity check, immediately after first integrating this into
    # wcm_pl.py): an EARLIER version of this function used a ONE-SIDED
    # p-value assuming "genuinely LOW total_norm is the significant
    # direction", generalizing from the mocap pilot where block_shuffle
    # consistently inflated the null (boundary-seam artifacts at the
    # newly-created block junctions add spurious area, biasing
    # null_mean upward). That assumption does NOT hold in general --
    # a synthetic pure-rotation trajectory showed z=+3.76 (null_mean
    # BELOW the real value), the opposite sign. The seam-artifact bias
    # direction depends on the trajectory's own smoothness scale
    # relative to block_size in a way not yet characterized. Now uses
    # the standard TWO-SIDED permutation p-value; treat z's SIGN as
    # informative but not yet fully trustworthy on its own -- use
    # hc_z/hc_p_value (above) as the primary, properly null-calibrated
    # signal for circulation_type classification.
    if null_std > 1e-9:
        p_low = float(np.mean(null_norms <= total_norm))
        p_high = float(np.mean(null_norms >= total_norm))
        p_value = float(min(1.0, 2 * min(p_low, p_high)))
    else:
        p_value = None

    return CirculationResult(
        areas=areas, total_norm=total_norm, null_mean=null_mean, null_std=null_std,
        z=z, p_value=p_value, half1_areas=half1_areas, half2_areas=half2_areas,
        half_consistency=half_consistency,
        hc_null_mean=hc_null_mean, hc_null_std=hc_null_std, hc_z=hc_z, hc_p_value=hc_p_value,
        block_size=block_size, n_points=T,
        n_null_trials=n_null_trials, claim_mode=claim_mode)


# ---------------------------------------------------------------------------
# PL-21: connection_audit -- cross-domain "coincidence" classifier
# ---------------------------------------------------------------------------

class ConnectionCriterion(Enum):
    """The four evidence axes a claimed cross-domain numerical match must
    be checked against before it is allowed to graduate from "we noticed
    two numbers are close" to "this is a real structural connection".
    Established 2026-07-11 (PL-21 candidate) as a generalization of
    same_sign_vertex_risk()'s (PL-20) spirit -- there, the target was
    ONE sensor's own geometry resonating with a normalization artifact;
    here, the target is a BRIDGE PAPER'S claim that two DIFFERENT
    domains' numbers resonate with each other."""
    # (a) can the match be derived from a shared governing equation,
    #     symmetry group, or conservation law -- not just observed?
    DERIVABILITY = "derivability"
    # (b) does the match survive when free parameters on either side are
    #     varied (e.g. across solar cycles 22-25, across seeds, across
    #     start_index) -- or does it only hold at the one setting where
    #     it was first noticed?
    ROBUSTNESS = "robustness"
    # (c) has the match been reproduced via a genuinely INDEPENDENT
    #     measurement/derivation pathway, not just recomputed the same
    #     way twice?
    INDEPENDENT_REPLICATION = "independent_replication"
    # (d) does treating the connection as real generate a NEW testable
    #     prediction (that was not simply reverse-engineered to fit
    #     the numbers already in hand)?
    NOVEL_PREDICTION = "novel_prediction"


@dataclass
class CriterionAssessment:
    criterion: ConnectionCriterion
    met: bool
    detail: str
    refuted: bool = False
    """PL-24 (v1.9, 2026-07-14). True when this assessment represents
    ACTIVE counter-evidence obtained by actually running an independent
    test -- not merely the absence of supporting evidence. `met` stays
    False in this case (the criterion was not satisfied), but `refuted`
    records that the reason it wasn't satisfied is a positive finding
    against the claim, distinguishable from "nobody has checked yet".
    Origin: the 2026-07-14 handover's reduced-scale Grokking replication
    (n=3 seeds) found full modular-arithmetic capability (val_acc=1.0)
    sustained for >=1500 epochs while cosD stayed at 0.02-0.14 the
    entire run -- i.e. LLM-23's cosD_birth-necessary-condition claim
    was not just untested, it was directly contradicted by new data.
    connection_audit()'s pre-PL-24 verdicts (STRUCTURAL/NUMERICAL/
    UNDETERMINED) collapsed this case to the same NUMERICAL bucket as
    a claim nobody had ever bothered to check -- a real information
    loss, since "no one looked" (open todo item) and "we looked and it
    was false" (closed negative result) call for different downstream
    handling in a Bridge Paper or Corrigendum."""


@dataclass
class ConnectionClaim:
    """A single claimed cross-domain numerical coincidence, as it would
    appear (or already appears) in a Bridge Paper -- e.g. 'Bridge Paper
    X's cosD_birth=0.4249 shows up in three unrelated systems' or
    'Bridge Paper S's collapse-time occupancy (1.67%) matches the
    antipodal-vertex-pair overcupancy ratio (1.6x) found in the E8
    same-sign-vertex investigation'.

    quantity_a/quantity_b are the two numbers actually being compared;
    quantity_label is a short human-readable name for what they measure
    (only meaningful if a and b are measuring the SAME thing in the
    same units -- if they are not even the same kind of quantity, that
    fact alone is worth recording via relative_discrepancy()==inf or a
    note in an assessment's `detail`, since comparing incommensurate
    quantities is itself evidence against DERIVABILITY)."""
    name: str
    domain_a: str
    domain_b: str
    quantity_a: float
    quantity_b: float
    quantity_label: str = ""
    assessments: List[CriterionAssessment] = field(default_factory=list)

    def relative_discrepancy(self) -> float:
        """|a-b| / |a|, as a fraction. Purely descriptive -- a SMALL
        discrepancy is necessary but nowhere near sufficient for
        STRUCTURAL status (see connection_audit()'s default posture:
        closeness alone, with zero criteria assessed, is classified
        NUMERICAL, not STRUCTURAL)."""
        if self.quantity_a == 0:
            return float('inf') if self.quantity_b != 0 else 0.0
        return abs(self.quantity_a - self.quantity_b) / abs(self.quantity_a)

    def assess(self, criterion: ConnectionCriterion, met: bool,
               detail: str, refuted: bool = False) -> "ConnectionClaim":
        """Record one criterion's outcome. Returns self so assessments
        can be chained: claim.assess(...).assess(...).assess(...).
        PL-24: pass refuted=True when `met=False` because an actual
        independent test was run and its result contradicts the claim
        (not merely because no test has been run yet)."""
        self.assessments.append(CriterionAssessment(criterion, met, detail, refuted))
        return self

    def n_criteria_met(self) -> int:
        return sum(1 for a in self.assessments if a.met)

    def n_criteria_refuted(self) -> int:
        """PL-24 (v1.9, 2026-07-14): count of assessments carrying
        active counter-evidence, as opposed to simple non-support."""
        return sum(1 for a in self.assessments if a.refuted)


class ConnectionVerdict(Enum):
    STRUCTURAL = "STRUCTURAL"
    NUMERICAL = "NUMERICAL"
    UNDETERMINED = "UNDETERMINED"
    REFUTED = "REFUTED"
    """PL-24 (v1.9, 2026-07-14): reserved for claims that were actually
    tested against independent data and contradicted by it -- a closed
    negative result, distinct from NUMERICAL's "nobody has ever bothered
    to check this" default posture. See CriterionAssessment.refuted."""


@dataclass
class ConnectionAuditResult:
    claim: ConnectionClaim
    verdict: ConnectionVerdict
    n_criteria_met: int
    n_criteria_total: int
    reason: str

    def summary(self) -> str:
        c = self.claim
        lines = [
            f"ConnectionClaim: {c.name}",
            f"  {c.domain_a}  <->  {c.domain_b}",
            f"  {c.quantity_label or 'value'}: {c.quantity_a:g} vs {c.quantity_b:g} "
            f"(relative discrepancy {c.relative_discrepancy() * 100:.2f}%)",
        ]
        for a in c.assessments:
            mark = "PASS" if a.met else "fail"
            lines.append(f"  [{mark}] {a.criterion.value}: {a.detail}")
        lines.append(f"  => VERDICT: {self.verdict.value} "
                      f"({self.n_criteria_met}/{self.n_criteria_total} criteria met) "
                      f"-- {self.reason}")
        return "\n".join(lines)


def connection_audit(claim: ConnectionClaim, structural_min: int = 4,
                      numerical_max: int = 0) -> ConnectionAuditResult:
    """PL-21 (v1.6, 2026-07-12), extended by PL-24 (v1.9, 2026-07-14).
    Classifies a ConnectionClaim as REFUTED / STRUCTURAL / NUMERICAL /
    UNDETERMINED based on how many of the four ConnectionCriterion axes
    were actually assessed, met, and -- as of PL-24 -- whether any
    assessment carries active counter-evidence (refuted=True).

    Origin (2026-07-11 handover, PL-21 candidate section): triggered by
    a direct question -- "is SQ-2's collapse-time occupancy (1.67%,
    Bridge Paper S) related to today's antipodal-vertex-pair overcupancy
    ratio (1.6x, E8 same-sign-vertex investigation)?" -- which on
    inspection turned out to be comparing two numbers from entirely
    different dimensions and generating mechanisms (a periodic
    time-domain occupancy fraction vs. a static catalog's vertex-pair
    count ratio) with no shared derivation, no parameter-robustness
    check, and no independent replication path. That case is what fixed
    this function's DEFAULT posture: with zero criteria assessed, a bare
    numeric match is NUMERICAL, never STRUCTURAL and never a neutral
    UNDETERMINED -- silence is not evidence, and the credible default
    for an unexamined coincidence is "no connection until shown
    otherwise," matching same_sign_vertex_risk()'s (PL-20) principle of
    defaulting to the worse-case interpretation until a check clears it.

    PL-24 origin (2026-07-14 handover): a reduced-scale, 3-seed
    independent replication of LLM-23's "cosD_birth crossing = necessary
    condition for capability" claim found full modular-arithmetic
    capability (val_acc=1.0, sustained >=1500 epochs) in all 3 seeds
    while cosD stayed at 0.02-0.14 throughout -- never approaching
    cosD_birth=0.4249. Under the PL-21 scheme this claim landed in the
    same NUMERICAL(0/4) bucket as LLM-9/10/22's claims, which were never
    independently tested at all. That is a real information loss: "no
    one has checked yet" (an open todo item, cheap to leave for later)
    and "we checked and it is false" (a closed negative result, citable
    as a finding in its own right per this file's honest-null discipline)
    demand different downstream handling in a Bridge Paper or
    Corrigendum. PL-24 therefore adds a REFUTED verdict, checked BEFORE
    the STRUCTURAL/NUMERICAL/UNDETERMINED logic: if ANY assessment on
    the claim carries refuted=True (see CriterionAssessment), the claim
    is REFUTED regardless of how many other criteria were nominally
    met -- active counter-evidence against a claim outweighs any
    theoretical support that happens to coexist with it, since a claim
    that predicts X but is empirically shown to produce not-X is false
    regardless of how well-derived X seemed beforehand.

    Default thresholds (deliberately strict, matching the 2026-07-11
    handover's "STRUCTURAL認定には(a)(b)(c)(d)が必要" note): STRUCTURAL
    requires ALL FOUR criteria met (structural_min=4); NUMERICAL is
    reserved for connections with ZERO criteria met (numerical_max=0).
    Anything in between (1-3 criteria met) is UNDETERMINED -- this is
    the honest middle ground for a connection that has SOME supporting
    evidence but not enough to cite as an established finding; it is a
    todo-list item, not a null result and not a discovery. Both
    thresholds are overridable per-call for claims where a lower bar is
    explicitly justified (e.g. exploratory ClaimMode.SCREENING-style
    review), but the module default stays strict on purpose -- it is
    much cheaper to under-claim a real connection for one more session
    than to let a numerology artifact into a Bridge Paper's Findings
    list, per this file's running theme (PL-16's honest-null discipline,
    PL-20's same-sign-vertex audit) that Claude/WCM-PL's credibility
    rests on actively hunting for reasons a result is NOT real before
    reporting that it is."""
    n_total = len(claim.assessments)
    n_met = claim.n_criteria_met()
    n_refuted = claim.n_criteria_refuted()
    if n_refuted > 0:
        return ConnectionAuditResult(
            claim=claim, verdict=ConnectionVerdict.REFUTED,
            n_criteria_met=n_met, n_criteria_total=n_total,
            reason=f"{n_refuted}/{n_total} assessment(s) carry active "
                   f"counter-evidence from an independent test -- this is a "
                   f"CLOSED negative result (the claim was checked and found "
                   f"false), not an open/unexamined item; cite it as a "
                   f"negative finding, do not merely omit it")
    if n_total == 0:
        return ConnectionAuditResult(
            claim=claim, verdict=ConnectionVerdict.NUMERICAL,
            n_criteria_met=0, n_criteria_total=0,
            reason="no criteria were ever assessed -- an unexamined numeric "
                   "match defaults to NUMERICAL (probable coincidence), not "
                   "STRUCTURAL and not a neutral UNDETERMINED; call "
                   ".assess(...) for at least one ConnectionCriterion before "
                   "citing this connection anywhere")
    if n_met >= structural_min:
        verdict = ConnectionVerdict.STRUCTURAL
        reason = (f"{n_met}/{n_total} criteria met (>= structural_min="
                  f"{structural_min}) -- treat as a genuine mechanistic "
                  f"connection, citable in a Bridge Paper's Findings")
    elif n_met <= numerical_max:
        verdict = ConnectionVerdict.NUMERICAL
        reason = (f"only {n_met}/{n_total} criteria met (<= numerical_max="
                  f"{numerical_max}) -- classify as numerology; do not cite "
                  f"as a finding even if the raw numbers are close")
    else:
        verdict = ConnectionVerdict.UNDETERMINED
        reason = (f"{n_met}/{n_total} criteria met -- some support but not "
                  f"enough to call either way yet; flag as an open item, "
                  f"not a result")
    return ConnectionAuditResult(claim=claim, verdict=verdict,
                                  n_criteria_met=n_met, n_criteria_total=n_total,
                                  reason=reason)


def connection_audit_report(results: List[ConnectionAuditResult]) -> str:
    """Batch report across several ConnectionAuditResults, for a
    retrospective sweep of a Bridge Paper's (or the whole corpus's)
    claimed cross-domain coincidences -- the 2026-07-11 handover's
    suggested next step ('Bridge Paper X等の過去の「一致」の数々...を
    この基準で遡及的に再点検すること')."""
    counts = {v: 0 for v in ConnectionVerdict}
    lines = ["=" * 78, "  PL-21 connection_audit report", "=" * 78]
    for r in results:
        counts[r.verdict] += 1
        lines.append("")
        lines.append(r.summary())
    lines.append("")
    lines.append("-" * 78)
    lines.append(f"  totals: STRUCTURAL={counts[ConnectionVerdict.STRUCTURAL]}  "
                 f"UNDETERMINED={counts[ConnectionVerdict.UNDETERMINED]}  "
                 f"NUMERICAL={counts[ConnectionVerdict.NUMERICAL]}  "
                 f"REFUTED={counts[ConnectionVerdict.REFUTED]}  "
                 f"(of {len(results)} claims audited)")
    lines.append("=" * 78)
    return "\n".join(lines)


def _demo():
    print("=" * 78)
    print("  WCM-PL v1.0 self-test: replaying today's two experiments")
    print("=" * 78)

    # --- Demo 1: primes, with the DOF guard now catching the trap live ---
    print("\n--- Demo 1: prime embedding (DOF guard should fire) ---")

    def sieve_first_n(n):
        limit = max(20, int(n * (np.log(n + 2) + 2))) if n > 5 else 20
        while True:
            is_p = np.ones(limit + 1, dtype=bool)
            is_p[:2] = False
            for i in range(2, int(limit ** 0.5) + 1):
                if is_p[i]:
                    is_p[i * i::i] = False
            primes = np.nonzero(is_p)[0]
            if len(primes) >= n:
                return primes[:n]
            limit *= 2

    N = 1000
    primes = sieve_first_n(N)
    cols = {
        'mod6': primes % 6,
        'mod24': primes % 24,
        'mod4': primes % 4,
        'logp': np.log(primes.astype(float)),
    }
    domain_hints = {'mod6': {1, 5}, 'mod4': {1, 3}}  # known for primes>3

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        space = Vec4Space(cols, domain_hints=domain_hints)
        for w in caught:
            print(f"  >> {w.message}")

    shape = ShapeSpace(space, norm='minmax')
    result = shape.cosD()
    print(f"\n  Raw cosD = {result.value:.4f}  verified = {result.verified}")
    print("  " + result.summary().replace("\n", "\n  "))

    # build coprime-to-6 domain-matched reference, same embedding
    def coprime6(n, start=5):
        out = []
        k = start
        while len(out) < n:
            if k % 6 in (1, 5):
                out.append(k)
            k += 1
        return np.array(out)

    ref = coprime6(N + 10)
    ref_pts = np.column_stack([ref % 6, ref % 24, ref % 4, np.log(ref.astype(float))])

    result.against(NullModel.shuffle()).against(NullModel.domain_matched(ref_pts))
    print("\n  After verification:")
    print("  " + result.summary().replace("\n", "\n  "))
    print("\n  => domain_matched delta is ~0: confirms PL-1's diagnosis that")
    print("     the high cosD was a coprime-to-6 artifact, not primality.")

    # --- Demo 2: relational layer type safety ---
    print("\n--- Demo 2: relational layer (Sequence -> GapVec -> Vec4Space) ---")
    t = np.array([14.13, 21.02, 25.01, 30.42, 32.94, 37.59, 40.92, 43.33,
                  48.01, 49.77, 52.97, 56.45, 59.35, 60.83, 65.11, 67.08,
                  69.55, 72.07, 75.70, 77.14])
    seq = Sequence(t)
    gaps = seq.unfolded_gaps(lambda tt: np.log(tt / (2 * np.pi)) / (2 * np.pi))
    print(f"  Sequence of {len(seq)} zero heights -> {len(gaps.gaps)} unfolded gaps")
    print(f"  mean unfolded gap = {gaps.gaps.mean():.4f} (theory -> 1 as n grows)")
    win_space = gaps.sliding_window(width=4)
    win_shape = ShapeSpace(win_space, norm='minmax')
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        win_result = win_shape.cosD()  # ClaimMode.STATISTICAL by default
        for w in caught2:
            print(f"  >> {w.message}")
    win_result.against(NullModel.shuffle())
    print("  " + win_result.summary().replace("\n", "\n  "))
    print("\n  => small shuffle delta (this tiny N=20 demo is noisier than the")
    print("     full N=500 study in wcm_riemann.py, where delta was ~0.001):")
    print("     same qualitative finding -- windowing mostly tracks the 1-D")
    print("     marginal gap distribution, not true GUE pair correlation.")
    print("  Note: the SampleSizeWarning above is CORRECT (N=16 << 100) -- this")
    print("  result is not citable as STATISTICAL regardless of the shuffle test.")

    # --- Demo 3: AnalogValue / collapse() / DigitalState consistency ---
    print("\n--- Demo 3: Analog/Digital hybrid layer (PL-6) ---")
    av = AnalogValue(shape.normalized_data, kind="vec4")   # same normalized prime data as Demo 1
    digital = av.collapse(verts=shape.verts)                # explicit collapse, all N points
    print(f"  Collapsed {len(digital.index)} AnalogValue points -> DigitalState "
          f"(ensemble={digital.is_ensemble})")
    readout = digital.ensemble_statistics()
    print(f"  ensemble_statistics() cosD = {readout.value[0]:.4f}  "
          f"hot_vertex = {readout.hot_vertex}")
    print(f"  ShapeSpace pipeline cosD   = {shape._cosD_value():.4f}  "
          f"hot_vertex = {shape.hot_vertex()[0]}  (should match exactly)")
    assert abs(readout.value[0] - shape._cosD_value()) < 1e-9, \
        "AnalogValue/DigitalState path must agree exactly with ShapeSpace"
    print("  => exact agreement confirms the two framings (bulk ShapeSpace vs.")
    print("     explicit per-point collapse + ensemble readout) are the same")
    print("     pipeline viewed at different levels of conceptual explicitness.")

    try:
        readout.collapse()
    except TypeError as e:
        print(f"\n  Attempting to .collapse() a scalar AnalogValue correctly raises:")
        print(f"    TypeError: {e}")

    # --- Demo 4: ClaimMode (PL-5) -- replaying AUDIT-1's small-N scenario ---
    print("\n--- Demo 4: ClaimMode (PL-5) -- closed-world vs. open-world ---")
    rng = np.random.default_rng(24)
    small_data = rng.uniform(0.0, 1.0, size=(14, 4))  # AUDIT-1 depth-2 scale: N=14
    small_cols = {f"a{i}": small_data[:, i] for i in range(4)}
    small_space = Vec4Space(small_cols, warn=False)
    small_shape = ShapeSpace(small_space, norm='minmax')

    print("  (a) Same small-N data, claimed as STATISTICAL (default):")
    with warnings.catch_warnings(record=True) as caught4:
        warnings.simplefilter("always")
        r_stat = small_shape.cosD()  # ClaimMode.STATISTICAL
        for w in caught4:
            print(f"      >> {w.message}")
    r_stat.against(NullModel.shuffle())
    print("      " + r_stat.summary().replace("\n", "\n      "))
    print(f"      .citable = {r_stat.citable}  "
          f"(False: verified-but-too-small-N is correctly NOT enough)")

    print("\n  (b) Same data + same cosD, reframed as SCREENING with corroboration:")
    r_screen = small_shape.cosD(claim_mode=ClaimMode.SCREENING)
    print("      (no SampleSizeWarning in SCREENING mode -- small N is expected)")
    r_screen.corroborate(
        "Example only: would normally cite an independently observed event "
        "(e.g. an actual aftershock sequence) or an already-published result.",
        source="(synthetic demo, no real corroboration attached)")
    print("      " + r_screen.summary().replace("\n", "\n      "))
    print(f"      .citable = {r_screen.citable}  "
          f"(True: corroboration recorded, even though N is identical to (a))")
    print("\n  => Same cosD value, same N, opposite citability -- because PL-5")
    print("     citability depends on the CLAIM being made, not the number alone.")

    # --- Demo 5: v1.1 true R2(s), validated on Poisson + GUE + real zeros ---
    print("\n--- Demo 5: TRUE two-point correlation R2(s) (v1.1) ---")
    rng5 = np.random.default_rng(24)

    # (a) Poisson synthetic: i.i.d. Exp(1) gaps -> already unfolded by construction
    pois_positions = np.cumsum(rng5.exponential(1.0, size=520))
    pc_pois = Sequence(pois_positions).pair_correlation(s_max=3.0, n_bins=15)
    cp = pc_pois.compare_to_poisson()
    print(f"  (a) Poisson synthetic (N={pc_pois.n_points}): "
          f"R2_at_min_s={cp['R2_at_min_s']:.3f} (expect ~1, no repulsion)")

    # (b) GUE random-matrix eigenvalues, empirically unfolded via KDE
    n_mat = 400
    A = rng5.normal(size=(n_mat, n_mat)) + 1j * rng5.normal(size=(n_mat, n_mat))
    H = (A + A.conj().T) / 2.0
    eigs = np.linalg.eigvalsh(H)
    unf_gue = Sequence(eigs).unfold_empirical(bandwidth_frac=0.06, edge_trim_frac=0.15)
    pc_gue = unf_gue.pair_correlation(s_max=3.0, n_bins=15)
    cg = pc_gue.compare_to_gue_theory()
    print(f"  (b) GUE random matrix (N={n_mat}, unfolded via KDE, "
          f"{pc_gue.n_points} pts after edge trim):")
    print(f"      R2_at_min_s={pc_gue.compare_to_poisson()['R2_at_min_s']:.3f} "
          f"(expect ~0, level repulsion)")
    print(f"      RMSE vs. GUE sine-kernel theory: {cg['rmse_vs_gue_theory']:.3f}")

    # (c) REAL Riemann zeta zeros, analytically unfolded via Riemann-von Mangoldt
    def Nbar(t):
        return (t / (2 * np.pi)) * np.log(t / (2 * np.pi)) - t / (2 * np.pi) + 7.0 / 8.0

    zero_heights = load_zero_heights_for_demo()
    unf_real = Sequence(zero_heights).unfold(Nbar)
    pc_real = unf_real.pair_correlation(s_max=3.0, n_bins=15)
    cr_p = pc_real.compare_to_poisson()
    cr_g = pc_real.compare_to_gue_theory()
    print(f"  (c) REAL zeta zeros (N={pc_real.n_points}, unfolded via "
          f"Riemann-von Mangoldt N_bar(t)):")
    print(f"      R2_at_min_s={cr_p['R2_at_min_s']:.3f} (Poisson predicts ~1, "
          f"GUE predicts ~0)")
    print(f"      RMSE vs. GUE sine-kernel theory: {cr_g['rmse_vs_gue_theory']:.3f}  "
          f"(vs. {cp['mean_abs_deviation_from_1']:.3f} mean |R2-1| for the "
          f"Poisson control)")
    print("\n  => Unlike this morning's sliding-window embedding (shuffle-invariant,")
    print("     no relational signal), the v1.1 true R2(s) clearly shows REAL zeta")
    print("     zeros repel at small s like GUE and UNLIKE Poisson -- the genuine")
    print("     Montgomery pair-correlation phenomenon, properly captured at last.")

    # --- Demo 6: PL-7 -- search_width, NullModel.stratified(), audit_search_statistic ---
    print("\n--- Demo 6: PL-7 -- search-width-aware testing & stratified nulls ---")
    rng6 = np.random.default_rng(24)

    # (a) search_width warning on .against()
    small_data6 = rng6.uniform(0.0, 1.0, size=(200, 4))
    cols6 = {f"a{i}": small_data6[:, i] for i in range(4)}
    space6 = Vec4Space(cols6, warn=False)
    shape6 = ShapeSpace(space6, norm='minmax')
    r6 = shape6.cosD()
    with warnings.catch_warnings(record=True) as caught6:
        warnings.simplefilter("always")
        r6.against(NullModel.shuffle(search_width=27))  # e.g. "best of 27 paths"
        for w in caught6:
            print(f"  (a) >> {w.message}")

    # (b) NullModel.stratified(): resample only within matched depth-strata
    def strata_by_depth_decile(space: Vec4Space) -> np.ndarray:
        dep_col = space.data[:, 2]  # axis index 2 ("a2" in this toy example)
        return np.digitize(dep_col, np.percentile(dep_col, np.arange(10, 100, 10)))

    strat_null = NullModel.stratified(strata_by_depth_decile)
    r6b = shape6.cosD()
    r6b.against(strat_null)
    print(f"  (b) stratified null (ToolB-style, depth-decile-matched): "
          f"{r6b.summary().splitlines()[-1]}")

    # (c) audit_search_statistic(): reproduce AUDIT-2's mechanics on a toy example
    print("\n  (c) audit_search_statistic() toy demo (mechanics of AUDIT-2):")

    def trial_pure_noise(search_width: int = 27) -> List[float]:
        # null trial: search_width independent N(0,1) draws (no structure)
        return list(rng6.normal(0, 1, size=search_width))

    # an "observed" value that IS just typical noise (should NOT be significant
    # once we correctly account for it being the best of 27 candidates)
    observed_unremarkable = float(np.percentile(rng6.normal(0, 1, size=27), 60))
    audit_a = audit_search_statistic(trial_pure_noise, observed_unremarkable,
                                      order_stat_rank=1, n_trials=300)
    print("      " + audit_a.summary().replace("\n", "\n      "))

    # an "observed" value that is GENUINELY extreme (e.g. real signal + noise)
    observed_genuine = float(np.max(rng6.normal(0, 1, size=27)) + 3.0)
    audit_b = audit_search_statistic(trial_pure_noise, observed_genuine,
                                      order_stat_rank=1, n_trials=300)
    print("      " + audit_b.summary().replace("\n", "\n      "))
    print("\n  => This is exactly AUDIT-2's mechanism (2026-06-30): the Kato-2012-")
    print("     matching path's lock_score=0.468 (rank 2/27) behaved like (a) above")
    print("     -- indistinguishable from a best-of-27 noise draw -- not like (b).")

    print("\n" + "=" * 78)
    print("  Self-test complete.")
    print("=" * 78)


def _demo_pl8():
    """PL-8 self-test: clarity index on WhiteNoise vs a structured attractor."""
    print("\n" + "=" * 78)
    print("  WCM-PL v1.1 self-test: PL-8 Clarity Index (Demo 7)")
    print("=" * 78)

    rng = np.random.default_rng(42)
    N = 20000
    MAX_D = 6
    NULL_TRIALS = 60

    # Build shared null once
    print("\n  Building depth-matched null distribution "
          f"(N={N:,}, {NULL_TRIALS} trials)...", end='', flush=True)
    null = build_clarity_null(N, max_depth=MAX_D, min_points=12,
                               norm_method='minmax',
                               n_trials=NULL_TRIALS, seed0=99000)
    print(" done")

    # Case A: WhiteNoise (FLAT fingerprint expected)
    noise_data = rng.uniform(0.0, 1.0, size=(N, 4))
    cr_noise = depth_curve(noise_data, null_by_depth=null,
                            max_depth=MAX_D, claim_mode=ClaimMode.STATISTICAL)
    print(f"\n  --- (A) WhiteNoise (expect FLAT, z≈0 everywhere) ---")
    print("  " + cr_noise.summary().replace("\n", "\n  "))
    assert cr_noise.fingerprint == FingerprintType.FLAT, \
        f"Expected FLAT, got {cr_noise.fingerprint}"
    print(f"  => fingerprint assertion PASSED: {cr_noise.fingerprint.value}")

    # Case B: tight 4D helix (loose analogue of a single-loop attractor;
    # NOT a real Rössler integration, just a smoke-test for a structured
    # positive case). HONESTY NOTE (2026-07-01 review): earlier revisions
    # of this demo commented "PERSISTENT expected" here, but this simple
    # helix actually classifies as FAST_DECAY (huge d0 z-score, then
    # decaying) -- it saturates a single hot vertex immediately rather
    # than persisting like the real Rössler/Mackey-Glass systems in the
    # Attractor Zoo catalogue. Left un-asserted deliberately: it is a
    # smoke test for the pipeline, not a validated positive control for
    # PERSISTENT. Use attractor_zoo.py's actual solve_ivp Rössler
    # integration for a genuine PERSISTENT-fingerprint reference case.
    t = np.linspace(0, 40 * np.pi, N)
    r = 1.0 + 0.05 * rng.normal(size=N)
    spiral_data = np.column_stack([
        r * np.cos(t),
        r * np.sin(t),
        0.05 * t + 0.05 * rng.normal(size=N),
        0.02 * np.cos(2.3 * t) + 0.02 * rng.normal(size=N)
    ])
    cr_spiral = depth_curve(spiral_data, null_by_depth=null,
                             max_depth=MAX_D, claim_mode=ClaimMode.STATISTICAL)
    print(f"\n  --- (B) 4D helix smoke test (structured positive case, "
          f"fingerprint not pre-asserted) ---")
    print("  " + cr_spiral.summary().replace("\n", "\n  "))
    print(f"  => fingerprint: {cr_spiral.fingerprint.value}  "
          f"collapse_depth: {cr_spiral.collapse_depth}")
    print(f"  => citable={cr_spiral.citable}  "
          f"(STATISTICAL: needs p<0.05 AND N>={MIN_N_FOR_RELIABLE_24CELL})")
    print("\n" + "=" * 78)
    print("  PL-8 self-test complete.")
    print("=" * 78)


def load_zero_heights_for_demo() -> np.ndarray:
    """Loads the cached zeta-zero heights computed earlier today
    (see wcm_riemann.py) if available; otherwise computes a small
    fallback batch directly via mpmath (slower)."""
    import json
    import os
    cache_path = '/home/claude/zeta_zeros_cache.json'
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return np.array(json.load(f), dtype=float)
    import mpmath
    mpmath.mp.dps = 15
    return np.array([float(mpmath.zetazero(n).imag) for n in range(1, 201)])


def _demo_pl9():
    """PL-9 self-test: TwoLayerDiagnostic on real zeta zeros vs a Poisson
    control, joining PL-8 (occupancy/clarity) with v1.1 (relational/R2(s))."""
    print("\n" + "=" * 78)
    print("  WCM-PL v1.2 self-test: PL-9 Two-Layer Diagnostic (Demo 8)")
    print("=" * 78)

    rng = np.random.default_rng(7)

    # (a) Real zeta zero heights -> should show relational repulsion
    #     (GUE-like) per Demo 5; occupancy layer read honestly, whatever
    #     it turns out to be for this N.
    zero_heights = load_zero_heights_for_demo()
    seq_zeta = Sequence(zero_heights)

    def N_bar(t):
        return (t / (2 * np.pi)) * np.log(np.maximum(t, 1e-9) / (2 * np.pi)) \
               - t / (2 * np.pi) + 7.0 / 8.0

    diag_zeta = TwoLayerDiagnostic.from_sequence(
        seq_zeta, label="Real zeta zeros (N=%d)" % len(zero_heights),
        window_width=4, unfold_fn=N_bar,
        max_depth=4, min_points=8, n_null_trials=60,
        claim_mode=ClaimMode.SCREENING)  # small N for zeros -> screening, honest
    print("\n  --- (a) Real zeta zeros ---")
    print("  " + diag_zeta.summary().replace("\n", "\n  "))

    # (b) Poisson (uncorrelated) control of similar size -> should show
    #     no relational repulsion; occupancy expected FLAT-ish.
    poisson_vals = np.sort(rng.exponential(scale=1.0, size=len(zero_heights)).cumsum())
    seq_poisson = Sequence(poisson_vals)
    diag_poisson = TwoLayerDiagnostic.from_sequence(
        seq_poisson, label="Poisson control (N=%d)" % len(poisson_vals),
        window_width=4, unfold_empirical=True,
        max_depth=4, min_points=8, n_null_trials=60,
        claim_mode=ClaimMode.SCREENING)
    print("\n  --- (b) Poisson control ---")
    print("  " + diag_poisson.summary().replace("\n", "\n  "))

    print("\n  => Both layers are structurally independent (PL-1 occupancy is\n"
          "     permutation-invariant, R2(s) is order-sensitive); the .agreement\n"
          "     label above is descriptive, NOT a substitute for PL-5 citability.\n"
          "     Real Ridgecrest/Attractor-Zoo use should call .corroborate(...)\n"
          "     on .clarity before treating any single run as a finding.")
    print("\n" + "=" * 78)
    print("  PL-9 self-test complete.")
    print("=" * 78)


def _demo_pl11():
    """PL-11 self-test: before/after comparison on E8Sensor + real prime
    gaps -- the case that exposed PL-10's depth-matched-null starvation
    problem in the first place (2026-07-01 field test)."""
    print("\n" + "=" * 78)
    print("  WCM-PL v1.2 self-test: PL-11 N-matched Noise Floor (Demo 9)")
    print("=" * 78)

    def sieve_first_n(n):
        limit = max(20, int(n * (np.log(n + 2) + 2)))
        while True:
            is_p = np.ones(limit + 1, dtype=bool)
            is_p[:2] = False
            for i in range(2, int(limit ** 0.5) + 1):
                if is_p[i]:
                    is_p[i * i::i] = False
            primes = np.nonzero(is_p)[0]
            if len(primes) >= n:
                return primes[:n]
            limit *= 2

    primes = sieve_first_n(8000)
    gaps = np.diff(primes).astype(float)
    win8 = sliding_window_nd(gaps, width=8)
    e8 = E8Sensor()

    print(f"\n  Real prime gaps, 8D Takens window: {win8.shape}")

    print("\n  --- BEFORE (PL-10, depth-matched null -- starves for 240 vertices) ---")
    cr_before = depth_curve_sensor(win8, e8, max_depth=6, min_points=12,
                                    n_null_trials=60, claim_mode=ClaimMode.SCREENING)
    print("  " + cr_before.summary().replace("\n", "\n  "))
    print(f"  => fingerprint: {cr_before.fingerprint.value} "
          f"(z-scores unavailable past d1 -- null starved, NOT signal decay)")

    print("\n  --- AFTER (PL-11, N-matched noise floor) ---")
    cr_after = depth_curve_sensor_Nmatched(win8, e8, max_depth=6, min_points=12,
                                            n_floor_trials=150,
                                            claim_mode=ClaimMode.SCREENING)
    print("  " + cr_after.summary().replace("\n", "\n  "))
    print(f"  => fingerprint: {cr_after.fingerprint.value} "
          f"(z-scores available at every depth the real recursion reaches)")

    assert cr_after.fingerprint == FingerprintType.PERSISTENT, \
        f"Expected PERSISTENT with N-matched null, got {cr_after.fingerprint}"
    print("\n  => assertion PASSED: N-matched null correctly reveals persistent "
          "structure\n     that the depth-matched null's early starvation had hidden.")
    print("\n" + "=" * 78)
    print("  PL-11 self-test complete.")
    print("=" * 78)


def _demo_pl13():
    """PL-13 self-test: pure rotation vs. random walk, both synthetic
    (T=3000, 4D). Sanity-checks circulation_scan() end-to-end and
    demonstrates the half_consistency vs. z distinction documented in
    this session's honesty notes."""
    print("\n" + "=" * 78)
    print("  WCM-PL v1.2 self-test: PL-13 Circulation Layer (Demo 10)")
    print("=" * 78)

    rng = np.random.default_rng(1)
    T = 3000
    t = np.linspace(0, 60 * np.pi, T)
    rotation = np.column_stack([
        np.cos(t), np.sin(t),
        0.05 * rng.normal(size=T), 0.05 * rng.normal(size=T)])
    randomwalk = np.cumsum(rng.normal(0, 1, size=(T, 4)), axis=0)
    randomwalk = randomwalk / randomwalk.std(axis=0, keepdims=True)

    print("\n  --- (A) Pure rotation (synthetic circular trajectory, "
          "expect SUSTAINED) ---")
    cr_rot = circulation_scan(rotation, n_null_trials=200, seed=5,
                               claim_mode=ClaimMode.SCREENING)
    print("  " + cr_rot.summary().replace("\n", "\n  "))
    assert cr_rot.circulation_type == CirculationType.SUSTAINED, \
        f"Expected SUSTAINED, got {cr_rot.circulation_type}"
    assert cr_rot.half_consistency > 0.9, \
        f"Expected near-perfect half-consistency for pure rotation, got {cr_rot.half_consistency}"
    print("  => assertions PASSED: half_consistency={:.2f}, type={}".format(
        cr_rot.half_consistency, cr_rot.circulation_type.value))

    print("\n  --- (B) Random walk (synthetic, no net circulation "
          "expected -- though see honesty note: a cumulative random\n"
          "      walk is smooth/low-frequency by construction and is "
          "NOT a clean null for this test) ---")
    cr_rw = circulation_scan(randomwalk, n_null_trials=200, seed=5,
                              claim_mode=ClaimMode.SCREENING)
    print("  " + cr_rw.summary().replace("\n", "\n  "))
    print(f"  => type={cr_rw.circulation_type.value}  "
          f"half_consistency={cr_rw.half_consistency:.2f} "
          f"(not asserted -- see honesty note above)")

    print("\n" + "=" * 78)
    print("  PL-13 self-test complete.")
    print("=" * 78)


def _demo_pl16():
    """PL-16 self-test: the exact case that motivated the fix (2026-07-04
    handover) -- real prime gaps through E8Sensor, PL-11's N-matched
    FRESH-UNIFORM null (which reports PERSISTENT, per _demo_pl11 above)
    vs. PL-16a's WINDOWED-SHUFFLE null (which should NOT), plus AUDIT-3's
    power-analysis-derived N and the z/sqrt(N) diagnostic."""
    print("\n" + "=" * 78)
    print("  WCM-PL v1.3 self-test: PL-16 Windowed-Shuffle Null + AUDIT-3 (Demo 11)")
    print("=" * 78)

    def sieve_first_n(n):
        limit = max(20, int(n * (np.log(n + 2) + 2)))
        while True:
            is_p = np.ones(limit + 1, dtype=bool)
            is_p[:2] = False
            for i in range(2, int(limit ** 0.5) + 1):
                if is_p[i]:
                    is_p[i * i::i] = False
            primes = np.nonzero(is_p)[0]
            if len(primes) >= n:
                return primes[:n]
            limit *= 2

    primes = sieve_first_n(8000)
    gaps = np.diff(primes).astype(float)
    e8 = E8Sensor()

    print(f"\n  Real prime gaps, N={len(gaps)}, dominant repeated values "
          f"(6, 12, 18, ...) drive marginal skew.")

    print("\n  --- (A) PL-11 fresh-uniform N-matched null (PL-10/11 as shipped) ---")
    win8 = sliding_window_nd(gaps, width=8)
    cr_uniform = depth_curve_sensor_Nmatched(win8, e8, max_depth=6, min_points=12,
                                              n_floor_trials=150,
                                              claim_mode=ClaimMode.SCREENING)
    print("  " + cr_uniform.summary().replace("\n", "\n  "))
    print(f"  => fingerprint: {cr_uniform.fingerprint.value}  "
          f"(this is the verdict that turned out NOT to survive a proper "
          f"permutation control)")

    print("\n  --- (B) PL-16a windowed-shuffle null (marginal-distribution-matched) ---")
    cr_shuffle = depth_curve_sensor_shuffled(gaps, e8, width=8, max_depth=6,
                                              min_points=12, n_null_trials=20,
                                              claim_mode=ClaimMode.SCREENING)
    print("  " + cr_shuffle.summary().replace("\n", "\n  "))
    print(f"  => fingerprint: {cr_shuffle.fingerprint.value}  "
          f"(real data vs. surrogates that share the SAME dominant-value "
          f"marginal -- this is the honest test)")

    zs_uniform = [p.z for p in cr_uniform.curve if p.z is not None]
    zs_shuffle = [p.z for p in cr_shuffle.curve if p.z is not None]
    print(f"\n  z-scores, fresh-uniform null:  {[f'{z:.2f}' for z in zs_uniform]}")
    print(f"  z-scores, windowed-shuffle null: {[f'{z:.2f}' for z in zs_shuffle]}")
    print("  => the collapse from large-|z| to near-zero |z| when switching "
          "nulls is the\n     PL-16 finding itself: PL-10/11's PERSISTENT "
          "verdict for this case was an\n     artifact of comparing against "
          "the wrong null, not a real discovery.")

    print("\n  --- z/sqrt(N) diagnostic (fresh-uniform null, for comparison) ---")
    for depth, ratio in z_over_sqrtN(cr_uniform):
        print(f"    depth={depth}  z/sqrt(N)={ratio:.4f}")
    print("  (a roughly FLAT profile here would itself have been a warning "
          "sign, independent\n   of the shuffle-null result above)")

    print("\n  --- AUDIT-3: power-analysis-derived N (replacing the bare "
          "N>=100 floor) ---")
    for d in (0.15, 0.28, 0.50, 0.80):
        n_req = required_n_for_effect_size(d)
        print(f"    to detect effect_size={d:.2f} at alpha=0.05, power=0.80: "
              f"need N>={n_req}")
    print(f"    (sanity check: effect_size=0.28 recovers "
          f"N~={required_n_for_effect_size(0.28)}, matching "
          f"MIN_N_FOR_RELIABLE_24CELL={MIN_N_FOR_RELIABLE_24CELL})")
    n16 = 16  # e.g. the binocular-rivalry dataset's subject count
    print(f"    inverse: with only N={n16} subjects, the smallest reliably "
          f"detectable effect\n    size at 80% power is "
          f"d>={detectable_effect_size_for_n(n16):.2f} -- any true effect "
          f"smaller than that\n    would be reported as 'not significant' "
          f"even though it is real.")

    print("\n" + "=" * 78)
    print("  PL-16 self-test complete.")
    print("=" * 78)


def _demo_pl17():
    """PL-17 self-test: on a signal whose real structure has already
    decayed under the honest null (e.g. today's Lorenz finding), the
    switcher must correctly REFUSE to recommend E8Sensor, rather than
    escalating dimensions just because Cell24Sensor's curve is short."""
    print("\n" + "=" * 78)
    print("  WCM-PL v1.4 self-test: PL-17 adaptive sensor switching (Demo 12)")
    print("=" * 78)

    rng = np.random.default_rng(24)

    def lorenz_x(n=8000, dt=0.01, transient=2000):
        from scipy.integrate import solve_ivp

        def f(t, s):
            x, y, z = s
            return [10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z]
        t_eval = np.arange(0, dt * (n + transient), dt)[:n + transient]
        sol = solve_ivp(f, (0, t_eval[-1]), [1.0, 1.0, 1.0], t_eval=t_eval,
                         method='RK45', rtol=1e-8, atol=1e-8)
        return sol.y[0][transient:transient + n]

    print("\n  --- Case A: Lorenz x(t) (today's finding: signal already decayed by "
          "the depth\n      Cell24Sensor stops -- switching to E8 must be REFUSED) ---")
    report_a = diagnose_and_switch_sensor(lorenz_x())
    print(f"  recommendation: {report_a.recommendation}")
    print(f"  reason: {report_a.reason}")
    assert report_a.recommendation == "stay_on_cell24", \
        "REGRESSION: PL-17 should refuse to switch for Lorenz (2026-07-04 finding)"

    print("\n  --- Case B: pure white noise (no structure anywhere -- must also "
          "refuse) ---")
    report_b = diagnose_and_switch_sensor(rng.normal(0, 1, size=8000))
    print(f"  recommendation: {report_b.recommendation}")
    print(f"  reason: {report_b.reason}")

    print("\n" + "=" * 78)
    print("  PL-17 self-test complete.")
    print("=" * 78)


def _demo_pl21():
    """PL-21 self-test: retroactively audit three real cross-domain
    'coincidences' from the WCM-PL research history, chosen to land in
    all three verdict buckets so the classifier's behavior is visible
    end-to-end rather than only on cherry-picked STRUCTURAL cases."""
    print("\n" + "=" * 78)
    print("  WCM-PL v1.6 self-test: PL-21 connection_audit (retrospective sweep)")
    print("=" * 78)

    results = []

    # --- Case 1: STRUCTURAL. The E8Sensor same-sign-vertex collapse
    # (NEGATIVE_RECORD #18) reproduced to 4 decimal places (cosD=0.9354,
    # vertex 239 occupancy ~100%) across earthquake inter-event gaps,
    # solar-flare GOES catalog axes, AND prime gaps -- three physically
    # unrelated domains, all sharing nothing but "heavy-tailed marginal
    # + minmax-normalized Takens/multi-axis embedding + E8's 240-root
    # geometry". This is the clean positive control: a real derivation
    # (PL-20's same_sign_vertex_risk geometry), survives being re-run on
    # totally different physics (solar cycles 22-25 for the flare case),
    # independently re-derived from first principles for prime gaps
    # rather than just recomputed, and it correctly PREDICTED that any
    # new heavy-tailed multi-axis dataset run through E8Sensor under
    # minmax would show the same pathology before the solar-flare check
    # was even run.
    c1 = ConnectionClaim(
        name="E8Sensor same-sign-vertex collapse (cosD=0.9354, vertex 239)",
        domain_a="JMA earthquake inter-event gaps (N=1.3M, Tohoku-wide)",
        domain_b="GOES solar-flare catalog axes (N=358,885, cycles 22-25)",
        quantity_a=0.9354, quantity_b=0.9354,
        quantity_label="depth-0 cosD at the pathological vertex")
    c1.assess(ConnectionCriterion.DERIVABILITY, True,
              "both cases reduce to the SAME mechanism: a heavy-tailed "
              "marginal minmax-normalized across all axes drives points "
              "toward the corner that E8's exact all-same-sign root "
              "(-0.5,)*8 occupies -- proven geometrically by "
              "same_sign_vertex_risk(), not just observed numerically")
    c1.assess(ConnectionCriterion.ROBUSTNESS, True,
              "reproduced across 4 solar cycles (22-25, very different "
              "activity levels) and multiple earthquake regions/periods "
              "without the match degrading")
    c1.assess(ConnectionCriterion.INDEPENDENT_REPLICATION, True,
              "independently reproduced a third time on prime-gap data "
              "(cosD=0.9354, vertex 239) via the same diagnostic pipeline "
              "applied fresh, not copy-pasted from the earthquake result")
    c1.assess(ConnectionCriterion.NOVEL_PREDICTION, True,
              "same_sign_vertex_risk() correctly predicted, in advance of "
              "running the solar-flare and prime-gap checks, that ANY "
              "heavy-tailed data through E8Sensor+minmax would collapse "
              "the same way -- confirmed, not fitted after the fact")
    results.append(connection_audit(c1))

    # --- Case 2: NUMERICAL. The actual 2026-07-11 case that motivated
    # PL-21: SQ-2's collapse-time occupancy (Bridge Paper S, a periodic
    # time-domain fraction from a continuous dynamical system) vs. the
    # antipodal-vertex-pair overcupancy ratio found the same day in the
    # E8 investigation (a static catalog's vertex-pair count ratio).
    # Different dimensions, different generating mechanisms, no shared
    # equation -- already judged numerology at the time; reproduced here
    # to confirm the formal audit agrees with that informal judgment.
    c2 = ConnectionClaim(
        name="SQ-2 collapse-time occupancy vs. E8 antipodal-pair overcupancy",
        domain_a="Bridge Paper S: Schrodinger-equation collapse-time occupancy",
        domain_b="E8 same-sign-vertex investigation: antipodal vertex-pair "
                 "(239,112) overcupancy ratio",
        quantity_a=0.0167, quantity_b=1.6,
        quantity_label="1.67% time-occupancy vs. 1.6x overcupancy ratio "
                        "(NOTE: not even the same kind of quantity)")
    c2.assess(ConnectionCriterion.DERIVABILITY, False,
              "no shared governing equation, symmetry, or conservation "
              "law connects a periodic time-domain occupancy FRACTION to "
              "a static catalog's vertex-PAIR COUNT ratio -- comparing "
              "them at all conflates two different kinds of quantity")
    results.append(connection_audit(c2))

    # --- Case 3: UNDETERMINED. cosD_birth ~= 0.4249 recurring across 3
    # systems is exactly the kind of claim the 2026-07-11 handover
    # flagged for retrospective review -- it has NOT yet been checked
    # against DERIVABILITY/ROBUSTNESS/REPLICATION/PREDICTION the way
    # Case 1 was, so it must not be reported as either confirmed or
    # debunked; it is an open item.
    c3 = ConnectionClaim(
        name="cosD_birth approx 0.4249 recurring across 3 WCM systems",
        domain_a="WCM_BIRTH constant (multiple Bridge Papers)",
        domain_b="water MD WA-7 finding (0.24% discrepancy noted)",
        quantity_a=0.4249, quantity_b=0.4249 * 1.0024,
        quantity_label="cosD_birth")
    c3.assess(ConnectionCriterion.ROBUSTNESS, True,
              "value recurs across >=3 independently-run Bridge Papers "
              "without being tuned to match -- some robustness evidence "
              "exists, but this alone was never checked against a shared "
              "derivation, an independent replication path, or a novel "
              "prediction, per the 2026-07-11 handover's todo list")
    results.append(connection_audit(c3))

    print(connection_audit_report(results))
    assert results[0].verdict == ConnectionVerdict.STRUCTURAL
    assert results[1].verdict == ConnectionVerdict.NUMERICAL
    assert results[2].verdict == ConnectionVerdict.UNDETERMINED
    print("\n  PL-21 self-test complete -- all three verdict buckets "
          "reached as expected.")
    print("=" * 78)


def _demo_pl24():
    """PL-24 self-test (v1.9, 2026-07-14): demonstrates the REFUTED
    verdict using the actual reduced-scale Grokking replication run
    this session -- a compute-feasible (no GPU/torch available; network
    egress disabled) analogue of Bridge Paper L's L-2/L-5 experiments,
    p=47 modular arithmetic, d_model=32 two-layer causal transformer,
    n=3 seeds. In all 3 seeds, full capability (val_acc=1.0, sustained
    >=1500 epochs) was reached while cosD stayed at 0.02-0.14 the whole
    run, never approaching cosD_birth=0.4249 -- directly contradicting
    LLM-23's "cosD_birth crossing = necessary condition for capability"
    claim. This is contrasted against an UNREFUTED-but-untested claim
    (LLM-9-style) to show the two no longer collapse to the same
    NUMERICAL bucket."""
    print("\n" + "=" * 78)
    print("  WCM-PL v1.9 self-test: PL-24 REFUTED verdict")
    print("=" * 78)

    results = []

    # (1) LLM-23-verify: actively refuted by the 3-seed reduced-scale
    # replication (2026-07-14).
    c1 = ConnectionClaim(
        name="LLM-23-verify: cosD_birth crossing as necessary condition "
             "for capability (reduced-scale replication, n=3 seeds)",
        domain_a="p=47 Grokking, d_model=32, 2-layer causal transformer "
                 "(seeds 0/1/2)",
        domain_b="BX-3 cosD_birth=0.4249 / LLM-23 claim",
        quantity_a=0.14, quantity_b=0.4249,
        quantity_label="max observed cosD during val_acc=1.0 vs cosD_birth")
    c1.assess(ConnectionCriterion.DERIVABILITY, False,
              "no mechanism derived; this is an empirical check only")
    c1.assess(ConnectionCriterion.ROBUSTNESS, False,
              "actively falsified in 3/3 seeds: full capability reached "
              "while cosD remained far below cosD_birth throughout",
              refuted=True)
    c1.assess(ConnectionCriterion.INDEPENDENT_REPLICATION, False,
              "replication was performed and reproduced the CONTRARY "
              "result (capability without birth-crossing) in all 3 seeds",
              refuted=True)
    c1.assess(ConnectionCriterion.NOVEL_PREDICTION, False, "n/a")
    results.append(connection_audit(c1))

    # (2) LLM-9-style claim: never independently tested (contrast case --
    # should land in NUMERICAL, not REFUTED, since no counter-evidence
    # was ever actually gathered for THIS specific claim).
    c2 = ConnectionClaim(
        name="LLM-9-style: untested numeric proximity claim (contrast case)",
        domain_a="grokking onset cosD (single run, no independent check)",
        domain_b="BX-3 cosD_birth=0.4249",
        quantity_a=0.1917, quantity_b=0.4249,
        quantity_label="cosD at onset vs cosD_birth")
    c2.assess(ConnectionCriterion.DERIVABILITY, False,
              "no shared derivation; BX-3 itself is NUMERICAL")
    c2.assess(ConnectionCriterion.ROBUSTNESS, False,
              "never independently tested -- no seed variation attempted "
              "for this specific claim (contrast with c1, where it WAS "
              "tested and failed)")
    results.append(connection_audit(c2))

    print(connection_audit_report(results))
    assert results[0].verdict == ConnectionVerdict.REFUTED
    assert results[1].verdict == ConnectionVerdict.NUMERICAL
    print("\n  PL-24 self-test complete -- REFUTED and NUMERICAL no longer "
          "collapse to the same bucket: an actively-falsified claim "
          "(c1) is now distinguishable from a merely-unexamined one (c2).")
    print("=" * 78)


def _demo_pl22():
    """PL-22 self-test: reproduces the 2026-07-12 Chen finding end-to-
    end -- (1) normalization_scale_sensitivity() flags outlier-leverage
    variability across offset windows of the same trajectory (the DATA
    diagnostic), (2) depth_curve_sensor_shuffled() (PL-16a, single-
    window null) shows the resulting z-score instability, (3)
    depth_curve_sensor_pooled_shuffled() (PL-22, pooled-reference-scale
    null) stabilizes it (the NORMALIZATION fix) while leaving the real
    observed cosD itself essentially untouched -- confirming the
    instability lived in the null, not the signal."""
    print("\n" + "=" * 78)
    print("  WCM-PL v1.7 self-test: PL-22 outlier-leverage + pooled-scale null")
    print("=" * 78)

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

    WIDTH, WINDOW_LEN, N_OFFSETS = 4, 3000, 6
    print("\n  --- generating Chen trajectory, cutting 6 offset windows ---")
    seq = gen_chen(30000)
    usable = len(seq) - WINDOW_LEN
    offsets = np.linspace(0, usable, N_OFFSETS).astype(int)
    windows = [seq[o:o+WINDOW_LEN] for o in offsets]
    cell24 = Cell24Sensor()

    print("\n  --- (1) normalization_scale_sensitivity(): outlier-leverage "
          "diagnostic, per window ---")
    leverages = []
    for off, w in zip(offsets, windows):
        emb = sliding_window_nd(w, width=WIDTH)
        diag = normalization_scale_sensitivity(emb)
        leverages.append(diag['max_leverage'])
        print(f"    offset={off:6d}  max_leverage={diag['max_leverage']:.3f}  "
              f"risk={diag['risk_level']}")
    print(f"    leverage varies {min(leverages):.2f}x - {max(leverages):.2f}x "
          f"across otherwise-identical-length windows of ONE trajectory --\n"
          f"    this variability, not any single window's absolute leverage, "
          f"is the PL-22 warning sign.")

    print("\n  --- (2) depth_curve_sensor_shuffled() (PL-16a, single-window "
          "null) ---")
    z_single = []
    for off, w in zip(offsets, windows):
        cr = depth_curve_sensor_shuffled(w, cell24, width=WIDTH, max_depth=1,
                                          min_points=12, n_null_trials=30,
                                          seed0=93000+off, claim_mode=ClaimMode.SCREENING)
        z0 = cr.curve[0].z
        z_single.append(z0)
        print(f"    offset={off:6d}  observed_cosD={cr.curve[0].observed_cosD:.4f}  "
              f"z(single-window null)={z0:.2f}")
    cv_single = float(np.std(z_single) / np.mean(z_single))
    print(f"    single-window-null z: CV={cv_single:.2f}")

    print("\n  --- (3) depth_curve_sensor_pooled_shuffled() (PL-22, pooled "
          "reference) ---")
    reference_pool = np.concatenate(windows)  # pool ALL 6 offset windows
    z_pooled = []
    for off, w in zip(offsets, windows):
        cr = depth_curve_sensor_pooled_shuffled(
            w, reference_pool, cell24, width=WIDTH, max_depth=1, min_points=12,
            n_null_trials=30, seed0=94000+off, claim_mode=ClaimMode.SCREENING)
        z0 = cr.curve[0].z
        z_pooled.append(z0)
        print(f"    offset={off:6d}  observed_cosD={cr.curve[0].observed_cosD:.4f}  "
              f"z(pooled-reference null)={z0:.2f}")
    cv_pooled = float(np.std(z_pooled) / np.mean(z_pooled))
    print(f"    pooled-reference-null z: CV={cv_pooled:.2f}")

    print(f"\n  => CV dropped from {cv_single:.2f} (single-window null) to "
          f"{cv_pooled:.2f} (pooled null)")
    assert cv_pooled < cv_single, \
        "REGRESSION: PL-22's pooled null should be MORE stable than PL-16a's " \
        "single-window null on Chen"
    print("  PL-22 self-test complete -- pooled-reference null verified more "
          "stable than\n  the single-window null on the same data, "
          "reproducing the 2026-07-12 finding.")
    print("=" * 78)


# ============================================================
# PL-23 (v1.8, 2026-07-13): the "isolated-minimum anchor" pathology,
# and an adaptive per-node normalization + streak-based risk flag.
#
# Discovered 2026-07-13 auditing whether the area-M scaling law
# (n=3: Tohoku/Kumamoto/Noto, log10(area_km2)=0.932*M-5.971, R^2=0.9968,
# from the 2026-06-16 handover) and recursive_24cell.py's logdep
# normalization are contaminated by the same outlier x normalization
# mechanism PL-22 found in Chen/E8/D5/PrimeGaps. They are NOT -- but a
# THIRD, distinct mechanism was found instead, orthogonal to both
# PL-20's same-sign-vertex resonance and PL-22's Chen-style window-
# boundary luck:
#
#   log1p(x - x_min) implicitly assumes x_min is representative of a
#   genuine BULK near the low end of the sample (as it is for Japan's
#   full earthquake catalog -- 19-44% of points sit within 5% of the
#   minimum depth, because shallow events are genuinely common). When
#   recursive_scan's self-renormalization narrows a subset to a band
#   where the local minimum has become an ISOLATED, non-representative
#   point (observed on Chile's miss path: 0.04% of points near the
#   min), the SAME transform manufactures leverage instead of reducing
#   it -- the compressed bulk moves AWAY from the anchored-at-zero
#   outlier in relative terms, not toward it.
#
# Real-path audit (validated against recursive_24cell.py + the actual
# JMA/Chile catalogs, not synthetic data):
#   Tohoku Kato-branch (HIT, d_target=0.48deg, exactly reproducing the
#     2026-06-14 handover's V21->V21->V21->V11->V19->V17->V17):
#     logdep HELPS at every level with a real bulk-near-min fraction
#     (depth0: 44.3% near min, dep leverage 5.963->1.441); never
#     crosses HIGH(>3.0) at any depth.
#   Kumamoto best-hit path (HIT, d_target=0.052deg=5.8km, area=7.33km^2
#     -- independently landing almost exactly on the 2026-06-16
#     handover's Sigma-3/ToolD-Seed result of 0.056deg/7.5km^2 despite
#     using a DIFFERENT method (plain multi_branch_scan, no seed/
#     release)): DOES cross HIGH at depths 4-5 (lon/lat, not dep!,
#     lev up to 3.99), but only after the subset had already shrunk to
#     n=523/271274 = 0.19% of the starting sample.
#   Chile best-candidate path (MISS, d_target=2.24deg, lock_score=0.0):
#     crosses HIGH at depths 2-3 (dep_log, lev up to 4.44) while STILL
#     holding n=2492/35430 = 7.0% of the starting sample -- i.e. well
#     before any real convergence.
#
# NEGATIVE RESULT, stated plainly: naive "does a HIGH-leverage streak
# ever occur on this path" does NOT separate hits from misses (both
# Kumamoto-hit and Chile-miss have a streak of length 2). What DOES
# separate the one hit-with-instability example from the one miss-
# with-instability example, in this n=1-vs-n=1 comparison, is *when*
# the instability strikes, measured as remaining-sample-fraction:
# instability after the subset is already down to a sliver (<1% of
# n0, roughly "already converged") coincided with a hit; instability
# while still holding a large fraction (~7% of n0, "not converged
# yet") coincided with a miss. This is a CANDIDATE diagnostic, backed
# by exactly one hit-with-instability and one miss-with-instability
# case -- nowhere near enough to confirm. It should be re-tested the
# moment more hit/miss examples with leverage instability become
# available (Noto once its catalog is recovered; any future new
# earthquake test).
# ============================================================

def anchor_transform_leverage(raw_col: np.ndarray, trim_frac: float = 0.05
                               ) -> Dict[str, object]:
    """PL-23 core diagnostic (EMPIRICAL, not predictive): for a 1D
    sample meant to be anchor-transformed as log1p(x - x.min()) (e.g.
    recursive_24cell.py's 'logdep' depth axis), measures leverage
    BOTH under the raw values and under the transform, and reports
    which one is actually lower on THIS sample -- rather than trying
    to predict it in advance from a proxy (an earlier bulk-near-min
    heuristic scored only 57-85% depending on the dataset; measuring
    both directly is exact and just as cheap).

    Returns dict(leverage_raw, leverage_transformed, chosen ['raw' or
    'log1p_anchor'], bulk_near_min_frac [diagnostic context only, NOT
    used to decide]).
    """
    col = np.asarray(raw_col, dtype=float)
    lev_raw = normalization_scale_sensitivity(col, trim_frac)['per_axis_leverage'][0]
    off = col - col.min()
    log_col = np.log1p(np.maximum(off, 0.0))
    lev_log = normalization_scale_sensitivity(log_col, trim_frac)['per_axis_leverage'][0]
    span = col.max() - col.min()
    bulk_near_min = float(np.mean(col <= col.min() + 0.02*span)) if span > 1e-12 else 1.0
    chosen = 'log1p_anchor' if lev_log < lev_raw else 'raw'
    return dict(leverage_raw=round(float(lev_raw), 4),
                leverage_transformed=round(float(lev_log), 4),
                chosen=chosen, bulk_near_min_frac=round(bulk_near_min, 4))


def adaptive_anchor_normalize(col: np.ndarray, trim_frac: float = 0.05
                               ) -> Tuple[np.ndarray, Dict[str, object]]:
    """PL-23 mitigation: applies anchor_transform_leverage() and
    ACTUALLY normalizes using whichever representation (raw or
    log1p(x-min)) has the lower measured leverage on this specific
    sample, before the usual [-1,1] minmax scaling. Falls back to raw
    (identical to plain 'minmax' on this axis) whenever the log anchor
    would make things worse -- this is the direct fix for the
    isolated-minimum pathology, without needing to predict it via a
    proxy threshold. Returns (normalized_[-1,1]_array, diagnostic_dict
    from anchor_transform_leverage())."""
    diag = anchor_transform_leverage(col, trim_frac)
    col = np.asarray(col, dtype=float)
    if diag['chosen'] == 'log1p_anchor':
        base = np.log1p(np.maximum(col - col.min(), 0.0))
    else:
        base = col
    lo, hi = float(base.min()), float(base.max())
    if hi - lo < 1e-12:
        normed = np.zeros_like(base)
    else:
        normed = 2.0*(base-lo)/(hi-lo) - 1.0
    return normed, diag


def leverage_streak_diagnostic(per_depth_max_leverage: TypingSeq[float],
                                high_threshold: float = 3.0,
                                n_per_depth: Optional[TypingSeq[int]] = None,
                                n0: Optional[int] = None) -> Dict[str, object]:
    """PL-23 risk-flag: given the per-recursion-depth max-leverage
    trace of an ALREADY-COMPLETED recursive_scan/multi_branch_scan
    path (any axis, any normalization -- this is diagnostic-only, it
    does not change how the path was computed), finds the longest
    consecutive run of depths with leverage > high_threshold, and (if
    n_per_depth/n0 are supplied) reports the sample-fraction remaining
    at the START of that streak.

    IMPORTANT, per the 2026-07-13 real-path audit above: streak
    LENGTH alone is NOT a validated hit/miss classifier (a length-2
    streak occurred on both a confirmed hit [Kumamoto] and a confirmed
    miss [Chile]). remaining_n_fraction_at_streak_start is the more
    promising candidate signal (low fraction, i.e. late-path/near-
    converged instability, on the one hit example; high fraction,
    i.e. early-path/pre-convergence instability, on the one miss
    example) but rests on n=1 vs n=1 and MUST be treated as an
    open hypothesis, not a rule, until more cases are available."""
    lev = list(per_depth_max_leverage)
    high = [v > high_threshold for v in lev]
    best_len, best_start, cur_len, cur_start = 0, None, 0, None
    for i, h in enumerate(high):
        if h:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0
    out: Dict[str, object] = dict(path_length=len(lev), longest_high_streak=best_len,
                                   streak_start_depth=best_start,
                                   any_high=any(high))
    if best_start is not None and n_per_depth is not None and n0:
        out['remaining_n_fraction_at_streak_start'] = round(
            float(n_per_depth[best_start]) / float(n0), 4)
    if best_len >= 2:
        out['risk_level'] = 'SUSTAINED'
    elif best_len == 1:
        out['risk_level'] = 'TRANSIENT'
    else:
        out['risk_level'] = 'CLEAN'
    return out


def _demo_pl23():
    """Reproduces the three real-catalog leverage traces from the
    2026-07-13 session (Tohoku Kato-branch HIT, Kumamoto best-hit
    path, Chile best-candidate MISS) as a regression check on
    leverage_streak_diagnostic(), using the EXACT per-depth max-
    leverage and n traces recorded that day (recomputing from the raw
    catalogs is out of scope for a self-test; those catalogs are
    multi-hundred-MB session uploads, not shipped with this file)."""
    print("=" * 78)
    print("PL-23 self-test: leverage_streak_diagnostic() on the three "
          "2026-07-13 real paths")
    print("=" * 78)
    cases = {
        'Tohoku_Kato_HIT': dict(
            max_lev=[1.959, 2.187, 1.707, 1.598, 2.680, 2.095, 2.134],
            n=[945120, 125433, 19217, 5098, 842, 120, 36], n0=945120,
            expect_risk='CLEAN'),
        'Kumamoto_best_HIT': dict(
            max_lev=[2.001, 2.575, 2.364, 1.973, 3.985, 3.298, 1.576],
            n=[271274, 38022, 9408, 1906, 523, 292, 41], n0=271274,
            expect_risk='SUSTAINED'),
        'Chile_best_MISS': dict(
            max_lev=[2.057, 2.421, 4.439, 3.830, 1.843, 1.960],
            n=[35430, 12253, 2492, 475, 134, 25], n0=35430,
            expect_risk='SUSTAINED'),
    }
    for name, c in cases.items():
        r = leverage_streak_diagnostic(c['max_lev'], n_per_depth=c['n'], n0=c['n0'])
        print(f"\n  {name}: {r}")
        assert r['risk_level'] == c['expect_risk'], f"REGRESSION on {name}"
    frac_hit = cases['Kumamoto_best_HIT']
    frac_miss = cases['Chile_best_MISS']
    r_hit = leverage_streak_diagnostic(frac_hit['max_lev'], n_per_depth=frac_hit['n'], n0=frac_hit['n0'])
    r_miss = leverage_streak_diagnostic(frac_miss['max_lev'], n_per_depth=frac_miss['n'], n0=frac_miss['n0'])
    print(f"\n  remaining_n_fraction_at_streak_start: "
          f"Kumamoto(HIT)={r_hit['remaining_n_fraction_at_streak_start']:.4f}  "
          f"Chile(MISS)={r_miss['remaining_n_fraction_at_streak_start']:.4f}")
    print("  (HIT instability struck far later/deeper in the recursion than "
          "MISS instability --\n   candidate signal, n=1 vs n=1, NOT confirmed. "
          "See PL-23 docstring.)")
    print("\n  NOTE: naive streak-length alone (SUSTAINED vs TRANSIENT/CLEAN) "
          "does NOT separate\n  hit from miss here -- both Kumamoto(HIT) and "
          "Chile(MISS) are SUSTAINED. This is the\n  headline negative result "
          "of PL-23: stated plainly so it isn't quietly dropped.")
    print("=" * 78)


# ---------------------------------------------------------------------------
# PL-25: geometric_numerology_stress_test -- generalized search-width /
# exact-match census tool for ANY claimed "structural invariant ratio
# derives target constant X" claim (v2.0, 2026-07-16).
# ---------------------------------------------------------------------------
#
# Origin: the 2026-07-16 session's BX-6 DERIVABILITY re-audit built an ad
# hoc version of this exact procedure (enumerate ratio/1-ratio/sqrt/
# 1-sqrt candidates over a hand-picked invariant dict; check how often a
# RANDOM target in a plausible range also finds a same-library "hit").
# That ad hoc script is promoted here to a first-class, reusable WCM-PL
# primitive so future BX-style claims (and re-examinations of EXISTING
# ones, including BX-2 itself) can be stress-tested without rewriting the
# search each time. This directly generalizes PL-20's same_sign_vertex_
# risk() principle (default to the worse-case interpretation until a
# check clears it) and PL-7's search-width-aware null testing, applied
# here to STRUCTURAL/GEOMETRIC claims rather than statistical ones.
#
# Two complementary, independent tests are provided, because they catch
# different failure modes:
#
#   (a) RANDOM-TARGET NULL (search_width_null): "if the target constant
#       had been some other, equally plausible value, would this same
#       invariant+transform library have ALSO produced a close match?"
#       A high hit rate means closeness-to-target has little diagnostic
#       value -- this is what sank BX-6's derivability attempt (100% of
#       random targets in [0.10,0.50] matched).
#
#   (b) EXACT-MATCH CENSUS (exact_match_census): for claims like BX-2
#       that assert an EXACT algebraic identity (not merely "close"),
#       the random-target null is less informative (an exact match to
#       an irrational-looking target is intrinsically rarer than a
#       tolerance-banded approximate one). The more relevant question is
#       "how many OTHER pairs of invariants in this same library ALSO
#       hit the target exactly (or to float precision)?" If several
#       unrelated pairs all hit it, the fact that (specifically) SO(4)
#       dimension over 24-cell vertex count reproduces it is not
#       privileged evidence for THAT particular mechanism -- any of the
#       other exact-hitting pairs would have looked equally compelling
#       had they been the ones a researcher noticed first.
@dataclass
class NumerologyStressTestResult:
    target: float
    tol: float
    raw_hits: List[Tuple[str, float]]
    distinct_hit_values: List[float]
    n_trials: int
    search_range: Tuple[float, float]
    p_spurious: float
    exact_match_expressions: List[str]

    def summary(self) -> str:
        lines = [
            f"NumerologyStressTest: target={self.target:.6f}  tol=+/-{self.tol}",
            f"  raw hits: {len(self.raw_hits)}  distinct values: "
            f"{len(self.distinct_hit_values)}",
        ]
        for v in self.distinct_hit_values:
            examples = [n for n, val in self.raw_hits if abs(val - v) < 1e-9]
            lines.append(f"    value={v:.6f}  (discrepancy "
                          f"{abs(v - self.target) * 100:.2f}pp)  via "
                          f"{len(examples)} expr(s), e.g. {examples[0]}")
        lo, hi = self.search_range
        lines.append(f"  search-width null: P(random target in [{lo},{hi}] "
                      f"hits within +/-{self.tol}) = {self.p_spurious:.3f} "
                      f"over {self.n_trials} trials")
        if self.exact_match_expressions:
            lines.append(f"  EXACT-match census: {len(self.exact_match_expressions)} "
                         f"other expression(s) reproduce the target to float "
                         f"precision: {self.exact_match_expressions}")
        else:
            lines.append("  EXACT-match census: no OTHER expression in this "
                         "library reproduces the target to float precision "
                         "-- the claimed pair is not merely one of many "
                         "equally-exact coincidences in this library.")
        return "\n".join(lines)


def build_ratio_candidates(invariants: Dict[str, float],
                            transforms: Optional[List[Tuple[str, Callable]]] = None
                            ) -> List[Tuple[str, float]]:
    """Shared candidate-generation step for both PL-25 tests. Default
    transform set (ratio, 1-ratio, sqrt(ratio), 1-sqrt(ratio)) matches
    the transform family that produced BX-2's cosD_complete identity and
    was used in the 2026-07-16 BX-6 re-audit -- kept identical here so
    results are comparable across claims, not silently re-tuned per
    claim to make any particular target easier or harder to hit."""
    if transforms is None:
        transforms = [
            ('{a}/{b}', lambda r: r),
            ('1-({a}/{b})', lambda r: 1 - r),
            ('sqrt({a}/{b})', lambda r: math.sqrt(r) if r >= 0 else None),
            ('1-sqrt({a}/{b})', lambda r: 1 - math.sqrt(r) if r >= 0 else None),
        ]
    names = list(invariants.keys())
    out: List[Tuple[str, float]] = []
    for n1, n2 in itertools.permutations(names, 2):
        a, b = invariants[n1], invariants[n2]
        if b == 0:
            continue
        r = a / b
        for label_fmt, fn in transforms:
            v = fn(r)
            if v is not None:
                out.append((label_fmt.format(a=n1, b=n2), v))
    return out


def geometric_numerology_stress_test(
        invariants: Dict[str, float], target: float, tol: float = 0.01,
        n_trials: int = 5000, search_range: Tuple[float, float] = (0.10, 0.50),
        exact_tol: float = 1e-9, seed: int = 42,
        transforms: Optional[List[Tuple[str, Callable]]] = None
) -> NumerologyStressTestResult:
    """PL-25 (v2.0, 2026-07-16). Run both the random-target search-width
    null AND the exact-match census against `target` using ratios of
    `invariants`. See module-level PL-25 docstring above for the
    rationale behind running both.

    NOTE on `search_range`: this should be chosen as the plausible a
    priori range for the KIND of quantity being tested (e.g. a
    percentage drop, [0,1]; an angle-derived cosine, [-1,1]), not
    tuned post hoc around the specific target to make the null look
    more or less damning. Callers should state their chosen range's
    justification alongside any result they cite."""
    candidates = build_ratio_candidates(invariants, transforms)
    hits = [(n, v) for n, v in candidates if abs(v - target) < tol]
    distinct_vals: List[float] = []
    for _, v in hits:
        if not any(abs(v - dv) < 1e-9 for dv in distinct_vals):
            distinct_vals.append(v)

    rng = random.Random(seed)
    all_vals = [v for _, v in candidates]
    lo, hi = search_range
    hit_count = 0
    for _ in range(n_trials):
        t = rng.uniform(lo, hi)
        if any(abs(v - t) < tol for v in all_vals):
            hit_count += 1
    p_spurious = hit_count / n_trials

    exact_matches = [n for n, v in candidates
                      if abs(v - target) < exact_tol]

    return NumerologyStressTestResult(
        target=target, tol=tol, raw_hits=hits,
        distinct_hit_values=distinct_vals, n_trials=n_trials,
        search_range=search_range, p_spurious=p_spurious,
        exact_match_expressions=exact_matches)


def _demo_pl26():
    """PL-26 self-test: confirm norm_method actually changes behavior
    now (regression guard against the 2026-07-21 silent-minmax bug
    recurring). Uses a right-skewed 1D sequence (a few large outliers)
    where minmax vs. rank vs. robust are expected to disagree, since
    that disagreement is exactly the symptom that would indicate the
    bug has returned (all three methods silently producing identical
    minmax output)."""
    print("\n" + "=" * 78)
    print("  WCM-PL v2.0 self-test: PL-26 norm_method bugfix regression guard")
    print("=" * 78)
    rng = np.random.default_rng(2026)
    seq = np.concatenate([rng.normal(0, 1, size=2000),
                          rng.normal(0, 1, size=20) * 50 + 500])  # outlier tail
    sensor = Cell24Sensor()
    outs = {}
    for m in ['minmax', 'rank', 'robust']:
        pts = _normalize_pts(sliding_window_nd(seq, width=4), m)
        outs[m] = pts
        print(f"  {m}: range=[{pts.min():.3f}, {pts.max():.3f}]  "
              f"std={pts.std():.3f}")
    assert not np.allclose(outs['minmax'], outs['rank']), \
        "REGRESSION: minmax and rank produced identical output"
    assert not np.allclose(outs['minmax'], outs['robust']), \
        "REGRESSION: minmax and robust produced identical output"
    # also confirm greedy_descent_sensor's norm_method argument actually
    # reaches _normalize_pts (the original bug site)
    trace_minmax = greedy_descent_sensor(sliding_window_nd(seq, width=4),
                                          sensor, max_depth=2, norm_method='minmax')
    trace_rank = greedy_descent_sensor(sliding_window_nd(seq, width=4),
                                        sensor, max_depth=2, norm_method='rank')
    assert trace_minmax[0].observed_cosD != trace_rank[0].observed_cosD, \
        "REGRESSION: greedy_descent_sensor ignored norm_method again"
    print("  => assertions PASSED: norm_method is honored; minmax/rank/robust "
          "genuinely differ")
    print("=" * 78)


def _demo_pl27_28():
    """PL-27/PL-28 self-test: (a) block_shuffle degenerates correctly to
    a full permutation at block_size=1 and preserves within-block
    contiguous runs at block_size>1; (b) a synthetic signal with KNOWN
    structure only above a certain scale (a slow sine, sampled finely)
    should show block-shuffle z-scores that shrink toward the null as
    block_size approaches/exceeds the signal's own period, since the
    null then starts destroying the very structure being measured --
    this is a sanity check on the block-shuffle null's behavior, not a
    claim about any real dataset."""
    print("\n" + "=" * 78)
    print("  WCM-PL v2.1 self-test: PL-27/28 block-shuffle + multiscale scan")
    print("=" * 78)
    rng = np.random.default_rng(2027)

    # (a) block_shuffle sanity checks
    raw = np.arange(20, dtype=float)
    bs1 = block_shuffle(raw, 1, np.random.default_rng(1))
    assert set(bs1.tolist()) == set(raw.tolist())
    bs5 = block_shuffle(raw, 5, np.random.default_rng(1))
    # every contiguous length-5 block of bs5 must be one of raw's own
    # contiguous length-5 blocks (order among blocks may differ)
    raw_blocks = {tuple(raw[i:i + 5]) for i in range(0, 20, 5)}
    bs5_blocks = {tuple(bs5[i:i + 5]) for i in range(0, 20, 5)}
    assert raw_blocks == bs5_blocks, "block contents not preserved"
    print("  (a) block_shuffle sanity checks PASSED "
          "(block_size=1 permutes freely, block_size=5 preserves block contents)")

    # (b) slow sine (period ~200 samples) embedded via multiscale_delay_scan
    n = 6000
    t = np.arange(n)
    signal = np.sin(2 * np.pi * t / 200.0) + 0.05 * rng.normal(size=n)
    sensor = Cell24Sensor()  # dim=4, fixed across the whole scan
    taus = [1, 17, 130]  # spans: 4, 52, 391 samples -- far-below-period,
                         # near-period, far-above-period (period=200)
    scan = multiscale_delay_scan(signal, sensor, taus, block_size_factor=1.0,
                                  max_depth=5, n_null_trials=40, seed0=94500)
    print("\n  Slow-sine (period~200 samples) multiscale delay scan (Cell24Sensor, dim=4 fixed):")
    print("  " + multiscale_scan_summary(scan).replace("\n", "\n  "))
    print("  (spans: 4=far below period, 52=below period, 391=spans ~2 periods)")
    print("=" * 78)
    print("  PL-27/28 self-test complete.")
    print("=" * 78)


def _demo_pl25():
    """PL-25 self-test: re-run BX-6's 2026-07-16 stress test through the
    now-formalized function (regression check against the ad hoc
    script's numbers), then apply the SAME procedure to BX-2's claimed
    exact identity (cosD_complete = 1 - sqrt(6/24) = 0.5000) as a check
    on the one Bridge Paper X theorem that has never itself been
    stress-tested."""
    invariants = {
        'V_24cell': 24, 'E_24cell': 96, 'F_24cell(tri)': 96, 'C_24cell(oct)': 24,
        'vertex_degree': 8, 'SO4_dim': 6, 'ambient_dim': 4, 'D4_roots': 24,
        'F4_roots': 48, 'F4_order': 1152, 'Coxeter_number_F4': 12,
        'half_ambient_dim': 2, 'octahedron_vertices': 6, 'cube_vertices': 8,
        '3sphere_dim': 3,
    }
    print("=" * 78)
    print("PL-25 self-test (a): BX-6 regression check (target=0.283)")
    print("=" * 78)
    r_bx6 = geometric_numerology_stress_test(invariants, target=0.283, tol=0.01,
                                              n_trials=5000, search_range=(0.10, 0.50))
    print(r_bx6.summary())
    assert r_bx6.p_spurious > 0.5, "REGRESSION: BX-6 spurious rate dropped"

    print()
    print("=" * 78)
    print("PL-25 self-test (b): BX-2 stress test (target=0.500, cosD_complete)")
    print("=" * 78)
    r_bx2 = geometric_numerology_stress_test(invariants, target=0.500, tol=0.01,
                                              n_trials=5000, search_range=(0.0, 1.0))
    print(r_bx2.summary())
    print("=" * 78)


# =====================================================================
# PL-29 (v2.2, 2026-07-26): formal occupancy-SHAPE comparison machinery.
#
# Every prior PL step reduces a shape_vec to a single scalar (cos_dist
# vs. the uniform baseline) before doing anything statistical with it.
# That throws away WHICH vertices are occupied -- only "how concentrated"
# survives. This section makes shape_vec comparison a first-class
# operation: distance between two occupancy vectors, a permutation null
# for testing whether two groups' shapes differ more than chance, and a
# robustness-grid runner that will not report a "clean" result unless it
# survives multiple taus/normalizations/variants (the tau=10-only
# motion-capture false lead earlier this project is the reason this is
# mandatory, not optional).
# =====================================================================

class ShapeDistanceMetric(Enum):
    COSINE = "cosine"            # 1 - cosine_similarity(sv_a, sv_b)
    JENSEN_SHANNON = "jensen_shannon"  # sqrt(JS divergence), base-2 (0..1)


def shape_distance(sv_a: np.ndarray, sv_b: np.ndarray,
                    metric: ShapeDistanceMetric = ShapeDistanceMetric.COSINE
                    ) -> float:
    """Distance between two occupancy distributions (shape_vecs), NOT
    their concentration. Both are assumed to already be normalized
    (sum to 1, as Sensor.shape_vec/soft_shape_vec always produce)."""
    a = np.asarray(sv_a, dtype=float)
    b = np.asarray(sv_b, dtype=float)
    if metric == ShapeDistanceMetric.COSINE:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float(1.0 - (a @ b) / (na * nb))
    elif metric == ShapeDistanceMetric.JENSEN_SHANNON:
        eps = 1e-12
        a = a + eps
        b = b + eps
        a = a / a.sum()
        b = b / b.sum()
        m = 0.5 * (a + b)
        def _kl(p, q):
            return float(np.sum(p * np.log2(p / q)))
        js = 0.5 * _kl(a, m) + 0.5 * _kl(b, m)
        return float(np.sqrt(max(js, 0.0)))
    else:
        raise ValueError(f"unknown metric {metric}")


def compute_shape_vec(raw_sequence: np.ndarray, sensor: Sensor, tau: int,
                       norm_method: str = 'rank') -> np.ndarray:
    """Raw scalar sequence -> Takens-embedded points (dim=sensor.dim,
    delay=tau) -> normalized -> hard-assigned -> shape_vec. The single
    onboarding step every PL-27/28-style analysis already does before
    collapsing to cos_dist; exposed here so shape-level code doesn't
    have to re-derive it ad hoc each time."""
    pts_raw = strided_window_nd(np.asarray(raw_sequence, dtype=float),
                                 dim=sensor.dim, tau=tau)
    pts = _normalize_pts(pts_raw, norm_method)
    return sensor.shape_vec(sensor.assign(pts))


@dataclass
class ShapeGroupTestResult:
    observed_distance: float
    null_distances: np.ndarray
    p_value: float
    n_trials: int
    tau: int
    norm_method: str
    metric: ShapeDistanceMetric

    @property
    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha

    def summary(self) -> str:
        return (f"shape_dist={self.observed_distance:.4f}  "
                f"null_mean={self.null_distances.mean():.4f}  "
                f"p={self.p_value:.4g}  (tau={self.tau}, {self.norm_method}, "
                f"{self.metric.value}, n_trials={self.n_trials})")


def shape_group_permutation_test(
        seq_a: np.ndarray, seq_b: np.ndarray, sensor: Sensor, tau: int,
        norm_method: str = 'rank',
        metric: ShapeDistanceMetric = ShapeDistanceMetric.COSINE,
        block_size: int = 10, n_trials: int = 200,
        rng: Optional[np.random.Generator] = None) -> ShapeGroupTestResult:
    """Does group A's occupancy SHAPE differ from group B's more than
    chance regrouping would produce?

    Null design (block-level, generalizing block_shuffle/PL-13/16a to a
    two-group comparison): chop the two RAW sequences into contiguous
    blocks of block_size samples, pool all blocks from both groups,
    then repeatedly re-split the pooled blocks into two groups of the
    original sizes (in blocks) at random, re-embed+re-assign each
    resampled group, and compute shape_distance between the resampled
    groups. This avoids pseudo-replication from strided_window_nd's
    overlapping embedded windows -- shuffling at the RAW-BLOCK level
    (not the embedded-point level) is what keeps each null trial's
    "sample size" honest.
    """
    if rng is None:
        rng = np.random.default_rng(29)
    a = np.asarray(seq_a, dtype=float)
    b = np.asarray(seq_b, dtype=float)

    sv_a = compute_shape_vec(a, sensor, tau, norm_method)
    sv_b = compute_shape_vec(b, sensor, tau, norm_method)
    observed = shape_distance(sv_a, sv_b, metric)

    n_blocks_a = len(a) // block_size
    n_blocks_b = len(b) // block_size
    if n_blocks_a < 2 or n_blocks_b < 2:
        raise ValueError("block_size too large for one of the two groups "
                          "(need >=2 full blocks per group)")
    blocks_a = a[:n_blocks_a * block_size].reshape(n_blocks_a, block_size)
    blocks_b = b[:n_blocks_b * block_size].reshape(n_blocks_b, block_size)
    pooled = np.concatenate([blocks_a, blocks_b], axis=0)
    n_total_blocks = len(pooled)

    null_distances = np.empty(n_trials)
    for t in range(n_trials):
        perm = rng.permutation(n_total_blocks)
        resampled_a = pooled[perm[:n_blocks_a]].reshape(-1)
        resampled_b = pooled[perm[n_blocks_a:n_blocks_a + n_blocks_b]].reshape(-1)
        try:
            sv_ra = compute_shape_vec(resampled_a, sensor, tau, norm_method)
            sv_rb = compute_shape_vec(resampled_b, sensor, tau, norm_method)
            null_distances[t] = shape_distance(sv_ra, sv_rb, metric)
        except Exception:
            null_distances[t] = np.nan
    valid = null_distances[~np.isnan(null_distances)]
    p = float((np.sum(valid >= observed) + 1) / (len(valid) + 1)) if len(valid) else float('nan')

    return ShapeGroupTestResult(observed_distance=observed, null_distances=valid,
                                 p_value=p, n_trials=n_trials, tau=tau,
                                 norm_method=norm_method, metric=metric)


class ShapeRobustnessVerdict(Enum):
    ROBUST_DISTINCT = "ROBUST_DISTINCT"    # significant across most/all cells
    TAU_SPECIFIC = "TAU_SPECIFIC"          # significant at only one/few taus, consistent norms
    NORM_SPECIFIC = "NORM_SPECIFIC"        # significant under only one normalization
    VARIANT_SPECIFIC = "VARIANT_SPECIFIC"  # significant for only one data variant (e.g. one marker)
    UNSTABLE = "UNSTABLE"                  # scattered significant cells, no coherent pattern
    NOT_DISTINCT = "NOT_DISTINCT"          # essentially nothing significant


def shape_robustness_scan(
        variants_a: Dict[str, np.ndarray], variants_b: Dict[str, np.ndarray],
        sensor: Sensor, taus: TypingSeq[int],
        norm_methods: TypingSeq[str] = ('rank', 'robust'),
        metric: ShapeDistanceMetric = ShapeDistanceMetric.COSINE,
        block_size: int = 10, n_trials: int = 200, alpha: float = 0.05,
        rng: Optional[np.random.Generator] = None
        ) -> Tuple[Dict[Tuple[str, int, str], ShapeGroupTestResult], ShapeRobustnessVerdict]:
    """Grid-scan a shape-group comparison over named data VARIANTS (e.g.
    different markers/features) x taus x norm_methods, and classify the
    overall robustness rather than reporting any single cell in
    isolation. Every "clean" shape-comparison result in this project's
    history that was checked only at one tau turned out to be tau-
    specific once scanned properly -- this function makes that check
    mandatory. minmax is EXCLUDED from the default norm_methods (PL-22
    pathology, same as anchored_width_scan's default)."""
    if rng is None:
        rng = np.random.default_rng(29)
    if set(variants_a.keys()) != set(variants_b.keys()):
        raise ValueError("variants_a and variants_b must share the same keys")

    cells: Dict[Tuple[str, int, str], ShapeGroupTestResult] = {}
    for name in variants_a:
        for tau in taus:
            for nm in norm_methods:
                try:
                    res = shape_group_permutation_test(
                        variants_a[name], variants_b[name], sensor, tau,
                        norm_method=nm, metric=metric, block_size=block_size,
                        n_trials=n_trials, rng=rng)
                    cells[(name, tau, nm)] = res
                except Exception:
                    continue

    total = len(cells)
    if total == 0:
        return cells, ShapeRobustnessVerdict.NOT_DISTINCT
    sig = {k: v for k, v in cells.items() if v.p_value < alpha}
    frac_sig = len(sig) / total

    if frac_sig >= 0.7:
        verdict = ShapeRobustnessVerdict.ROBUST_DISTINCT
    elif frac_sig == 0:
        verdict = ShapeRobustnessVerdict.NOT_DISTINCT
    else:
        sig_variants = {k[0] for k in sig}
        sig_taus = {k[1] for k in sig}
        sig_norms = {k[2] for k in sig}
        if len(sig_variants) == 1 and len(variants_a) > 1:
            verdict = ShapeRobustnessVerdict.VARIANT_SPECIFIC
        elif len(sig_norms) == 1 and len(norm_methods) > 1:
            verdict = ShapeRobustnessVerdict.NORM_SPECIFIC
        elif len(sig_taus) <= max(1, len(taus) // 3):
            verdict = ShapeRobustnessVerdict.TAU_SPECIFIC
        else:
            verdict = ShapeRobustnessVerdict.UNSTABLE
    return cells, verdict


def shape_robustness_summary(cells: Dict[Tuple[str, int, str], ShapeGroupTestResult],
                              verdict: ShapeRobustnessVerdict, alpha: float = 0.05) -> str:
    total = len(cells)
    sig = [k for k, v in cells.items() if v.p_value < alpha]
    lines = [f"ShapeRobustnessVerdict: {verdict.value}  "
             f"({len(sig)}/{total} cells significant at alpha={alpha})"]
    for k in sorted(sig):
        name, tau, nm = k
        lines.append(f"  SIG  variant={name!r} tau={tau} norm={nm}: {cells[k].summary()}")
    return "\n".join(lines)


def shape_vs_background_distribution(
        anchor_seq: np.ndarray, background_seqs: TypingSeq[np.ndarray],
        sensor: Sensor, taus: TypingSeq[int],
        norm_methods: TypingSeq[str] = ('rank', 'robust'),
        metric: ShapeDistanceMetric = ShapeDistanceMetric.COSINE,
        block_size: int = 10, n_trials: int = 200, alpha: float = 0.05,
        rng: Optional[np.random.Generator] = None
        ) -> Tuple[List[Tuple[str, int, str]], ShapeRobustnessVerdict]:
    """PL-29c. Compare ONE anchored/near-event sequence against a
    DISTRIBUTION of many separate background sequences.

    IMPORTANT, hard-won lesson: do NOT concatenate the background
    windows into one pooled sequence and run shape_robustness_scan
    against that pool. Concatenating N unrelated windows end-to-end
    creates artificial block-composition boundaries at every splice
    point that shape_group_permutation_test's block-permutation null
    does not anticipate, and this contaminates the result -- confirmed
    directly on real earthquake data (2026-07-26): pooling gave a
    rank-only "significant" pattern, while an independent pool-vs-pool
    calibration check showed the OPPOSITE (robust-only) pattern,
    proving the pooling itself was driving the artifact, not real
    structure. The fix is this function: run the anchor against EACH
    background window SEPARATELY (pairwise), then aggregate how many
    individual comparisons come out significant. On the same data this
    resolved cleanly (individual comparisons agreed across most
    windows and across both rank AND robust).

    Returns (list of significant (background_index_label, tau, norm)
    cells, aggregate verdict) using the same fraction-based
    classification as shape_robustness_scan.
    """
    if rng is None:
        rng = np.random.default_rng(29)
    variants_a = {}
    variants_b = {}
    for i, bg in enumerate(background_seqs):
        label = f"bg{i}"
        variants_a[label] = np.asarray(anchor_seq, dtype=float)
        variants_b[label] = np.asarray(bg, dtype=float)
    cells, verdict = shape_robustness_scan(
        variants_a, variants_b, sensor, taus, norm_methods=norm_methods,
        metric=metric, block_size=block_size, n_trials=n_trials, alpha=alpha, rng=rng)
    sig = sorted(k for k, v in cells.items() if v.p_value < alpha)
    return sig, verdict


# =====================================================================
# PL-30/31/32 (v2.3, 2026-07-26): the earthquake session's "anchored
# width scan", "SoftmaxSensor temperature sweep", and "gap statistics"
# patterns, promoted from ad hoc scripts to permanent, always-available
# WCM-PL functions, per explicit user instruction that these three are
# now to be applied routinely (not re-derived from scratch each domain).
# =====================================================================

def _sample_background_windows(sequence: np.ndarray, width: int, n_bg: int = 40,
                                anchor_idx: Optional[int] = None,
                                exclude_radius: int = 0) -> List[np.ndarray]:
    """Shared background-window sampling primitive for PL-30/31, so
    their null pools are built identically. Samples up to n_bg
    non-overlapping windows of `width` samples, evenly spaced across
    `sequence`, optionally excluding a radius around anchor_idx (to
    avoid the background pool leaking the very event being tested)."""
    seq = np.asarray(sequence, dtype=float)
    n = len(seq)
    max_start = n - width
    if max_start < 0:
        return []
    stride = max(max_start // n_bg, 1)
    starts = [k * stride for k in range(n_bg) if 0 <= k * stride <= max_start]
    out = []
    for s in starts:
        end = s + width - 1
        if anchor_idx is not None and exclude_radius > 0:
            if not (end < anchor_idx - exclude_radius or s > anchor_idx + exclude_radius):
                continue
        out.append(seq[s:s + width])
    return out


@dataclass
class WidthScanResult:
    width: int
    norm_method: str
    hard_z: float
    percentile: float
    n_bg: int


def anchored_width_scan(
        sequence: np.ndarray, anchor_idx: int, widths: TypingSeq[int],
        sensor: Sensor, norm_methods: TypingSeq[str] = ('rank', 'robust'),
        n_bg: int = 40, tau: int = 1, exclude_radius: int = 0
        ) -> List[WidthScanResult]:
    """PL-30. Fix a window's END at `anchor_idx` and scan how far back
    the lookback WIDTH reaches (rather than sliding a fixed-width
    window chronologically). For each width, compute the anchored
    window's hard occupancy-shape cos_dist and compare it against an
    empirical distribution built from n_bg (default 40, the earthquake
    width-scan's own established standard -- NOT the smaller n=8 pools
    that were shown this project to give unstable/contradictory
    calibration) background windows of the same width. minmax is
    EXCLUDED from the default norm_methods (PL-22 leverage pathology).
    Returns one WidthScanResult per (width, norm_method)."""
    seq = np.asarray(sequence, dtype=float)
    out = []
    for width in widths:
        if anchor_idx - width + 1 < 0:
            continue
        anchor_window = seq[anchor_idx - width + 1: anchor_idx + 1]
        bg_windows = _sample_background_windows(seq, width, n_bg=n_bg,
                                                  anchor_idx=anchor_idx,
                                                  exclude_radius=exclude_radius)
        if len(bg_windows) < 3:
            continue
        for nm in norm_methods:
            def _hard_cosD(w):
                pts_raw = strided_window_nd(w, dim=sensor.dim, tau=tau)
                pts = _normalize_pts(pts_raw, nm)
                return sensor.cos_dist(sensor.shape_vec(sensor.assign(pts)))
            bg_vals = np.array([_hard_cosD(w) for w in bg_windows])
            obs = _hard_cosD(anchor_window)
            std = bg_vals.std()
            z = (obs - bg_vals.mean()) / std if std > 1e-12 else float('nan')
            pct = float(np.mean(bg_vals <= obs)) * 100
            out.append(WidthScanResult(width=width, norm_method=nm, hard_z=z,
                                        percentile=pct, n_bg=len(bg_windows)))
    return out


def width_scan_summary(results: TypingSeq[WidthScanResult]) -> str:
    lines = ["PL-30 anchored_width_scan results:"]
    for r in results:
        lines.append(f"  width={r.width:6d}  norm={r.norm_method:8s}  "
                      f"z={r.hard_z:7.2f}  pctile={r.percentile:5.1f}  n_bg={r.n_bg}")
    return "\n".join(lines)


@dataclass
class SoftmaxTauSweepResult:
    norm_method: str
    tau_star: float
    peak_z: float
    hard_z: float
    z_by_tau: Dict[float, float]


def softmax_peak_z_tau_sweep(
        sequence: np.ndarray, anchor_idx: int, width: int, sensor: Sensor,
        taus: TypingSeq[float] = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0),
        norm_methods: TypingSeq[str] = ('rank', 'robust'), n_bg: int = 40,
        embed_tau: int = 1) -> List[SoftmaxTauSweepResult]:
    """PL-31. Sweep SoftmaxSensor's temperature (soft_shape_vec) over
    `taus` for a single anchored window, and locate tau* as the
    argmax of the BACKGROUND-RELATIVE z(tau) curve.

    HAZARD (caught and documented after making this exact mistake
    while reconstructing the mechanism as a smoke test): tau* is NOT
    argmax of raw cosD_soft(tau) -- cos_dist under soft_shape_vec is
    monotonically NON-INCREASING in tau for both the anchor AND the
    background (softening always reduces concentration toward the
    uniform baseline), so taking the argmax of the raw curve always
    just returns the grid's smallest tau, regardless of where the
    anchor's detection advantage over background actually peaks. You
    must z-score against the background at EACH tau first, then take
    the argmax of that z(tau) curve.
    """
    seq = np.asarray(sequence, dtype=float)
    if anchor_idx - width + 1 < 0:
        raise ValueError("anchor_idx too close to sequence start for this width")
    anchor_window = seq[anchor_idx - width + 1: anchor_idx + 1]
    bg_windows = _sample_background_windows(seq, width, n_bg=n_bg, anchor_idx=anchor_idx)
    if len(bg_windows) < 3:
        raise ValueError("too few background windows for this width/n_bg")

    out = []
    for nm in norm_methods:
        def _pts(w):
            pts_raw = strided_window_nd(w, dim=sensor.dim, tau=embed_tau)
            return _normalize_pts(pts_raw, nm)

        anchor_pts = _pts(anchor_window)
        bg_pts_list = [_pts(w) for w in bg_windows]

        hard_z_num = sensor.cos_dist(sensor.shape_vec(sensor.assign(anchor_pts)))
        hard_bg = np.array([sensor.cos_dist(sensor.shape_vec(sensor.assign(p)))
                             for p in bg_pts_list])
        hard_z = (hard_z_num - hard_bg.mean()) / hard_bg.std() if hard_bg.std() > 1e-12 else float('nan')

        z_by_tau = {}
        for tau in taus:
            obs_soft = sensor.cos_dist(sensor.soft_shape_vec(anchor_pts, tau))
            bg_soft = np.array([sensor.cos_dist(sensor.soft_shape_vec(p, tau))
                                 for p in bg_pts_list])
            std = bg_soft.std()
            z_by_tau[tau] = (obs_soft - bg_soft.mean()) / std if std > 1e-12 else float('nan')

        valid = {t: z for t, z in z_by_tau.items() if not np.isnan(z)}
        if valid:
            tau_star = max(valid, key=valid.get)
            peak_z = valid[tau_star]
        else:
            tau_star, peak_z = float('nan'), float('nan')

        out.append(SoftmaxTauSweepResult(norm_method=nm, tau_star=tau_star,
                                          peak_z=peak_z, hard_z=hard_z,
                                          z_by_tau=z_by_tau))
    return out


def softmax_sweep_summary(results: TypingSeq[SoftmaxTauSweepResult]) -> str:
    lines = ["PL-31 softmax_peak_z_tau_sweep results:"]
    for r in results:
        lines.append(f"  norm={r.norm_method:8s}  hard_z={r.hard_z:7.2f}  "
                      f"tau*={r.tau_star}  peak_z={r.peak_z:7.2f}")
    return "\n".join(lines)


@dataclass
class GapStatistics:
    mean: float
    median: float
    q25: float
    std: float
    entropy: float


def compute_gap_statistics(pts: np.ndarray, sensor: Sensor) -> GapStatistics:
    """PL-32. Per-point top1-minus-top2 assignment-margin distribution
    (gap_i = d_i^(1) - d_i^(2), the mechanistic quantity behind the
    softmax-crossover tau* hypothesis: tau ~ gap is the natural scale
    where soft assignment starts to diverge meaningfully from hard).

    CAVEAT (carry forward, don't re-derive from scratch): on the
    earthquake dataset this tau*-vs-gap relationship was confirmed
    ONLY under robust normalization (best single predictor: Q25 of
    this distribution, not the mean) -- NUMERICAL tier, not
    cross-normalization STRUCTURAL. Treat any new domain/region as an
    open question, not a foregone conclusion, until independently
    re-checked.
    """
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    unit = pts / norms
    dots = unit @ sensor.vertices().T
    sorted_dots = np.sort(dots, axis=1)[:, ::-1]
    gaps = sorted_dots[:, 0] - sorted_dots[:, 1]

    assign = sensor.assign(pts)
    sv = sensor.shape_vec(assign)
    p = sv[sv > 0]
    ent = float(-(p * np.log(p)).sum())

    return GapStatistics(mean=float(gaps.mean()), median=float(np.median(gaps)),
                          q25=float(np.percentile(gaps, 25)), std=float(gaps.std()),
                          entropy=ent)


def _demo_pl29():
    """Self-test PL-29/29c against synthetic ground-truth scenarios:
    (a) two groups drawn from the SAME distribution should mostly NOT
    be shape-distinct; (b) two groups with a genuine occupancy-shape
    difference (built by biasing which vertex-directions dominate)
    should come back distinct at a reasonable alpha."""
    print("=" * 78)
    print("PL-29 self-test: shape_vec comparison machinery")
    print("=" * 78)
    rng = np.random.default_rng(2029)
    sensor = Cell24Sensor()

    same_a = rng.standard_normal(2000).cumsum()
    same_b = rng.standard_normal(2000).cumsum()
    r_null = shape_group_permutation_test(same_a, same_b, sensor, tau=1,
                                           norm_method='rank', n_trials=200, rng=rng)
    print(f"(a) same-distribution pair: {r_null.summary()}")
    assert r_null.p_value > 0.03, "REGRESSION: same-distribution pair falsely significant"

    biased = rng.standard_normal(2000) * 0.3
    biased[::7] += 4.0   # periodic large excursions bias which vertices get hit
    plain = rng.standard_normal(2000)
    r_diff = shape_group_permutation_test(biased, plain, sensor, tau=1,
                                           norm_method='rank', n_trials=200, rng=rng)
    print(f"(b) shape-biased pair:      {r_diff.summary()}")

    print()
    variants_a = {'v1': same_a, 'v2': biased}
    variants_b = {'v1': same_b, 'v2': plain}
    cells, verdict = shape_robustness_scan(variants_a, variants_b, sensor,
                                            taus=[1, 5, 10], n_trials=100, rng=rng)
    print(shape_robustness_summary(cells, verdict))
    print("=" * 78)


def _demo_pl30_31_32():
    """Mechanical self-test only (deliberately does NOT try to force a
    toy signal to reproduce the earthquake domain's specific
    qualitative pattern -- that was tried twice during development and
    failed both times, which would have meant cherry-picking a third
    synthetic signal just to get a matching headline number). Checks
    only: correct cell counts, valid percentile/z types, honest None
    on undersized background pools, and internally consistent
    tau*/peak_z bookkeeping."""
    print("=" * 78)
    print("PL-30/31/32 self-test: anchored width scan, softmax sweep, gap stats")
    print("=" * 78)
    rng = np.random.default_rng(3031)
    sensor = Cell24Sensor()
    seq = rng.standard_normal(6000).cumsum()
    anchor_idx = 5000

    widths = [50, 100, 200]
    wr = anchored_width_scan(seq, anchor_idx, widths, sensor,
                              norm_methods=('rank', 'robust'), n_bg=20)
    print(width_scan_summary(wr))
    assert len(wr) == len(widths) * 2, "REGRESSION: unexpected cell count in width scan"
    for r in wr:
        assert 0.0 <= r.percentile <= 100.0

    sr = softmax_peak_z_tau_sweep(seq, anchor_idx, 200, sensor,
                                   norm_methods=('rank', 'robust'), n_bg=20)
    print(softmax_sweep_summary(sr))
    for r in sr:
        assert r.tau_star in r.z_by_tau or np.isnan(r.peak_z)

    pts_raw = strided_window_nd(seq[anchor_idx - 200:anchor_idx], dim=sensor.dim, tau=1)
    pts = _normalize_pts(pts_raw, 'rank')
    gs = compute_gap_statistics(pts, sensor)
    print(f"PL-32 gap statistics: mean={gs.mean:.4f} median={gs.median:.4f} "
          f"q25={gs.q25:.4f} std={gs.std:.4f} entropy={gs.entropy:.4f}")
    assert gs.mean >= 0.0 and gs.std >= 0.0

    too_short = seq[:30]
    empty = anchored_width_scan(too_short, 25, [100], sensor, n_bg=20)
    assert empty == [], "REGRESSION: width scan should return nothing for an undersized pool"
    print("undersized-background-pool case correctly returns [] (not a false result)")
    print("=" * 78)


if __name__ == '__main__':
    _demo()
    _demo_pl8()
    _demo_pl9()
    _demo_pl11()
    _demo_pl13()
    _demo_pl16()
    _demo_pl17()
    _demo_pl21()
    _demo_pl22()
    _demo_pl23()
    _demo_pl24()
    _demo_pl25()
    _demo_pl26()
    _demo_pl27_28()
    _demo_pl29()
    _demo_pl30_31_32()
