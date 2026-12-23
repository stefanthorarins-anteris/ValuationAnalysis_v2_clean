"""
reviewReference.py  --  READ-ONLY human-review reference DATA artifacts.

Emits three reference artifacts for the CEO's manual review of a run's shortlist.
They are DECISION-SUPPORT DATA ONLY: nothing here feeds scoring or the ranking.

  ARTIFACT 1  RawMetricsTop100-<date>_<datasource>.csv
              One row per shipped general top-100 name (carve-on / deduped general):
              source, carve_label, AggScore, rankOfRanks_diag (the equal-weight
              DIAGNOSTIC rank-sum -- NOT a competing ranking), the RAW value of each
              playbook metric (returnOnCapitalEmployed ... CycleHeat), and -- folded
              in as ARTIFACT 3 -- a <metric>_pct column giving that name's percentile
              within its OWN cohort's full distribution.

  ARTIFACT 2  CohortMetricStats-<date>_<datasource>.csv   (LONG form)
              One row per (cohort, metric): count, mean, std, min, p10, p25, p50, p75,
              p90, max over the FULL carved + size-floored cohort membership this run --
              EVERY peer (every miner, every REIT, ...), including names that never
              reached Stage-2 scoring -- so it is a true peer benchmark, not a stat over
              the 25 top-scored names.  Median + quartiles are the headline; mean is kept
              but is fragile on small/skewed cohorts.

  ARTIFACT 3  per-name cohort percentile within that FULL cohort distribution -- folded
              into ARTIFACT 1 as <metric>_pct.

CRITICAL BOUNDARY (do not violate -- CEO-ratified):
  These artifacts are computed from a COPY of the RAW metrics captured BEFORE
  normalizeAndDropNA (postBoRank.postBoScoreRanking -> rankdic['postScoreMetric_raw'])
  and emitted AFTER scoring.  NOTHING here is EVER read back into postScoreMetric_df /
  getAggScore / normalizeAndDropNA / the ranking.  Feeding cohort means/percentiles
  into the score would be cross-sectional sector-neutralization (a cheap miner would be
  re-centered against other miners instead of scored on absolute terms), which is
  CEO-ratified OFF (risk-premium principle).  This module only READS a result dict and
  WRITES CSVs.  It is also DISTINCT from carveOut.COHORT_WEIGHTS (within-cohort side-list
  reweighting) -- it must never become a backdoor to cross-sectional neutralization.

CURRENCY GUARD (ARTIFACT 2/3):
  Distributions are computed ONLY over currency-INVARIANT ratios/scores -- the
  PLAYBOOK_METRICS allow-list (margins / returns / yields / growth / Piotroski /
  Altman-Z / moatScore / CycleHeat).  Absolute-currency fields (price, marketCap) are
  never even present in the metric frame, and currency-denominated scorer inputs that
  ARE present (EPStoEPSmean in per-share earnings units; marketCapRevQuants, a pool
  rank) are deliberately EXCLUDED by the allow-list.  A cohort mixes GBp / USD / CAD, so
  aggregating an absolute-currency field would be meaningless.

  `grahamNumberToPrice` USED TO BE LISTED HERE AS CURRENCY-DENOMINATED.  It is not, and
  this header was the side that was wrong -- see register D-10 (resolved 2026-08-05).
"""

import os
import sys

import numpy as np
import pandas as pd

import list_order as lo

# The playbook metrics, in ARTIFACT-1 column order.  Every one is currency-INVARIANT.
# This IS the allow-list: ARTIFACT 2/3 only ever touch these, so absolute-currency /
# currency-denominated scorer inputs (price, marketCap, EPStoEPSmean, marketCapRevQuants,
# BoScore, DcfToPrice, priceGrowth, grahamNumberToPrice) can never leak into a cohort
# distribution.
#
# `shareCountChange` / `longTermDebtChange` ADDED 2026-08-04 (E-2).  Both are dimensionless
# (a count over a count; a difference of two stock/stock ratios), so both are admissible under
# the currency-invariance rule above.  They are added because they carry 0.30 of the FIN-1
# vector between them, and without them a FIN-1 review page explained only 55.0% of its own
# score -- see `assert_allow_list_covers_the_weighted_metrics` for the measured coverage and the
# guard that now keeps this list tied to the weight vector.
#
# `grahamNumberToPrice` ADDED 2026-08-05 (register D-10).  The module header used to list it
# among the currency-denominated inputs while METRIC_BASIS called it unitless; only one could
# be right and the HEADER was wrong.  grahamNumber = sqrt(22.5 * EPS_ttm * BVPS) has units of
# sqrt(currency^2 / share^2) = CURRENCY PER SHARE, and `price` is currency per share, so the
# currency cancels exactly.  The decisive argument is not the algebra but the COMPANY IT
# KEEPS: `bVpRatio` and `tbVpRatio` are the SAME FORM -- a per-share statement quantity over
# price -- and both have always been on this list.  Excluding only grahamNumberToPrice was
# internally inconsistent, not conservative.  It carries real Stage-2 weight (P-E Tier 3), so
# leaving it off the page left part of the score unexplained.
PLAYBOOK_METRICS = [
    'returnOnCapitalEmployed', 'returnOnEquity', 'RoA', 'grossProfitMargin',
    'freeCashFlowYield', 'currentRatio', 'earnYield', 'revenueGrowth',
    'incomeQuality', 'Altman-Z', 'Piotroski', 'bVpRatio', 'tbVpRatio',
    'grahamNumberToPrice',
    'freeCashFlowPerShareGrowth', 'moatScore', 'CycleHeat',
    'shareCountChange', 'longTermDebtChange',
    'interestCoverage', 'navPerShareGrowth',
    #  2026-12-16: the unusual-earnings pair (scoringWeights B.5c) -- both dimensionless.
    'earningsVsHistory', 'nonOperatingShare',
]

# Fields that must NEVER be aggregated as a cohort distribution (absolute-currency or
# currency-denominated).  Kept as an explicit assertion target so a future edit that
# widens the metric set trips the guard rather than silently neutralizing by currency.
_CURRENCY_ABSOLUTE_DENY = {
    'price', 'marketCap', 'EPStoEPSmean', 'marketCapRevQuants',
}


#  WEIGHTED METRICS DELIBERATELY OUTSIDE THE ALLOW-LIST, each with its reason.
#
#  This is NOT `_CURRENCY_ABSOLUTE_DENY` and must not be conflated with it: that set answers
#  "may this be aggregated as a cohort DISTRIBUTION", which is a narrower question.  This set
#  answers "is this metric's absence from the review page a DECISION".  Written out separately
#  and per-metric so that the coverage guard below cannot be satisfied by quietly widening a
#  set -- every entry has to carry a reason a reader can disagree with.
_ALLOW_LIST_EXEMPT = {
    'marketCapRevQuants':
        'a POOL-RELATIVE size quartile code, and deny-listed as currency-denominated '
        '(_CURRENCY_ABSOLUTE_DENY): a cohort mixing GBp/SEK/USD cannot have its market-cap '
        'quartiles compared. STATED RESIDUAL, not a clean pass -- a FIN-1 page still cannot '
        'show the 0.15 this metric carries there.',
    'EPStoEPSmean':
        'in per-share EARNINGS units, so it is currency-denominated and already in '
        '_CURRENCY_ABSOLUTE_DENY.',
    'BoScore': 'w = 0 in every vector since E-2 -- nothing to explain.',
    'DcfToPrice': 'w = 0.000 (deliberately zeroed; no point-in-time DCF exists).',
    'priceGrowth': 'w = 0.000 (deliberately zeroed; uncorrected semi-annual level bias).',
}


def allow_list_coverage(weights=None):
    """How much of a pool's WEIGHT the playbook allow-list actually explains, per pool.

    THE GAP THIS EXISTS TO MAKE LOUD (added 2026-08-04, E-2).  `PLAYBOOK_METRICS` is a
    hand-maintained allow-list and NOTHING tied it to the weight vector, so a metric could
    carry real weight and simply never appear on the review page that is supposed to justify
    the pick.  It was not hypothetical: measured before E-2's two metrics were added, FIN-1
    explained only 55.0% of its own score -- and 45%, not 30%, because `marketCapRevQuants` was
    ALREADY absent (it is deny-listed as currency-denominated, which is correct for a cohort
    DISTRIBUTION but still leaves the page unable to explain that weight).

    Returns {pool: (covered_fraction, [uncovered metrics, worst first])}.  `moatScore` is in the
    allow-list but is not a weighted metric, so it never counts against coverage.
    """
    import scoringWeights as sw
    allow = set(PLAYBOOK_METRICS)
    vectors = dict(general=sw.DEPLOYED)
    vectors.update({label: sw.COHORT_WEIGHTS[label] for label in sw.COHORT_LABELS})
    if weights is not None:
        vectors = dict(weights)
    out = {}
    for pool, vec in vectors.items():
        total = sum(abs(float(w)) for w in vec.values())
        if total <= 0:
            out[pool] = (1.0, [])
            continue
        missing = {k: abs(float(w)) for k, w in vec.items()
                   if k not in allow and abs(float(w)) > 0}
        covered = 1.0 - sum(missing.values()) / total
        out[pool] = (covered, sorted(missing, key=lambda k: -missing[k]))
    return out


def assert_allow_list_covers_the_weighted_metrics(min_covered=0.80, exempt=None):
    """Raise when a weighted metric is absent from the review page WITHOUT a stated reason,
    or when a pool's coverage falls below `min_covered`.

    Two distinct failures, deliberately both here.  The first is the silent one that motivated
    this: a metric acquires weight and nobody adds it to the hand-maintained allow-list, so the
    page that justifies a pick cannot show part of the score.  The second is a floor, for the
    case where every absence IS reasoned but they add up.

    `exempt` defaults to `_ALLOW_LIST_EXEMPT`, whose entries each carry a reason -- read them
    before trusting a green result, because two are STATED RESIDUALS rather than clean
    exclusions (`marketCapRevQuants` in FIN-1, and `grahamNumberToPrice`, whose exclusion rests
    on a contradiction inside this module).

    `min_covered` is a floor on a KNOWN-INCOMPLETE list, NOT a target -- do not read 0.80 as
    "80% is fine".  Measured after E-2 registered its two metrics: general 85.5%, Mining 83.7%,
    REIT 85.3%, FIN-1 85.0%, FIN-2 85.7%, FIN-3 83.9%.  FIN-1 was **55.0%** before, which is
    the size of the hole this guard exists to prevent recurring.
    """
    exempt = set(exempt if exempt is not None else _ALLOW_LIST_EXEMPT)
    coverage = allow_list_coverage()
    problems = []
    for pool, (covered, missing) in sorted(coverage.items()):
        unexplained = [m for m in missing if m not in exempt]
        if unexplained:
            problems.append('%s: %.1f%% covered, carries weight but is NEITHER in the '
                            'allow-list NOR exempt with a reason: %s'
                            % (pool, 100 * covered, unexplained))
        elif covered < min_covered:
            problems.append('%s: only %.1f%% covered (floor %.1f%%); every absence is '
                            'reasoned but they now add up to more than the floor allows: %s'
                            % (pool, 100 * covered, 100 * min_covered, missing))
    if problems:
        raise AssertionError(
            'reviewReference.PLAYBOOK_METRICS has drifted off the weight vector -- a review '
            'page cannot explain its own pick:\n  ' + '\n  '.join(problems)
            + '\nAdd them to PLAYBOOK_METRICS (AND to generate_presentation.PLAYBOOK_METRICS, '
              'which is a second copy), or add an _ALLOW_LIST_EXEMPT entry WITH A REASON. Do '
              'not widen the exemption set without one.')
    return {pool: cov for pool, (cov, _m) in coverage.items()}

_ALL_COHORTS = ['general', 'REIT', 'Mining', 'Materials', 'InvestmentVehicle',
                'FinManager', 'BalanceSheetFin', 'EnergyShipping']

# postBmRankingDict keys among the currency-invariant playbook set (grahamNumberToPrice
# is a postBm key but is NOT in PLAYBOOK_METRICS, so it is excluded here).
_CI_BM_KEYS = ['RoA', 'earnYield', 'bVpRatio', 'revenueGrowth', 'incomeQuality',
               'returnOnEquity', 'returnOnCapitalEmployed', 'currentRatio',
               'grossProfitMargin']


# --------------------------------------------------------------------------- #
#  Full-membership raw-metric computation (from cdx_df; scales to the universe) #
# --------------------------------------------------------------------------- #
def _pool_raw_fast(sources, cdx_df, nq=16, pool=None):
    """Compute the currency-invariant playbook metrics (all of PLAYBOOK_METRICS except
    moatScore, which is merged separately) for `sources`, straight from cdx_df.

    Uses the SAME stage2_metrics functions as the live scorer and the certified offline
    PIT loop (stage2_pit._stage2_metric_loop_offline) -- so the values are bit-for-bit
    identical (verified: max abs diff 0.0) -- but builds the frame in O(n) via a single
    groupby('source') instead of that loop's O(n^2) per-row .loc assignment.  This is
    what lets the cohort distributions cover the FULL carved+size-floored membership
    (thousands of names) rather than just the Stage-2-scored subset.

    `pool`: the list these names are on, or {source: list}: a few metrics have another window
    on one list (stage2_metrics.NEWEST_ONLY).

    None of these metrics is pool-relative (each is a per-ticker reduction over the
    name's own history), so a name's value is identical whether computed over the scored
    pool or the full membership -- only marketCapRevQuants would differ, and that
    pool-rank field is deliberately NOT a playbook metric.
    """
    import stage2_metrics as sm
    import createDicts as cdic
    import reporting_period as rp

    postBm, _postNew = cdic.getPostDict()
    sub = cdx_df[cdx_df['source'].isin(set(sources))].copy()
    if sub.empty:
        return pd.DataFrame(columns=['source'])
    sub['date'] = pd.to_datetime(sub['date'], errors='coerce')
    sub = sub.sort_values(['source', 'date'], ascending=[True, False])   # newest-first
    # Period-aware, exactly as the live scorer: these are the RAW values the CEO reads
    # beside the ranking, so they must be computed on the same windows that produced the
    # score -- otherwise a semi-annual name's displayed metric would not match its own
    # AggScore input.
    freq_map = rp.frequency_by_source(sub)
    rows = []
    for src, t in sub.groupby('source', sort=False):
        r = {'source': src}
        _rpy = rp.rows_per_year(freq_map, src)
        _pool = pool.get(src) if isinstance(pool, dict) else pool
        for k in _CI_BM_KEYS:
            r[k] = sm.postbm_metric(k, postBm[k]['eqMet'], t, sm.scoring_window(k, _pool, nq),
                                    rpy=_rpy)
        r['freeCashFlowYield'] = sm.free_cash_flow_yield(t.freeCashFlow, t.marketCap,
                                                        nq, rpy=_rpy, tempcdx=t)
        r['freeCashFlowPerShareGrowth'] = sm.free_cash_flow_per_share_growth(
            t.freeCashFlow, t.weightedAverageShsOut, nq, rpy=_rpy, tempcdx=t)
        r['tbVpRatio'] = sm.tbv_p_ratio(t, sm.scoring_window('tbVpRatio', _pool, nq), rpy=_rpy)
        r['Altman-Z'] = sm.altman_z(t, rpy=_rpy)
        r['Piotroski'] = sm.piotroski(t, rpy=_rpy)
        #  E-2's two extracted Piotroski components.  They carry 0.30 of the FIN-1 vector, so
        #  the reference artifact has to show them or a FIN-1 page cannot explain its own score.
        r['shareCountChange'] = sm.share_count_change(t, rpy=_rpy)
        r['longTermDebtChange'] = sm.long_term_debt_change(t, rpy=_rpy)
        #  2026-08-06.  `interestCoverage` carries 0.060 of the general vector (S Tier 1) and
        #  `navPerShareGrowth` 0.090 of FIN-1's -- both large enough that a review page without
        #  them cannot explain its own score.
        r['interestCoverage'] = sm.interest_coverage(t, nq, rpy=_rpy)
        r['navPerShareGrowth'] = sm.nav_per_share_growth(t, nq, rpy=_rpy)
        # rpy passed for lockstep with the live scorer (fix 2026-07-30) -- every other metric
        # on these lines already scales its window to the filer's frequency; CycleHeat was the
        # one that did not, so the reference artifact reported a different h than the deck.
        r['CycleHeat'] = sm.cycleheat(t, rpy=_rpy)
        #  2026-12-16: the unusual-earnings pair -- the SAME shared functions the scorer calls.
        #  MEASURED VALUES ONLY (delta review D-2): an unmeasurable cell is NaN (blank marker,
        #  and absent from the peer distribution), with `<col>_reason` saying why.  The fill
        #  the scorer charges for it is never shown as a value.
        for _ue_col in sm.UE_SCORING_FILL_COLUMNS:
            _sv, _raw, _why = sm.ue_metric_for_scoring(_ue_col, t)
            r[_ue_col] = _raw
            r[_ue_col + '_reason'] = _why
        rows.append(r)
    return pd.DataFrame(rows)


def full_membership_pools(membership, cdx_df, moatdf=None, nq=16):
    """dist_pools = {cohort_label: full-membership raw metric df} computed from cdx_df.

    membership : {cohort_label: [source, ...]} -- the FULL carved + size-floored
                 membership per cohort (every peer, incl. names never Stage-2-scored).
    Returns pools ready for cohort_stats_long / percentile distributions, with moatScore
    merged on where available.
    """
    pools = {}
    for label, sources in membership.items():
        if sources:
            pools[label] = _pool_raw_fast(sources, cdx_df, nq=nq, pool=label)
    return _merge_moat(pools, moatdf)


# --------------------------------------------------------------------------- #
#  Percentile helper (scipy-free; matches scipy.percentileofscore kind='mean') #
# --------------------------------------------------------------------------- #
def _percentile_of(dist, value):
    """Percentile of `value` within 1-D array-like `dist` (NaNs dropped).

    Equivalent to scipy.stats.percentileofscore(dist, value, kind='mean'):
    the average of the 'weak' (<=) and 'strict' (<) ranks, in [0, 100].
    Returns NaN when `value` is NaN or the distribution is empty.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    a = np.asarray(dist, dtype='float64')
    a = a[~np.isnan(a)]
    n = a.size
    if n == 0:
        return np.nan
    strict = np.count_nonzero(a < value)
    weak = np.count_nonzero(a <= value)
    return 100.0 * (strict + weak) / (2.0 * n)


# --------------------------------------------------------------------------- #
#  Core builders (path-agnostic: driven by raw_pools + the shipped ranking)   #
# --------------------------------------------------------------------------- #
def _finite_series(s):
    """Coerce to numeric and map +/-inf to NaN.

    The RAW capture is taken BEFORE normalizeAndDropNA, which is exactly where the
    scorer replaces inf with NaN (an undefined ratio, e.g. bVpRatio = 1/pbRatio when
    pbRatio == 0).  The reference distributions and displayed raw values mirror that:
    inf becomes blank, so a single divide-by-zero row can't turn a cohort's mean / max /
    p90 into inf.  This is the SAME inf handling the scorer applies -- not a new rule.
    """
    return pd.to_numeric(s, errors='coerce').replace([np.inf, -np.inf], np.nan)


def _present_metrics(df):
    """PLAYBOOK_METRICS actually present in `df` (order preserved). Also asserts no
    currency-absolute field sneaks into the working set."""
    cols = set(df.columns)
    present = [m for m in PLAYBOOK_METRICS if m in cols]
    leaked = _CURRENCY_ABSOLUTE_DENY & set(present)
    assert not leaked, ("reviewReference currency guard: absolute-currency field(s) %s "
                        "must never be aggregated" % sorted(leaked))
    return present


def cohort_stats_long(raw_pools):
    """ARTIFACT 2: LONG-form (cohort, metric, count, mean, std, min, p10, p25, p50,
    p75, p90, max) over each pool's raw values.

    raw_pools : dict {cohort_label: DataFrame with 'source' + raw metric columns}.
    Only currency-invariant PLAYBOOK_METRICS present in a pool are aggregated.
    """
    rows = []
    for cohort in _ALL_COHORTS:
        df = raw_pools.get(cohort)
        if df is None or df.empty:
            continue
        for metric in _present_metrics(df):
            s = _finite_series(df[metric]).dropna()
            if s.empty:
                continue
            arr = s.to_numpy(dtype='float64')
            rows.append({
                'cohort': cohort,
                'metric': metric,
                'count': int(arr.size),
                'mean': float(np.mean(arr)),
                'std': float(np.std(arr, ddof=1)) if arr.size >= 2 else np.nan,
                'min': float(np.min(arr)),
                'p10': float(np.percentile(arr, 10)),
                'p25': float(np.percentile(arr, 25)),
                'p50': float(np.percentile(arr, 50)),
                'p75': float(np.percentile(arr, 75)),
                'p90': float(np.percentile(arr, 90)),
                'max': float(np.max(arr)),
            })
    return pd.DataFrame(rows, columns=['cohort', 'metric', 'count', 'mean', 'std',
                                       'min', 'p10', 'p25', 'p50', 'p75', 'p90', 'max'])


#  An unmeasurable unusual-earnings cell is published BLANK with `<col>_reason` beside it
#  (delta review D-2; round-2 check R2-1).  A blank cell with no recorded reason -- an older
#  pickle, a caller that threads none -- says so in words; it is never blank-with-nothing.
UE_REASON_NOT_RECORDED = 'reason not recorded in this pickle'
UE_REASON_DERIVED_SUFFIX = ' (derived at replay)'


def _carry_ue_reasons(out, general_raw, metrics_present):
    """`out` with `<col>_reason` placed right after each unusual-earnings column it shows.

    Taken from `general_raw` when it carries the reason; otherwise '' for a measured cell and
    UE_REASON_NOT_RECORDED for a blank one.  A reason on a measured cell ('' = computed) stays
    ''.  Non-UE columns are untouched."""
    import stage2_metrics as sm
    for m in [c for c in sm.UE_SCORING_FILL_COLUMNS if c in metrics_present]:
        rc = m + '_reason'
        if rc in general_raw.columns:
            why = out['source'].map(general_raw.drop_duplicates('source')
                                    .set_index('source')[rc])
        else:
            why = pd.Series(np.nan, index=out.index, dtype=object)
        blank = out[m].isna()
        known = why.notna() & ~why.astype(str).isin(['', 'not recorded', 'nan'])
        #  blank: its reason, else not-recorded (never blank-with-nothing); measured: ''.
        why = pd.Series(np.where(blank, np.where(known, why.astype(str),
                                                 UE_REASON_NOT_RECORDED), ''),
                        index=out.index, dtype=object)
        if rc in out.columns:
            out = out.drop(columns=[rc])
        out.insert(list(out.columns).index(m) + 1, rc, why.astype(object).values)
    return out


def attach_ue_reasons(raw_pool, reasons_df=None, cdx_df=None):
    """(raw_pool with `<col>_reason` columns, how) for the unusual-earnings pair.

    reasons_df : the run's `postScoreMetric_reasons` (live, or a pickle that saved it) --
                 mapped by source onto a COPY (not merged), so the frame keeps its basis
                 stamp and order.  how = 'recorded'.
    cdx_df     : for a pickle WITHOUT recorded reasons -- the reasons are DERIVED at replay by
                 the same `stage2_metrics.ue_metric_for_scoring` the run used, over the
                 pickle's own cdx.  A cell whose derived reason is not '' is BLANKED (an
                 older raw snapshot held the scoring fill there, which reads like a measured
                 number) and the reason says it was derived.  A name the cdx cannot rebuild
                 reads UE_REASON_NOT_RECORDED.  how = 'derived'.
    Neither    : returned as is; `raw_top_table` then labels blank cells not-recorded.
                 how = 'not recorded'.
    """
    import stage2_metrics as sm
    if raw_pool is None or 'source' not in getattr(raw_pool, 'columns', []):
        return raw_pool, 'not recorded'
    cols = [c for c in sm.UE_SCORING_FILL_COLUMNS if c in raw_pool.columns]
    if not cols:
        return raw_pool, 'not recorded'
    if reasons_df is not None and 'source' in getattr(reasons_df, 'columns', []):
        add = [c for c in reasons_df.columns if c != 'source' and c not in raw_pool.columns]
        if add:
            raw_pool = raw_pool.copy()
            m = reasons_df.drop_duplicates('source').set_index('source')
            for c in add:
                raw_pool[c] = raw_pool['source'].map(m[c])
        return raw_pool, 'recorded'
    if cdx_df is None:
        return raw_pool, 'not recorded'
    derived = _pool_raw_fast(list(raw_pool['source']), cdx_df)
    raw_pool = raw_pool.copy()
    for c in cols:
        rc = c + '_reason'
        if rc not in derived.columns:
            raw_pool[rc] = UE_REASON_NOT_RECORDED
            continue
        why = raw_pool['source'].map(derived.drop_duplicates('source')
                                     .set_index('source')[rc])
        blank = why.notna() & (why.astype(str) != '')
        raw_pool.loc[blank.values, c] = np.nan
        raw_pool[rc] = [UE_REASON_NOT_RECORDED if (w is None or (isinstance(w, float)
                                                                  and np.isnan(w)))
                        else ('' if w == '' else str(w) + UE_REASON_DERIVED_SUFFIX)
                        for w in why]
    return raw_pool, 'derived'


def raw_top_table(top_rank_df, labels, dist_pools, top_raw_pool=None,
                  with_percentiles=True):
    """ARTIFACT 1 (+ ARTIFACT 3 folded in as <metric>_pct).

    top_rank_df  : the SHIPPED general ranking (postRank head(100)); must carry
                   'source', 'AggScore', 'rankOfRanks_diag' and optionally 'moatScore'.
    labels       : Series source -> carve_label (carve['labels']); None (pre-carve).
    dist_pools   : dict cohort_label -> FULL-membership raw metric DataFrame.  Used ONLY
                   for the ARTIFACT-3 percentile distributions (every peer).
    top_raw_pool : the raw metric DataFrame that supplies the DISPLAYED top-100 RAW
                   values (the live scorer's capture, postScoreMetric_raw).  When None,
                   falls back to dist_pools['general'] (which contains the top-100 with
                   identical values -- the metrics are per-ticker, pool-independent).
    with_percentiles : if True, add a <metric>_pct column per playbook metric giving the
                   name's percentile within its OWN cohort's FULL distribution (ARTIFACT 3).

    The RAW metric values come from top_raw_pool / dist_pools (never from top_rank_df,
    whose metric columns are the post-normalize z-scores).  Each unusual-earnings column
    shown is followed by `<col>_reason` (`_carry_ue_reasons`; R2-1).
    """
    general_raw = top_raw_pool if top_raw_pool is not None else dist_pools.get('general')
    if general_raw is None or general_raw.empty:
        raise ValueError("raw_top_table: need a general raw pool "
                         "(top_raw_pool or dist_pools['general'])")

    # NB: moatScore is deliberately NOT taken here -- it is sourced from the raw pool
    # (below) when present, with a top_rank_df fallback, so it never collides in the
    # merge that follows.
    keep = ['source']
    for c in (*lo.score_columns(top_rank_df), 'AggScore', 'rankOfRanks_diag', 'rankOfRanks'):
        if c in top_rank_df.columns and c not in keep:
            keep.append(c)
    out = top_rank_df[keep].copy().reset_index(drop=True)

    # carve_label per name (pre-carve -> a single sentinel so the column is never blank).
    if labels is not None:
        out.insert(1, 'carve_label', out['source'].map(labels).fillna('general'))
    else:
        out.insert(1, 'carve_label', '(pre-carve)')
    #  Which score ordered the rows, and why if it is a fallback; absent when it is AggScore.
    if lo.agg_is_information(top_rank_df):
        out['order_basis'] = lo.basis_text(top_rank_df)

    # RAW playbook metric values, joined from the general raw pool by source.
    metrics_present = _present_metrics(general_raw)
    raw_block = general_raw[['source'] + metrics_present].copy()
    for m in metrics_present:                      # mirror the scorer's inf -> NaN
        raw_block[m] = _finite_series(raw_block[m])
    out = out.merge(raw_block, on='source', how='left')
    out = _carry_ue_reasons(out, general_raw, metrics_present)

    # moatScore raw column: the raw-pool merge above already brought it in when the pool
    # carried it (moatScore is in PLAYBOOK_METRICS).  Otherwise fall back to the shipped
    # ranking's merged moatScore, and finally to NaN -- so ARTIFACT 1 ALWAYS carries a
    # moatScore column (schema stability across live / recompute paths).
    if 'moatScore' not in out.columns:
        if 'moatScore' in top_rank_df.columns:
            out = out.merge(top_rank_df[['source', 'moatScore']].drop_duplicates('source'),
                            on='source', how='left')
        else:
            out['moatScore'] = np.nan

    if with_percentiles:
        # ARTIFACT 3: percentile of each name's raw metric within its OWN cohort's FULL
        # distribution (from dist_pools[label] -- every carved+floored peer).  Top-100
        # names are general-pool names, so the distribution is the full general pool; the
        # per-cohort lookup stays general-keyed so it remains correct if a non-general
        # name ever appears.
        dist_cache = {}

        def _dist(cohort, metric):
            key = (cohort, metric)
            if key not in dist_cache:
                pool = dist_pools.get(cohort)
                if pool is None or metric not in pool.columns:
                    dist_cache[key] = np.array([], dtype='float64')
                else:
                    dist_cache[key] = _finite_series(
                        pool[metric]).dropna().to_numpy('float64')
            return dist_cache[key]

        for metric in metrics_present:
            pct_vals = []
            for _, r in out.iterrows():
                cohort = r['carve_label'] if r['carve_label'] in dist_pools else 'general'
                pct_vals.append(_percentile_of(_dist(cohort, metric), r.get(metric)))
            out[metric + '_pct'] = pct_vals

    return out


def build(dist_pools, top_rank_df, labels, top_raw_pool=None, with_percentiles=True):
    """Build (artifact1_df, artifact2_df).

    dist_pools   : FULL-membership raw pools -> ARTIFACT 2 stats + ARTIFACT 3 percentiles.
    top_raw_pool : the scored-capture general pool -> ARTIFACT 1 displayed raw values
                   (None -> use dist_pools['general']).
    """
    art2 = cohort_stats_long(dist_pools)
    art1 = raw_top_table(top_rank_df, labels, dist_pools, top_raw_pool=top_raw_pool,
                         with_percentiles=with_percentiles)
    return art1, art2


# --------------------------------------------------------------------------- #
#  moatScore merge helper                                                     #
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
#  BASIS MARKER (review R-N4, 2026-07-25)                                     #
# --------------------------------------------------------------------------- #
# These CSVs carry the metric values EXACTLY as the scorer computed them: on the
# source's own REPORTING PERIOD (a quarter, or a half for a semi-annual filer).  The HTML
# presentation annualizes selected flow metrics for display, so the SAME column name can
# show a different number in the two artifacts -- e.g. IMPP 0.02706 here vs 0.108243 in
# the HTML (x4).  Neither is wrong; they are different bases, and until now nothing said
# so, which is the whole defect: a reader comparing the two silently concludes one is
# broken.
#
# Chosen fix: a `metric_basis` COLUMN appended to every row.  Picked over suffixing the
# affected column names (`_perQ`) because (a) renaming columns breaks every existing
# consumer of these CSVs and the backtest harness keys off the names, and (b) it would
# require me to enumerate exactly which metrics the HTML annualizes -- and that file is
# under concurrent edit by the presentation dev, so any list I hard-coded here could be
# stale the moment I wrote it.  A single self-describing column is accurate regardless of
# what the HTML does, and appending it (rather than inserting) leaves positional readers
# untouched.  It is also the pattern already used for `band_selection` in the market-cap
# band CSVs, so it is not a new convention.
# PER-COLUMN bases (review S6 / domain N2, corrected 2026-07-26).  The first version of
# this marker made ONE blanket claim -- "per-reporting-period, NOT annualized" -- over a
# frame that carries THREE different bases, so it mislabelled the very columns it was added
# to disambiguate.  What is actually true, column by column:
#
#   per-QUARTER-equivalent : the five flow/stock metrics are multiplied by
#       per_quarter_factor(rpy), so EVERY source is on a common per-quarter basis -- a
#       semi-annual filer's value is NOT per-half.
#   trailing-FULL-YEAR     : Altman-Z's x3/x5 are trailing-year sums.
#   annual YoY             : the growth metrics compare against one year earlier.
#   per-period / unitless  : everything else (stocks, ratios of same-period flows, counts).
#
# The HTML presentation annualizes selected flow metrics for display, so a column here can
# differ from the same-named column there by ~4x.  Emitted as a `metric_basis` LEGEND ROW
# rather than as a per-row column: one row per artifact, keyed by column name, so it stays
# accurate as columns change and costs one row instead of one wide column on every row.
METRIC_BASIS = {
    'RoA': 'per-quarter-equivalent (x per_quarter_factor)',
    'earnYield': 'per-quarter-equivalent (x per_quarter_factor)',
    'returnOnEquity': 'per-quarter-equivalent (x per_quarter_factor)',
    'returnOnCapitalEmployed': 'per-quarter-equivalent (x per_quarter_factor)',
    'freeCashFlowYield': 'per-quarter-equivalent (x per_quarter_factor)',
    'Altman-Z': 'x3/x5 trailing FULL-YEAR sums; x1/x2/x4 point-in-time stocks',
    'revenueGrowth': 'annual YoY (rpy rows back)',
    'freeCashFlowPerShareGrowth': 'COMPOUND ANNUAL rate between two trailing-YEAR '
                                  'FCF-per-share sums (newest full year vs the oldest one '
                                  'in the window); both legs required POSITIVE, else '
                                  'refused -- NOT a mean of per-quarter YoY ratios, which '
                                  'is what this said until 2026-10-05',
    'Piotroski': 'count 0-9 (unitless)',
    'shareCountChange': 'annual YoY fractional change in share count (unitless); '
                        'POSITIVE = dilution, and the weight is NEGATIVE',
    'longTermDebtChange': 'annual YoY change in the longTermDebt/totalAssets ratio '
                          '(unitless); POSITIVE = leverage added, and the weight is NEGATIVE',
    'interestCoverage': 'operatingIncome / interestExpense over the scoring window '
                        '(unitless, x-covered); same-period flow/flow, so NOT annualized. '
                        'Rows with interestExpense <= 0 are REFUSED, not scored as infinite '
                        '-- a debt-free name has no coverage ratio',
    'navPerShareGrowth': 'PROXY -- annualised growth of BOOK VALUE PER SHARE over the '
                         'scoring window (unitless rate/yr). The NAV leg is GAAP book '
                         'equity per share: EXACT only for ASC-946 investment companies '
                         'and an APPROXIMATION for every other vehicle. It is NOT a '
                         'fund-published NAV and NOT a price-to-NAV discount (that level '
                         'is bVpRatio); it asks whether the stated NAV COMPOUNDS. '
                         'Non-positive or absent endpoints are REFUSED',
    'CycleHeat': 'self-normalised z, capped [-3,3] (unitless)',
    'earningsVsHistory': 'trailing-year net income minus the median of up to 10 prior one-year '
                         'sums, over their mean absolute value (unitless; HIGHER = more '
                         'windfall-like; a PENALTY, weight -0.05 in the deployed general '
                         'vector since 2026-12-20, 0 in the cohort vectors). '
                         'Missing for a data reason (gap, zero denominator) is FILLED at 1.1537, '
                         'the typical charge. Fewer than 3 prior years '
                         'is FILLED at 2.341, the screened-universe p90 -- short history costs. '
                         'A filled value is SCORED, never shown: the cell is blank and '
                         'earningsVsHistory_reason says why',
    'nonOperatingShare': '(pre-tax income - operating income) / |pre-tax income| over the '
                         'trailing year (unitless; POSITIVE = profit from below the operating '
                         'line; a PENALTY, weight -0.035 in the deployed general vector since '
                         '2026-12-20, 0 in the cohort vectors; charged only ABOVE ZERO). '
                         'Not measurable (no valid trailing year, a missing leg, zero pre-tax '
                         'income) is FILLED at 0.0980, the typical charge -- scored, never '
                         'shown: the cell is blank and nonOperatingShare_reason says why',
    'grahamNumberToPrice': 'ratio of trailing-year Graham to price (unitless)',
    #  =========================================================================== #
    #  THESE THREE NAME THEIR **WINDOW**, NOT JUST THEIR DIMENSION                  #
    #  (reviewer S2-4, 2026-09-07)                                                  #
    #  =========================================================================== #
    #  All three used to read `'stock/stock ratio (unitless)'`, which names the
    #  DIMENSION and says nothing about the window -- so the legend could not
    #  disambiguate the one thing a reader actually collides with.
    #
    #  THE CASE, MEASURED ON THE SHIPPED 2026-09-01 RUN.  `MGY` publishes THREE
    #  current ratios across three artifacts, all from the SAME panel column:
    #
    #      RawMetricsTop100  1.8197  mean of the newest 16 rows of `currentRatio`
    #      AggScoreTop100    0.9591  newest row, totalCurrentAssets/totalCurrentLiabs
    #      deck              0.96    the CSV's number, printed RED (< 1.0)
    #      PresentationTop20 1.5361  FMP's FY2025 annual row (fixed by Q-96)
    #
    #  Reproduced exactly: `sm.postbm_metric('currentRatio', 'currentRatio', panel, 16,
    #  rpy=4)` = 1.819686577417519, and the newest 20 vendor rows begin
    #  0.9591, 1.1003, 1.5361, ... -- so the run's own vendor field AGREES with our
    #  quotient on the newest row (both 0.9591) and every divergence in sight is a
    #  DIFFERENT WINDOW OF ONE COLUMN.  A four-year mean of a deteriorating liquidity
    #  series reads healthy while the current quarter is a red flag, and the legend
    #  said only "unitless".
    #
    #  THE NUMBER IS NOT ASSERTED HERE, IT IS PINNED.  The window is
    #  `reporting_period.scale_window(stage2_metrics.window_quarters(key, nq), rpy)`,
    #  i.e. the run's own `-nrperiods` scaled to the filer's frequency -- so `16` is the
    #  DEFAULT and not a constant.  `test_display_basis.
    #  test_the_METRIC_BASIS_window_MATCHES_the_stage2_registry` recomputes it from the
    #  registry and fails if this text goes stale, which is the same
    #  duplicate-and-enforce trade `conftest` makes for its guarded paths.
    'bVpRatio': ('stock/stock ratio (unitless) -- MEAN over the Stage-2 SCORING WINDOW '
                 '(STAGE2_METRIC_SPEC window basis `scoring`: the run\'s -nrperiods, '
                 'rpy-scaled; 16 rows on a quarterly filer at the default). NOT a '
                 'point-in-time reading, and NOT the reciprocal of any published P/B. '
                 'EXCEPT on the InvestmentVehicle list: the newest report alone'),
    'tbVpRatio': ('stock/stock ratio (unitless) -- MEAN over the Stage-2 SCORING WINDOW '
                  '(as bVpRatio: the run\'s -nrperiods, rpy-scaled; 16 rows on a '
                  'quarterly filer at the default). NOT a point-in-time reading, except on '
                  'the InvestmentVehicle list: the newest report alone'),
    'currentRatio': ('stock/stock ratio (unitless) -- MEAN of the panel\'s own '
                     '`currentRatio` column over the Stage-2 SCORING WINDOW (the run\'s '
                     '-nrperiods, rpy-scaled; 16 rows on a quarterly filer at the '
                     'default). *** THIS IS NOT THE NUMBER IN AggScoreTop100, THE DECK OR '
                     'THE XLSX ***: those publish the NEWEST ROW\'s '
                     'totalCurrentAssets/totalCurrentLiabilities (postBo.'
                     '_current_ratio_panel_table). MGY, 2026-09-01: 1.8197 here, 0.9591 '
                     'there -- one column, two windows, and only the newest row is '
                     'comparable to the deck\'s 1.0 solvency line'),
    'grossProfitMargin': 'same-period flow/flow ratio (unitless)',
    'incomeQuality': 'same-period flow/flow ratio (unitless)',
    'moatScore': 'count 0-11 over ANNUALIZED comparators (unitless)',
    'marketCapRevQuants': 'pool-relative size code (unitless)',
}
_METRIC_BASIS_DEFAULT = 'per reporting period / unitless (not annualized)'
_METRIC_BASIS_HTML_NOTE = ('NOTE: the HTML presentation annualizes selected flow metrics '
                           'for display, so a column can differ from the same-named HTML '
                           'value by ~4x.')


def _basis_row(df):
    """A single LEGEND row naming each column's basis, appended under the data."""
    if df is None or not hasattr(df, 'columns') or df.empty:
        return df
    out = df.copy()
    legend = {}
    for c in out.columns:
        if c == 'source':
            legend[c] = '__METRIC_BASIS__'
        else:
            legend[c] = METRIC_BASIS.get(c, _METRIC_BASIS_DEFAULT)
    if lo.agg_is_information(out):
        #  `list_order`: the columns are there only when AggScore does not order the rows.
        legend['AggScore'] = 'stage-2 score; INFORMATION ONLY, it only breaks ties in the order'
        legend['order_basis'] = 'what sets the order of the rows'
        legend['stage1Score'] = 'stage-1 score; SETS the order of the rows'
        if lo.order_of(out) == lo.NEW_FILTER3:
            legend['AggScore'] = 'stage-2 score; INFORMATION ONLY, does not set the order'
            legend['stage1Score'] = 'stage-1 score; one of the three parts, and the tie-break'
            legend.update(lo.nf3.LEGEND)
    legend_row = pd.DataFrame([legend], columns=out.columns)
    note = {c: ('' if c != 'source' else _METRIC_BASIS_HTML_NOTE) for c in out.columns}
    return pd.concat([out, legend_row, pd.DataFrame([note], columns=out.columns)],
                     ignore_index=True)


def _stamp_basis(df):
    """Append the per-column basis legend.  No-op on None/empty."""
    return _basis_row(df)

def _merge_moat(raw_pools, moatdf):
    """Merge moatScore (full-universe, from moatIdentifier) onto each raw pool so it
    joins the currency-invariant metric set.  No-op if moatdf is missing/empty."""
    if moatdf is None or getattr(moatdf, 'empty', True) or 'moatScore' not in getattr(
            moatdf, 'columns', []):
        return raw_pools
    mm = moatdf[['source', 'moatScore']].dropna(subset=['source']).drop_duplicates('source')
    merged = {}
    for label, df in raw_pools.items():
        if df is None or df.empty or 'moatScore' in df.columns:
            merged[label] = df
        else:
            merged[label] = df.merge(mm, on='source', how='left')
    return merged


# --------------------------------------------------------------------------- #
#  LIVE emission (called from postBo.writeResWrapper)                         #
# --------------------------------------------------------------------------- #
#  =========================================================================== #
#  WHAT A LIVE RUN WILL WRITE, DECIDED BEFORE IT WRITES ANY OF IT               #
#  (register Q-95, CEO ruling of 2026-09-03 applied)                            #
#  =========================================================================== #
#  THE HOLE THIS CLOSES.  On 2026-09-03 `postBo.writeResWrapper` was changed to DECLARE
#  every deliverable BEFORE attempting its write, so a write that fails leaves a
#  declared-but-absent file and `deliverables.audit_deliverables` reports it MISSING and
#  the run exits 2.  These two files escaped: `emit_live` returned its filenames AFTER
#  `to_csv` returned, so a failure REMOVED THEM FROM THE DECLARATION -- and the audit's
#  expected set IS that declaration, so their absence was, in `deliverables`' own words,
#  invisible to it.  Both residuals are recorded in that module's "WHAT THE AUDIT CANNOT
#  DETECT" block, which also names the correct fix: return the intended names before
#  writing them, HERE, because re-deriving them in `postBo` would be the
#  second-enumeration defect (`conftest._EVIDENCE_GLOBS` vs `Sbocker.allowlist_patterns`)
#  that this repo has now logged twice.
#
#  WHY IT HAS TO BE THIS FUNCTION AND NOT A CONSTANT.  Whether these files exist AT ALL is
#  decided by THREE preconditions -- cohort labels, a captured raw-metric frame, and full
#  cohort membership -- and a pre-carve run legitimately produces neither file.  A caller
#  that guessed the names would declare two files a legitimate run was never going to
#  write, i.e. it would turn a correct run into an exit-2.  So the preconditions and the
#  names stay in ONE place and the plan is what leaves it.
#
#  ONE ENUMERATION, ENFORCED BY CONSTRUCTION: `emit_live` does not spell the names itself
#  any more, it calls this and writes to what it is given.  There is no second copy of
#  either the names or the gate to drift.
_ARTIFACT_KINDS = ('RawMetricsTop100', 'CohortMetricStats')


def artifact_name(kind, date_str, datasource):
    """`<kind>-<date>_<datasource>.csv` -- the ONE place either artifact's name is spelled.

    Used by `plan_live` (the live declaration) AND by `emit_from_saved` (the hand-run
    recompute), which had its own copy of both format strings.  Two copies of a filename in
    one module is the same second-enumeration defect one layer down, and the live path's
    fix would have made it worse by adding a third.
    """
    return '%s-%s_%s.csv' % (kind, date_str, datasource)


def plan_live(resdic, fidag, datasource, tickerfilter, out_dir='.'):
    """What `emit_live` INTENDS to write, decided from `resdic` alone and WITHOUT writing.

    Returns `{'files': [...], 'skip_reason': None}` -- or `{'files': [], 'skip_reason':
    '<one sentence>'}` when a precondition is not met, which is a legitimate outcome on a
    pre-carve run and NOT a failure.

    THE CALLER DECLARES `files` BEFORE CALLING `emit_live`, so a write (or a computation)
    that then fails leaves a declared-but-absent deliverable for the end-of-run audit.
    `emit_live` calls this itself, so the two can never disagree about either the names or
    the gate.

    IT DOES NO I/O, NO NETWORK AND NO PANDAS WORK -- three key lookups, two emptiness tests
    and two `str.format`s.  That is deliberate and it is the residual: a plan that raised
    would declare nothing, exactly as a side-list whose FRAME PREPARATION raises is not
    declared today.  Keeping this function down to lookups is what makes that residual
    small enough to state rather than guard.
    """
    labels = resdic.get('carveout_labels')
    if labels is None:
        return {'files': [], 'skip_reason':
                'carve absent (pre-carve run) -> no cohort labels to produce cohort '
                'reference artifacts from'}

    top_raw_pool = resdic.get('postScoreMetric_raw')
    if top_raw_pool is None or top_raw_pool.empty:
        return {'files': [], 'skip_reason':
                'no captured raw metrics (postScoreMetric_raw absent or empty)'}

    if not resdic.get('carve_full_membership'):
        return {'files': [], 'skip_reason':
                'full cohort membership absent (carve_full_membership)'}

    return {'files': [os.path.join(out_dir, artifact_name(kind, fidag, datasource))
                      for kind in _ARTIFACT_KINDS],
            'skip_reason': None}


def emit_live(resdic, fidag, datasource, tickerfilter, out_dir='.'):
    """Write ARTIFACTS 1-3 for a LIVE run.

    ARTIFACT 1 displayed raw values come from the live scorer's capture
    (resdic['postScoreMetric_raw']).  ARTIFACT 2/3 distributions are computed over the
    FULL carved+size-floored membership (resdic['carve_full_membership']), recomputed
    from cdx_df -- every peer, not just the Stage-2-scored subset.

    GATE: needs cohort labels + full membership -> returns [] with a printed note when
    carve is absent (a pre-carve run cannot produce cohort labels).  Returns the list of
    written filenames (for the Drive-transfer sync).

    THE FILENAMES AND THE GATE COME FROM `plan_live` (register Q-95) so a caller can
    DECLARE them before this runs.  Nothing here re-spells either.
    """
    import time
    plan = plan_live(resdic, fidag, datasource, tickerfilter, out_dir=out_dir)
    if plan['skip_reason'] is not None:
        print('reviewReference: %s -> skipping reference artifacts.' % plan['skip_reason'],
              flush=True)
        return []
    f1, f2 = plan['files']

    labels = resdic.get('carveout_labels')
    top_raw_pool = resdic.get('postScoreMetric_raw')
    #  The blanked unusual-earnings cells carry their reason into ARTIFACT 1 (delta review D-2).
    #  Assigned on a copy (not merged), so the frame keeps its basis stamp and order; and
    #  raw_top_table now CARRIES them into ARTIFACT 1 (round-2 check R2-1).
    #  A results pickle saved before the reasons existed carries none: derive them from its own
    #  cdx, so a -loadboresults replay never shows a blank cell with nothing beside it (R3-1).
    top_raw_pool, _ = attach_ue_reasons(top_raw_pool, resdic.get('postScoreMetric_reasons'),
                                        cdx_df=resdic.get('cdx_df'))
    membership = resdic.get('carve_full_membership')

    moatdf = resdic.get('moatdf')
    # ARTIFACT 2/3 distributions: FULL carved+size-floored membership, recomputed from
    # cdx_df (every peer, not just the Stage-2-scored subset).  Timed so the added
    # wall-clock is visible to the CEO.
    t0 = time.time()
    dist_pools = full_membership_pools(membership, resdic['cdx_df'], moatdf)
    dt = time.time() - t0
    n_full = sum(len(v) for v in membership.values())
    print(f"reviewReference: full-membership raw metrics computed for {n_full} names "
          f"across {len(membership)} cohorts in {dt:.1f}s (added wall-clock).", flush=True)

    # ARTIFACT 1 displayed raw values: the live scorer's capture (unchanged).
    top_raw_pool = _merge_moat({'general': top_raw_pool}, moatdf)['general']
    top_rank_df = resdic['postRank'].head(100)
    art1, art2 = build(dist_pools, top_rank_df, labels, top_raw_pool=top_raw_pool,
                       with_percentiles=True)

    #  ONE GUARD PER FILE, so a failure on the first does not silently abandon the second
    #  -- the same shape `writeResWrapper`'s side-list loop was given on 2026-09-03, and
    #  for the same reason.  BOTH names are already declared by the caller, so a raise here
    #  leaves a declared-but-absent deliverable and the end-of-run audit exits 2.  It is
    #  RE-RAISED after both attempts rather than swallowed: the caller's `except` prints the
    #  stage banner, and a stage that fails silently while its files are declared would
    #  report the absence without ever saying why.
    written, failures = [], []
    for path, frame in ((f1, art1), (f2, art2)):
        try:
            _stamp_basis(frame).to_csv(path, index=False)
            written.append(path)
        except Exception as _we:
            failures.append((path, _we))
            print('!!! REVIEW-REFERENCE ARTIFACT FAILED TO WRITE: %s (%s: %s). It is '
                  'DECLARED, so the end-of-run deliverable audit will report it MISSING '
                  'and the run will exit 2.'
                  % (os.path.basename(path), type(_we).__name__, _we), flush=True)
    if written:
        print('Review-reference artifacts written: '
              + ', '.join(os.path.basename(p) for p in written)
              + ' (READ-ONLY; not fed back into scoring).', flush=True)
    if failures:
        raise failures[0][1]
    return written


# --------------------------------------------------------------------------- #
#  RECOMPUTE-FROM-SAVED emission (called by run_analysis_on_saved_run.py)      #
# --------------------------------------------------------------------------- #
def _saved_membership(dmdic):
    """FULL carved+size-floored membership {cohort: [source,...]} for a saved pickle.

    Prefers the membership STORED by the run (carve_full_membership -- exact to that
    run); else re-derives it by re-running the carve partition from BoScore_df + cdx_df
    (uses local sector/industry pickles, so it can differ slightly from the original run
    if those changed).  Returns None if the pickle is pre-carve.
    """
    m = dmdic.get('carve_full_membership')
    if m:
        return m
    if dmdic.get('carveout_labels') is None:
        return None
    import carveOut as co
    #  `replay_label` -- register Q-93.  This path RE-DERIVES a carve from a SAVED pickle,
    #  possibly weeks after the run that made it, using whatever sector/industry pickles are
    #  on disk today.  Writing that carve's evidence to `DedupSurvivorReport_<today>.csv`
    #  would overwrite the evidence of TODAY's production run with a reconstruction of an
    #  older one -- the same class of clobber as the analysis suite's replay passes, from a
    #  hand-run tool.  The label carries the saved run's own date stamp.
    carve = co.partition_universe(dmdic['BoScore_df'], dmdic['cdx_df'],
                                  dmdic.get('Tickers_df'), mcap_floor=25e6, cohort_head=25,
                                  replay_label='savedmembership_%s'
                                               % (dmdic.get('date_created') or 'saved'))
    return {'general': list(carve['general']['source']),
            **{lab: list(cs['source']) for lab, cs in carve['cohorts'].items()}}


def emit_from_saved(dmdic, out_dir='.', date_str=None, datasource=None):
    """Produce ARTIFACTS 1-3 from a SAVED run's pickle (offline; no network, no re-run).

    Same FULL-membership semantics as the live path: ARTIFACT 2/3 distributions are over
    every carved+size-floored peer, recomputed from cdx_df via the pure stage2_metrics
    functions.  Cases, auto-detected:
      (1/2) carve-on pickle: ARTIFACTS 1-3.  Membership from the stored
            carve_full_membership when present (exact to the run), else re-derived by
            re-running the carve partition.  ARTIFACT-1 displayed raw values come from the
            captured postScoreMetric_raw when present, else from the recomputed full
            general pool (identical values -- the metrics are per-ticker).
      (3)   pre-carve pickle (no cohort labels, e.g. the Jan snapshots): recompute raw
            metrics for the top-100 and emit ARTIFACT 1 only, reporting clearly that
            ARTIFACTS 2-3 need a carve-on run.

    Returns {'files': [...], 'case': int, 'note': str, 'added_wall_s': float}.
    """
    import time
    date_str = date_str or dmdic.get('date_created') or 'saved'
    datasource = datasource or dmdic.get('datasource', 'fmp')
    carve_on = dmdic.get('carveout_labels') is not None
    top_rank_df = dmdic['postRank'].head(100)
    moatdf = dmdic.get('moatdf')

    files = []
    added = 0.0
    if carve_on:
        membership = _saved_membership(dmdic)
        t0 = time.time()
        dist_pools = full_membership_pools(membership, dmdic['cdx_df'], moatdf)
        added = time.time() - t0
        stored = dmdic.get('carve_full_membership') is not None
        has_raw = dmdic.get('postScoreMetric_raw') is not None
        top_raw_pool = None
        ue_how = 'recomputed'
        if has_raw:
            #  Reasons as the run recorded them; an older pickle has none, so they are
            #  DERIVED from its own cdx (round-2 check R2-1) -- never blank-with-nothing.
            raw_snap, ue_how = attach_ue_reasons(dmdic['postScoreMetric_raw'],
                                                 dmdic.get('postScoreMetric_reasons'),
                                                 dmdic['cdx_df'])
            top_raw_pool = _merge_moat({'general': raw_snap}, moatdf)['general']
        art1, art2 = build(dist_pools, top_rank_df, dmdic['carveout_labels'],
                           top_raw_pool=top_raw_pool, with_percentiles=True)
        n_full = sum(len(v) for v in membership.values())
        note = ("case %d: carve-on. FULL-membership stats over %d names%s; ARTIFACT-1 raw "
                "from %s; unusual-earnings reasons %s." % (
                    1 if stored else 2, n_full,
                    "" if stored else " (carve RE-DERIVED from local pickles)",
                    "captured raw" if has_raw else "recomputed full general pool", ue_how))
        case = 1 if stored else 2
    else:
        # ---- Case 3: pre-carve -> ARTIFACT 1 only ----------------------------
        t0 = time.time()
        general_raw = _pool_raw_fast(list(top_rank_df['source']), dmdic['cdx_df'])
        added = time.time() - t0
        dist_pools = _merge_moat({'general': general_raw}, moatdf)
        art1 = raw_top_table(top_rank_df, labels=None, dist_pools=dist_pools,
                             with_percentiles=False)
        art2 = None
        note = ("case 3: PRE-CARVE pickle (no cohort labels). ARTIFACT 1 (raw metrics) "
                "produced; ARTIFACTS 2-3 (cohort stats + percentiles) NEED A CARVE-ON RUN "
                "-- they cannot be produced without cohort membership.")
        case = 3

    #  NAMED BY `artifact_name`, NOT BY A SECOND COPY OF THE FORMAT STRING.  This function
    #  had its own two f-strings; `plan_live` would have made a third.  `date_str` here is
    #  the SAVED run's stamp (or 'saved'), not today's -- the semantics differ from the live
    #  path, the SPELLING must not.
    f1 = os.path.join(out_dir, artifact_name(_ARTIFACT_KINDS[0], date_str, datasource))
    _stamp_basis(art1).to_csv(f1, index=False)
    files.append(f1)
    if art2 is not None:
        f2 = os.path.join(out_dir, artifact_name(_ARTIFACT_KINDS[1], date_str, datasource))
        _stamp_basis(art2).to_csv(f2, index=False)
        files.append(f2)

    print("reviewReference.emit_from_saved: " + note, flush=True)
    print("  added wall-clock (full-membership recompute): %.1fs" % added, flush=True)
    print("  wrote: " + ", ".join(os.path.basename(f) for f in files), flush=True)
    return {'files': files, 'case': case, 'note': note, 'added_wall_s': added}
