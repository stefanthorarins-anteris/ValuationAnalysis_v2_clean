"""Stage-2 per-ticker metric formulas -- the SINGLE source of truth.

These are the exact metric computations of the Stage-2 (AggScore) scorer.  They
are imported by BOTH:

  * production  postBoRank.postBoScoreRanking   (the LIVE scorer)
  * offline     baseline_tools/stage2_pit._stage2_metric_loop_offline
                (the certified point-in-time reproduction / validation gate)

Before this module existed the two carried hand-copied duplicates of every
formula, kept in sync only by a "MUST stay in lockstep" comment -- a silent-
divergence hazard for the validation north-star (structural review S1).  Housing
each formula ONCE here removes the hand-sync: touch a formula and both callers
move together.

Behaviour contract: every function reproduces the *production* formula
bit-for-bit (production is the shipped scorer).  For CycleHeat the two paths were
NOT truly equivalent before -- on duplicate-dated (restated) EPS quarters the
live scorer and the offline reproduction picked DIFFERENT tied rows for the
"current" quarter (the ILMN-type case).  They are now ALIGNED, by construction,
via a canonical restatement tie-break in the shared EPS prep
(prepare_eps_series -> keep the last-ingested record per date); both paths call
the one shared cycleheat().  Every other metric is a straight relocation of the
production formula.

Pure functions only: they take pandas objects in and return a scalar (or, for
add_mcap_quants, a Series).  No network, no I/O, no DataFrame mutation of the
caller's frames.

TWO PRECONDITIONS ON EVERY `tempcdx` PASSED IN HERE, both owned by the caller:

  1. ROW ORDER = reporting_period.NEWEST_FIRST (row 0 = the most recent period).  Every
     window below is POSITIONAL -- head(w), iloc[0], iloc[lag], pct_change(-1),
     shift(-rpy) -- so the wrong orientation reads the wrong end of the history silently.
     The boundary that guarantees it is postBoRank._sort_cdx_newest_first for the live
     scorer and the equivalent sort in baseline_tools/stage2_pit for the offline path;
     the shared vocabulary and the check live in reporting_period ("ROW ORDER" section).
     These functions do NOT re-sort: re-sorting per metric would hide a mis-oriented
     caller and would change tie order on duplicate-dated rows.
  2. `rpy` is THIS source's rows-per-year.  What each metric does with it -- window basis
     and frequency treatment -- is declared ONCE in STAGE2_METRIC_SPEC below, not decided
     at the call sites.
"""

import numpy as np
import pandas as pd

import nan_policy as npol
import reporting_period as rp

# =========================================================================== #
#  THE STAGE-2 METRIC REGISTRY -- THE AUTHORITY, NOT A DESCRIPTION             #
# =========================================================================== #
# WHY THIS TABLE EXISTS, AND WHY IT DRIVES rather than DOCUMENTS.  Frequency/window
# knowledge used to live at the CALL SITES, with a tuple beside it that merely *claimed* to
# say which metrics get the flow correction.  Three shipped consequences:
#   * `CycleHeat` received NEITHER `nq` NOR `rpy` -- the only metric in the block taking
#     neither -- so a semi-annual filer's self-reference baseline spanned 11.04 years
#     against a quarterly peer's 5.53 off the same ~22.5 rows (~14% of the universe, 31 of
#     57 rendered deck pages);
#   * `EPStoEPSmean` was the LAST uncapped window: its baseline WAS the fetch depth, so at
#     `-nrperiods 80` it became a ~20-year growth penalty;
#   * the old `STAGE2_FLOW_OVER_STOCK` tuple was WRONG -- `incomeQuality` was NOT in it and
#     yet DID receive the per-quarter correction, because `postbm_metric` special-cased the
#     key and applied the factor inside the metric function.  A reader checking "does
#     incomeQuality get the flow correction?" against the tuple got the wrong answer, and
#     that is exactly the reasoning path that let the Stage-1/Stage-2 accruals divergence
#     hide for a month.
# So the table is now the single authority and the code READS it: `flow_factor()` and
# `window_quarters()` below are the only places a per-metric frequency decision is made, and
# `unregistered_metrics()` -- checked once per pool by postBoScoreRanking -- REFUSES the run
# for a metric that has no entry rather than defaulting it silently.  Adding a metric to
# createDicts.getPostDict() without adding it here is a LOUD failure by design.
#
# EVERY window in this module is written for QUARTERLY rows and scaled by `rpy` (rows per
# year: 4 quarterly, 2 semi-annual -- reporting_period).  rpy defaults to 4 everywhere, so a
# caller that passes nothing is BIT-IDENTICAL to the pre-2026-07-25 behaviour; only a source
# classified semi-annual takes a different window.  The scaling is always
# CALENDAR-equivalent: a 4-row YoY becomes 2 rows, a head(16) window becomes head(8).

# --- window basis: WHICH window the metric is defined over ---------------------------
WINDOW_SCORING = 'scoring_nq'        # the ambient scoring window (`nq`, 16 quarters today)
WINDOW_CYCLEHEAT_BASE = 'cycleheat_base_nq'   # CYCLEHEAT_BASE_NQ -- a business cycle
WINDOW_EPS_MEAN_BASE = 'eps_mean_base_nq'     # EPS_MEAN_BASE_NQ -- a business cycle
WINDOW_POINT_IN_TIME = 'point_in_time'        # newest row only (+ a `rpy` YoY lag)
WINDOW_NONE = 'none'                          # not a windowed quantity at all
#  ONE-YEAR BLOCKS BY CALENDAR SPAN (annual_blocks): a trailing year and up to ANNUAL_BLOCKS_MAX
#  prior years, each a sum over the rows whose covered spans total 365 +/- 45 days.  Deliberately
#  NOT in `_WINDOWED_BASES`: the block's own span test IS its gap handling (a block that contains
#  a filing gap overshoots 410 days and is invalid), so the row-coverage seam does not apply.
WINDOW_ANNUAL_BLOCKS = 'annual_blocks'

# --- frequency treatment: WHAT the reporting convention does to the value -------------
# PER_QUARTER is the only one that produces a multiplicative factor (rp.per_quarter_factor:
# x1.0 quarterly -- an exact no-op -- x0.5 semi-annual).  The others are declarations that
# NO factor is correct, each with its own reason, so that "no correction" is a recorded
# decision rather than an omission.
FREQ_PER_QUARTER = 'per_quarter'     # flow / stock -> reads ~2x on a semi-annual filer
FREQ_SCALE_FREE = 'scale_free'       # flow/flow or stock/stock -> the scale cancels
FREQ_YOY_WINDOW = 'yoy_window'       # handled by the `rpy`-row YoY shift itself
FREQ_SELF_NORMALISED = 'self_normalised'      # measured against the name's own history
FREQ_ANNUAL_SUM = 'annual_sum'       # trailing full-year sum inside the metric (Altman)
FREQ_PERIOD_SPAN = 'period_span'     # a per-period SPAN the window cannot fix (priceGrowth)
FREQ_CORRECTED_UPSTREAM = 'corrected_upstream'  # already corrected at ingest
FREQ_NOT_A_TIME_SERIES = 'not_a_time_series'   # pool-level / pass-through, no periods

_FREQ_TREATMENTS = (FREQ_PER_QUARTER, FREQ_SCALE_FREE, FREQ_YOY_WINDOW,
                    FREQ_SELF_NORMALISED, FREQ_ANNUAL_SUM, FREQ_PERIOD_SPAN,
                    FREQ_CORRECTED_UPSTREAM, FREQ_NOT_A_TIME_SERIES)
_WINDOW_BASES = (WINDOW_SCORING, WINDOW_CYCLEHEAT_BASE, WINDOW_EPS_MEAN_BASE,
                 WINDOW_POINT_IN_TIME, WINDOW_NONE, WINDOW_ANNUAL_BLOCKS)

#  key -> (window basis, frequency treatment, why the frequency treatment is what it is)
#  EVERY key of createDicts.getPostDict() must appear here (test_stage2_registry pins it,
#  and postBoScoreRanking refuses the run otherwise).
STAGE2_METRIC_SPEC = {
    # ---- postBmRankingDict ----------------------------------------------------------
    'RoA':                  (WINDOW_SCORING, FREQ_PER_QUARTER,
                             'netIncome (flow) / totalAssets (stock)'),
    'earnYield':            (WINDOW_SCORING, FREQ_PER_QUARTER,
                             'earnings (flow) / marketCap (stock)'),
    'returnOnEquity':       (WINDOW_SCORING, FREQ_PER_QUARTER,
                             'netIncome (flow) / equity (stock)'),
    'returnOnCapitalEmployed': (WINDOW_SCORING, FREQ_PER_QUARTER,
                             'EBIT (flow) / capital employed (stock)'),
    'incomeQuality':        (WINDOW_SCORING, FREQ_PER_QUARTER,
                             '(CFO - netIncome) (flow) / totalAssets (stock) -- the entry '
                             'the old tuple was MISSING while the code applied the factor '
                             'anyway; the factor is now applied HERE, from this table'),
    'grossProfitMargin':    (WINDOW_SCORING, FREQ_SCALE_FREE, 'flow / flow'),
    'currentRatio':         (WINDOW_SCORING, FREQ_SCALE_FREE, 'stock / stock'),
    'bVpRatio':             (WINDOW_SCORING, FREQ_SCALE_FREE, 'stock / stock'),
    'grahamNumberToPrice':  (WINDOW_SCORING, FREQ_CORRECTED_UPSTREAM,
                             'grahamNumber already uses the frequency-corrected EPS_ttm at '
                             'ingest, and it carries sqrt(2) not 2x -- re-correcting here '
                             'would OVERSHOOT'),
    'revenueGrowth':        (WINDOW_SCORING, FREQ_YOY_WINDOW,
                             'pct_change(-rpy) is one YEAR for either frequency'),
    # ---- postNewRankingDict ---------------------------------------------------------
    'freeCashFlowYield':    (WINDOW_SCORING, FREQ_PER_QUARTER,
                             'FCF (flow) / marketCap (stock)'),
    #  CHANGED 2026-10-05 FROM FREQ_YOY_WINDOW, and the change is load-bearing rather than
    #  cosmetic: this metric is no longer a pct_change series but a COMPOUND RATE between two
    #  trailing-year endpoints, and the series handed to the seam is the per-row
    #  FCF-per-share LEVEL series.  A level series has no arithmetic lag at its old end, so
    #  `structural_lag` must be 0 here -- see the function's own "THE ONE REGISTRY CHANGE
    #  THIS FORCES" note for what that forgives if left at `rpy`.
    'freeCashFlowPerShareGrowth': (WINDOW_SCORING, FREQ_SCALE_FREE,
                             'a ratio of two trailing-YEAR FCF-per-share sums (flow/flow, '
                             'both already annual) raised to 1/years -- the scale cancels '
                             'and the ANNUALISATION carries the frequency, because `years` '
                             'is derived from the row count and rpy'),
    'tbVpRatio':            (WINDOW_SCORING, FREQ_SCALE_FREE, 'stock / stock'),
    'priceGrowth':          (WINDOW_SCORING, FREQ_PERIOD_SPAN,
                             'a semi-annual period IS a 6-month move -- a LEVEL difference '
                             'the window cannot fix; w = 0.000, so nothing rests on it'),
    'EPStoEPSmean':         (WINDOW_EPS_MEAN_BASE, FREQ_SELF_NORMALISED,
                             "a deviation from the name's own EPS baseline, divided by "
                             '|that baseline| -- dimensionless; the window carries the '
                             'frequency'),
    'CycleHeat':            (WINDOW_CYCLEHEAT_BASE, FREQ_SELF_NORMALISED,
                             "a z-score against the name's own EPS history -- the window "
                             'IS the correction'),
    'Altman-Z':             (WINDOW_POINT_IN_TIME, FREQ_ANNUAL_SUM,
                             'x3/x5 are TRUE trailing full-year sums over rpy rows, '
                             'because Altman coefficients are absolute'),
    'Piotroski':            (WINDOW_POINT_IN_TIME, FREQ_YOY_WINDOW,
                             'six of nine criteria compare row 0 against row rpy'),
    #  The two Piotroski components EXTRACTED as standalone metrics for the FIN-1
    #  (investment vehicle) vector -- issue E-2, 2026-08-04.  Identical window and
    #  frequency treatment to `Piotroski` itself BY CONSTRUCTION: they read the same two
    #  rows (0 and rpy) that its p7 and p5 read, so a faithful extraction cannot declare
    #  anything else.
    'shareCountChange':     (WINDOW_POINT_IN_TIME, FREQ_YOY_WINDOW,
                             'Piotroski p7 (no new shares) made continuous: row 0 against '
                             'row rpy, one YEAR for either frequency'),
    'longTermDebtChange':   (WINDOW_POINT_IN_TIME, FREQ_YOY_WINDOW,
                             'Piotroski p5 (falling leverage) made continuous: the CHANGE '
                             'in a stock/stock ratio, so scale-free on both sides; the '
                             'rpy-row lag carries the frequency'),
    #  THE S-BLOCK TIER-1 INSTRUMENT (2026-08-06).  Both legs are the SAME PERIOD'S FLOW, so
    #  the ratio is frequency-invariant and takes NO per-quarter factor -- deliberately the
    #  same declaration Stage-1 makes for its own `uInterestCoverage` (createDicts: "BOTH LEGS
    #  ARE THE SAME PERIOD'S FLOW ... it gets NO reporting_period.STAGE1_FLOW_CORRECTION
    #  entry").  The two stages agreeing on the frequency treatment is not cosmetic: they read
    #  the same two fields, and a factor on one side only would make a semi-annual filer's
    #  Stage-1 and Stage-2 coverage readings differ by 2x.
    'interestCoverage':     (WINDOW_SCORING, FREQ_SCALE_FREE,
                             'operatingIncome (flow) / interestExpense (flow), same period -- '
                             'the scale cancels, exactly as in the Stage-1 criterion'),
    #  FIN-1's R-block Tier-1 carrier (2026-08-06).  See scoringWeights D.4 for WHY this is
    #  not the price-to-NAV metric that was asked for.
    'navPerShareGrowth':    (WINDOW_SCORING, FREQ_SCALE_FREE,
                             'a ratio of two book-values-per-share (stock/stock) raised to '
                             '1/years -- the scale cancels and the ANNUALISATION carries the '
                             'frequency, because `years` is derived from the row count and rpy'),
    'marketCapRevQuants':   (WINDOW_POINT_IN_TIME, FREQ_NOT_A_TIME_SERIES,
                             'a POOL-level market-cap quartile code read off the newest row'),
    'DcfToPrice':           (WINDOW_SCORING, FREQ_NOT_A_TIME_SERIES,
                             'a head(nq) mean of a DCF frame with its own cadence, not the '
                             'fundamentals panel; w = 0.000'),
    'BoScore':              (WINDOW_NONE, FREQ_NOT_A_TIME_SERIES,
                             'a straight pass-through of the Stage-1 score; w = 0.000'),
    #  THE TWO UNUSUAL-EARNINGS METRICS (2026-12-16; reports/unusual-earnings-2026-12-16).
    #  Both are built from one-year SUMS (annual_blocks), never from a single quarter, so the
    #  pre-2015 half-year rows that are an annual total split in two cannot fake a quarter-level
    #  swing: the split halves sum back to the annual figure.  Both are scored on a FIXED,
    #  ONE-SIDED ruler (postBoRank.FIXED_ONE_SIDED_RULER), not on the pool-centred z.
    'earningsVsHistory':    (WINDOW_ANNUAL_BLOCKS, FREQ_ANNUAL_SUM,
                             'trailing-year net income against the median of up to 10 prior '
                             'one-year sums, over their mean absolute value -- flow/flow on '
                             'calendar-year blocks, so the reporting frequency cancels'),
    'nonOperatingShare':    (WINDOW_ANNUAL_BLOCKS, FREQ_ANNUAL_SUM,
                             '(incomeBeforeTax - operatingIncome) / |incomeBeforeTax| over the '
                             'trailing-year block -- flow/flow, the frequency cancels'),
}


def _spec(key):
    """The registry row for `key`, or a LOUD failure.  The whole point of the table."""
    try:
        return STAGE2_METRIC_SPEC[key]
    except KeyError:
        raise KeyError(
            "Stage-2 metric %r has NO entry in stage2_metrics.STAGE2_METRIC_SPEC. Add one "
            "-- declare its WINDOW basis (%s) and its FREQUENCY treatment (%s) -- rather "
            "than letting it default silently: an unregistered metric is how CycleHeat "
            "shipped with no window and EPStoEPSmean shipped uncapped."
            % (key, '/'.join(_WINDOW_BASES), '/'.join(_FREQ_TREATMENTS)))


def flow_factor(key, rpy):
    """The multiplicative frequency correction for `key`, FROM THE REGISTRY.

    rp.per_quarter_factor(rpy) for a flow-over-stock metric (1.0 quarterly = exact no-op,
    0.5 semi-annual); 1.0 for every other declared treatment.  Raises on an unregistered
    key -- see _spec.
    """
    _window, freq, _why = _spec(key)
    if freq not in _FREQ_TREATMENTS:
        raise ValueError('stage2_metrics: %r declares unknown frequency treatment %r'
                         % (key, freq))
    return rp.per_quarter_factor(rpy) if freq == FREQ_PER_QUARTER else 1.0


def window_quarters(key, scoring_nq):
    """The window `key` is defined over, IN QUARTERS, before `rp.scale_window` scales it.

    `scoring_nq` is the caller's ambient scoring window (production passes 16).  A metric
    whose baseline is a business cycle takes its OWN constant instead, which is why the
    fetch depth can no longer decide it.  Returns None for a metric that has no window.
    """
    window, _freq, _why = _spec(key)
    if window == WINDOW_SCORING:
        return scoring_nq
    if window == WINDOW_CYCLEHEAT_BASE:
        return CYCLEHEAT_BASE_NQ
    if window == WINDOW_EPS_MEAN_BASE:
        return EPS_MEAN_BASE_NQ
    if window in (WINDOW_POINT_IN_TIME, WINDOW_NONE, WINDOW_ANNUAL_BLOCKS):
        #  ANNUAL_BLOCKS is a CALENDAR window (span-based, see annual_blocks), not a row count,
        #  so it has no quarter count for `rp.scale_window` to scale.
        return None
    raise ValueError('stage2_metrics: %r declares unknown window basis %r' % (key, window))


#  The window bases that make a metric a WINDOWED metric -- i.e. one whose value is a reduction
#  over a run of fundamentals rows, and which therefore must take the coverage, gappiness and
#  calendar-gap tests.  Kept as a tuple beside the bases themselves so `windowed_metric_keys`
#  cannot fall out of step with the declarations.
_WINDOWED_BASES = (WINDOW_SCORING, WINDOW_CYCLEHEAT_BASE, WINDOW_EPS_MEAN_BASE)


def windowed_metric_keys(spec=None):
    """Every registry key whose value is a reduction over a run of FUNDAMENTALS rows.

    DERIVED FROM THE REGISTRY, NEVER HAND-LISTED, and that is the whole point of the function.
    `test_nan_policy.test_every_windowed_metric_goes_through_the_ONE_seam` used to enumerate seven
    functions by hand -- and OMITTED `eps_to_eps_mean`, which is exactly the metric that had
    silently opted out of the seam.  A test named for enumerating *every* windowed metric that can
    miss one is decorative; this makes the enumeration a property of the declarations instead.

    `FREQ_NOT_A_TIME_SERIES` is excluded, and by a DERIVED rule rather than a carve-out list:
    `DcfToPrice` is declared WINDOW_SCORING but its window runs over a DCF frame with its own
    cadence, not over the fundamentals panel, so there are no period-end dates for a gap test to
    read and no fundamentals rows for coverage to count.  Its registry row already says so.
    """
    spec = STAGE2_METRIC_SPEC if spec is None else spec
    return tuple(k for k, (w, f, _why) in spec.items()
                 if w in _WINDOWED_BASES and f != FREQ_NOT_A_TIME_SERIES)


#  READ AT THE NEWEST REPORTED PERIOD ONLY, for this list only (Stefán, 2026-12-23).  For an investment
#  vehicle the question is today's discount to book, and a four-year mean still sees the old one
#  (Molten Ventures: price to book 0.81 at the last report, 0.31-0.63 before).  Both figures are the
#  report's own, price included: the price at that period's end, NEVER the price of the run day.
NEWEST_ONLY = {'InvestmentVehicle': ('bVpRatio', 'tbVpRatio')}


def scoring_window(key, pool, nq):
    """The scoring window of `key` on the list `pool`: `nq` quarters, or 1 = the newest report."""
    return 1 if key in NEWEST_ONLY.get(pool, ()) else nq


def structural_lag(key, rpy):
    """Rows at the OLD end of `key`'s series that CANNOT be computable, by arithmetic.

    Read from the registry, never guessed at a call site.  A YoY metric is
    `pct_change(-rpy)`, so its oldest `rpy` rows have no counterpart; `priceGrowth` is
    `pct_change(-1)`, so one row.  Everything else is 0.

    `nan_policy.window_verdict` subtracts this from the COVERAGE DENOMINATOR when those rows
    fall inside the window (which only happens on a source whose panel is shorter than
    window+lag).  Without it, a short history would fail coverage for an ARITHMETIC reason --
    the exact defect the "denominator = rows present" choice exists to avoid, reappearing one
    level down.  Measured: 54 extra `revenueGrowth` sources and 28 extra
    `freeCashFlowPerShareGrowth` sources would be flagged.
    """
    _window, freq, _why = _spec(key)
    if freq == FREQ_YOY_WINDOW:
        return int(rpy)
    if freq == FREQ_PERIOD_SPAN:
        return 1
    return 0


def _reduce(values, key, w, rpy, tempcdx=None, boundary_ok=None,
            scoring_nq=npol.SCORING_WINDOW_NQ):
    """The windowed reduction for `key`, WITH the two-tier NaN policy applied.

    THE ONE SEAM.  Every windowed metric in this module goes through here, so coverage,
    gappiness and boundary imputation are decided in exactly one implementation
    (`nan_policy.window_verdict`) for the live scorer, the certified PIT reproduction and the
    offline tools alike.  Before this existed each metric ended in a bare `.head(w).mean()`,
    which is a reduction that cannot tell "measured over 15 of 16 quarters" from "measured
    over 2 of 16".
    """
    return npol.window_verdict(values, w, key, rpy, tempcdx=tempcdx,
                               structural_lag=structural_lag(key, rpy),
                               scoring_nq=scoring_nq, boundary_ok=boundary_ok)


def unregistered_metrics(keys):
    """Which of `keys` have NO registry entry.  Empty list = the vector is fully declared.

    Called once per pool by postBoScoreRanking, which REFUSES the run when it is non-empty:
    a metric added to getPostDict() without a registry entry must not be scored on a
    silently-defaulted window, which is the defect class this table exists to close.
    """
    return [k for k in keys if k not in STAGE2_METRIC_SPEC]


#  BACKWARDS-COMPATIBLE VIEW, now DERIVED from the registry rather than hand-maintained
#  beside it -- which is what made it wrong (incomeQuality was absent from the tuple while
#  receiving the correction).  Read-only: nothing decides behaviour from this name any more.
STAGE2_FLOW_OVER_STOCK = tuple(k for k, (_w, f, _y) in STAGE2_METRIC_SPEC.items()
                               if f == FREQ_PER_QUARTER)


# --------------------------------------------------------------------------- #
#  Pool-level helper                                                          #
# --------------------------------------------------------------------------- #
def _mcap_for_quants(cdxtop):
    """The market-cap series the size BANDS are cut over: USD from the real
    `reportedCurrency`, or NaN.  NEVER a guess (register D-5, CEO 2026-08-06).

    marketCap is stored in each company's REPORTING currency, mixed across the pool, so
    banding the raw field bands companies partly by which currency they report in: a SEK
    reporter looks ~10x bigger than an equally sized USD reporter, an ISK/KRW/JPY reporter
    far more.

    WHY THERE IS NO FALLBACK ANY MORE -- the change absolute bands forced.  Until
    2026-08-06 this function converted with the coarse exchange-suffix guess ON
    (`allow_suffix_fallback=True`) and fell back to the RAW column when that yielded
    nothing.  Under POOL QUARTILES that was defensible: a relative cut partly CANCELS a
    systematic currency error, because every name in one currency shifts together and the
    quartile boundaries move with them.  ABSOLUTE EDGES DO NOT CANCEL.  A Korean issuer
    reporting won reads as >= $10B and scores -0.5 whatever its real size, and the curated
    universe is deliberately multi-currency (KSC/KOE, PAR, AMS, TSX, LSE).  Measured on the
    9,012-name 2026-01-08 panel: `reportedCurrency` is absent, yet the suffix guess moved
    2,932 companies' rate off 1.0 and the remaining 6,080 were banded raw-as-if-USD -- so
    every non-neutral band on saved data rested on a guess, and a coarse-suffix rate is not
    a reporting-currency rate (FRES.L reports USD; the .L IOB lines are foreign issuers).

    So: where the reporting currency is genuinely unknown, the row is UNKNOWN and
    `add_mcap_quants` scores it NEUTRAL (MCAP_QUANT_MISSING = 0.0) rather than banding a
    guess.  Nothing is misbanded; some names are merely unscored, which is recoverable.
    This also makes the two consumers CONSISTENT -- `partition_by_marketcap` already gates
    on `carveOut.currency_data_present`, and this metric was the one place still guessing.

    CONSEQUENCE, stated so it is not a surprise: on every pickle saved BEFORE
    `reportedCurrency` flows, this returns all-NaN, the column is CONSTANT 0.0, and
    `normalizeAndDropNA` puts every name at z = 0 (its `sigma == 0 -> 1.0` guard), i.e. the
    size tilt carries NO information for that run and its w = 0.049681 is inert.  That is
    the intended degradation, it is announced by the `status=constant` banner the
    normalizer prints, and it self-heals on the next full fetch.
    """
    try:
        import carveOut as _co
        return pd.to_numeric(_co.marketcap_usd_series(cdxtop), errors="coerce")
    except Exception:
        #  carveOut unavailable (offline tooling): still no guess -- unknown, not raw.
        return pd.Series(np.nan, index=getattr(cdxtop, "index", None), dtype="float64")


#  mcapQuants value for a row whose market cap is NOT KNOWN: the NEUTRAL midpoint of the
#  metric's own [-0.5 .. +0.5] range, matching the Stage-2 missing-data convention used
#  everywhere else (normalizeAndDropNA maps a NaN metric to z = 0 = pool-neutral).
MCAP_QUANT_MISSING = 0.0


#  ABSOLUTE market-cap bands, in USD (register D-5, CEO 2026-08-06).  Replaces the pool
#  quartiles; see `add_mcap_quants` for why.
#
#  EDGES are HALF-DECADES (x3, x3.33, x3, x3.33, x3.33): size / neglect effects are
#  log-linear, so equal LOG widths give equal resolution per unit of the effect.  A band
#  is LEFT-CLOSED, RIGHT-OPEN -- [100M, 300M) scores +0.3, and exactly 10B scores -0.5 --
#  so the table reads the way the spec is written ("< $100M", ">= $10B").
#
#  SIX bands, i.e. an EVEN count, is LOAD-BEARING, not a taste: an odd count puts a middle
#  band at exactly 0.0, which collides with MCAP_QUANT_MISSING and would make a mid-cap
#  INDISTINGUISHABLE from a name with no market cap at all.  Do not add or drop one band.
#
#  The SCORES span exactly [-0.5, +0.5] -- the same range the quartile map spanned -- so
#  the deployed weight (marketCapRevQuants w = 0.049681) keeps meaning what it meant.
#  Widening the range would be a weight increase in disguise.
MCAP_BAND_EDGES_USD = (100e6, 300e6, 1e9, 3e9, 10e9)
MCAP_BAND_SCORES = (0.5, 0.3, 0.1, -0.1, -0.3, -0.5)

#  A market cap of <= 0 is not a very small company, it is a broken reading, and with
#  ABSOLUTE edges it would land in the MOST-REWARDED band (+0.5, the maximum small-cap
#  reward) -- the same defect class as the +0.8333 qcut sentinel below.  Treated as
#  MISSING instead.  (Under the old quartile cut it landed in the smallest quartile, so
#  this is a fix that rides along, not a behaviour the bands introduced.)
MCAP_MIN_POSITIVE = 0.0


def add_mcap_quants(cdxtop):
    """ABSOLUTE market-cap band score in [-0.5 .. +0.5], SMALLER caps scoring HIGHER (set
    by postBoRank._compute_ticker_metrics as `marketCapRevQuants`).

    Banded over the USD market cap (see _mcap_for_quants), NOT the mixed-currency raw
    field.  The conversion is MORE load-bearing here than it was under quartiles, not
    less: with absolute edges an unconverted reporter lands in a band decided by its
    REPORTING CURRENCY (a SEK reporter reads ~10x too big, an ISK/KRW/JPY one far more),
    so a band is only as trustworthy as `reportedCurrency` flowing through ingest.  It is
    therefore GATED on it: no reportedCurrency -> no band -> NEUTRAL, never a guess
    (CEO 2026-08-06; see _mcap_for_quants for the whole argument and its consequence).

    WHY ABSOLUTE, NOT QUARTILES (register D-5, CEO 2026-08-06).  The metric was
    `pd.qcut(..., 4)` -- POOL quartiles, so a company's own size score moved when OTHER
    companies moved, and the cut ran over ROWS rather than companies (a multi-row issuer
    counted several times), which put the 100-name Stage-2 pool at a lopsided 30/31/19/20
    instead of 25/25/25/25.  Absolute bands make the score a property of the COMPANY:
    pool-invariant, run-to-run comparable, and unaffected by the row-vs-company cut.
    Six bands rather than four also give the size axis real resolution -- see
    MCAP_BAND_EDGES_USD for why the count is even and the range unchanged.

    A row with NO market cap (or a non-positive one) scores MCAP_QUANT_MISSING = 0.0,
    i.e. neutral, and 0.0 is NOT any band's score, so missing stays distinguishable from
    every real band.  Kept from the quartile implementation, whose defect it fixed
    (2026-07-25): ``pd.qcut`` assigns ``cat.codes == -1`` to NaN, and -1 fell straight
    through the ``(-1) * (code/3 - 0.5)`` mapping to **+0.8333** -- OUTSIDE the metric's
    intended range and BETTER than the most-rewarded real bucket by 0.333, so absent
    market cap earned the maximum small-cap reward.  Verified on the 2026-07-17 panel:
    exactly the 746 rows with no market cap carried +0.8333.  Same defect class as the
    EPStoEPSmean `return 0` sentinel and the Montier `fillna(99999)`.

    Degenerate-pool caveat GONE: the old ``duplicates='drop'`` path silently narrowed the
    range when quartile edges coincided, so on a small or clustered pool the mapping no
    longer covered [-0.5, +0.5].  Absolute edges cannot collapse, so the range is now the
    same on any pool, including a single row.
    """
    try:
        usd = pd.to_numeric(pd.Series(_mcap_for_quants(cdxtop)), errors="coerce")
        usd = usd.where(usd > MCAP_MIN_POSITIVE)          # <= 0 is a broken reading
        # side='right' => a value EQUAL to an edge falls in the HIGHER band, i.e. bands
        # are left-closed / right-open, matching the spec ("< $100M", "$100M - $300M").
        idx = np.searchsorted(np.asarray(MCAP_BAND_EDGES_USD, dtype=float),
                              usd.to_numpy(dtype=float), side="right")
        vals = pd.Series(np.asarray(MCAP_BAND_SCORES, dtype=float)[idx],
                         index=usd.index)
        # NaN sorts to the far end, so it must be overwritten, not banded.
        return vals.where(usd.notna(), MCAP_QUANT_MISSING)
    except Exception:
        return pd.Series(0.0, index=cdxtop.index)


# --------------------------------------------------------------------------- #
#  postBmRankingDict metrics                                                  #
# --------------------------------------------------------------------------- #
#  Minimum book equity for any ratio that DIVIDES by it.  Negative equity does not make a
#  return ratio bad -- it makes it INVERT, so a loss over a deficit reads as a high return.
#  Mirrors _IQ_MIN_ASSETS in role; `> 0` because zero equity is division by zero.
_ROE_MIN_EQUITY = 0.0


def postbm_metric(key, met, tempcdx, nq, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """One postBmRankingDict metric for a single ticker (postBoRank._compute_ticker_metrics).

    grahamNumberToPrice / returnOnEquity / bVpRatio / revenueGrowth / incomeQuality are
    special-cased in the ARITHMETIC; every other key is the head(window) mean of its ``eqMet``
    column.

    THE WINDOW AND THE FREQUENCY FACTOR BOTH COME FROM THE REGISTRY, not from this function:
    `window_quarters(key, nq)` and `flow_factor(key, rpy)`.  That is the point of the table
    -- there is no branch here that can apply a correction the table does not declare, and
    no key can reach the arithmetic without an entry (`_spec` raises).  `incomeQuality` used
    to get its factor INSIDE income_quality_accruals, which is why the tuple that was
    supposed to list the corrected metrics did not list it.

    The window is scaled to `rpy` so the average spans the same CALENDAR time for a
    semi-annual filer, and revenueGrowth's YoY shift is `rpy` rows (4 quarters OR 2 halves)
    instead of a hard-coded 4 -- on a semi-annual name a 4-row shift measured TWO-year
    growth and called it annual.
    """
    _wq = window_quarters(key, nq)
    if _wq is None:
        # The registry says this metric has NO window (point-in-time / pass-through), so it
        # cannot be computed as a head(w) mean.  Loud, because the silent alternative --
        # rp.scale_window(None, rpy) raising a bare TypeError deep in the arithmetic, or worse
        # a defaulted window -- is the failure mode the registry exists to remove.
        raise ValueError(
            "stage2_metrics.postbm_metric was asked for %r, which STAGE2_METRIC_SPEC declares "
            "as window basis %r -- it has no averaging window, so it cannot be computed here. "
            "Either it belongs in the postNewRankingDict block with its own function, or its "
            "registered window basis is wrong." % (key, _spec(key)[0]))
    w = rp.scale_window(_wq, rpy)
    ff = flow_factor(key, rpy)          # x1.0 unless the registry says flow-over-stock
    if key == "grahamNumberToPrice":
        #  THE ONE TYPE-D COLUMN THAT TAKES A BOUNDARY (nan_policy.BOUNDARY_LIMIT).  Fully
        #  undefined over the window AND undefined because an input was ADVERSE -> the limit
        #  0.0, which is this metric's floor.  Undefined because the INPUTS WERE MISSING ->
        #  refused (NaN -> column median).  `grahamUndefinedReason` is what tells the two
        #  apart, and it is 99.1% adverse / 0.9% gap on this panel -- which is the whole
        #  empirical case for treating "undefined" and "missing" as different objects.
        #  PARTIAL coverage keeps its own observations and is NOT collapsed (see
        #  window_verdict): a name with 4 of 16 computable Graham quarters WAS profitable four
        #  times.
        return _reduce(tempcdx["grahamNumber"] / tempcdx["price"], key, w, rpy,
                       tempcdx=tempcdx, boundary_ok=npol.graham_adverse_mask(tempcdx),
                       scoring_nq=nq) * ff
    elif key == "returnOnEquity":
        # SIGN-INVERSION GUARD (2026-08-04).  ROE = netIncome/equity, so a NEGATIVE equity with
        # a NEGATIVE net income gives a POSITIVE, often LARGE, return on equity -- the same
        # denominator-sign defect that `incomeQuality` was rewritten for (see
        # income_quality_accruals).  Stage-1 carries this criterion too and refuses the same
        # rows; this is the Stage-2 half of one fix, and the two must not diverge.
        #
        # MEASURED on Stage-1's head(8) window: the netIncome<0 / equity<0 cell passes the 12%
        # hurdle on 2,255 of 2,426 rows (92.95%), while netIncome>0 / equity<0 passes 0 of
        # 1,235 -- so the perverse group is essentially the whole negative-equity population.
        #
        # THE ROW-MASK IDIOM IS income_quality_accruals's, DELIBERATELY: mask the inadmissible
        # denominator to NaN, let the window mean skip it, and a name with NO admissible row
        # comes out NaN -> z = 0 = pool-neutral, never a real score.  Two consequences a
        # reviewer should weigh rather than take on trust:
        #  * a name with SOME negative-equity quarters is now scored on its admissible ones,
        #    which is mildly adversely selected -- the same objection that applies to
        #    incomeQuality today.  A stricter "refuse the whole name" rule is defensible; it
        #    would be a NEW convention, and inventing a third one here is worse than matching
        #    the existing one.
        #  * a fully-refused name lands at the column median rather than at a FLOOR, and the
        #    median sits ABOVE the single-negative band -- so strict "double negative ranks
        #    below every single negative" is NOT achieved here.  Deferred, and the reason is
        #    SCOPE, not impossibility: an earlier note claimed no finite floor exists because
        #    the single-negative band is unbounded below in the metric's own units.  That is
        #    true of the RAW units and irrelevant, because the pipeline ranks in SQUASHED z,
        #    which is BOUNDED -- `zeta = -squash_k` is a perfectly stable, pool-INDEPENDENT
        #    floor.  What is actually missing is a REFUSED channel distinct from MISSING:
        #    normalizeAndDropNA replaces +-inf with NaN before the ruler runs
        #    (postBoRank.py, the `df_clean[col].replace([np.inf, -np.inf], np.nan)` line), so a
        #    sentinel cannot reach the squash, and adding that channel is boundary-imputation
        #    work touching the shared normaliser -- a different, open item.
        #    Measured proportionality: 0 of 100 names in the deployed pool have ANY
        #    double-negative ROE row, so the floor changes nothing today.
        # Either way this is a strict improvement on the status quo, which scored those names
        # ABOVE the median on a number built from two negatives.
        _eq = pd.to_numeric(tempcdx["totalStockholdersEquity"], errors="coerce")
        _roe = pd.to_numeric(tempcdx[met], errors="coerce").where(_eq > _ROE_MIN_EQUITY)
        #  THE ADVERSE SELECTION THE COMMENT ABOVE FLAGS IS NOW PRICED, and by the general rule
        #  rather than by a carve-out for this metric.  The masked rows are non-computable rows,
        #  so `nan_policy`'s coverage test sees them: a name with FEWER THAN HALF its window
        #  admissible is no longer scored on its selected good quarters -- it goes to the column
        #  median.  MEASURED: 338 sources (4.37%) [universe], 0 [pool].  The "mildly adversely
        #  selected" residual is therefore bounded at coverage >= 0.50 rather than unbounded.
        return _reduce(_roe, key, w, rpy, tempcdx=tempcdx, scoring_nq=nq) * ff
    elif key == "bVpRatio":
        return _reduce(1 / tempcdx[met], key, w, rpy, tempcdx=tempcdx, scoring_nq=nq) * ff
    elif key == "revenueGrowth":
        return _reduce(tempcdx[met].pct_change(-int(rpy), fill_method=None),
                       key, w, rpy, tempcdx=tempcdx, scoring_nq=nq) * ff
    elif key == "incomeQuality":
        return income_quality_accruals(tempcdx, nq, rpy=rpy) * ff
    else:
        return _reduce(tempcdx[met], key, w, rpy, tempcdx=tempcdx, scoring_nq=nq) * ff


# --------------------------------------------------------------------------- #
#  incomeQuality -- SIGN-SAFE, SCALE-FREE  (audit D2, fixed 2026-08-01)        #
# --------------------------------------------------------------------------- #
# Minimum totalAssets for the denominator.  TA is a positive stock for any going concern;
# this only rejects the degenerate rows (0.35% of the universe panel are exactly 0, none
# negative), so it is a guard, not a filter.
_IQ_MIN_ASSETS = 0.0


def income_quality_accruals(tempcdx, nq, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """Earnings quality as CASH-BACKING OF EARNINGS, scaled by assets:

        mean over the window of   (CFO - netIncome) / totalAssets

    HIGH = operating cash flow exceeds accounting earnings = low accruals = GOOD.

    WHY THE RATIO IT REPLACES WAS BROKEN (audit D2).  Stage-2 weighted FMP's `incomeQuality`
    = CFO / netIncome at w = +0.072.  That is a ratio whose DENOMINATOR CHANGES SIGN, so it
    INVERTS for loss-makers, and it EXPLODES as NI -> 0.  Stage-1 got the sign-safe treatment
    in July (`CFOlessEarnings = CFO - NI`, createDicts.BoMetric_special_dict); Stage-2 was
    missed and kept the ratio.  Measured on the shipped 2026-07-17 top-100 panel, by quadrant
    (MEDIANS -- the means are meaningless because the ratio explodes):
        NI>0 CFO>0  healthy                     n=1827   median  +1.625
        NI>0 CFO<0  profit but no cash          n= 195   median  -1.078   (correctly bad)
        NI<0 CFO>0  loss but CASH-GENERATIVE    n= 184   median  -1.987   <-- the GOOD case,
                                                                              PENALISED hardest
        NI<0 CFO<0  loss AND burning cash       n=  85   median  +0.489   <-- the BAD case,
                                                                              REWARDED
    A company losing money while generating cash is the single clearest "earnings understate
    the business" signal there is, and the shipped metric ranked it BELOW a company losing
    money AND burning cash.  The per-name metric spanned -19.78 .. +190.41 on that pool.

    THE FIX, MEASURED PER SOURCE ON THE FULL 7,729-SOURCE UNIVERSE (trailing-year NI/CFO
    quadrants; the shipped top-100 is 99/100 profitable, so the inversion is invisible there
    and only bites in the carve-out cohort pools and any future pool holding loss-makers):
        quadrant                              n      OLD median      NEW median
        NI>0 CFO>0  healthy                 4596        +1.392         +0.0087
        NI>0 CFO<0  profit but no cash       322        +0.069         -0.0054
        NI<0 CFO>0  loss but CASH-GEN        1100        +0.128        +0.0222
        NI<0 CFO<0  loss AND burning        1575        +0.742         +0.0266
    THE CONSTRAINT THAT MATTERS IS MET: the GOOD loss-maker moves from far BELOW the healthy
    median (+0.128 vs +1.392, i.e. heavily penalised at w=+0.072) to ABOVE it (+0.0222 vs
    +0.0087, i.e. rewarded).  And "profit but no cash" is the only quadrant that goes negative,
    which is the one that should.

    SEMANTICS -- READ THIS BEFORE CALLING THE LAST ROW A RESIDUAL INVERSION.  The cash-BURNING
    loss-maker still edges the cash-GENERATING one (+0.0266 vs +0.0222).  That is correct by
    construction and is the SAME accepted semantics as the Stage-1 form (see
    createDicts.BoMetric_special_dict, which states it explicitly): this is an EARNINGS-QUALITY
    (accruals) test, NOT a profitability test.  A company with a large non-cash writedown
    (NI very negative, CFO mildly negative) genuinely does have earnings that understate its
    cash, and that is what this metric is asking.  Profitability is scored separately and by
    other metrics in this same vector (RoA, earnYield) and at Tier S in Stage-1.  Ordering
    loss-makers by profitability is not this metric's job, and building that in would
    re-introduce a second quantity into a metric that finally measures one thing.

    WHY totalAssets AND NOT REVENUE (the denominator must never approach or cross zero, or the
    explosion is simply rebuilt with a new fuse).  Measured over the full 176,781-row panel:
        totalAssets :  0 negative rows,  613 zero rows (0.35%),  1 NaN
                       -> and ZERO sources have all-nonpositive assets
        revenue     :  1,307 NEGATIVE rows,  10,477 zero rows (6.67% non-positive)
                       -> and 244 SOURCES are entirely zero-revenue
    Revenue can be legitimately zero (pre-revenue biotech, a shell, a holding company) and can
    even go NEGATIVE (contra-revenue / refunds), which would re-introduce the exact
    sign-flipping-denominator defect being fixed.  Total assets cannot go negative -- a
    NEGATIVE-EQUITY company still has positive assets, because equity, not assets, is what
    goes negative -- and no source in the universe lacks them entirely.  It is also the
    denominator the accruals literature uses (Sloan 1996).

    THEY DO NOT "AGREE ON BASIS BY CONSTRUCTION" WITH forensicFlags.sloanAccruals -- an
    earlier version of this docstring claimed that, and it is FALSE (corrected 2026-08-02,
    re-read off forensicFlags.buildSloanAccruals).  The two share only the DENOMINATOR
    VARIABLE, `totalAssets`, and differ on every other axis a basis is made of:
      * numerator period : PER-PERIOD (CFO - NI) here, TTM sums over `rpy` rows there;
      * denominator      : the POINT-IN-TIME totalAssets of the same row here, the AVERAGE
                           of the closing and one-year-earlier levels there;
      * reduction        : a mean over the scoring window here, the single most recent value
                           there;
      * SIGN             : OPPOSITE.  This metric is (CFO - NI), high = GOOD; sloanAccruals
                           is (NI - CFO), high = more accruals = BAD.
    So they are two different quantities that happen to be scaled by the same field name, and
    a reader who took the "agree by construction" line at face value would have read their
    signs the same way round.  Nothing in this function depends on them agreeing -- the claim
    was load-bearing only as reassurance, which is exactly why a wrong one is worse than none.

    A zero/NaN/negative TA row yields NaN, which normalizeAndDropNA maps to z = 0 = neutral --
    the Stage-2 convention for "not computable", never a real score.

    SIGN: unchanged at w = +0.072, and this is VERIFIED, not assumed.  The replaced ratio was
    high-is-good (for a profitable firm, more cash per unit of earnings is better) and so is
    this: CFO - NI > 0 means earnings are more than fully cash-backed.  On the healthy
    NI>0/CFO>0 population the two quantities are positively rank-correlated, so +0.072 keeps
    its meaning on the names where the old metric was not inverted.  No flip is applied.

    SCALE: (flow - flow) / stock, so it is a flow/stock ratio and takes the same per-quarter
    normalisation as earnYield / RoA -- a semi-annual filer's six-month CFO and NI over a
    point-in-time asset base would otherwise read ~2x a quarterly peer's.  x1.0 for quarterly,
    so the quarterly path is unchanged by the frequency correction itself.

    THAT FACTOR IS APPLIED BY THE CALLER, FROM THE REGISTRY -- `postbm_metric` multiplies by
    `flow_factor('incomeQuality', rpy)`, and STAGE2_METRIC_SPEC declares this metric
    FREQ_PER_QUARTER.  It is deliberately NOT applied inside this function any more (moved
    2026-08-02): while it lived here, `incomeQuality` was absent from the table that was
    supposed to list every flow-corrected metric, so the table said the opposite of what the
    code did.  A DIRECT caller of this function therefore gets the UNCORRECTED per-period
    value -- which is the honest thing for a function that takes no view on frequency
    treatment -- and must apply `flow_factor` itself if it wants the scored quantity.

    WEIGHT PROVENANCE, stated because it is a real caveat and not a defect to hide: 0.072 was
    fitted against the RATIO.  It is therefore a weight INHERITED by a different quantity.
    Re-fitting is a separate, unauthorised exercise; this is a known and accepted consequence
    of correcting the metric without re-running the weight fit.
    """
    ni = pd.to_numeric(tempcdx["netIncome"], errors="coerce")
    cfo = pd.to_numeric(tempcdx["netCashProvidedByOperatingActivities"], errors="coerce")
    ta = pd.to_numeric(tempcdx["totalAssets"], errors="coerce")
    ta = ta.where(ta > _IQ_MIN_ASSETS)          # 0 / negative / NaN -> NaN, never a divisor
    val = (cfo - ni) / ta
    #  Reduced through the shared NaN-policy seam, so the TA-masked rows count against coverage
    #  exactly as the ROE-masked ones do.  MEASURED: coverage < 0.50 on 6 sources (0.08%)
    #  [universe] / 0 [pool]; >= 2 interior gaps on 47 (0.61%) / 0.
    return _reduce(val, 'incomeQuality', rp.scale_window(nq, rpy), rpy,
                   tempcdx=tempcdx, scoring_nq=nq)


# --------------------------------------------------------------------------- #
#  postNewRankingDict metrics                                                 #
# --------------------------------------------------------------------------- #
def free_cash_flow_yield(tempfcf, tempmcap, nq, rpy=rp.DEFAULT_ROWS_PER_YEAR,
                         tempcdx=None):
    """FCF / marketCap, head(nq) mean (call site: postBoRank._compute_ticker_metrics).

    FLOW/STOCK: a semi-annual row's FCF is a 6-month flow over a point-in-time market
    cap, so the per-row yield reads ~2x a quarterly peer's.  The value is z-scored
    downstream, so the correction only needs to fix the SEMI-ANNUAL/QUARTERLY ratio and is
    applied on a common per-quarter basis (x1 quarterly = no-op).  Ruling applied
    2026-07-25; the previous note here said this was deferred.

    `tempcdx` is OPTIONAL and ADDITIVE (2026-08-05).  It is the only thing this function
    needs for the NAME-level calendar-gap test, and it is optional purely so the five existing
    call sites keep working unchanged; the two SCORING paths (postBoRank and
    baseline_tools/stage2_pit) DO pass it, and a test pins that they do.  Coverage and
    interior-gap tests apply either way -- they read the series, not the dates."""
    return _reduce(tempfcf / tempmcap, 'freeCashFlowYield', rp.scale_window(nq, rpy), rpy,
                   tempcdx=tempcdx, scoring_nq=nq) * rp.per_quarter_factor(rpy)


def free_cash_flow_per_share_growth(tempfcf, tempshares, nq,
                                    rpy=rp.DEFAULT_ROWS_PER_YEAR, tempcdx=None):
    """COMPOUND ANNUAL growth of TRAILING-YEAR FCF-per-share across the scoring window
    (call site: postBoRank._compute_ticker_metrics).

        (FCFps_ttm_newest / FCFps_ttm_oldest) ** (1 / years) - 1

    where each endpoint is the SUM of `rpy` consecutive per-share cells -- the newest full
    year, `.iloc[0:rpy]`, against the oldest full year inside the window -- and `years` is the
    calendar span between the two legs' end dates (row count / rpy only without dates).
    REFUSED (NaN) when either year is incomplete or non-finite, or when only the OLDEST year is
    non-positive (a turnaround).  A non-positive NEWEST year takes FCF_GROWTH_BURN_FLOOR.

    WHAT THIS REPLACES, AND WHY A MEAN OF RATIOS WAS NOT A GROWTH RATE.  Until 2026-10-05 this
    was `(fcf/shares).pct_change(-rpy)` reduced by a mean over the 16 window cells.  Each cell
    divides by the value `rpy` rows back, and that base is a SINGLE QUARTER'S free cash flow --
    a quantity that is routinely negative and routinely near zero for companies with no
    cash-flow problem at all.  Two consequences, and the first is worse than the second:

      * A NEGATIVE BASE INVERTS THE SIGN.  FCF/share improving from -2 to -1 reads as -50%.
        MEASURED on the 2026-10-05 general pool (100 names): 63 names carry at least one
        non-positive base inside the scored window.  `BOSS.DE` scored -7.82 -- the THIRD most
        negative value of the 97 computed, i.e. close to the largest penalty this metric can
        award -- while its trailing-year FCF/share had in fact gone from EUR 0.21 to EUR 8.95
        (EUR 14.8m to EUR 618.8m of free cash flow).  The metric was reporting the opposite
        of the company.
      * A NEAR-ZERO BASE MAKES THE MAGNITUDE ARBITRARY, AND THE BASE DOES NOT HAVE TO BE
        NEGATIVE FOR THAT.  `META`'s 2022-07-01 quarter was +0.118 per share; the cell that
        divided by it read +44.7, and the mean of sixteen cells came out at +2.864 -- "FCF per
        share grew 286% a year", against a true compound rate of +20.5%.  META sat at rank 14
        on the 2026-10-05 panel and ranks 23 on the honest number.  THIS IS WHY REFUSING ONLY
        THE NON-POSITIVE BASES IS NOT THE FIX: it does not touch META at all, and it removes
        the sign-flipped cells that were partially CANCELLING the inflated ones, which
        measurably made the worst readings WORSE (216050.KQ +79.2 -> +116.9).  The estimator
        had to go, not its worst cells.

    The two quantities are not a clean and a noisy version of one another.  On the 87 names of
    the 2026-10-05 pool where both are defined, Spearman rho = -0.14 (08-29: -0.02, 08-11:
    +0.17) and 34 names change SIGN.  Restricted to the 35 names with no non-positive base at
    all, rho = +0.415.  So the old column was substantially uninformative about the thing it
    was named for, and the w = 0.0818 fitted against it is a weight INHERITED by a different
    quantity -- the same caveat `income_quality_accruals` carries, and recorded for the same
    reason.  Re-fitting is a separate, unauthorised exercise.

    WHY A TRAILING YEAR AT EACH END RATHER THAN TWO SINGLE ROWS (the `nav_per_share_growth`
    shape).  BVPS is a point-in-time STOCK, so one row of it is a complete reading.  FCF is a
    FLOW and a seasonal one: a single quarter at either end would put the whole metric at the
    mercy of one quarter's working-capital swing, which is precisely the sensitivity that sank
    the old form.  Summing `rpy` rows is `altman_z`'s trailing-full-year idiom and carries its
    rule too -- an INCOMPLETE year is NaN, never a silently part-year sum, because a
    3-of-4-quarter numerator over a 4-quarter denominator understates growth by an arithmetic
    artifact rather than reporting one.

    A NON-POSITIVE LEG HAS NO RATE, AND THE TWO DIRECTIONS ARE TREATED DIFFERENTLY.  A
    fractional power of a negative ratio is undefined, and a ratio of two negatives says
    nothing about the direction of travel.  On 2026-10-05, 32 of the 40 refused names (all six
    pools) were TURNAROUNDS -- oldest year <= 0, newest > 0 -- including all 10 in the general
    top-100; 4 went from positive to burning cash and 4 burned cash in both years.
      * TURNAROUND: abstains; the cell is filled at the column median and the imputation
        ladder charges that fill like any other imputed weight (owner ruling: the charge
        stays).  No adverse multiplier -- not in `postBoRank.ADVERSE_ABSENCE_MULTIPLIER`.
      * BURNING CASH ON THE NEWEST YEAR: not the median -- the metric floor
        `FCF_GROWTH_BURN_FLOOR` (strict, per owner preference).

    A NEAR-ZERO POSITIVE BASE YEAR STILL STRETCHES THE RATIO, and no floor is applied against
    it -- measured, not assumed.  An `EPS_MEAN_FLOOR_FRAC`-style floor at 1% of the base
    year's own sum of |FCF/share| binds on NOBODY across all three panels (latent machinery),
    and at 10% it binds on 2 names per panel including `BOSS.DE`, whose +247%/yr IS a true
    reading of a EUR 15m -> EUR 619m trailing-year move.  The residual tail is real and
    bounded: max |value| falls 79.18 -> 5.46 (08-29: 8.20 -> 2.75, 08-11: 40.12 -> 2.67), and
    the squash caps any one name's contribution at |w| * k whatever the raw value.

    THE SEAM IS KEPT, by the idiom this module already uses for an endpoint pair (see
    `nav_per_share_growth` and `eps_to_eps_mean`): `_reduce` is called on the per-row
    FCF-per-share LEVEL series for its POLICY VERDICT ONLY -- coverage, interior gappiness and
    the name-level calendar test -- and its value (a mean) is discarded.  `window_verdict` is
    untouched and no other metric's treatment changes.

    THE ONE REGISTRY CHANGE THIS FORCES, stated because it is a real behaviour change and not
    bookkeeping: the declaration moves from FREQ_YOY_WINDOW to FREQ_SCALE_FREE.  The gated
    series is now a LEVEL series, which has no arithmetic lag at its old end, so
    `structural_lag` for this key must be 0 rather than `rpy` -- subtracting a lag that does
    not exist would forgive up to `rpy` genuinely missing rows in the coverage denominator of
    a short panel.  `flow_factor` returns 1.0 for both treatments, so nothing else moves, and
    the change is scoped to this key because `structural_lag` reads the registry per key.
    MEASURED side effect: `DLB` becomes computable on all three panels.  Under the old form a
    SINGLE vendor gap at row 11 punched TWO holes in the derived series -- the cell itself,
    and the cell `rpy` rows newer that used it as a base -- which tripped the >= 2
    interior-runs rule; the level series has the one hole the panel actually has.  On
    2026-10-05 that also takes DLB's imputed weight below `IMPUTED_EXCLUDE_AT`, so it
    re-enters the ranked output.

    Both legs are per-share trailing-YEAR flows, so the ratio is dimensionless and
    currency-invariant, and the ANNUALISATION carries the frequency: `years` is the calendar
    span between the legs, so a 16-row quarterly window and an 8-row semi-annual one are both
    the same three years (and a window with a missing quarter is not mistaken for 3 years).  `tempcdx` -- see free_cash_flow_yield.
    """
    fcfps = (pd.to_numeric(pd.Series(tempfcf).reset_index(drop=True), errors='coerce')
             / pd.to_numeric(pd.Series(tempshares).reset_index(drop=True), errors='coerce'))
    fcfps = fcfps.replace([np.inf, -np.inf], np.nan)
    w = rp.scale_window(nq, rpy)
    #  POLICY GATE, value discarded -- see "THE SEAM IS KEPT" above.
    _gate = _reduce(fcfps, 'freeCashFlowPerShareGrowth', w, rpy,
                    tempcdx=tempcdx, scoring_nq=nq)
    if pd.isna(_gate):
        return np.nan
    if w and len(fcfps) > w:
        fcfps = fcfps.head(w)
    rows = len(fcfps)
    n = int(rpy)
    if n < 1 or rows < 2 * n:
        #  the two trailing years would overlap (or there is no window at all), so there
        #  is no span to annualise over
        return np.nan
    newest = fcfps.iloc[0:n]
    oldest = fcfps.iloc[rows - n:rows]
    if newest.isna().any() or oldest.isna().any():
        #  an INCOMPLETE year is refused, never summed short -- altman_z's rule
        return np.nan
    ttm_new = _finite(newest.sum())
    ttm_old = _finite(oldest.sum())
    if ttm_new is None or ttm_old is None:
        return np.nan
    if ttm_new <= 0:
        #  BURNING CASH NOW: the metric's floor, not the median (FCF_GROWTH_BURN_FLOOR).
        return FCF_GROWTH_BURN_FLOOR
    if ttm_old <= 0:
        #  TURNAROUND: no rate from a non-positive base -- median fill + ladder charge (owner).
        return np.nan
    years = _leg_span_years(tempcdx, rows, n, rpy)
    if not years or years <= 0:
        return np.nan
    try:
        return (ttm_new / ttm_old) ** (1.0 / years) - 1.0
    except OverflowError:
        #  a near-zero base over a sub-year span: no finite rate to state
        return np.nan


#  The value a name burning cash on its NEWEST trailing year takes: the analytic limit of the
#  growth rate as the newest leg -> 0+, i.e. -100%/yr, the floor of the metric -- the same
#  column-space boundary idiom as `nan_policy.BOUNDARY_LIMIT['grahamNumberToPrice']`, not the
#  ladder multiplier, which leaves the cell at the median.  Strict, per owner preference.
FCF_GROWTH_BURN_FLOOR = -1.0


def _leg_span_years(tempcdx, rows, n, rpy):
    """Years between the two trailing-year legs' END dates (rows 0 and rows-n, newest-first),
    from `periodEndDate` (else `date`); the row count / rpy only when no dates are available."""
    for col in ('periodEndDate', 'date'):
        if tempcdx is not None and col in getattr(tempcdx, 'columns', []):
            d = pd.to_datetime(pd.Series(tempcdx[col]).reset_index(drop=True), errors='coerce')
            if len(d) >= rows and pd.notna(d.iloc[0]) and pd.notna(d.iloc[rows - n]):
                a, b = d.iloc[0], d.iloc[rows - n]
                return abs((a.year - b.year) * 12 + (a.month - b.month)
                           + (a.day - b.day) / 30.4375) / 12.0
    return (rows - n) / float(rpy)


def interest_coverage(tempcdx, nq, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """operatingIncome / interestExpense, head(nq) mean -- the S block's Tier-1 instrument
    (call site: postBoRank._compute_ticker_metrics).

    "Can one period's operating profit cover one period's interest bill?"  This is the
    question a STOCK leverage ratio cannot answer, and until 2026-08-06 the Stage-2 solvency
    block had no direct instrument for it at all -- `currentRatio` is a liquidity proxy and
    `Altman-Z` is a 1968 discriminant fitted on US manufacturers.

    Both legs are the SAME PERIOD'S FLOW, so the ratio is frequency-invariant: it takes no
    per-quarter factor, only the averaging window scales.  That matches Stage-1's own
    `uInterestCoverage`, which deliberately has no STAGE1_FLOW_CORRECTION entry.

    THE GUARD IS THE SUBSTANTIVE HALF, and it is the same one Stage-1 makes (calcMetrics):
    **rows with `interestExpense <= 0` are REFUSED (NaN), not scored.**  FMP reports 0 for a
    DEBT-FREE name, so dividing would give +/-inf -> a debt-free company would be marked down
    or up on an arithmetic artifact of having no debt.  Refusing the row hands the leverage
    question to the rest of the block instead.  A NEGATIVE interestExpense (a net-interest-
    income presentation, which is why this metric is out of domain for FIN-3 altogether) is
    refused on the same line.

    A negative `operatingIncome` over a positive interest bill is NOT refused: an operating
    loss that cannot service the debt is a real and adverse reading, and it is the exact
    reading this block exists to catch.
    """
    oi = pd.to_numeric(tempcdx["operatingIncome"], errors="coerce")
    ie = pd.to_numeric(tempcdx["interestExpense"], errors="coerce")
    #  refuse the row rather than divide: see the guard note above
    ie = ie.where(ie > 0)
    return _reduce((oi / ie).replace([np.inf, -np.inf], np.nan),
                   'interestCoverage', rp.scale_window(nq, rpy), rpy,
                   tempcdx=tempcdx, scoring_nq=nq)


def nav_per_share_growth(tempcdx, nq, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """Annualised growth of BOOK VALUE PER SHARE across the scoring window -- FIN-1's R-block
    Tier-1 carrier (call site: postBoRank._compute_ticker_metrics).

        (BVPS_newest / BVPS_oldest) ** (1 / years) - 1,   years = (rows - 1) / rpy

    **THIS IS A PROXY, AND THE NAME OVERSTATES IT.**  The NAV leg is GAAP
    `bookValuePerShare`, which EQUALS net asset value per share only under US
    investment-company accounting (ASC 946, where the portfolio is carried at fair value).
    For every other vehicle in the cohort it is an APPROXIMATION whose error is whatever the
    balance sheet carries at cost rather than at fair value.  No endpoint this pipeline
    fetches publishes a real NAV, so no exact form is available; do not read, quote or render
    this column as a fund-published NAV.  (reviewReference.METRIC_BASIS repeats the caveat on
    the review page, which is the artifact the CEO actually reads.)

    WHAT IT MEASURES, AND WHY IT IS NOT `bVpRatio` AGAIN.  It is deliberately NOT the
    price-to-NAV DISCOUNT -- that level is already carried by `bVpRatio` (P-A), and a
    discount-persistence column measures rho = +0.806 against it.  This asks whether the NAV
    is REAL: a stated NAV that is an accounting artifact fails to COMPOUND, whatever the
    discount to it.  Measured on the 88-name FIN-1 cohort: computable on 87, and
    rho = -0.277 against `bVpRatio`.  Full reasoning in scoringWeights D.4.

    REFUSED (NaN) when either endpoint is absent or <= 0.  A non-positive book value makes the
    ratio meaningless rather than merely large -- and for a vehicle whose thesis IS its book
    value, a negative one is a different object, not a bad score.  Fractional powers of a
    negative base are also undefined, so there is nothing to compute.  NaN then imputes to the
    column MEDIAN like every other Stage-2 metric; it is never 0.0, which on a positive-weight
    column would assert "did not compound" -- a judgement made from missing data.

    Both legs are per-share stocks, so the ratio is scale-free and currency-invariant; the
    ANNUALISATION carries the frequency, because `years` is derived from the row count and
    `rpy` (a 16-row quarterly window and an 8-row semi-annual one are both 4 years).
    """
    try:
        bvps = pd.to_numeric(tempcdx["bookValuePerShare"], errors="coerce")
        bvps = bvps.replace([np.inf, -np.inf], np.nan)
        w = rp.scale_window(nq, rpy)
        #  POLICY GATE, the `eps_to_eps_mean` idiom: this metric is an ENDPOINT PAIR, not a
        #  reduction, so it cannot be expressed through `_reduce` -- but it IS a registered
        #  windowed metric and must therefore take the same NAME-level calendar-gap refusal as
        #  every other one.  Only the NaN-ness of `_gate` is used; its value (the mean BVPS
        #  over the window) is not the metric.
        _gate = _reduce(bvps, 'navPerShareGrowth', w, rpy, tempcdx=tempcdx, scoring_nq=nq)
        if pd.isna(_gate):
            return np.nan
        if w and len(bvps) > w:
            bvps = bvps.head(w)
        rows = len(bvps)
        if rows < 2:
            return np.nan
        newest = _finite(bvps.iloc[0])
        oldest = _finite(bvps.iloc[rows - 1])
        if newest is None or oldest is None or newest <= 0 or oldest <= 0:
            return np.nan
        years = (rows - 1) / float(rpy)
        if years <= 0:
            return np.nan
        return (newest / oldest) ** (1.0 / years) - 1.0
    except Exception:
        return np.nan


def tbv_p_ratio(tempcdx, nq, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """Tangible book value per share / price, head(nq) mean
    (call site: postBoRank._compute_ticker_metrics).
    Both inputs are point-in-time STOCKS, so only the averaging window scales."""
    return _reduce(tempcdx["tangibleBookValuePerShare"] / tempcdx["price"],
                   'tbVpRatio', rp.scale_window(nq, rpy), rpy,
                   tempcdx=tempcdx, scoring_nq=nq)


# Minimum |mean EPS| for the EPStoEPSmean denominator, as a FRACTION of the mean
# ABSOLUTE EPS over the same window.  Below this the mean is a near-cancellation of
# a swinging EPS series (mean ~ 0 with large |EPS|), so the ratio explodes on
# arithmetic rather than on economics -> NaN (= neutral) instead of a huge number.
EPS_MEAN_FLOOR_FRAC = 0.01


#  EPStoEPSmean's BASELINE window, in QUARTERS, scaled to the filer's own frequency by
#  rp.scale_window -- the same treatment CYCLEHEAT_BASE_NQ gives CycleHeat, and for the
#  same reason.
#
#  WHY A CAP EXISTS AT ALL (fix, 2026-07-31).  This was the LAST uncapped window in the
#  Stage-2 block: `epsmean = eps.mean()` took no `nq` and averaged the WHOLE per-ticker
#  panel, and `cdx_dftop100` has no row cap (postBo.py), so the baseline length WAS the
#  fetch depth.  The metric is (epsmean - ewma_recent) / |epsmean| with w = +0.056, so
#  POSITIVE = recent EPS below the stock's own history = REWARDED.  A longer baseline drags
#  `epsmean` toward older, smaller earnings, which makes the numerator more negative for any
#  company whose EPS has GROWN -- i.e. the longer the fetch, the harder a grower is
#  penalised.  Measured on the shipped 2026-07-17 top-100 (90 names defined on both windows),
#  full 24-row panel vs the most recent 12 rows:
#      mean  -1.317 -> -0.623      std 2.715 -> 1.291      spearman 0.785
#      14 of 90 names CHANGE SIGN, i.e. flip from penalised to rewarded or back
#      rising-EPS names (n=78): -1.461 on the full panel vs -0.533 on the recent half
#      falling-EPS names (n=9):  -0.004 on the full panel vs -1.159 on the recent half
#  So the full-panel baseline is inverted relative to the metric's own thesis: it punishes
#  growth and spares decline.  At `-nrperiods 80` the baseline becomes ~20 YEARS and the
#  metric stops being a mean-reversion/trough detector at all -- it becomes a 20-year growth
#  penalty.  The cap makes the baseline a fixed CALENDAR span regardless of fetch depth.
#
#  WHY 28 QUARTERS -- deliberately the SAME VALUE as CYCLEHEAT_BASE_NQ, chosen by the same
#  two constraints: long enough to contain a full business cycle (the history a
#  mean-reversion baseline needs), and >= the ~24 rows a quarterly filer carries on the
#  CURRENT panel so it CANNOT BIND there -- making this change BIT-IDENTICAL for every
#  quarterly name today, which is the regression that matters.  It is kept as its OWN
#  constant rather than an alias of CYCLEHEAT_BASE_NQ: these are two different metrics with
#  two different baselines, and one must not move silently when the other is retuned.
#
#  DECLARED IN THE REGISTRY as STAGE2_METRIC_SPEC['EPStoEPSmean'] -> WINDOW_EPS_MEAN_BASE, and
#  `window_quarters('EPStoEPSmean', nq)` returns THIS constant.  The registry decides WHICH
#  window basis the metric uses; this constant is the VALUE of that basis and keeps the
#  reasoning above.  test_stage2_registry pins the two together so the default below cannot
#  drift from the declaration.
EPS_MEAN_BASE_NQ = 28


#  ###################################################################################
#  ##   WHY `EPStoEPSmean` IS NaN -- A PER-NAME REASON STAMP (Q-97, 2026-09-07)      ##
#  ###################################################################################
#  THE DEFECT.  `postBoRank.ADVERSE_ABSENCE_MULTIPLIER` charges an absent `EPStoEPSmean` at
#  x2.0 on the CEO's 2026-09-01 ruling, because for THIS column absence usually IS the adverse
#  fact: the metric is NaN because a recent quarter was a loss, and the median fill would
#  otherwise score a loss-maker as typical.  But the gate that establishes "a recent quarter was
#  a loss" is `all(eps.iloc[0:rpy] > 0)`, and `NaN > 0` is ALSO False -- so a single MISSING
#  recent EPS, a vendor gap, fails the same gate and would be charged as though it were a loss.
#  A second path is reason-blind for the same reason: the `den <= EPS_MEAN_FLOOR_FRAC * scale`
#  floor returns NaN on a near-cancelling EPS series, which is arithmetic, not adversity.
#  `postBoRank` recorded both as a KNOWN OPEN ITEM because `stage2_metrics.py` was outside the
#  file scope of the change that added the multiplier.  This closes it.
#
#  INCIDENCE, MEASURED, so the size of the thing is known and not guessed.  Re-walking this
#  function's own gates for every source:
#      panel / pool                       computed  adverse-loss  vendor-gap  floor  refused
#      CUR3K 2026-08-11 top-100 pool            91             7           0      0        2
#      CUR3K 2026-08-11 universe (2,624)     1,260         1,323           0      2       39
#      CUR6K 2026-08-29 top-100 pool            93             5           0      0        2
#      CUR6K 2026-08-29 universe (4,934)     2,515         2,356           0      2       61
#  The pool numbers reproduce `postBoRank`'s own 7-adverse / 2-gap split on the 08-11 panel
#  independently, which is the check that this re-walk is walking the right gates.
#  *** THE VENDOR-GAP PATH IS LATENT: 0 of 2,624 and 0 of 4,934.  So this fix changes NO score
#  on either panel, and that is the honest headline.  What it changes is that the multiplier
#  stops being reason-blind -- the defect was that NOTHING WOULD HAVE STOPPED IT, not that it
#  was firing. ***  The FLOOR path is NOT latent: 2 sources per universe (AQN.TO and QNST on
#  08-11; 039840.KQ and 0AAJ.L on 08-29).  Neither is in either top-100 today, so neither is
#  charged today -- but they are live rows one pool boundary away from being charged 2.0x for
#  arithmetic.
#
#  WHY AN OUT-PARAMETER AND NOT A SECOND FUNCTION.  A `reason_for_eps_to_eps_mean(tempcdx)`
#  helper would have to re-walk the same five gates in the same order, and one fact computed in
#  two places drifting apart is this repo's most-logged defect class.  The `reason=` list is the
#  idiom `getData_fmp.fillPreReqdf` already uses for `conflicts=` and `fallbacks=`: default
#  None collects nothing, so every existing caller -- including the offline reproduction -- is
#  bit-identical and cannot even observe the change.
EPS_MEAN_REASON_COMPUTED = ''
EPS_MEAN_REASON_ADVERSE_LOSS = 'adverse-loss'
EPS_MEAN_REASON_VENDOR_GAP = 'vendor-gap'
EPS_MEAN_REASON_FLOOR = 'floor'
EPS_MEAN_REASON_WINDOW_REFUSED = 'window-refused'
EPS_MEAN_REASON_SHORT_HISTORY = 'short-history'
EPS_MEAN_REASONS = (EPS_MEAN_REASON_ADVERSE_LOSS, EPS_MEAN_REASON_VENDOR_GAP,
                    EPS_MEAN_REASON_FLOOR, EPS_MEAN_REASON_WINDOW_REFUSED,
                    EPS_MEAN_REASON_SHORT_HISTORY)
#  THE ONLY REASON THE MULTIPLIER MAY CHARGE.  One tuple, read by the charge site, so "which
#  absences are adverse" is a single fact rather than a condition repeated downstream.
#    * `vendor-gap` -- the CEO ruled this out explicitly ("do not double-charge a genuine
#      vendor gap"), and it is the whole point of the stamp.
#    * `floor` -- a near-cancelling mean EPS makes the ratio explode on arithmetic rather than
#      on economics; that is a property of the DENOMINATOR, not of the company's earnings.
#    * `window-refused` -- the NAME-LEVEL calendar-gap refusal (the company stopped filing).
#      Such a name arrives at the ladder with a huge imputed-weight share and is EJECTED by the
#      top rung rather than charged, so this entry is belt-and-braces; it is listed anyway
#      because "the ladder happens to catch it first" is a property of the cut, not of the
#      reason, and the cut is a CEO-tunable number.
#    * `short-history` -- fewer rows than the positivity gate needs.  Absence of data.
EPS_MEAN_ADVERSE_REASONS = (EPS_MEAN_REASON_ADVERSE_LOSS,)


def eps_to_eps_mean(tempcdx, nq=EPS_MEAN_BASE_NQ, rpy=rp.DEFAULT_ROWS_PER_YEAR,
                    reason=None):
    """Exponentially-weighted recent EPS vs its baseline-window mean, expressed as a
    FRACTION OF THAT MEAN (call site: postBoRank._compute_ticker_metrics).

      (epsmean - ewma_recent_eps) / |epsmean|

    Positive = the most recent year sits BELOW the stock's own EPS history (the
    mean-reversion side the +0.056 weight is betting on); negative = above.

    `epsmean` -- the BASELINE -- is the mean over the most recent
    `scale_window(nq, rpy)` rows, NOT over the whole panel (fix 2026-07-31; see
    EPS_MEAN_BASE_NQ for the measured defect).  Both the baseline and the
    EPS_MEAN_FLOOR_FRAC scale are computed over that same window, so the floor test
    stays a comparison of two quantities on one window.  `nq` is in QUARTERS and
    `rpy` scales it to the filer's own frequency, so the baseline spans the same
    CALENDAR time for a semi-annual filer as for a quarterly one -- and, crucially,
    the same span whatever `-nrperiods` the fetch used.

    DIMENSIONLESS (audit C4 fix, 2026-07-19).  The numerator alone is in currency
    per share, so the metric used to be a mixed-currency PRICE/EPS-LEVEL ranking,
    not a deviation measure: cross-sectionally z-scoring it ranked a KRW-quoted
    name (SKHY, ~807,000/share) far above every USD name for arithmetic reasons.
    Measured on the shipped 2026-07-17 top-100: spearman(|metric|, share price) =
    0.642 (pearson 1.00, driven by SKHY alone; 0.786 excluding it) BEFORE, and
    -0.058 after dividing by |epsmean|.  A share split -- which changes nothing
    economically -- used to move this metric by the split factor; now it does not.

    NaN, NOT 0, when the metric is undefined (audit C4, second limb).  The old
    `return 0` sentinel was a RAW zero that then z-scored to (0 - poolmean)/std,
    i.e. a real, pool-dependent, non-neutral score for "not computable".  NaN is
    the honest answer and normalizeAndDropNA maps it to z = 0 = genuinely neutral,
    which is the Stage-2 convention for missing data everywhere else.

    NO BOUNDARY IMPUTATION HERE -- THIS COLUMN IS *REFUSED*, DELIBERATELY (2026-08-05).
    nan-policy.md ADDENDUM A2 assigns this metric a boundary of -1.0.  That is wrong twice
    over, and both reasons are recorded in `nan_policy.REFUSED_NOT_IMPUTED['EPStoEPSmean']`:
      * THE SPEC'S LIMIT IS THE LIMIT OF THE SIGN-REVERSED FORMULA.  It writes
        "(EPS - mean)/abs(mean)"; the shipped formula below is (mean - recent)/|mean|.
      * TAKE THE ACTUAL LIMIT AND IT IS NOT A FLOOR.  Driving the non-positive recent EPS to
        0+ sends the EWMA term to 0, leaving epsmean/|epsmean| = +1 whenever epsmean > 0 --
        and +1.0 is this metric's OBSERVED MAXIMUM, i.e. the most-REWARDED value (w = +0.0516).
        Measured over the 3,888 sources that hit the positivity gate: the limit is not even a
        constant (min -275.79, median -1.00, max +1.00) and is positive for 25.8% of them.
      ADDENDUM A1 admits a boundary only where the limit is FINITE *and* the metric's WORST
      admissible value, so its own escape clause fires: REFUSE.
    AND REFUSING IS ALSO WHAT THE CEO'S INSTRUCTION WANTS, which is the part worth reading
    twice: this NaN was never a punishment.  The positivity gate exists to stop a LOSS-MAKER
    collecting the maximum mean-reversion reward, so imputing at any boundary would either
    hand it that reward (+1) or invent a fresh punishment (-1) -- and "I don't think we should
    punish them again for it" rules out the second.  The column median is the neutral answer
    and it is what a NaN already gets.
    """
    #  `reason`: optional LIST.  The reason this metric is NaN is appended to it (see the
    #  EPS_MEAN_REASON_* block above for the vocabulary and the measured incidence).  Default
    #  None = collect nothing, which keeps every existing caller bit-identical -- the same
    #  out-parameter idiom `getData_fmp.fillPreReqdf` uses for `conflicts=`/`fallbacks=`.
    #  A computed value appends nothing, so `reason == []` and "no reason recorded" are the
    #  same statement: the metric is defined.
    def _why(tag):
        if reason is not None:
            reason.append(tag)
        return np.nan
    eps = tempcdx["netIncome"] / tempcdx["weightedAverageShsOut"]
    eps = eps.replace([np.inf, -np.inf], np.nan)
    #  POLICY GATE (added 2026-08-05 -- REVIEW FINDING).  This function did NOT go through the
    #  shared seam, so it took NO calendar-gap test at all: on a frame with two filing stoppages
    #  `RoA` and `CycleHeat` came back NaN and this metric came back with a real value.  Three
    #  places asserted the property the code lacked (`_reduce`'s "THE ONE SEAM" docstring,
    #  `nan_policy.SCORING_WINDOW_NQ`'s "falls back to this", and a test that enumerated seven
    #  functions by hand and omitted this one).  The enumeration is now DERIVED from the registry
    #  (`windowed_metric_keys`) so it cannot omit a metric again.
    #  Only the NaN-ness of `_gate` is used; its value (the mean EPS over the baseline window) is
    #  not the metric.  This column is TYPE-D, so `window_verdict` deliberately does NOT apply the
    #  coverage or interior-gap tests to it -- a partial Graham/EPS history keeps its own
    #  observations (ADDENDUM A's closing clause).  What the gate adds here is the NAME-level
    #  calendar-gap refusal, which is not Type-D-conditional: a company that stopped filing twice
    #  has no trustworthy window for ANY windowed metric.
    _gate = _reduce(eps, 'EPStoEPSmean', rp.scale_window(nq, rpy), rpy, tempcdx=tempcdx)
    if pd.isna(_gate):
        return _why(EPS_MEAN_REASON_WINDOW_REFUSED)
    # BASELINE TRUNCATION.  tempcdx is NEWEST-FIRST (postBoRank._sort_cdx_newest_first, and
    # the offline PIT loop sorts the same way), so head() keeps the MOST RECENT rows -- the
    # same end of the series the EWMA below reads via iloc[0:rpy].  Truncating by ROW (no
    # dropna) rather than by observation is deliberate: it matches every other head()-window
    # metric in this module, and it leaves the positional iloc indices the EWMA depends on
    # exactly where they were, so a panel shorter than the window is untouched.
    _win = rp.scale_window(nq, rpy)
    if _win and len(eps) > _win:
        eps = eps.head(_win)
    epsmean = eps.mean()
    a = 0.4
    tw = a * (1 + (1 - a) + (1 - a) ** 2 + (1 - a) ** 3)
    # POSITIVITY GATE over the most recent YEAR: `rpy` rows, not a hard-coded 4.  On a
    # semi-annual filer 4 rows is TWO years, so the gate demanded two straight profitable
    # years where a quarterly peer only had to show one.
    # The length guard is a no-op for the live top-100 pool (always >= 4 rows) but is
    # load-bearing for the offline survivorship-clean reproduction, whose dead-merged
    # universe includes short-history names -- without it the indexed access below raises.
    #  ---- THE THREE GATES, EACH NAMING ITSELF (Q-97) -----------------------------------
    #  `all(eps.iloc[0:_ny] > 0)` IS FALSE FOR TWO DIFFERENT FACTS -- a recent LOSS and a
    #  recent MISSING quarter -- and the multiplier downstream charges only one of them.  The
    #  gate is therefore SPLIT rather than merely annotated: the NaN test runs FIRST, so a
    #  vendor gap can never be reported as a loss.  The arithmetic is unchanged; both branches
    #  still return NaN, and the pass condition is still "the whole recent year is positive".
    _ny = int(rpy)
    if len(eps) < max(4, _ny):
        return _why(EPS_MEAN_REASON_SHORT_HISTORY)
    _head = eps.iloc[0:_ny]
    if _head.isna().any():
        return _why(EPS_MEAN_REASON_VENDOR_GAP)
    if bool((_head > 0).all()):
        den = abs(epsmean)
        scale = eps.abs().mean()
        if (not np.isfinite(den) or not np.isfinite(scale)
                or den <= EPS_MEAN_FLOOR_FRAC * scale):
            #  ARITHMETIC, NOT ADVERSITY.  The mean of a swinging EPS series can cancel to
            #  near zero with large |EPS| on both sides; the ratio then explodes on the
            #  denominator.  Nothing about that is a fact about the company's earnings, so it
            #  must not be charged as one -- the reviewer's second reason-blind path.
            return _why(EPS_MEAN_REASON_FLOOR)
        # The exponential weighting spans the most recent YEAR: `rpy` terms with
        # geometric weights (1-a)^k, renormalised by their own sum so the weights still
        # total 1 whatever rpy is.  With rpy=4 `tw` and the four terms are unchanged, so a
        # quarterly name is bit-identical.
        _w = [(1 - a) ** k for k in range(_ny)]
        _tw = a * sum(_w)
        raw = epsmean - (a / _tw) * sum(eps.iloc[k] * _w[k] for k in range(_ny))
        return raw / den
    #  The remaining case: every recent EPS is PRESENT and at least one is <= 0.  That is the
    #  loss the positivity gate exists for, and the only absence the multiplier may charge.
    return _why(EPS_MEAN_REASON_ADVERSE_LOSS)


def price_growth(tempcdx, nq, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """Per-period price appreciation, head(nq) mean
    (call site: postBoRank._compute_ticker_metrics).

    cdx is NEWEST-first, so pct_change(-1) = (newer - older)/older is POSITIVE
    when the price rose.  NO negation (the leading '-' was a sign bug removed in
    lockstep here and offline).  NaN when the price column is missing/empty.
    """
    if "price" in tempcdx.columns and not tempcdx["price"].empty:
        # pct_change(-1) is ONE REPORTING PERIOD, which is already frequency-relative --
        # it needs no rescaling. Only the averaging window does, so the mean covers the
        # same calendar span for both frequencies. (A semi-annual name's per-period price
        # change is a 6-month move vs a quarterly name's 3-month one -- a LEVEL
        # difference the window cannot fix; priceGrowth is w=0.000 so nothing rests on
        # it, but it is noted with freeCashFlowYield in the report.)
        return _reduce(tempcdx["price"].pct_change(-1, fill_method=None),
                       'priceGrowth', rp.scale_window(nq, rpy), rpy,
                       tempcdx=tempcdx, scoring_nq=nq)
    return np.nan


def altman_z(tempcdx, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """Altman-Z from fundamentals, most-recent row
    (call site: postBoRank._compute_ticker_metrics).

    Z = 1.2*x1 + 1.4*x2 + 3.3*x3 + 0.6*x4 + 1.0*x5.  NaN when unusable.

    x3 (EBIT/TA) and x5 (Sales/TA) are FULL-YEAR flows in the published model, and are
    now computed as TRAILING FULL-YEAR SUMS over `rpy` rows (valuation-specialist
    annualization ruling, 2026-07-25).  They used to take a SINGLE period's
    operatingIncome and revenue against total assets, which (a) put both terms at ~1/4
    of their intended magnitude -- the audit's 1/4-scale defect, which is why the mcap
    term x4 dominated Z -- and (b) exposed them to the quarter's seasonality.  Summing
    the trailing year fixes both at once, and does so for BOTH frequencies (4 quarters or
    2 halves).  x1 / x2 / x4 are STOCK/STOCK and are untouched.

    NOTE this is NOT a no-op for quarterly names: x3 and x5 grow ~4x, so Z rises (median
    4.369 -> 5.303 on the shipped top-100).  It does NOT make the published 1.8/3.0
    distress bands usable -- an earlier version of this comment claimed that, wrongly.
    Those bands are DELIBERATELY UNUSED here: the display is VERDICT_GRAY with no tick and
    the R3 Z-limb was removed, precisely because this quantity is not the published Z.  It
    is still ~one term: independently re-derived under the annualized code, 0.6*x4
    (marketCap/totalLiabilities) is 66.5% of mean |contribution| and correlates +0.997 with
    Z.  The value of the fix is that the flow terms are now sign-correct and
    seasonality-free, not that Z became interpretable.
    Altman's absolute coefficients are why a genuine
    full-year sum is required here rather than the per-quarter normalisation used for the
    z-scored metrics.
    """
    try:
        n = int(rpy)
        if len(tempcdx) >= 1:
            curr = tempcdx.iloc[0]
            ta = curr["totalAssets"]
            tl = curr["totalLiabilities"]
            if ta > 0 and tl > 0:
                x1 = (curr["totalCurrentAssets"] - curr["totalCurrentLiabilities"]) / ta
                x2 = curr["totalStockholdersEquity"] / ta
                # Trailing full-year flow sums (newest-first frame -> head(n)).  NaN when
                # the year is incomplete, so a short history yields NaN rather than a
                # silently part-year Z.
                if len(tempcdx) < n:
                    return np.nan
                _oi = pd.to_numeric(tempcdx["operatingIncome"], errors="coerce").head(n)
                _rev = pd.to_numeric(tempcdx["revenue"], errors="coerce").head(n)
                if _oi.isna().any() or _rev.isna().any():
                    return np.nan
                x3 = _oi.sum() / ta
                x4 = curr["marketCap"] / tl
                x5 = _rev.sum() / ta
                return 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5
        return np.nan
    except Exception:
        return np.nan


#  Piotroski's prior-period row is ONE YEAR back, which is `rpy` rows: 4 for a quarterly
#  filer, 2 for a semi-annual one.  tempcdx is NEWEST-FIRST
#  (postBoRank._sort_cdx_newest_first), so row `rpy` is one year older than row 0.
_PIOTROSKI_YOY_LAG = 4          # quarterly default; see piotroski(rpy=...)


def piotroski(tempcdx, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """Piotroski F-score (9 binary criteria) from fundamentals, current vs the
    SAME QUARTER ONE YEAR EARLIER (call site:
    postBoRank._compute_ticker_metrics).  NaN when unusable.

    YEAR-OVER-YEAR, not quarter-over-quarter (audit C2 fix, 2026-07-19).  Six of
    the nine criteria (p3 dROA, p5 dLeverage, p6 dLiquidity, p7 dilution, p8
    dMargin, p9 dTurnover) are Piotroski DELTA tests defined against the prior
    YEAR.  They used to read tempcdx.iloc[1] -- the previous QUARTER -- which
    makes every delta a seasonal comparison (a retailer's Q4-vs-Q3 margin move is
    seasonality, not fundamental improvement).  Measured on the 2026-07-17
    shipped top-100: corr(quarterly version, yearly version) = 0.545 and 33% of
    the pool crosses the >=7 / <7 "strong F-score" line, so this is a material
    re-ordering, not a rounding difference.

    SEMI-ANNUAL REPORTERS -- RESOLVED (2026-07-25).  FMP labels H1/H2 as Q2/Q4, so a
    semi-annual filer has 2 rows per year and a fixed lag of 4 compared against TWO
    years ago.  The lag is now `rpy` (reporting_period), so a semi-annual name compares
    H1 against the PRIOR YEAR'S H1 and a quarterly name is unchanged at 4.

    A NaN COMPONENT NOW MAKES THE COMPOSITE NaN (nan-policy.md D-9 / section 4a, 2026-08-05).
    IT DID NOT BEFORE, AND THAT WAS THE DEFECT: `NaN > x` is False, so a missing input scored
    the point 0 -- INDISTINGUISHABLE FROM FAILING THE TEST.  A company was therefore marked
    down for a gap in the provider's data, which is the one thing this project's standing
    premise forbids ("missing data must never reward by default" cuts both ways: it must not
    silently PUNISH either, because a punishment for absence is not a measurement of the
    company).
    WHY NaN AND NOT "the fraction of the computable tests passed": that form would REWARD a
    company for having fewer tests apply to it.  Making the COMPOSITE NaN reaches the honest
    place instead -- the column becomes unavailable, `normalizeAndDropNA` imputes it at the
    column MEDIAN, and nothing is either credited or docked.  The precedent is already in this
    module and was built this way on purpose: `share_count_change` and `long_term_debt_change`.
    MEASURED [panel]: 117 sources (1.51%) [universe], 33 of the 4,287 general-carved names
    (0.77%), **0 of the 100 deployed pool names** -- and every one of them arrives via
    `netCashProvidedByOperatingActivities` (p2 and p4).
    p5's STRUCTURAL ZERO IS NOW DISCRIMINATED (register B-8 extended to Piotroski, CEO ruling
    2026-08-06).  The note below used to say p5 was a SEPARATE ruling because Piotroski is a
    metric this project only MIMICS (D-9) and changing it would be a redesign.  THE CEO RULED
    THE OTHER WAY: this is CONFORMANCE, NOT REDESIGN.  p5 asks "did long-term debt fall".  A
    row whose `longTermDebt == 0` while a sibling debt field is strictly POSITIVE is levered
    somewhere, so its zero is NON-DISCLOSURE OR MISALLOCATION -- and evaluating `0 < 0` on it
    does not answer Piotroski's question, it fails it by default.  Applying
    `_long_term_debt_undisclosed` (the SAME discriminator built for
    `long_term_debt_change`) does not change WHAT p5 asks; it stops the metric answering a
    question the data cannot support.  Absence is then NaN, which under the composite rule
    above makes `Piotroski` NaN -- unavailable, imputed at the column median, neither credited
    nor docked.  THAT is the honest place; a forced FAIL is a punishment for a provider gap.

    SAME CAVEAT AS B-8, VERBATIM, BECAUSE IT IS THE SAME FIELDS.  `totalDebt` and
    `shortTermDebt` were captured on 2026-08-05 and A SAVED PICKLE CAN NEVER GAIN A COLUMN, so
    they are ABSENT FROM EVERY EXISTING PANEL.  When neither sibling is present the
    discriminator CANNOT FIRE and this function behaves EXACTLY as it did before -- so the
    change is UNEXERCISABLE on saved data and only becomes live after the next full fetch.  A
    PRESENT-BUT-ZERO sibling is evidence FOR debt-freedom and correctly does not fire.  How
    many of the 476 sources it will actually reach is therefore UNMEASURED and UNMEASURABLE
    here: 476 is the count of sources whose p5 reads a zero, NOT the count whose zero is
    contradicted -- the genuinely unlevered ones are a real observation and must keep failing
    p5, because their leverage genuinely did not fall.

    AND DO NOT RECORD D-9 AS CLOSED BY THIS.  Two of the three structural zeros are STILL
    OPEN and no NaN rule reaches them: `revenue == 0` fails p9 on 380 sources and
    `grossProfitMargin == 0` fails p8 on 380.  Neither has a sibling field that contradicts it
    the way `totalDebt` contradicts `longTermDebt`, so the B-8 pattern does not transfer --
    they need a provider-level presence flag at ingest, not a metric change (nan-policy.md
    section 5).
    """
    try:
        lag = int(rpy)
        if len(tempcdx) >= lag + 1:
            curr = tempcdx.iloc[0]     # Most recent quarter
            prev = tempcdx.iloc[lag]   # Same quarter one year earlier (4 rows older)
            #  Every input the nine components read, from BOTH rows.  `_finite` returns None
            #  for absent / non-numeric / non-finite -- the same helper the two extracted
            #  components use, so "what counts as present" is stated once for all three.
            need_curr = ('totalAssets', 'netIncome',
                         'netCashProvidedByOperatingActivities', 'longTermDebt',
                         'currentRatio', 'weightedAverageShsOut', 'grossProfitMargin',
                         'revenue')
            need_prev = ('totalAssets', 'netIncome', 'longTermDebt', 'currentRatio',
                         'weightedAverageShsOut', 'grossProfitMargin', 'revenue')
            c = {k: _finite(curr[k]) for k in need_curr}
            p = {k: _finite(prev[k]) for k in need_prev}
            if any(v is None for v in c.values()) or any(v is None for v in p.values()):
                return np.nan
            #  B-8 EXTENDED TO p5 (CEO 2026-08-06): a `longTermDebt == 0` that a sibling
            #  debt field CONTRADICTS is non-disclosure, so p5 is UNANSWERABLE and the
            #  composite is NaN -- not a forced FAIL. Absent siblings (every saved pickle)
            #  -> no verdict -> byte-identical behaviour. Placed with the other
            #  all-inputs-present checks and BEFORE any component is scored, so a single
            #  return covers it exactly as the NaN-input check above does.
            if _long_term_debt_undisclosed(curr) or _long_term_debt_undisclosed(prev):
                return np.nan
            ta_curr = c["totalAssets"]
            ta_prev = p["totalAssets"]
            if ta_curr > 0 and ta_prev > 0:
                p1 = 1 if c["netIncome"] / ta_curr > 0 else 0
                p2 = 1 if c["netCashProvidedByOperatingActivities"] > 0 else 0
                roa_curr = c["netIncome"] / ta_curr
                roa_prev = p["netIncome"] / ta_prev
                p3 = 1 if roa_curr > roa_prev else 0
                p4 = 1 if c["netCashProvidedByOperatingActivities"] > c["netIncome"] else 0
                ltd_ratio_curr = c["longTermDebt"] / ta_curr
                ltd_ratio_prev = p["longTermDebt"] / ta_prev
                p5 = 1 if ltd_ratio_curr < ltd_ratio_prev else 0
                p6 = 1 if c["currentRatio"] > p["currentRatio"] else 0
                p7 = 1 if c["weightedAverageShsOut"] <= p["weightedAverageShsOut"] else 0
                p8 = 1 if c["grossProfitMargin"] > p["grossProfitMargin"] else 0
                at_curr = c["revenue"] / ta_curr
                at_prev = p["revenue"] / ta_prev
                p9 = 1 if at_curr > at_prev else 0
                return p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        return np.nan
    except Exception:
        return np.nan


# =========================================================================== #
#  TWO PIOTROSKI COMPONENTS, EXTRACTED AS STANDALONE METRICS (E-2, 2026-08-04)  #
# =========================================================================== #
#  WHY THEY EXIST.  For a FIN-1 investment vehicle (closed-end fund / BDC) SEVEN of
#  Piotroski's nine components are undefined or degenerate -- and, as `piotroski` above
#  shows line by line, an undefined component does NOT propagate NaN: a NaN input makes
#  every `>` / `<` / `<=` comparison False, so the point scores 0, which is
#  indistinguishable from FAILING the test.  The composite is therefore not merely
#  uninformative in that cohort, it is SYSTEMATICALLY PUNITIVE against every member of it,
#  which is why `Piotroski` carries no weight there at all (scoringWeights, `C` block OOD
#  in FIN-1).
#
#  But two of the nine ARE meaningful for a vehicle, and they are the closest thing the
#  pipeline has to the NAV-quality instrument that cohort otherwise entirely lacks:
#  SHARE ISSUANCE (p7) and CHANGE IN LONG-TERM DEBT (p5).  Issuing shares below net asset
#  value is the canonical BDC red flag -- total NAV rises while NAV PER SHARE falls, so a
#  vehicle can look cheap on book-to-price while bleeding per-share value.
#
#  THE TWO DESIGN DECISIONS, both stated because either could reasonably have gone the
#  other way:
#
#  1. CONTINUOUS, NOT BINARY.  Piotroski's own points are 0/1; these return the underlying
#     SIGNED QUANTITY whose sign is that point.  Three reasons.  (a) A 1% issuance and a
#     40% issuance are not the same red flag, and the whole purpose here is a magnitude the
#     cross-sectional ruler can rank.  (b) A binary column on a small cohort is almost all
#     ties, and the pool is ~25 names.  (c) It is monotone-consistent with the point it came
#     from: sign(shareCountChange) <= 0 IS p7, sign(longTermDebtChange) < 0 IS p5, so
#     nothing about the extraction reverses Piotroski's judgement.
#
#  2. AN UNDEFINED INPUT YIELDS NaN -- NEVER A PASS AND NEVER A FAIL.  This is the standing
#     project premise ("missing data must never reward by default") and it is the specific
#     defect the parent composite has.  These functions are deliberately NOT a "fraction of
#     the computable tests passed": such a form would REWARD a company for having fewer
#     tests apply to it.  NaN goes to `normalizeAndDropNA`, which median-centres the column
#     and imputes NaN to exactly the column MEDIAN -- genuinely neutral, and neutral on the
#     RAW scale too because the weight is negative (a NaN is not quietly credited with
#     "did not dilute").
#
#  THE LIMIT, RECORDED: both are CHANGE measures, so an unlevered vehicle that stays
#  unlevered reads 0.0 while a levered one that deleverages reads better than it.  That is
#  the extracted component's own semantics; a LEVEL term would be a new metric, not an
#  extraction, and is not in scope here.


def _yoy_rows(tempcdx, rpy):
    """(row 0, row rpy) -- this period and the SAME period one year earlier -- or None.

    THE SHARED SEAM for the two extracted components, and it is deliberately the same
    indexing `piotroski` does: newest-first frame, so row `rpy` is exactly one year older
    than row 0 (4 rows quarterly, 2 semi-annual).  Sharing it is what makes "extracted from
    Piotroski" true of the ROWS as well as of the formula -- a second hand-written lag here
    is how the two would drift apart.
    """
    lag = int(rpy)
    if len(tempcdx) < lag + 1:
        return None
    return tempcdx.iloc[0], tempcdx.iloc[lag]


def _finite(value):
    """`value` as a float, or None when it is absent / non-numeric / non-finite.

    An ABSENT input must reach the caller as None so the metric can return NaN.  The one
    thing it must never do is coerce to 0.0, which is how the parent composite turns
    "unknown" into "failed".
    """
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def share_count_change(tempcdx, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """Fractional YoY change in the share count -- Piotroski p7 made continuous
    (call site: postBoRank._compute_ticker_metrics).

        (shsOut_now - shsOut_one_year_ago) / shsOut_one_year_ago

    POSITIVE = DILUTION (shares issued), negative = buyback, 0.0 = unchanged.  The metric
    is deliberately named for the QUANTITY rather than for the judgement: the weight carries
    the sign (negative in the FIN-1 vector), exactly as `CycleHeat` does, so the published
    column always holds the change as measured.

    Dimensionless (a count over a count), so no frequency factor applies -- only the lag,
    which `rpy` supplies.

    NaN when: fewer than rpy+1 rows; either share count absent / non-finite; or the prior
    share count is <= 0 (the denominator would be meaningless, not merely large).  NaN is
    the honest answer for "not computable" and normalizeAndDropNA imputes it to the column
    median; returning 0.0 there would assert "did not dilute", which is a PASS awarded for
    missing data.
    """
    try:
        rows = _yoy_rows(tempcdx, rpy)
        if rows is None:
            return np.nan
        curr, prev = rows
        now = _finite(curr["weightedAverageShsOut"])
        then = _finite(prev["weightedAverageShsOut"])
        if now is None or then is None or then <= 0:
            return np.nan
        return (now - then) / then
    except Exception:
        return np.nan


#  The B-8 sibling fields, named once.  `totalDebt` and `shortTermDebt` were captured on
#  2026-08-05 and are ABSENT FROM EVERY EXISTING PICKLE, so every reader of this must treat
#  "column not on the frame" as NO VERDICT rather than as evidence either way.
_B8_DEBT_SIBLINGS = ('totalDebt', 'shortTermDebt')


def _long_term_debt_undisclosed(row):
    """Is this row's `longTermDebt == 0` CONTRADICTED by a sibling debt field?

    True  -- longTermDebt is exactly 0 while some sibling is strictly positive: the entity
             is levered somewhere, so the zero is non-disclosure/misallocation, not
             debt-freedom.
    False -- everything else, INCLUDING the case where no sibling is present at all.  That
             degradation is the point: on a panel without the siblings this function can
             never fire and callers behave exactly as they did before B-8.
    """
    ltd = _finite(row.get("longTermDebt") if hasattr(row, "get") else row["longTermDebt"])
    if ltd is None or ltd != 0:
        return False
    for col in _B8_DEBT_SIBLINGS:
        try:
            sib = _finite(row[col])
        except (KeyError, IndexError):
            continue          # column absent from this panel -> no verdict from it
        if sib is not None and sib > 0:
            return True
    return False


def long_term_debt_change(tempcdx, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """YoY change in the long-term-debt-to-assets RATIO -- Piotroski p5 made continuous
    (call site: postBoRank._compute_ticker_metrics).

        longTermDebt_now / totalAssets_now  -  longTermDebt_then / totalAssets_then

    POSITIVE = leverage ADDED, negative = deleveraging, 0.0 = unchanged.  As with
    `share_count_change` the sign lives in the weight, not in the name.

    THE RATIO, NOT THE RAW DELTA, and that is the faithful extraction: `piotroski`'s p5
    compares `longTermDebt / totalAssets` across the two periods, so differencing that ratio
    is the quantity whose sign p5 tests.  It also makes the metric scale-free and
    currency-invariant on both sides, which a raw currency delta would not be -- and this
    pool mixes GBp / SEK / USD / CAD reporters.

    NaN when: fewer than rpy+1 rows; either totalAssets absent or <= 0; or either
    longTermDebt absent / non-finite.  A REPORTED ZERO long-term debt is NOT absent -- an
    unlevered vehicle genuinely has a leverage ratio of 0 and differencing two zeros
    genuinely gives 0.0, so that case returns 0.0 and is a real observation.  Only a MISSING
    field yields NaN.

    MEASURED RESIDUAL ON THAT CONTRACT, recorded because it is the one way it can bite
    (2026-08-04, local 9,012-name panel): `longTermDebt` is **0.00% NaN and 25.33% EXACTLY
    ZERO**.  So the NaN branch above is effectively UNREACHABLE in practice -- FMP reports 0
    rather than omitting the field.  The contract is still the right one and there is no
    upstream zero-fill to undo, but the consequence must be stated plainly rather than left
    implied: **if FMP's 0 ever conflates "has no long-term debt" with "did not disclose it",
    this metric reads the second as the first, and the -0.15 weight then awards a PASS for
    missing data -- in the one cohort where leverage IS the solvency signal.**

    THE NON-DISCLOSURE DISCRIMINATOR (register B-8, CEO ruling 2026-08-05).  The note above
    said the two cases are "the same byte on the wire".  They are not, once the SIBLING debt
    fields are on the frame: a row with `longTermDebt == 0` while `totalDebt > 0` (or
    `shortTermDebt > 0`) is levered somewhere, so its zero is NON-DISCLOSURE OR
    MISALLOCATION, not a debt-free balance sheet -- whereas all of them at zero is genuinely
    unlevered.  RULING: the non-disclosure case is **NaN**, i.e. the metric is UNAVAILABLE
    and takes the existing secondary (column-median) NaN treatment.  ABSENCE IS NOT A PASS;
    it is the -0.15 weight that makes the distinction directional, so conflating them hands
    a free pass to non-disclosers.

    DEGRADATION IS THE NORMAL CASE TODAY, and it is deliberate.  `totalDebt` /
    `shortTermDebt` were captured on 2026-08-05 and **A SAVED PICKLE CAN NEVER GAIN A
    COLUMN**, so they are ABSENT FROM EVERY EXISTING PANEL.  When neither sibling is present
    the discriminator cannot fire and this function behaves EXACTLY AS IT DID BEFORE -- a
    reported zero stays a real observation.  So this change is unexercisable on saved data
    and only becomes live after the next full fetch; the test pins both directions.
    A PRESENT-BUT-ZERO sibling is evidence FOR debt-freedom and correctly does not fire.

    STILL OPEN, and NOT closed by this: `piotroski`'s p5 reads the same conflated zero and
    fails `0 < 0` forever on 476 sources (6.17%).  The identical discriminator would fix it,
    but p5 is a component of a metric this project is deliberately only MIMICKING (D-9), so
    it is a separate ruling, not a silent ride-along on this one.
    """
    try:
        rows = _yoy_rows(tempcdx, rpy)
        if rows is None:
            return np.nan
        curr, prev = rows
        ta_now = _finite(curr["totalAssets"])
        ta_then = _finite(prev["totalAssets"])
        if not ta_now or not ta_then or ta_now <= 0 or ta_then <= 0:
            return np.nan
        ltd_now = _finite(curr["longTermDebt"])
        ltd_then = _finite(prev["longTermDebt"])
        if ltd_now is None or ltd_then is None:
            return np.nan
        # B-8: a zero that the sibling debt fields CONTRADICT is non-disclosure -> NaN.
        # Absent siblings (every saved pickle) -> no verdict -> unchanged behaviour.
        if _long_term_debt_undisclosed(curr) or _long_term_debt_undisclosed(prev):
            return np.nan
        return ltd_now / ta_now - ltd_then / ta_then
    except Exception:
        return np.nan


def cycleheat_zscore(eps_clean, eps_current):
    """CycleHeat's core: self-normalised z-score of ``eps_current`` vs the
    stock's own EPS history ``eps_clean`` (callers: cycleheat below, and
    baseline_tools.stage2_pit).

    This is the drift-prone FORMULA -- shared so the live scorer and the offline
    reproduction can never disagree on it.  It deliberately does NOT decide the
    ORDER of ``eps_clean`` or which row is "current": each caller prepares its
    own EPS series (see cycleheat() below vs the offline loop) and passes
    ``eps_current`` explicitly.  Keeping series-preparation caller-side preserves
    each path's exact floating-point reduction order bit-for-bit while still
    unifying the formula.

    Positive = earnings well above the stock's own mean (hot / late-cycle);
    negative = below (cold / potential recovery).  No market-beta multiplier
    (removed as an axis error).  Capped to [-3, 3].  NaN when < 2 observations.
    """
    if len(eps_clean) >= 2:
        eps_mean = eps_clean.mean()
        eps_std = eps_clean.std()
        if eps_std > 0 and not np.isnan(eps_std):
            eps_zscore = (eps_current - eps_mean) / eps_std
        elif eps_mean != 0:
            eps_zscore = (eps_current - eps_mean) / abs(eps_mean)
        else:
            eps_zscore = 0.0
        return max(-3.0, min(eps_zscore, 3.0))
    return np.nan


def canonical_by_date(tempcdx, cols):
    """`tempcdx[['date'] + cols]` as a DERIVED copy, date-ASCENDING, one row per date.

    THE CANONICAL RESTATEMENT TIE-BREAK, in one place (2026-12-16; it was inline in
    `prepare_eps_series` until `annual_blocks` needed the identical rule).  Unparseable dates are
    dropped; the sort is STABLE, so same-date ties keep ingestion order, and keep-last selects
    the most-recently-ingested (restated / current) record -- see `prepare_eps_series` for the
    ILMN case that fixed the rule.  It sorts its OWN copy, never the caller's frame, which is why
    it is the one named exemption from the "the Stage-2 boundary is the only sorter" guard.
    """
    f = tempcdx[["date"] + list(cols)].copy()
    f["date"] = pd.to_datetime(f["date"], errors="coerce")
    f = f.dropna(subset=["date"])
    f = f.sort_values("date", kind="stable")            # ascending; ties keep ingestion order
    return f.drop_duplicates(subset="date", keep="last")   # canonical = last-ingested per date


def prepare_eps_series(tempcdx):
    """Canonical per-ticker EPS history for CycleHeat, shared by the live scorer
    (cycleheat) and the offline reproduction (stage2_pit) so they agree BY
    CONSTRUCTION on duplicate-dated (restated) quarters.

    THE PROBLEM this solves: FMP sometimes carries >1 record for a single period
    `date` (a restatement, or a fiscal/calendar-boundary collision).  cdx_df has
    NO filing-date / acceptedDate / period column to disambiguate, and the live
    scorer (date-ascending, iloc[-1]) and the offline path (newest-first,
    iloc[0]) used to pick DIFFERENT tied rows for the "current" quarter -- e.g.
    ILMN as-of 2023-01-27 has two 2022-10-01 rows (netIncome -139M vs -3.816B),
    and the two paths disagreed on which is "now".

    CANONICAL RULE (deterministic; documented assumption): collapse each date to
    ONE row, keeping the LAST-INGESTED record.  cdx_df stores fundamentals in
    ingestion order oldest-first and both callers derive tempcdx from it via
    stable sorts, so same-date ties preserve ingestion order; keep-last selects
    the most-recently-obtained (restated / current) figure.  Verified on the ILMN
    2022-Q3 GRAIL-impairment case: keep-last yields the GAAP-reported -3.816B,
    not the -139M pre-restatement line.  (No filing-date exists to do better;
    the value shows no consistent magnitude pattern across names, so ingestion
    recency is the principled, deterministic signal.)

    Returns the cleaned EPS Series in DATE-ASCENDING order (most-recent quarter =
    .iloc[-1]); rows with an unparseable date and inf/NaN EPS are dropped.
    """
    f = canonical_by_date(tempcdx, ["netIncome", "weightedAverageShsOut"])
    eps = f["netIncome"] / f["weightedAverageShsOut"]
    return eps.replace([np.inf, -np.inf], np.nan).dropna()


#  CycleHeat's baseline window, in QUARTERS, scaled to the filer's own frequency by
#  rp.scale_window (28 quarterly rows / 14 semi-annual rows = ~7 years either way).
#
#  WHY A CAP EXISTS AT ALL (fix, 2026-07-30).  CycleHeat is a SELF-REFERENCE z-score: how far
#  the latest EPS sits above the stock's OWN history.  It therefore depends entirely on how
#  much history it is handed -- and it was handed "whatever rows exist", the only metric in the
#  Stage-2 block taking neither `nq` nor `rpy`.  Two measured consequences on the 07-17 panel:
#    * A SEMI-ANNUAL filer's window already spanned 11.04 years (median 11.50, max 25.25)
#      against a quarterly peer's 5.53 (median 5.75) -- ~2x the calendar time off the same
#      ~22.5 rows, because rows-per-year differs.  ~14% of the universe, and 31 of 57 rendered
#      deck pages, were being measured against a baseline twice as long as their peers'.
#    * A LONGER window RAISES h for an improving company, because a longer history means a
#      lower baseline to exceed.  Measured on the 1,065 deep-history names (span > 8y):
#      mean h on the full window vs the most recent half was +0.981 vs +0.735 for rising-EPS
#      names (+0.246 sigma) and -0.797 vs -0.642 for falling ones.  w(CycleHeat) = -0.080, so
#      that is a straight PENALTY on exactly the population the CEO singled out as needing
#      protection: "a real value company that has recently become one".
#  At `-nrperiods 80` those spans would become ~20 and ~40 years, so the deep-history fetch --
#  undertaken to make cyclicality DETECTABLE -- would have intensified the penalty on improving
#  companies instead.  The cap makes h a fixed-calendar-time measure regardless of fetch depth.
#
#  WHY 28 QUARTERS.  Two constraints pick it: it must be long enough to contain a full business
#  cycle (the quantity the metric is named for), and it must be >= the ~24 rows a quarterly
#  filer carries on the CURRENT panel so it CANNOT BIND there -- making this change bit-identical
#  for every quarterly name today, which is the regression that matters.  7 years satisfies both.
#
#  DECLARED IN THE REGISTRY as STAGE2_METRIC_SPEC['CycleHeat'] -> WINDOW_CYCLEHEAT_BASE, and
#  `window_quarters('CycleHeat', nq)` returns THIS constant.  The registry decides WHICH window
#  basis the metric uses; this constant is the VALUE of that basis and keeps the reasoning
#  above.  test_stage2_registry pins the two together so the default below cannot drift from
#  the declaration.
#
#  ==================================================================================
#  CEO RULING, 2026-08-14 -- THIS WINDOW IS A DELIBERATE EXCEPTION AND IT STANDS.
#  ==================================================================================
#  The CEO's standing preference is that metrics use "the last 4 years or last 3 years".
#  28 quarters is SEVEN years -- nearly twice that -- and it was put to him as such.  HE
#  RULED THAT IT STANDS, for the reason the block above is built on: a 4-year window
#  CANNOT SEE A CYCLE, so capping CycleHeat at 4 years would not shorten the metric, it
#  would remove the thing the metric measures.  7 years is what makes cyclicality
#  detectable at all, which is the whole purpose of the deep fetch this constant was
#  written for.
#
#  RECORDED HERE, AT THE USE SITE, BECAUSE EVERY OTHER RULING IN THIS CODEBASE IS AND
#  THESE TWO WERE NOT.  The other long window is the history-bonus saturation point
#  (`calcScore.HISTORY_BONUS_SATURATION_ROWS`, 40 rows = 10 years), ruled the same day
#  and for its own separate reason; the two are NOT one decision and must not be
#  collapsed into "the CEO allows long windows".
#
#  THE SHORT-WINDOW PREFERENCE IS NOT WITHDRAWN by this.  It still governs every other
#  metric in this module; what is recorded is that CycleHeat and the history bonus are
#  the two named exceptions to it, each on its own stated grounds.
CYCLEHEAT_BASE_NQ = 28


def cycleheat(tempcdx, nq=CYCLEHEAT_BASE_NQ, rpy=rp.DEFAULT_ROWS_PER_YEAR):
    """CycleHeat for BOTH the live scorer and the offline reproduction
    (call site: postBoRank._compute_ticker_metrics).

    Uses the shared canonical EPS history (prepare_eps_series) -- one row per
    date, restatement tie broken to the last-ingested figure -- TRUNCATED to the most recent
    `scale_window(nq, rpy)` observations, then delegates the z-score to cycleheat_zscore.
    "current" = the most-recent quarter (.iloc[-1] of the date-ascending series).  NaN on
    failure.

    `rpy` is THIS filer's rows-per-year, so the window spans the same CALENDAR time for a
    semi-annual filer as for a quarterly one -- the same treatment every neighbouring metric in
    the Stage-2 block already had.  Defaults keep old behaviour only in the degenerate sense
    that a caller omitting `rpy` gets the quarterly window; callers MUST pass it (all three do).
    """
    try:
        w = rp.scale_window(nq, rpy)
        #  POLICY GATE (2026-08-05).  CycleHeat is Type U, so coverage and interior gappiness
        #  apply to it like every other windowed metric -- but they must be measured on the
        #  ROW series, before `prepare_eps_series` drops the non-computable rows, because a
        #  dropna'd series has no gaps left to find.  Only the NaN-ness of `_gate` is used; its
        #  value (the mean EPS) is not the metric.  MEASURED: coverage < 0.50 on 0 sources,
        #  >= 2 interior gaps on 15 sources (0.19%) [universe] / 0 [pool].
        #  NOTE the two windows are not the same object and that is pre-existing: this gate is
        #  row-based (head(w) of the panel), while prepare_eps_series takes the most recent w
        #  OBSERVATIONS after its own dropna/dedup.  The gate is deliberately the stricter,
        #  row-based reading -- it is the one that can see a gap.
        _gate = _reduce((pd.to_numeric(tempcdx["netIncome"], errors="coerce")
                         / pd.to_numeric(tempcdx["weightedAverageShsOut"], errors="coerce")),
                        'CycleHeat', w, rpy, tempcdx=tempcdx)
        if pd.isna(_gate):
            return np.nan
        eps_clean = prepare_eps_series(tempcdx)
        if w and len(eps_clean) > w:
            eps_clean = eps_clean.tail(w)          # most-recent w observations
        if len(eps_clean) >= 2:
            return cycleheat_zscore(eps_clean, eps_clean.iloc[-1])   # iloc[-1] = MOST RECENT
        return np.nan
    except Exception:
        return np.nan


def dcf_to_price(dcf, nq):
    """DCF fair value / price from a per-ticker DCF frame
    (call site: postBoRank._compute_ticker_metrics).

    PRODUCTION-ONLY: the offline PIT reproduction has no point-in-time DCF, so it
    drops this metric (DcfToPrice is weight 0 in the live vector).  Kept here for
    readability of the live scorer.  Handles the JSON-API ('Stock Price') and CSV
    bulk ('StockPrice'/'stock_price') column variants.  NaN when unusable.
    """
    if dcf is None or dcf.empty:
        return np.nan
    price_col = None
    if "Stock Price" in dcf.columns:
        price_col = "Stock Price"
    elif "StockPrice" in dcf.columns:
        price_col = "StockPrice"
    elif "stock_price" in dcf.columns:
        price_col = "stock_price"
    if "dcf" in dcf.columns and price_col:
        temp = dcf["dcf"].head(nq).mean()
        temp2 = dcf[price_col].iloc[0] if len(dcf) > 0 else None
        if temp2 is not None and temp2 != 0:
            return temp / temp2
        return np.nan
    return np.nan


# =========================================================================== #
#  UNUSUAL EARNINGS -- `earningsVsHistory` (A) and `nonOperatingShare` (C)     #
#  (2026-12-16; projects/investment-filter/reports/unusual-earnings-2026-12-16) #
# =========================================================================== #
#  WHAT THEY ARE FOR.  A value screen that ranks on earnings buys whatever earned the most this
#  year, and a windfall year -- a peak-cycle shipper, a one-off gain -- looks exactly like a cheap
#  quality business on every profit metric.  These two ask whether THIS year's earnings are
#  unusual, so Stage 2 can weigh that against the cheapness the same earnings create.  They are
#  WEIGHTED metrics, not vetoes: a name that trips them keeps competing on a lower score.
#
#  DEFINITIONS -- pre-declared in ud_definitions.txt before any return was joined, implemented
#  here to match the reference implementation ud_det.py, with TWO deliberate departures made on
#  2026-12-16 (later): prior years are every valid block on BOTH sides of a filing gap (the
#  reference stopped at the first invalid one), and a missing value is FILLED (see below).
#
#    one-year block   the newest row and the rows before it whose covered spans total 365 +/- 45
#                     days.  A row's span = its `date` minus the previous row's `date` (the first
#                     row takes the filer's median spacing).  `date` is the period START, so the
#                     span is the length of the period the row covers.  Flow fields are SUMMED;
#                     a block with any NaN in a field has that field NaN.
#    TTM block        block 0, ending at the newest row PASSED IN.  This function never filters
#                     by date: the backtest hands it only the rows public at the anchor
#                     (stage2_pit.slice_available), the live scorer hands it everything.
#    prior years      the span-valid blocks among 1..10 walked back from the TTM block,
#                     non-overlapping, on both sides of a filing gap.
#
#    A  earningsVsHistory = (NI_ttm - median(NI_prior)) / mean(|NI_prior|),  >= 3 prior years
#    C  nonOperatingShare = (incomeBeforeTax_ttm - operatingIncome_ttm) / |incomeBeforeTax_ttm|
#
#  Higher = more windfall-like for both.  A is a deviation from the company's OWN median scaled
#  by its own typical size, so it is dimensionless and currency-free; a loss year in the history
#  is handled by the median (robust) and the mean ABSOLUTE value (never cancels to zero on a
#  swinging series the way a signed mean would).  C > 0 means pre-tax income exceeds operating
#  income: the profit came from below the operating line (gains, investment income, one-offs).
#
#  KNOWN LIMITATION, kept as validated.  `date - previous date` is the PREVIOUS row's period
#  length (date is the period start), so at a half-year -> quarterly switch the first quarterly
#  row is credited ~184 days and its block overshoots and is invalid, so that ONE year is lost
#  (the years before it still count since the gap fix; pinned in test_unusual_earnings).  A forward span moves ~4% of pool rows
#  in BOTH directions and `periodEndDate - date` reads ~90 days on semi-annual rows, so neither
#  is a clean fix.
#
#  SHORT HISTORY COSTS (owner ruling, 2026-12-16).  Fewer than 3 prior years -> A is FILLED at the
#  screened-universe 90th percentile (nan_policy.SHORT_HISTORY_FILL), inside this function so the
#  backtest sees it.  See that table for why, and for why it is not charged twice.

ANNUAL_BLOCK_DAYS_MIN = 320          # 365 - 45
ANNUAL_BLOCK_DAYS_MAX = 410          # 365 + 45
ANNUAL_BLOCKS_MAX_PRIOR = 10         # blocks j = 1..10 before the TTM block
EARNINGS_VS_HISTORY_MIN_PRIOR = 3
_ANNUAL_BLOCK_FIELDS = ('netIncome', 'operatingIncome', 'incomeBeforeTax')

#  Per-name reasons, the same out-parameter idiom as EPS_MEAN_REASON_* (Q-97).
EVH_REASON_COMPUTED = ''
#  TWO FILLS (2026-12-16, later), and the split is the point:
#    SHORT HISTORY -> nan_policy.SHORT_HISTORY_FILL (screened-universe p90, 2.341): the company
#                     has fewer than 3 valid prior one-year blocks IN TOTAL -- adverse evidence.
#    DATA GAP      -> nan_policy.MISSING_FILL (the typical charge, 1.1537): enough history, but the
#                     value cannot be computed -- neither a bonus (0 is the best score on a one-sided
#                     ruler) nor the short-history price.
#  The metric is therefore never NaN when the name has any rows at all.
EVH_REASON_SHORT_HISTORY = 'short-history'            # < 3 valid prior blocks in total -> p90 fill
EVH_REASON_NO_TTM_BLOCK = 'no-ttm-block'              # newest year invalid, >= 3 prior -> typical fill
EVH_REASON_VENDOR_GAP = 'vendor-gap'                  # TTM NI NaN, or < 3 prior years with NI -> typical fill
EVH_REASON_FLOOR = 'floor'                            # mean |prior NI| == 0            -> typical fill
EVH_REASON_NO_ROWS = 'no-rows'                        # nothing passed in               -> typical fill
EVH_SHORT_FILL_REASONS = (EVH_REASON_SHORT_HISTORY,)
EVH_TYPICAL_FILL_REASONS = (EVH_REASON_NO_TTM_BLOCK, EVH_REASON_VENDOR_GAP, EVH_REASON_FLOOR,
                            EVH_REASON_NO_ROWS)
EVH_FILLED_REASONS = EVH_SHORT_FILL_REASONS + EVH_TYPICAL_FILL_REASONS


def annual_blocks(tempcdx):
    """[block0, block1, ...] newest first; each {field: sum or NaN, 'ok': bool, 'n_rows': int}.

    Rows are de-duplicated on `date` keeping the LAST-INGESTED record -- the same canonical rule
    and the same stable-sort mechanics as `prepare_eps_series`, so a restated period is read the
    same way by every earnings metric.  Walks back at most 1 + ANNUAL_BLOCKS_MAX_PRIOR blocks.
    It does NOT stop at an invalid TTM block (the reference ud_blocks.py did): the history behind
    it is what tells a data gap from a short history.  `non_operating_share` reads block 0 only.
    """
    if tempcdx is None or len(tempcdx) == 0:
        return []
    f = canonical_by_date(tempcdx, [k for k in _ANNUAL_BLOCK_FIELDS if k in tempcdx.columns])
    if f.empty:
        return []
    d = f['date'].values
    sp = np.diff(d).astype('timedelta64[D]').astype(float)
    med = float(np.median(sp)) if len(sp) else 365.0
    sp = np.concatenate([[med], sp])
    vals = {k: (pd.to_numeric(f[k], errors='coerce').to_numpy(dtype='float64')
                if k in f.columns else np.full(len(f), np.nan))
            for k in _ANNUAL_BLOCK_FIELDS}
    out = []
    i = len(f) - 1
    while i >= 0 and len(out) < 1 + ANNUAL_BLOCKS_MAX_PRIOR:
        tot, j = 0.0, i
        while j >= 0 and tot < ANNUAL_BLOCK_DAYS_MIN:
            tot += sp[j]
            j -= 1
        rows = slice(j + 1, i + 1)
        ok = ANNUAL_BLOCK_DAYS_MIN <= tot <= ANNUAL_BLOCK_DAYS_MAX
        b = {'ok': ok, 'n_rows': i - j}
        for k in _ANNUAL_BLOCK_FIELDS:
            v = vals[k][rows]
            b[k] = float(v.sum()) if ok and not np.isnan(v).any() else np.nan
        out.append(b)
        i = j
    return out


def _prior_blocks(blocks):
    """The valid prior years: every span-valid block among blocks 1..10, ON BOTH SIDES OF A
    FILING GAP (2026-12-16, later).  The reference ud_det.py stopped at the first invalid block,
    which handed a long history broken by one gap the short-history price; the diagnostic found
    that group neutral (median -0.21 / loss 0.36, the pool's own level), and the definitions
    file's prose says "valid blocks j >= 1", not "contiguous"."""
    return [b for b in blocks[1:] if b['ok']]


def earnings_vs_history(tempcdx, reason=None):
    """A: (NI_ttm - median(NI_prior)) / mean(|NI_prior|) -- see the section header.

    THE MEASUREMENT ONLY.  When it cannot be computed it returns NaN and appends the reason:
    short history (< 3 valid prior one-year blocks in total), a vendor gap, a zero denominator,
    no valid trailing year despite enough history, no rows.  The PRICE of that absence --
    `nan_policy.SHORT_HISTORY_FILL` or `nan_policy.MISSING_FILL` -- is applied at SCORING by
    `scoring_fill`, which both Stage-2 loops call (delta review D-2, 2026-12-19): a published
    cell must never show a fill as though it were measured.

    `reason`: optional LIST; the reason (EVH_REASON_*) is appended when the value is NOT a plain
    computation.  Default None collects nothing (same idiom as `eps_to_eps_mean`).
    """
    def _why(tag, value=np.nan):
        if reason is not None:
            reason.append(tag)
        return value

    def _short(tag):
        return _why(tag)

    def _gap(tag):
        return _why(tag)

    bl = annual_blocks(tempcdx)
    if not bl:
        return _gap(EVH_REASON_NO_ROWS)
    prior = _prior_blocks(bl)
    if len(prior) < EARNINGS_VS_HISTORY_MIN_PRIOR:
        return _short(EVH_REASON_SHORT_HISTORY)
    if not bl[0]['ok']:
        return _gap(EVH_REASON_NO_TTM_BLOCK)
    #  HISTORY LENGTH is counted on span-valid blocks (above); the VALUE uses those of them with a
    #  finite net income.  A vendor gap in one year therefore costs that year, not the metric --
    #  the typical-charge fill applies only when fewer than 3 usable prior years remain.
    ni = np.array([b['netIncome'] for b in prior], dtype='float64')
    ni = ni[np.isfinite(ni)]
    ni_ttm = bl[0]['netIncome']
    if len(ni) < EARNINGS_VS_HISTORY_MIN_PRIOR or not np.isfinite(ni_ttm):
        return _gap(EVH_REASON_VENDOR_GAP)
    den = float(np.mean(np.abs(ni)))
    if not den > 0:
        return _gap(EVH_REASON_FLOOR)
    return (ni_ttm - float(np.median(ni))) / den


#  Why `non_operating_share` could not be measured (delta review D-2).
NONOP_REASON_NO_TTM_BLOCK = 'no-ttm-block'           # no rows, or the trailing year is not a valid block
NONOP_REASON_MISSING_LEG = 'missing-leg'             # pre-tax or operating income missing in the TTM block
NONOP_REASON_ZERO_PRETAX = 'zero-pretax'             # pre-tax income exactly 0 (undefined share)
NONOP_FILLED_REASONS = (NONOP_REASON_NO_TTM_BLOCK, NONOP_REASON_MISSING_LEG,
                        NONOP_REASON_ZERO_PRETAX)


def non_operating_share(tempcdx, reason=None):
    """C: (incomeBeforeTax_ttm - operatingIncome_ttm) / |incomeBeforeTax_ttm| on the TTM block.

    THE MEASUREMENT ONLY: NaN, with the reason appended (NONOP_REASON_*), when the trailing-year
    block is invalid, either leg is missing, or pre-tax income is exactly zero.  The price of
    that absence -- the TYPICAL CHARGE, `nan_policy.MISSING_FILL` (review F4-1: NaN on the
    one-sided ruler is 0, the BEST score) -- is applied at SCORING by `scoring_fill`, so the
    published cell stays blank (delta review D-2).
    """
    def _gap(tag):
        if reason is not None:
            reason.append(tag)
        return np.nan

    bl = annual_blocks(tempcdx)
    if not bl or not bl[0]['ok']:
        return _gap(NONOP_REASON_NO_TTM_BLOCK)
    ibt, oi = bl[0]['incomeBeforeTax'], bl[0]['operatingIncome']
    if not (np.isfinite(ibt) and np.isfinite(oi)):
        return _gap(NONOP_REASON_MISSING_LEG)
    if ibt == 0:
        return _gap(NONOP_REASON_ZERO_PRETAX)
    return (ibt - oi) / abs(ibt)


#  THE FIXED ONE-SIDED RULER CONSTANTS (x0, s) for the two metrics above.  READ BY
#  postBoRank.FIXED_ONE_SIDED_RULER -- that table, not this one, is what the normaliser consults.
#
#  DERIVATION (2026-12-16).  Over every passed-veto pool name-anchor of the five 2018-2022
#  backtest anchors (5,142 rows; ud_eval2.pkl from the unusual-earnings diagnostic, all rows,
#  NOT conditioned on a 36-month outcome existing):
#      x0 = the median of the metric's defined values
#      s  = (q75 - q25) / 1.349, the normal-consistent robust sigma
#    earningsVsHistory  n 3,666   median 0.4616   q25 -0.1777  q75 1.1533   s 0.9867
#    nonOperatingShare  n 4,982   median -0.0925  q25 -0.3894  q75 0.0131   s 0.2984
#  So a name is charged only for being HOTTER THAN THE TYPICAL SCREENED NAME, by how many robust
#  sigmas -- never for being as hot as the typical PICK (the defect of the pool-centred z, whose
#  centre is the median of a top-100 already selected for high earnings).
#  IN-SAMPLE for those anchors.  Per-anchor medians move (A 0.14 .. 0.69), which is the reason a
#  FIXED constant is used rather than re-estimating per anchor: the ruler must not drift with the
#  cycle it is trying to detect.
#  THE SCORING FILL for the two metrics above (delta review D-2, 2026-12-19).  The metrics
#  return NaN + reason; BOTH Stage-2 loops write `scoring_fill(...)` into the SCORING frame,
#  so every scorer (live, backtest, tuner) sees exactly the value it saw before the split,
#  while the published raw cell (live `postScoreMetric_raw`, the deck, the CSV) stays BLANK
#  with its reason beside it.  NOT for NaN of unknown cause (an exception): that stays NaN.
UE_SCORING_FILL_COLUMNS = ('earningsVsHistory', 'nonOperatingShare')


def fill_for_reason(col, why):
    """(fill, nan_policy rule) the scorer charges for an unmeasurable `col` with reason `why`,
    or (NaN, None) when the reason is not one the fill covers.  PURE -- no counting."""
    if col == 'earningsVsHistory':
        if why in EVH_SHORT_FILL_REASONS:
            return npol.SHORT_HISTORY_FILL[col][0], npol.RULE_SHORT_HISTORY_FILL
        if why in EVH_TYPICAL_FILL_REASONS:
            return npol.MISSING_FILL[col][0], npol.RULE_MISSING_TYPICAL_FILL
    if col == 'nonOperatingShare' and why in NONOP_FILLED_REASONS:
        return npol.MISSING_FILL[col][0], npol.RULE_MISSING_TYPICAL_FILL
    return np.nan, None


def scoring_fill(col, value, why):
    """The value to SCORE for `col`: `value` when finite, else the fill its reason prices.

    earningsVsHistory: short history -> SHORT_HISTORY_FILL (p90); any other EVH reason ->
    MISSING_FILL (typical charge).  nonOperatingShare: any NONOP reason -> MISSING_FILL.
    A NaN with no recognised reason is returned as NaN (no silent fill).  Counted in
    `nan_policy.POLICY_COUNTS` exactly as before the split.
    """
    if value is not None and np.isfinite(value):
        return value
    fill, rule = fill_for_reason(col, why)
    if rule is not None:
        npol._count(col, rule)
    return fill


def ue_metric_for_scoring(col, tempcdx):
    """(score_value, raw_value, reason) for one of UE_SCORING_FILL_COLUMNS -- the ONE call both
    Stage-2 loops make, so they cannot drift.  reason '' = computed."""
    why = []
    #  Explicit dispatch: a third column added to the tuple without its function here must
    #  fail loudly, not silently compute nonOperatingShare under its name (round-2 check).
    fn = {'earningsVsHistory': earnings_vs_history,
          'nonOperatingShare': non_operating_share}.get(col)
    if fn is None or col not in UE_SCORING_FILL_COLUMNS:
        raise KeyError("ue_metric_for_scoring: no metric function for %r" % (col,))
    raw = fn(tempcdx, reason=why)
    r = why[0] if why else ''
    return scoring_fill(col, raw, r), raw, r


EVH_RULER_X0 = 0.4616
EVH_RULER_S = 0.9867
#  nonOperatingShare IS ANCHORED AT ZERO, NOT AT ITS MEDIAN (review F4, 2026-12-20).  The 12-16
#  derivation above put x0 at the universe median, -0.0925.  The median is NEGATIVE because the
#  typical screened name pays more interest than it earns below the line, so a median anchor
#  charged a name with NO non-operating result at all (x = 0 -> 0.0108 AggScore at w -0.035),
#  charged a net-cash name earning interest more (x = +0.05 -> 0.0165), and charged a name whose
#  interest bill is 9%+ of pre-tax income NOTHING.  Inside this term leverage was favoured over
#  net cash, which is not what the owner asked to punish ("profit from below the operating line").
#  At x0 = 0 only a POSITIVE share -- pre-tax income above operating income -- is charged.
#  THE SLOPE IS UNCHANGED (s = 0.2984, the robust sigma of the same 4,982 values) and so is the
#  bound: the charge is still |w| * squash(z, k=3) < |w| * 3 = 0.105.  Every x > 0 now charges
#  LESS than before, by |w| * (squash((x+0.0925)/s) - squash(x/s)): 0.0108 at x = 0, 0.0091 at
#  0.27, 0.0030 at 1.0, 0.0001 at 5.0 -- so the top of the scale charges essentially the same.
#  The share of the derivation universe charged falls from 50% (above the median) to 29.5%
#  (1,469 of 4,982 above zero).  The scoring fill moves with it: nan_policy.MISSING_FILL.
NONOP_RULER_X0 = 0.0
NONOP_RULER_S = 0.2984
