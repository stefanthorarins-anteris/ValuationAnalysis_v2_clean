"""THE TWO-TIER NaN POLICY -- one module, so the whole rule is auditable in one place.

Built to `projects/investment-filter/design/nan-policy.md` (specification + ADDENDUM) and to
the CEO's direction behind it:

    "we should have some columns such that if there are NaNs, we should just disqualify them.
     Then there are secondary columns where we have some way of dealing with NaNs that don't
     benefit the ticker."

    "On the partial, we should treat as NaN if the coverage is worse than some threshold. We
     should also treat as NaN if there are a lot of gaps in it (but most not hit on
     semi-annual stuff)."

    "For metrics that are NaN because of adverse things I don't think we should punish them
     again for it. So just put it like earnings were close to 0."

FOUR MECHANISMS, and each one has exactly ONE home:

  1. PRIMARY PRESENCE (section 1a / ADDENDUM C) -- five RAW inputs whose absence makes the
     valuation question unanswerable.  A source-level EJECT, applied by
     `data_quality.filter_invalid_data` (NOT a new gate -- see `primary_eject`).
  2. COVERAGE + GAPPINESS (section 3) -- a windowed metric computed on too little, or on a
     scattered, history becomes NaN, which the Stage-2 normaliser then imputes at the column
     MEDIAN.  Applied by `window_verdict`, called from every windowed metric in
     `stage2_metrics`.
  3. BOUNDARY IMPUTATION (ADDENDUM A) -- a metric undefined because an input is ADVERSE takes
     the analytic LIMIT of the metric at that input's domain boundary, admissible only where
     that limit is finite AND is the metric's WORST admissible value.  `BOUNDARY_LIMIT`.
  4. REFUSAL -- where the limit does not exist, is infinite, or lands on the metric's BEST
     side, the metric is refused (stays NaN -> column median).  `REFUSED_NOT_IMPUTED`.

WHAT IS DELIBERATELY *NOT* HERE, because both were closed by the CEO:

  * NO Stage-2 `returnOnEquity` FLOOR.  Considered and CLOSED (CEO, 2026-08-05): "Such a
    company (negative equity with high earnings) could be surging due to good investments. But
    that would pop up as positive somewhere else. We just need to make sure it is not treated
    positively here."  Refusing the metric puts the name at the column MEDIAN, which is
    neutral rather than positive, so the requirement is already met and a floor would be a
    second punishment for one fact.  The open note in
    `stage2_metrics.postbm_metric` ("strict double-negative ranks below every single negative
    is NOT achieved here") is therefore CLOSED AS NOT-WANTED, not outstanding.
  * NO REFUSED-vs-MISSING CHANNEL.  A per-cell reason channel through the normaliser was
    explicitly ruled out.  Observability is instead a run-level COUNT (`POLICY_COUNTS` below):
    it answers "how many cells did each rule convert, per column, per pool" without giving a
    cell two identities that every consumer of `postScoreMetric` would then have to know
    about.

EVERY NUMBER IN THIS MODULE IS MEASURED on [panel = baseline_tools/resdic_2026-07-17_CORRECTED
.pickle, 176,781 rows / 7,729 sources; pool = its deployed general top-100].  A figure with no
panel attached is how this project carried a stale pair of numbers for weeks -- do not re-quote
one without it.
"""

import numpy as np
import pandas as pd

import reporting_period as rp


# =========================================================================== #
#  1.  PRIMARY PRESENCE -- the five raw inputs, and the two impossibility checks
# =========================================================================== #
#  THE RULE THAT GENERATES THE LIST, so it is an enumeration and not a preference.  A column is
#  PRIMARY iff it is a RAW PROVIDER INPUT and either
#    (a) the valuation question does not exist without it, or
#    (b) it IS the substance of an income-quality or an indebtedness test.
#  Derived metrics are NEVER primary: `uGrahamNumberToPrice` is all-NaN on 24.97% of the
#  universe and `dSalesToInventory` on 40.76%, and both are undefined precisely BECAUSE the
#  company is loss-making or asset-light -- which is an answer, not a gap.  Ejecting on a
#  derived metric would disqualify companies for being cheap-and-troubled, i.e. the CEO's own
#  rule inverted.
#
#  `revenue` and `totalAssets` were DROPPED from primary (ADDENDUM C1, CEO: "Everything that
#  does not indicate income quality or indebtedness is suspect to me tbh").  Both are SCALE
#  denominators -- they answer "how big is it", not "are these earnings real".  They keep a
#  place here only as ARITHMETIC IMPOSSIBILITY checks (`SANITY_IMPOSSIBLE`), which is what
#  their entire measured eject always was.
#
#  A LEGITIMATE ZERO OR NEGATIVE VALUE NEVER DISQUALIFIES.  A negative `netIncome` is the
#  answer the filter exists to read; zero revenue is a real investment vehicle.  Only absence
#  (NaN) and arithmetic impossibility disqualify.

#  (a) -- there is no valuation question without these.  Condition: NaN or <= 0.
PRIMARY_POSITIVE = (
    #  price: cheapness is a ratio TO price.  No price, no P/E, no yield, no discount.
    'price',
    #  marketCap: the actual denominator of earnYield (w 0.127), freeCashFlowYield (0.065) and
    #  marketCapRevQuants (0.052) -- 24.4% of the general weight vector.
    'marketCap',
    #  weightedAverageShsOut: every per-share quantity, INCLUDING `price` itself, which is
    #  marketCap/shares since the 2026-07-19 ingest fix.
    'weightedAverageShsOut',
)

#  (b) -- these ARE the income-quality / indebtedness test.  Condition: NaN ONLY.
PRIMARY_PRESENT = (
    #  netIncome: the earnings whose quality is the whole question.  Sign is never a reason.
    'netIncome',
    #  netCashProvidedByOperatingActivities: "do the earnings convert to cash" -- the accrual
    #  test itself.  THE ONLY LIMB WITH REAL CONTENT: 117 sources (1.51%) [universe], 0 [pool].
    'netCashProvidedByOperatingActivities',
    #  totalStockholdersEquity: the indebtedness denominator -- leverage, and what is left for
    #  owners.
    'totalStockholdersEquity',
)

#  ARITHMETIC IMPOSSIBILITY on the same newest row -> the same eject, for a different reason.
#  {field: (comparison, bound)} -- the row is inadmissible when the comparison holds.
#  MEASURED [universe] / [pool]: totalAssets <= 0 -> 13 (0.17%) / 0 ; revenue < 0 -> 36
#  (0.47%) / 0.  Union with the primary limbs: 166 (2.15%) / 0.
SANITY_IMPOSSIBLE = {
    #  A going concern has positive assets.  A NEGATIVE-equity company still has positive
    #  assets -- equity is what goes negative -- so <= 0 here is a broken statement, not a
    #  distressed one.
    'totalAssets': ('<=', 0.0),
    #  Revenue may legitimately be ZERO (a pre-revenue biotech, a holding company) and this
    #  check deliberately does NOT fire on that.  Only a NEGATIVE revenue on the AS-OF row is
    #  treated as impossible.
    'revenue': ('<', 0.0),
}

#  WHY THE VERDICT IS TAKEN ON THE SOURCE'S NEWEST ROW, and not on any row of its history.
#  THIS IS A DELIBERATE READING OF section 2, and the numbers in the spec are the numbers this
#  reading produces -- so it is also the reading the spec was measured under.  Three reasons:
#
#   1. IT IS THE QUESTION BEING ASKED.  The filter values the company AS OF NOW.  A missing
#      2018 cash-flow statement does not make today's valuation unanswerable; a missing
#      current one does.
#   2. A ROW-LEVEL FLAG WOULD NOT BE SELECTIVE.  `check_price_sanity` flags a ROW, and
#      `filter_invalid_data` then deletes every row AT OR BEFORE it -- prefix removal.  Run
#      row-level, the two impossibility checks alone touch 476 sources on `revenue < 0`
#      (6.16%) and 366 on `totalAssets <= 0` (4.74%) and would delete history in front of
#      them, against 36 and 13 on the newest row.  And `revenue < 0` is NOT reliably
#      corruption at that volume -- 1,307 panel rows are negative, and
#      `stage2_metrics.income_quality_accruals` already records negative revenue as
#      legitimate contra-revenue / refunds.  Treating a documented legitimate value as
#      corruption, and cascading it backwards over a name's whole history, is a far larger
#      change than the one the CEO authorised.
#   3. IT REPRODUCES THE MEASUREMENT.  Section 1a's per-limb figures (totalAssets 13, revenue
#      36, union of limbs 1-6 = 49) and ADDENDUM C's union (117) are exactly the newest-row
#      counts, reproduced to the source; no other window reproduces them.
#
#  DEVIATION FROM THE SPEC, STATED RATHER THAN BURIED: section 1a's limb 7 marks the CFO limb
#  "pool-conditional -- not primary where both consumers carry w = 0, i.e. FIN-1".  That is NOT
#  implemented, and could not be without inverting the pipeline: the eject decides UNIVERSE
#  MEMBERSHIP and runs at `Sbocker.py:490`, while cohort membership is decided by the carve-out
#  far downstream of it, so a cohort-conditional eject would either need a new gate after the
#  carve (which section 2 forbids) or a duplicate cohort classifier inside data_quality.
#  MEASURED COST OF NOT IMPLEMENTING IT: 4 of the 79 FIN-1 members, 0 pool names.
PRIMARY_VERDICT_ROW = 'newest'

#  A DELIBERATE ABSTENTION IS NOT AN ABSENT INPUT -- the column that says so.
#  §5's `refuse_impossible_cells` blanks cells whose value the vendor contradicts.  Three of
#  the fields it can blank are PRIMARY (`totalStockholdersEquity` here; `totalAssets` and
#  `revenue` under SANITY_IMPOSSIBLE), and `_limb_fails` reads a blank as ABSENCE -- so the
#  §5 guard, whose entire contract is "abstain, never eject", was EJECTING JHX and SZZL
#  through this door.  Measured before the fix: 0 sources ejected -> 2, both on
#  `totalStockholdersEquity`/NaN, i.e. the change deleted the $10bn company it exists to
#  protect.  (Found in independent review, 2026-08-14.)
#
#  THE FIX IS TO MAKE THE REFUSAL LEGIBLE RATHER THAN TO STOP REFUSING.  Each row carries the
#  pipe-joined names of the fields §5 refused ON THAT ROW, so `primary_eject` can tell "we
#  declined to trust this number" from "the provider never sent one".  A column, not a module
#  registry, deliberately: it rides `pd.concat`, the saved pickle and the `-loadbometric`
#  reload with the data it describes, and `reset_counts` already documents what a module-level
#  accumulator costs when one process scores twice.
#
#  IT IS THE CLASS THAT IS FIXED, NOT THE INSTANCE.  Dropping `totalStockholdersEquity` from
#  the identity's blanked fields also clears both ejects at zero measured cost, and was the
#  reviewer's verified stopgap -- but it re-arms silently the moment any future relation names
#  a primary field (`netIncome` and `netCashProvidedByOperatingActivities` are both one edit
#  away), and the defect is precisely that an abstention is indistinguishable from an absence.
SANITY_REFUSED_COLUMN = 'sanityRefusedFields'
_SANITY_REFUSED_SEP = '|'


def refused_stamp(value):
    """One stamp cell as a string: '' for an unstamped row, WHETHER IT HOLDS NaN OR ''.  The
    two spellings both mean 'nothing refused here' (a panel carries both: '' on the other rows
    of a refused ticker, NaN on tickers with no refusal), and `str(NaN)` is the token 'nan'."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ''
    return str(value)


def stamp_with(value, fields):
    """One stamp cell with the names of `fields` added."""
    have = {t for t in refused_stamp(value).split(_SANITY_REFUSED_SEP) if t}
    return _SANITY_REFUSED_SEP.join(sorted(have | set(fields)))


def refused_fields_mask(df, field, column=SANITY_REFUSED_COLUMN):
    """Boolean Series: True where `field` was DELIBERATELY REFUSED by §5 on that row.

    A frame without the column has refused nothing -- every pre-§5 panel, every test frame and
    every external caller keeps its exact previous behaviour.
    """
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    col = df[column].astype('object').where(df[column].notna(), '')
    tok = _SANITY_REFUSED_SEP + field + _SANITY_REFUSED_SEP
    return col.map(lambda v: tok in (_SANITY_REFUSED_SEP + str(v) + _SANITY_REFUSED_SEP))


def primary_limbs():
    """[(field, condition_label)] for every limb, primary and impossibility, in report order."""
    out = [(f, 'NaN or <= 0') for f in PRIMARY_POSITIVE]
    out += [(f, 'NaN') for f in PRIMARY_PRESENT]
    out += [(f, 'impossible: %s %g' % (op, b)) for f, (op, b) in SANITY_IMPOSSIBLE.items()]
    return out


def _limb_fails(values, field):
    """Boolean Series: True where `values` (already numeric) is INADMISSIBLE for `field`."""
    if field in PRIMARY_POSITIVE:
        return values.isna() | (values <= 0)
    if field in PRIMARY_PRESENT:
        return values.isna()
    op, bound = SANITY_IMPOSSIBLE[field]
    #  NaN is NOT an impossibility -- these two fields are SECONDARY for absence (ADDENDUM C1),
    #  so a NaN here goes to the column median like any other secondary gap.  `fillna(False)`
    #  rather than `fillna(True)`, and that asymmetry with the domain guards
    #  (calcMetrics.apply_domain_guard uses fillna(False) to make an UNDETERMINED DOMAIN
    #  inadmissible) is deliberate: there the question is "may I score this row", here it is
    #  "must I delete this company".
    cmp_ = (values <= bound) if op == '<=' else (values < bound)
    return cmp_.fillna(False)


def primary_eject(df, source_col='source', date_col='date', verbose=False):
    """Sources to EJECT, and which limb fired -- the section 1a / ADDENDUM C verdict.

    `df` is a cdx-schema frame carrying several rows per source in ANY row order (the verdict
    is taken on each source's LATEST `date`, found explicitly rather than by position, so this
    cannot be broken by an oldest-first caller).

    Returns a DataFrame [source, date, field, limb, value] with ONE row per (source, limb)
    that fired -- so the report says WHICH limb ejected each name, which section 2 asks for.
    Empty frame when nothing ejects.

    NOT A NEW GATE.  This is called from inside `data_quality.filter_invalid_data`, the
    source-level exclusion that already exists and already runs twice.  A second gate is worse
    than either, and Stage-1 structurally CANNOT express an eject: `calcScore.calcByTier`
    returns a PASS-RATE, so a NaN there is soft degradation (a name failing eight of eight
    rows on a Tier-S criterion still scores).  That ruling is not reopened here.
    """
    if df is None or len(df) == 0 or source_col not in df.columns:
        return pd.DataFrame(columns=['source', 'date', 'field', 'limb', 'value'])
    fields = [f for f, _ in primary_limbs()]
    missing = [f for f in fields if f not in df.columns]
    if missing:
        #  LOUD, not silent: a panel that does not carry a primary input cannot be checked for
        #  its presence, and quietly skipping the limb would report "0 ejected" for a reason
        #  that has nothing to do with the data.
        raise KeyError(
            'nan_policy.primary_eject: the frame is missing %d field(s) the primary-presence '
            'policy is defined over: %s. Every one is a RAW provider input that every cdx '
            'panel carries; a frame without them cannot be checked, and reporting 0 ejects '
            'would be a false negative.' % (len(missing), missing))
    _keep = [source_col, date_col] + fields + (
        [SANITY_REFUSED_COLUMN] if SANITY_REFUSED_COLUMN in df.columns else [])
    d = df[_keep].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors='coerce')
    #  The AS-OF row per source = its latest parseable date.  `idxmax` on the date picks it
    #  regardless of the caller's row order; ties keep the first occurrence, which matches
    #  every other newest-row reader in the pipeline (`stage2_metrics` reads row 0 of a
    #  newest-first frame, i.e. the first of a tied pair).
    d = d.dropna(subset=[date_col])
    if d.empty:
        return pd.DataFrame(columns=['source', 'date', 'field', 'limb', 'value'])
    newest = d.loc[d.groupby(source_col)[date_col].idxmax()]
    rows = []
    for field, limb in primary_limbs():
        v = pd.to_numeric(newest[field], errors='coerce')
        bad = _limb_fails(v, field)
        #  A CELL §5 REFUSED IS AN ABSTENTION, NOT AN ABSENCE, so it must not eject the source.
        #  Without this the guard that exists to keep JHX in the universe removed it.
        bad = bad & ~refused_fields_mask(newest, field)
        if not bad.any():
            continue
        sub = newest.loc[bad, [source_col, date_col]].copy()
        sub['field'] = field
        sub['limb'] = limb
        sub['value'] = v[bad].values
        rows.append(sub.rename(columns={source_col: 'source', date_col: 'date'}))
    out = (pd.concat(rows, ignore_index=True) if rows
           else pd.DataFrame(columns=['source', 'date', 'field', 'limb', 'value']))
    if verbose:
        n_src = out['source'].nunique() if len(out) else 0
        print('PRIMARY-PRESENCE EJECT: %d source(s) of %d (%.2f%%) fail at least one limb on '
              'their newest row.' % (n_src, newest[source_col].nunique(),
                                     100.0 * n_src / max(1, newest[source_col].nunique())),
              flush=True)
        if len(out):
            for field, limb in primary_limbs():
                k = int((out['field'] == field).sum())
                if k:
                    print('    %-40s %-18s %5d source(s)' % (field, limb, k), flush=True)
    return out


# =========================================================================== #
#  2.  COVERAGE AND GAPPINESS -- partial history collapses into NaN            #
# =========================================================================== #
#  The CEO's simplification: FOUR cases become TWO.  full -> use it; partial-but-adequate ->
#  use it; partial-BELOW-THRESHOLD -> NaN; absent -> NaN.  Then ONE rule handles NaN.

#  Below this share of its window a windowed metric is not a measurement of the window.
COVERAGE_MIN = 0.50

#  THE DENOMINATOR IS ROWS *PRESENT*, NOT THE NOMINAL WINDOW.  390 of 7,729 sources (5.05%)
#  carry fewer rows than their scaled window; against a nominal denominator they would fail
#  coverage on every metric BY CONSTRUCTION, which turns a coverage rule into a covert
#  history-DEPTH filter and double-counts `min_periods_required = 8` in data_quality.
#
#  AND THE STRUCTURAL LAG COMES OFF THAT DENOMINATOR TOO, for the same reason one step down.
#  A YoY metric is `pct_change(-rpy)`, so the OLDEST `rpy` rows of a source's series have no
#  counterpart and are NaN BY ARITHMETIC, not by absence.  On a source whose panel is shorter
#  than window+lag those structural NaNs sit INSIDE the window and would be counted as gaps:
#  measured, that alone flags an extra 54 sources on `revenueGrowth` and 28 on
#  `freeCashFlowPerShareGrowth` -- i.e. it would penalise a short history through the coverage
#  door, which is precisely what "rows present" was chosen to avoid.  The lag is read from the
#  metric REGISTRY (`stage2_metrics.STAGE2_METRIC_SPEC`), never guessed at a call site.
COVERAGE_DENOMINATOR = 'rows_present_less_structural_lag'

#  GAPPINESS IS A SECOND, SEPARATE TEST -- coverage asks HOW MANY rows are computable,
#  gappiness asks whether they are CONTIGUOUS.  A semi-annual filer with 8 of 8 has full
#  coverage and no gaps; a quarterly filer at rows 1, 4, 7, 10 has half coverage AND is gappy.
#  A scattered series makes a mean or a trend less trustworthy at equal coverage, and it is the
#  signature of a company that STOPPED REPORTING -- which is information, not absence.

#  (i) CALENDAR gappiness, NAME-level.  A gap is a spacing of more than GAP_TOLERANCE x the
#  filer's OWN expected cadence.  FREQUENCY-NORMALISATION IS NOT OPTIONAL AND THIS IS THE
#  MEASUREMENT THAT SAYS SO: under the cadence-relative rule semi-annual filers are flagged
#  24 of 1,108 (2.17%) against quarterly 407 of 6,620 (6.15%) -- i.e. LESS often, correctly.
#  Under a naive FIXED 3-month expectation at the same 1.6x tolerance, 1,108 of 1,108 (100%)
#  are flagged.  The machinery to avoid it already exists
#  (`reporting_period`); do NOT invent a second notion of "expected rows".
GAP_TOLERANCE = 1.6
#  The AMBIENT Stage-2 scoring window, in quarters, that the NAME-level calendar test is taken
#  over.  It is a fallback, not an authority: every caller that HAS the ambient `nq` passes it
#  (`stage2_metrics._reduce(..., scoring_nq=nq)`).  The two metrics that cannot -- `CycleHeat`
#  and `EPStoEPSmean`, whose own `nq` is a 28-quarter BASELINE, not the scoring window -- fall
#  back to this.  Production runs the scoring window at 16, so the fallback and the passed
#  value agree today; keeping it a named constant is what makes a future divergence visible
#  rather than silent.
SCORING_WINDOW_NQ = 16
#  TWO, not one: one gap is routinely a late filing or a fiscal-year change; two is a
#  stoppage.  A threshold of 1 would cost 432 sources (5.59%) and 7 pool names for a signal
#  that is mostly calendar noise.  At 2: 142 (1.84%) [universe], 2 [pool].
MAX_CALENDAR_GAPS = 1
_DAYS_PER_MONTH = 30.4375

#  (ii) METRIC-level gappiness, PER COLUMN: interior missing RUNS in the metric's own
#  computable mask.  Leading and trailing missing stretches are NOT interior -- a trailing
#  stretch is the structural lag above, and a leading one is a metric that has simply stopped
#  being computable, which coverage already prices.  MEASURED at >= 2 runs [universe]/[pool]:
#  grahamNumberToPrice 197 (2.55%)/3, returnOnEquity 110 (1.42%)/0, freeCashFlowPerShareGrowth
#  104/0, revenueGrowth 84/0, incomeQuality 47 (0.61%)/0, CycleHeat 15/0, everything else <= 10.
#  Type-U union: 285 (3.69%) [universe], 0 [pool].
MAX_INTERIOR_RUNS = 1


def expected_month_spacing(rpy):
    """Months between consecutive filings for a source with `rpy` rows per year."""
    return 12.0 / float(int(rpy))


def calendar_gap_count(dates, rpy, window_quarters=SCORING_WINDOW_NQ):
    """Number of CADENCE-RELATIVE filing gaps in the source's most recent scaled window.

    `dates` is that one source's period-end dates in any order; the most recent
    `rp.scale_window(window_quarters, rpy)` of them are examined.  A gap is a spacing of more
    than `GAP_TOLERANCE` x this filer's own expected cadence -- 4.8 months for a quarterly
    filer, 9.6 for a semi-annual one.
    """
    d = pd.to_datetime(pd.Series(list(dates)), errors='coerce').dropna().sort_values()
    w = rp.scale_window(int(window_quarters), rpy)
    d = d.iloc[-w:] if len(d) > w else d
    if len(d) < 2:
        return 0
    spacing = d.diff().dropna().dt.days.to_numpy(dtype='float64')
    return int((spacing > GAP_TOLERANCE * expected_month_spacing(rpy) * _DAYS_PER_MONTH).sum())


def calendar_gap_refused(tempcdx, rpy, window_quarters=SCORING_WINDOW_NQ,
                         date_col='date'):
    """True when this source has stopped filing often enough that no WINDOWED metric of it is
    a measurement -- `MAX_CALENDAR_GAPS` or more gaps in the scaled scoring window.

    THE WINDOW IS THE AMBIENT SCORING WINDOW FOR EVERY METRIC, not each metric's own.  This is
    a NAME-level property ("this company stopped filing twice in four years"), so making it
    per-metric would give one company two different answers to one question about it.

    CONSEQUENCE, STATED PLAINLY BECAUSE THE SPEC OVERSTATES IT.  Section 3b(i) concludes "2 or
    more calendar gaps therefore DISQUALIFIES", on the grounds that `earnYield` is primary.  It
    does not, and cannot: the primary set is five RAW INPUTS (section 1a / ADDENDUM C), and
    `earnYield` is a derived metric which section 1c rules can never be primary.  What actually
    happens is that every windowed metric goes to the column MEDIAN while the point-in-time
    ones (Piotroski, Altman-Z, marketCapRevQuants, shareCountChange, longTermDebtChange) still
    score, so `normalizeAndDropNA` does not drop the row either.  So this rule NEUTRALISES; it
    does not eject.  The name is then visible as such in the run's own
    `MissingDataFillReport` (it will carry a large `imputed_weight_share`).
    IF AN EJECT IS WANTED IT IS A CEO DECISION AND THE PRICE IS MEASURED: 142 sources (1.84%)
    [universe] and 2 [pool].  It is not taken here.
    """
    if tempcdx is None or date_col not in getattr(tempcdx, 'columns', []):
        return False
    return calendar_gap_count(tempcdx[date_col], rpy, window_quarters) > MAX_CALENDAR_GAPS


def interior_missing_runs(computable):
    """Number of interior missing RUNS in a boolean 'this row is computable' mask.

    Leading/trailing missing stretches are excluded -- see MAX_INTERIOR_RUNS.  An all-missing
    or all-present mask has 0 runs.
    """
    a = np.asarray(computable, dtype=bool)
    if not a.any():
        return 0
    first, last = int(a.argmax()), len(a) - 1 - int(a[::-1].argmax())
    runs, prev = 0, True
    for x in a[first:last + 1]:
        if (not x) and prev:
            runs += 1
        prev = bool(x)
    return runs


# =========================================================================== #
#  3.  BOUNDARY IMPUTATION, AND 4. REFUSAL                                     #
# =========================================================================== #
#  THE RULE (ADDENDUM A1), verbatim in intent:
#
#      For a metric undefined because an input is ADVERSE, impute the LIMIT of the metric as
#      that input approaches its domain boundary from the admissible side.
#            v_impute(metric) = lim metric(x)  as x -> boundary+
#      Admissible ONLY when that limit EXISTS, is FINITE, and is the metric's WORST admissible
#      value.  Where the limit is +/-infinity, or lands at the metric's BEST value, the rule
#      does NOT apply and the metric must be REFUSED, not imputed.
#
#  IT IS A LIMIT, NOT "the smallest representable positive input".  `sqrt(22.5 * 1e-308 *
#  BVPS)` happens to equal the limit for the one column here, but it is not robust in general
#  (a formula with a 1/x term overflows) and a magic epsilon is not auditable.  Each limit is
#  taken analytically and written HERE, beside the metric that owns it -- the same place
#  `STAGE2_METRIC_SPEC` already declares window and frequency treatment.
#
#  TYPE D vs TYPE U (carried from missing-data-regime.md section 3).  Type D = the column is
#  undefined BECAUSE of what the company is; Type U = absence says nothing about the company.
#  Type D is exactly two columns.
TYPE_D = ('grahamNumberToPrice', 'EPStoEPSmean')

#  {metric: (limit, why)} -- the column-space value imputed when the metric is FULLY undefined
#  over its window AND the reason is adverse.
BOUNDARY_LIMIT = {
    #  Stage-2.  metric = mean over the window of grahamNumber/price, and
    #  grahamNumber = sqrt(22.5 * EPS_ttm * BVPS) which is undefined for EPS_ttm <= 0 or
    #  BVPS <= 0.  As EPS_ttm -> 0+ (BVPS > 0 fixed): sqrt(22.5 * 0+ * BVPS) -> 0, so
    #  grahamNumber/price -> 0/price = 0.  FINITE, and it is the FLOOR: the whole meaningful
    #  range of this metric is above zero for any profitable company (observed [pool] minimum
    #  +0.1254), so 0.0 ranks the name BELOW every observed name on this one axis.  ADMISSIBLE.
    'grahamNumberToPrice': (
        0.0, 'lim sqrt(22.5*EPS_ttm*BVPS)/price as EPS_ttm -> 0+  =  0 ; the metric floor'),
    #  Stage-1 (the same quantity, per ROW, before the unity test).  The criterion column is
    #  grahamNumber/price and `calcScore.calcByTier` tests `metvec - 1 > 0`, so imputing 0.0
    #  makes the TESTED value -1.0 and the criterion FAILS -- which is exactly what it does
    #  with the NaN today.  BEHAVIOUR-IDENTICAL BY CONSTRUCTION, and that identity is the
    #  strongest available confirmation that the rule is right: the fail becomes DERIVED
    #  ("there is no earnings-based valuation floor to compare price against") rather than
    #  incidental ("the number was missing").
    'uGrahamNumberToPrice': (
        0.0, 'same limit, per row; unity test then yields -1.0 = FAIL, as today'),
}

#  {metric: (fill, why)} -- a value imputed AT SCORING (`stage2_metrics.scoring_fill`, called by
#  both Stage-2 loops through `ue_metric_for_scoring`; until delta review D-2 it was inside the
#  metric function), in the metric's own raw units, when the company has too little history for the metric to be defined (2026-12-16).
#
#  NOT A BOUNDARY LIMIT, and kept apart from BOUNDARY_LIMIT for that reason: a boundary is the
#  metric's limiting value as an adverse input goes to its edge, while this is a declared
#  PRICE FOR AN ABSENCE.  `earningsVsHistory` asks "is this year's net income unusually high
#  against the company's own past", and a company with fewer than three prior years cannot be
#  asked.  On the unusual-earnings diagnostic (reports/unusual-earnings-2026-12-16) those names
#  were the worst group in the pool -- short-history names with few rows: median 36-month excess
#  -0.636 against -0.152 for names that had the history -- so leaving them at the neutral fill
#  would REWARD an absence the evidence says is adverse.  The owner's ruling: short history must
#  cost, at the screened-universe 90th percentile of the metric.
#
#  WHY IN THE SHARED LOOP HELPER AND NOT IN THE NORMALISER: so the backtest sees it.  `stage2_pit`
#  calls the same helper on the rows public at the anchor; a fill applied later in the live
#  scorer only would be invisible to every backtest.
#
#  NO DOUBLE CHARGE.  Since D-2 the PUBLISHED raw cell is BLANK with a reason (the scoring frame
#  holds the fill); `missing_data_fill_report` shows it as imputed but its `charged_weight_share`
#  excludes a cell already priced at scoring, so the imputation ladder does not charge it again.  Recorded instead as a policy COUNT under RULE_SHORT_HISTORY_FILL, and per
#  name through the metric's `reason=` out-parameter.
#
#  THE NUMBER.  2.341 = the 90th percentile of `earningsVsHistory` over every passed-veto pool
#  name-anchor of the 2018-2022 backtest anchors (3,666 defined values of 5,142 rows; the
#  diagnostic's ud_eval2.pkl).  On the metric's fixed ruler (x0 0.462, s 0.987 -- see
#  postBoRank.FIXED_ONE_SIDED_RULER) that is a squash input of +1.90.  In-sample for those
#  anchors; recorded, not tuned.
SHORT_HISTORY_FILL = {
    'earningsVsHistory': (
        2.341, 'fewer than 3 valid prior annual blocks in total: filled at the '
               'screened-universe p90 of the metric, so short history COSTS'),
}

#  {metric: (fill, why)} -- a value imputed INSIDE the metric when it is missing for a reason
#  OTHER than short history: a vendor gap inside a counted year, a zero denominator, or a company
#  with enough history whose newest year is not a valid block (2026-12-16, later).
#
#  WHY NOT THE NEUTRAL 0.  On a ONE-SIDED ruler 0 is the BEST score, and 62-83 of each backtest
#  top-100 are charged on `earningsVsHistory`; a missing value at 0 was therefore a relative BONUS
#  (RHI, a vendor gap, entered a 2022 top-20 at -137pp that way).  WHY NOT THE 90th PERCENTILE:
#  that is the price of SHORT HISTORY, which the diagnostic found adverse; a data gap is not
#  evidence of a windfall.  So: the TYPICAL CHARGE -- neither bonus nor penalty relative to the
#  names that pay.
#
#  THE NUMBER.  1.1537 = the median `earningsVsHistory` among the CHARGED names (value > x0 =
#  0.4616) of the same 5,142 passed-veto pool name-anchors that set x0/s/p90 (1,833 charged of
#  3,666 defined; ud_eval2.pkl).  It equals the universe q75 by construction.  On the ruler it is
#  a squash input of 0.70, zeta 0.683.  In-sample for the 2018-2022 anchors.
MISSING_FILL = {
    'earningsVsHistory': (
        1.1537, 'missing for a reason other than short history (vendor gap, zero denominator, '
                'no valid trailing year despite >= 3 prior years): filled at the TYPICAL CHARGE '
                '-- the median value among charged names -- so a gap is neither bonus nor penalty'),
    #  nonOperatingShare (review F4-1, 2026-12-19).  It returned NaN, and the one-sided ruler maps
    #  NaN to 0 -- the BEST score -- so an unmeasurable share escaped the charge that ~half the
    #  measured names pay (160 of 5,142 pool name-anchors, 3.1%, were undefined).  Same price as
    #  earningsVsHistory's gap: the TYPICAL CHARGE -- the median value among CHARGED names.
    #  0.0980 since 2026-12-20 (review F4): the ruler is now anchored at x0 = 0, so the charged
    #  names are those with a value > 0 -- 1,469 of the 4,982 defined values of the same 5,142
    #  passed-veto pool name-anchors (ud_eval2.pkl) -- and 0.0980 is their median.  On the
    #  ruler: squash input 0.328 (0.0114 AggScore at w -0.035).  It was 0.0131 (the universe q75
    #  = the median above the old x0 = the universe median -0.0925; squash input 0.354, charge
    #  0.0123), so an unmeasurable share now costs about the same as before.  In-sample for the
    #  2018-2022 anchors.  Live from 2026-12-20 (weight -0.035 in the deployed set).
    'nonOperatingShare': (
        0.0980, 'not measurable (no valid trailing-year block, a missing leg, or zero pre-tax '
                'income): filled at the TYPICAL CHARGE -- the median value among charged names '
                '-- so it is neither the best score (NaN -> 0 on the one-sided ruler) nor a penalty'),
}

#  {metric: why it is refused instead} -- the escape clause of A1, exercised.
REFUSED_NOT_IMPUTED = {
    #  ADDENDUM A2 gives this metric a boundary of -1.0 at the 34.4th percentile.  THAT IS
    #  WRONG ON BOTH COUNTS, and the error is a SIGN error in the spec against the shipped
    #  formula.  `stage2_metrics.eps_to_eps_mean` computes
    #      (epsmean - ewma_recent_eps) / |epsmean|
    #  i.e. mean MINUS recent -- POSITIVE means the recent year sits BELOW the name's own
    #  history, which is the mean-reversion side the +0.0516 weight BETS ON.  The spec's table
    #  writes the limit of "(EPS - mean)/abs(mean)", i.e. recent MINUS mean, which is the
    #  formula with its sign reversed; that is where -1.0 comes from.
    #
    #  TAKE THE ACTUAL LIMIT AND THE RULE REFUSES ITSELF.  The adverse condition is "one of the
    #  most recent `rpy` EPS is <= 0"; driving those to 0+ makes the EWMA term -> 0, leaving
    #  epsmean/|epsmean| = +1 when epsmean > 0.  MEASURED over the 3,888 sources that hit the
    #  gate: the limit is NOT a constant (min -275.79, p10 -2.17, median -1.00, p90 +0.82, max
    #  +1.00) and it is POSITIVE for 25.8% of them -- landing at +1.0, which is the METRIC'S
    #  OBSERVED MAXIMUM (universe max +1.000).  So for a quarter of the affected names the
    #  "boundary" is the single most REWARDED value the column can take, and for the rest it
    #  sits at the 21st percentile rather than at a floor.
    #
    #  A1's own escape clause therefore applies: the limit is not the metric's worst admissible
    #  value, so REFUSE.  And refusing is also what the CEO's instruction wants here, because
    #  this metric's NaN was never a PUNISHMENT to begin with -- the positivity gate exists to
    #  stop a loss-maker collecting the maximum mean-reversion reward.  Imputing -1.0 would
    #  have been a fresh punishment (measured in the spec itself: ten pool names each drop 0-3
    #  ranks), which is the opposite of "I don't think we should punish them again for it".
    'EPStoEPSmean': (
        'the limit is not the metric floor -- it is +1.0 (the observed MAXIMUM, i.e. the '
        'most-rewarded value) for 25.8% of the 3,888 affected sources and only median -1.0 '
        '(21st percentile) for the rest; A1 admits a boundary only where the limit IS the '
        'worst admissible value, so this one is REFUSED and stays at the column median'),
    #  Not a Stage-2 metric, recorded because the coordinator asked whether the family is
    #  closed.  revenue/inventory as inventory -> 0 is +INFINITY, which lands on the metric's
    #  BEST side and would score a PASS: an inventory-free business acing an inventory-TURN
    #  test.  Tier N (w = 0) already achieves the refusal; the intent is recorded so a future
    #  re-weighting cannot reactivate it silently.  3,641 sources (47.11%), 26 pool.
    'dSalesToInventory': (
        'limit is +infinity and lands on the metric BEST side -> would score a PASS for having '
        'no inventory; refused (and w = 0 already achieves it)'),
    #  The whole B2 family: these are NOT NaN at all -- the ratio returns a finite number with
    #  the WRONG SIGN, so no NaN rule can reach them and no boundary exists to impute.  They
    #  were fixed at `da79aee` by inversion or by a domain guard, and THAT LIST IS NOT
    #  REOPENED HERE.
    'B2_sign_inverting_family': (
        'not undefined but PERVERSE -- fixed by inversion or domain guard at da79aee '
        '(createDicts / calcMetrics.STAGE1_DOMAIN_GUARDS); no boundary applies'),
}

#  Reasons, as stamped by `getData_fmp.stamp_frequency_and_graham`, under which Graham's
#  non-computability is ADVERSE rather than a data gap.  MEASURED over the 61,832 newest-8 rows
#  of the panel: negative_eps 22,103 + negative_bv 1,109 = 23,212 adverse against
#  missing_inputs 208 -- so 99.1% of Graham's non-computability is adverse and 0.9% is a
#  genuine gap.  That is the strongest evidence in this project that "undefined" and "missing"
#  are different objects.
GRAHAM_ADVERSE_REASONS = ('graham_undefined_negative_eps', 'graham_undefined_negative_bv')
GRAHAM_REASON_COLUMN = 'grahamUndefinedReason'
#  A FOURTH REASON, AND IT IS NOT ADVERSE (Q-92, 2026-09-07).  `grahamNumber` is built from
#  `bookValuePerShare`, which THIS MODULE'S price-scale rule refuses -- so after `getData_fmp`
#  re-derives the number on the blanked frame (`restamp_derived_after_refusal`) there is a third
#  way for it to be undefined: the input was ABSTAINED ON, not absent and not adverse.
#
#  IT COULD HAVE BEEN FOLDED INTO `graham_missing_inputs`, WHICH IS WHY THE SPLIT IS ARGUED.
#  The POLICY is identical -- neither is in `GRAHAM_ADVERSE_REASONS`, so both abstain at the
#  column median and neither takes the adverse boundary of 0.0.  What the separate token buys is
#  that the run's own evidence stops conflating "the vendor never filed this" with "we judged
#  this cell to contradict its own balance sheet", which is the distinction the whole section-5
#  design rests on and the same one Q-74's level disclosure exists for.
#
#  *** IT MUST NOT OUTRANK A NEGATIVE EPS, AND THE FIRST VERSION OF THIS RULE DID (review F-1,
#  2026-09-07).  `bookValuePerShare` is the ONLY Graham input any producer refuses -- `epsTTM`
#  comes from `netIncome` / `weightedAverageShsOut`, which nothing in this module refuses -- so
#  on a refused row the trailing EPS is still a FINITE, MEASURED, NEVER-REFUSED number.  Testing
#  `refused` first therefore stripped `graham_undefined_negative_eps` off 371 rows / 97 sources
#  (2026-08-29 CUR6K, armed; 44 / 21 on 2026-08-11 CUR3K), of which 100% were negative-EPS and
#  NOT ONE was negative-book-value -- moving every one from the 0.0 metric FLOOR that
#  `BOUNDARY_LIMIT` imputes to the column MEDIAN.  `graham_adverse_mask` feeds
#  `window_verdict`'s `boundary_ok`, which is what an ALL-NaN Stage-2 window RESOLVES TO, so a
#  loss-maker was being rewarded for an absence -- the exact defect the adverse-absence
#  multiplier exists to prevent, one layer up.  ("`grahamNumberToPrice` is NaN either way
#  because `price` is refused too" is true per row and beside the point.)  Disarmed the same
#  measurement gives 228 / 46 and 22 / 10, so arming the band raised the exposure 1.6x in rows
#  and 2.1x in sources: two separately-reviewed changes compounding.
#  THE PRECEDENCE NOW YIELDS TO A FINITE NON-POSITIVE EPS, and NOT to `graham_missing_inputs` --
#  see `getData_fmp.stamp_graham_and_epsTTM` for why the narrower order is the right one and how
#  it keeps the pre-refusal stamp bit-identical. ***
#  WHAT THE TOKEN IS STILL FOR: a row whose Graham is undefined ONLY because we refused an input
#  (positive or absent EPS, refused book value).  Its POLICY is identical to
#  `graham_missing_inputs` -- neither is adverse, both land at the column median -- and what the
#  separate token buys is that the run's own evidence stops conflating "the vendor never filed
#  this" with "we judged this cell to contradict its own balance sheet", which is the distinction
#  the whole section-5 design rests on and the same one Q-74's level disclosure exists for.
GRAHAM_REASON_INPUT_REFUSED = 'graham_input_refused'
#  The raw cells `getData_fmp.stamp_graham_and_epsTTM` divides, in the order it divides them.
#  Named here so the reason stamp and the refusal producers cannot drift: a producer that starts
#  refusing one of these makes the token fire automatically.
GRAHAM_INPUT_FIELDS = ('netIncome', 'weightedAverageShsOut', 'bookValuePerShare')


def graham_adverse_mask(df):
    """Rows whose `grahamNumber` is undefined because an input was ADVERSE (not missing).

    Returns an all-False mask when the reason column is absent, which is the honest answer: a
    panel with no reason column cannot distinguish adverse from missing, and imputing on a
    guess would put a real value where a gap is.
    """
    if df is None or GRAHAM_REASON_COLUMN not in getattr(df, 'columns', []):
        return pd.Series(False, index=getattr(df, 'index', None))
    return df[GRAHAM_REASON_COLUMN].isin(GRAHAM_ADVERSE_REASONS).fillna(False)


# =========================================================================== #
#  OBSERVABILITY -- a run-level COUNT, not a per-cell channel                   #
# =========================================================================== #
#  One row per (pool, column, rule) accumulated across a run, in the same style as
#  `postBoRank.NORM_DIAGNOSTICS`: a LIST appended to, because the Stage-2 scorer runs ONCE PER
#  POOL and a per-call dict would leave only the last cohort.  Nothing reads it back into a
#  score.  This is what section 2 asks for ("add the two threshold counts") WITHOUT the
#  refused-vs-missing channel the CEO ruled out.
POLICY_COUNTS = []
_ACTIVE_POOL = ['general']


def reset_counts(label='general'):
    """Clear `POLICY_COUNTS` for a NEW RUN.  Called once per run by `postBo.postBoWrapper`.

    WHY THIS EXISTS (review finding, 2026-08-05): the counter is a module-level accumulator, and
    it was never cleared in production.  Accumulating ACROSS POOLS within one run is the point --
    the Stage-2 scorer runs once per pool and a per-call dict would leave only the last cohort --
    but accumulating across RUNS is not: any process that scores twice (the backtest harness, the
    tuner, a test session, `baseline_tools/nan_policy_report`'s two arms) would report the first
    run's conversions again in the second, and the count is one of the artifacts the run is
    judged on.  `NORM_DIAGNOSTICS` has the same shape and the same exposure; only tests reset it
    today.
    """
    del POLICY_COUNTS[:]
    _ACTIVE_POOL[0] = label or 'general'


def set_pool(label):
    """Label subsequent `POLICY_COUNTS` rows.  Called once per pool by the Stage-2 scorer."""
    _ACTIVE_POOL[0] = label or 'general'


def _count(column, rule):
    POLICY_COUNTS.append({'pool': _ACTIVE_POOL[0], 'column': column, 'rule': rule})


def counts_frame():
    """POLICY_COUNTS as a (pool, column, rule, n) frame.  Empty frame when nothing fired."""
    if not POLICY_COUNTS:
        return pd.DataFrame(columns=['pool', 'column', 'rule', 'n'])
    return (pd.DataFrame(POLICY_COUNTS).groupby(['pool', 'column', 'rule'])
            .size().reset_index(name='n').sort_values(['pool', 'column', 'rule']))


def report_counts(verbose=True):
    """Print the per-rule conversion counts for the run.  EMITS ONLY."""
    f = counts_frame()
    if not verbose:
        return f
    if f.empty:
        print('NaN-POLICY: no cell was converted by coverage, gappiness or a boundary limit.',
              flush=True)
        return f
    print('NaN-POLICY CONVERSIONS (per pool / column / rule):', flush=True)
    for _, r in f.iterrows():
        print('    %-10s %-30s %-24s %5d' % (r['pool'], r['column'], r['rule'], r['n']),
              flush=True)
    return f


# =========================================================================== #
#  THE ONE ENTRY POINT EVERY WINDOWED METRIC CALLS                             #
# =========================================================================== #
RULE_COVERAGE = 'coverage_below_min'
RULE_METRIC_GAPS = 'interior_gaps'
RULE_CALENDAR_GAPS = 'calendar_gaps'
RULE_BOUNDARY = 'boundary_imputed'
RULE_REFUSED = 'refused_no_boundary'
#  A value imputed AT SCORING for too little history (SHORT_HISTORY_FILL).  Counted here; the
#  published cell is blank + reason, and the ladder does not charge it again (D-2).
RULE_SHORT_HISTORY_FILL = 'short_history_filled'
#  A value imputed AT SCORING for a DATA gap with enough history (MISSING_FILL).
RULE_MISSING_TYPICAL_FILL = 'missing_filled_at_typical_charge'


def window_verdict(values, w, key, rpy, tempcdx=None, structural_lag=0,
                   scoring_nq=SCORING_WINDOW_NQ, boundary_ok=None):
    """The windowed reduction of `values`, with the whole two-tier policy applied.

    THIS IS THE ONLY PLACE A COVERAGE, GAPPINESS OR BOUNDARY DECISION IS MADE, so every
    Stage-2 caller -- production, the certified PIT reproduction and the offline tools --
    inherits it from one implementation rather than from four copies.

    values         : the metric's PER-ROW series, NEWEST-FIRST, over the source's full panel.
    w              : this metric's already-scaled window (rp.scale_window(...)).
    key            : the Stage-2 metric key -- decides Type D/U and the boundary limit.
    rpy            : this source's rows per year.
    tempcdx        : the source's frame, for the NAME-level calendar-gap test and (for
                     grahamNumberToPrice) the adverse-vs-missing reason.  None disables the
                     calendar test only; coverage and gappiness still apply.
    structural_lag : rows at the OLD end that cannot be computable by arithmetic (the YoY
                     lag).  Removed from the coverage DENOMINATOR -- see COVERAGE_DENOMINATOR.
    scoring_nq     : the ambient scoring window, in quarters, for the calendar-gap test.
    boundary_ok    : boolean mask, aligned to `values`, marking rows whose non-computability is
                     ADVERSE.  Required for a Type-D column to take its boundary; None means
                     "cannot tell", which refuses rather than imputes.

    ORDER IS PART OF THE POLICY.  The calendar test is name-level and comes FIRST (a company
    that stopped filing has no trustworthy window for any metric to be measured over).  Then
    the Type-D branch, because a fully-undefined Type-D column must reach its BOUNDARY rather
    than the coverage rule's NaN -- inverting these two is the one ordering the spec calls out
    by name ("a correctly-computed coverage feeding a median fill on a Type-D column CREATES
    the reward the whole scheme exists to prevent").
    """
    v = pd.to_numeric(pd.Series(list(values)), errors='coerce')
    v = v.replace([np.inf, -np.inf], np.nan)
    n_full = len(v)
    vw = v.head(int(w)) if w else v.head(0)
    n_present = len(vw)
    if n_present == 0:
        return np.nan

    # ---- name-level calendar gappiness ------------------------------------------------
    if calendar_gap_refused(tempcdx, rpy, scoring_nq):
        _count(key, RULE_CALENDAR_GAPS)
        return np.nan

    ok = vw.notna()
    n_ok = int(ok.sum())

    # ---- Type D: fully undefined -> boundary or refuse; partial -> its own observations --
    if key in TYPE_D:
        if n_ok == 0:
            lim = BOUNDARY_LIMIT.get(key)
            adverse = False
            if boundary_ok is not None:
                bm = pd.Series(list(boundary_ok), index=v.index).head(int(w))
                adverse = bool(bm.fillna(False).any())
            if lim is not None and adverse:
                _count(key, RULE_BOUNDARY)
                return float(lim[0])
            _count(key, RULE_REFUSED)
            return np.nan
        #  PARTIAL COVERAGE MUST NOT TAKE THE BOUNDARY (ADDENDUM A, closing clause).  A name
        #  with 4 of 16 computable Graham quarters WAS profitable four times; imputing "as if
        #  earnings were 0" would discard its own observations.  It keeps its observed mean;
        #  the D-8 coverage SHRINKAGE toward the column prior is the designed treatment and is
        #  a separate, unimplemented item -- NOT the coverage-to-NaN collapse, which is why
        #  the coverage and interior-gap gates below are skipped for Type D.
        return vw.mean()

    # ---- Type U: coverage, then interior gappiness -------------------------------------
    if n_ok == 0:
        return np.nan
    n_struct = max(0, int(structural_lag) - max(0, n_full - n_present))
    denom = max(0, n_present - n_struct)
    if denom == 0:
        return np.nan
    if (n_ok / float(denom)) < COVERAGE_MIN:
        _count(key, RULE_COVERAGE)
        return np.nan
    if interior_missing_runs(ok.to_numpy()) > MAX_INTERIOR_RUNS:
        _count(key, RULE_METRIC_GAPS)
        return np.nan
    return vw.mean()


# =========================================================================== #
#  5.  CROSS-FIELD IMPOSSIBILITY -- the vendor's numbers contradict each other #
# =========================================================================== #
#  THE CEO'S RULING (2026-08-14): an input sanity check that ABSTAINS.  "A ratio that is
#  physically impossible means the VENDOR DATA IS WRONG, not that the company is unusual."
#
#  WHY IT IS HERE AND NOT IN `data_quality.check_price_sanity`, WHICH IS THE OBVIOUS HOME.
#  That function is the repo's existing cross-field-plausibility idiom and its thresholds are
#  set exactly where "the combination becomes ARITHMETICALLY IMPOSSIBLE".  But a False from
#  it enters `filter_invalid_data`, which deletes every row AT OR BEFORE the flagged one
#  (prefix removal).  The corruption this section exists for sits on the NEWEST row of JHX --
#  so routing it there would delete a $10bn building-products company's entire history over
#  one bad cell.  That is an EJECT; the CEO ruled ABSTAIN.  Section 1's `SANITY_IMPOSSIBLE`
#  has the same problem for the same reason (it ejects the SOURCE).  So this is a FIFTH
#  mechanism with a fifth home: it refuses CELLS.
#
#  IS THIS `vendor_contamination`'s JOB?  NO -- IT IS A DIFFERENT CHECK, and the difference is
#  not cosmetic.  `vendor_contamination` answers "are these numbers SOMEONE ELSE'S?": it hashes
#  (date, revenue, totalAssets) triples ACROSS SOURCES, finds pairs sharing three or more, and
#  compares company names -- which is how it found `058820.KQ` serving Chipotle's statements.
#  Its evidence is BETWEEN two names, its output is a REPORT a human promotes into
#  `QUARANTINE_RULES`, and it removes whole row windows.  This check answers "are these numbers
#  CONSISTENT WITH THEMSELVES?": its evidence is WITHIN one filing (or one name's own adjacent
#  periods), it needs no second source to exist, it is AUTOMATIC because an identity violation
#  admits no legitimate reading, and it refuses CELLS.  Neither subsumes the other -- JHX's
#  divided-by-1e6 assets match no other company on earth, so the contamination detector cannot
#  see them, and Chipotle's statements under a KOSDAQ ticker are internally perfectly
#  consistent, so this check cannot see those.  They are deliberately kept apart.
#  ONE COUPLING, AND IT RUNS ONE WAY (review S11).  They are not INDEPENDENT: this check runs
#  upstream at fetch time and can NaN `totalAssets`, which is one of the three fields
#  `vendor_contamination._triples` hashes and then `dropna`s on.  So ~50 of 61,354 rows lose
#  their corroboration capacity for the cross-source detector.  Immaterial in size, and stated
#  here so the next reader does not re-derive it.
#
#  WHY THE INSTRUMENT IS AN ACCOUNTING IDENTITY AND NOT A RATIO BOUND.  The change was
#  proposed as "derive thresholds for the impossible ratios (SGA/revenue, (LTD+CL)/assets)
#  from the panel".  MEASURED, THAT DOES NOT WORK AND THE PROPOSAL IS REFUSED:
#  `GXAI` -- a real pre-revenue micro-cap ramping from $256 to $6.0M of quarterly revenue --
#  carries sgaTTM/salesTTM of 9,456 and, one quarter earlier, +inf.  `RDZN`'s CORRUPT value
#  is 1.98e5.  Twenty-fold apart, both on the same axis: no threshold on that ratio separates
#  a legitimately unusual company from a corrupt cell, and the brief's own instruction was
#  that the line is "physically impossible, not unusual -- orders of magnitude, not factors".
#  An IDENTITY has no such tail.  A pre-revenue biotech's balance sheet balances; a leveraged
#  REIT's balances; a commodity trader's balances.  Every relation below is a definitional
#  containment or the balance-sheet identity itself, so a company cannot fail one by being
#  unusual -- only by being misreported.  [panel = HomeGDrive/pipeline Boresults_dic CUR3K
#  2026-08-13, 61,354 rows / 2,629 sources.]
#
#  THE DEFECT IS A UNITS ERROR, AND SAYING SO IS WHAT SETS THE THRESHOLDS.  The two names
#  that motivated this are not "extreme", they are off by a POWER OF TEN:
#      JHX  2026-04-01  totalAssets 1.3493e4 while totalLiabilities + equity = 1.34934e10
#                       -- reported assets are (L+E)/1e6 TO FIVE FIGURES; totalCurrentAssets
#                       (1.7592e3 vs 1.8268e9) and PP&E (3.2794e3 vs 3.3188e9) are divided by
#                       the same 1e6 while revenue, SG&A, debt and equity stay full-scale.
#      RDZN 2024-10-01  totalCurrentLiabilities 6.136344e13 against totalLiabilities 6.2476e7
#                       -- current liabilities 982,186x TOTAL liabilities.
#      RDZN 2025-10-01  SG&A 1.090059e13 against 1.006e7 the quarter before and 1.542e7 after.
#  NOTE THE SHAPE: RDZN's are SINGLE CELLS.  The claim that "RDZN's SGA is ~2e5x its revenue
#  across four rows" is the TTM rolling sum smearing ONE corrupt cell over four windows, not
#  four bad rows -- the raw panel has exactly one of each.
#
#  WHAT IS DELIBERATELY *NOT* HERE, because it was measured and REFUSED:
#    * `SGA <= grossProfit - operatingIncome` (total operating expenses).  A true inequality,
#      and it catches RDZN's SG&A cell at 9.74e5.  But the DENOMINATOR degenerates on real
#      companies -- FMP reports operatingIncome == grossProfit whenever the opex lines are
#      absent -- so the ratio reaches 1.03e3 for ERA.PA, 1.45e3 for LACR.PA, 1.49e3 for CFX.L
#      and 6.16e9 / 8.18e10 for two Korean industrials, all with ordinary statements.  RDZN
#      sits INSIDE that population.  No threshold separates them, so the limb is not shipped
#      and RDZN's SG&A cell is instead caught by the isolated-spike rule below.
#    * `revenue / totalAssets` (asset turnover).  It would catch SSRM, whose 2026-04-01
#      balance sheet is scaled down ~1,390x while its income statement is not -- but its
#      legitimate tail (traders, distributors) runs into the same decade, and 65 panel rows
#      sit in [100, 1000) with no way to adjudicate them from the panel alone.  SSRM is
#      therefore NOT caught by this change and is named here rather than left implied.
#      IT IS MISSED FOR *TWO* REASONS, NOT ONE (review S6).  Its identities hold because the
#      whole balance sheet was scaled together -- AND its corrupt row is its NEWEST, where
#      the spike rule is structurally blind (see the endpoint note below).  An earlier draft
#      gave only the first, which reads as though the spike rule had had a shot at it.
#  EACH RELATION DECLARES WHETHER IT IS TWO-SIDED, AND THAT FLAG IS NOT COSMETIC.  The first
#  version of this table had no such flag and tested `ratio >= factor` for everything -- which
#  silently MISSED JHX, the case that motivated the whole change: its `totalAssets` is
#  (L+E)/1e6, so the identity ratio is 1e-6 and a one-sided upper test never fires.  Caught by
#  measuring the before/after rather than by reading the code.
#    IDENTITY (A = L + E) -> TWO-SIDED: either side of 1 is the same contradiction.
#    CONTAINMENT (subset <= superset) -> ONE-SIDED: a subset being much SMALLER than its
#    superset is the normal case and must never fire.
IMPOSSIBLE_RELATIONS = (
    #  (name, numerator fields, denominator fields, factor, two_sided, fields refused)
    #
    #  BALANCE-SHEET IDENTITY.  A = L + E, so A/(L+E) = 1 for any correct filing.  MEASURED
    #  log10 of that ratio: 90.14% within +-0.02 (i.e. +-5%), and the distribution is
    #  RIGHT-SKEWED for a real reason -- FMP's `totalStockholdersEquity` frequently excludes
    #  minority interest, which makes A exceed L+E by the MI share (7.37% in [1.05, 1.26],
    #  1.54% in [1.26, 2.0]).  That mechanism is BOUNDED: minority interest cannot exceed the
    #  balance sheet, so it cannot take the ratio past ~2.  Counts by |log10|:
    #      [0.5,1) 122    [1,2) 54    [2,3) 10    [3,5.5) 7    [5.5,6.5) 2
    #  A factor of 100 is 50x past the largest mechanism that can produce a LEGITIMATE
    #  deviation, and there is then a clean 2.4-decade empty band below it.  CORRECTED
    #  (review S7): the far bin holds TWO rows, not one -- JHX at 10^-6.00 and FMONC.PA at
    #  10^+5.62.  An earlier draft said 'JHX alone at 1e-6', which is wrong in the direction
    #  that matters, because FMONC.PA is caught by the UPPER limb and would be missed if the
    #  relation were reasoned about as a lower-tail test.
    #  COST 19 rows of 61,197 computable (0.031%).  The 54 rows in [10,100) -- 51 above, 3
    #  below -- are LEFT ALONE: they are probably wrong too, but no mechanism names them, and
    #  that is the over-reach line.
    ('balance_sheet_identity',
     ('totalAssets',), ('totalLiabilities', 'totalStockholdersEquity'), 100.0, True,
     ('totalAssets', 'totalLiabilities', 'totalStockholdersEquity')),

    #  CURRENT ASSETS ARE A SUBSET OF TOTAL ASSETS.  No filer, no convention, no sector: a
    #  subset cannot exceed its superset.  MEASURED TCA/TA: 0.445% in (1, 1.1] (rounding and
    #  restated lines), 1 row in (1.1, 2], 2 rows in (2, 10], **ZERO rows in (10, 100]**, then
    #  7 rows in (100, 1000] -- a measured empty decade separating the slop from the
    #  degenerate population, exactly the density argument the AQI floor was rebuilt on.  The
    #  cut is placed where the empty band is.  COST 7 rows (0.011%); all seven adjudicated
    #  (CRML totalAssets 3,125 against TCA 344,668; RAIN 401,763 against 53.8M; ALAQU.PA x5).
    ('current_assets_within_assets',
     ('totalCurrentAssets',), ('totalAssets',), 10.0, False,
     ('totalCurrentAssets', 'totalAssets')),

    #  NET PP&E IS A SUBSET OF TOTAL ASSETS.  Same argument.  MEASURED PPE/TA: 2 rows in
    #  (1, 1.1], 13 in (1.1, 2], 5 in (2, 10], then 19 rows at >= 10 of which every one is
    #  adjudicable as corrupt (OTEX 2026-04 PP&E 6.57e11 against assets 1.31e10; USIO
    #  2025-10 6.58e12 against 1.35e8; three Korean KOSDAQ names whose totalAssets is the
    #  1,000x-too-small cell the identity limb also flags).  COST 19 rows (0.031%).
    ('ppe_within_assets',
     ('propertyPlantEquipmentNet',), ('totalAssets',), 10.0, False,
     ('propertyPlantEquipmentNet', 'totalAssets')),

    #  CURRENT LIABILITIES ARE A SUBSET OF TOTAL LIABILITIES -- AND THIS ONE GETS 500, NOT 10,
    #  FOR A MEASURED REASON.  FMP populates `totalLiabilities` with only a FRAGMENT of the
    #  liability side for insurers and banks while `totalCurrentLiabilities` carries the whole
    #  of it, so the ratio reaches 247.5 for KakaoBank (323410.KS), 78 for ENJ/ENO, 30 for
    #  085620.KS, 18.9 for Sun Life (SLF.TO) and 15 for iA Financial (IAG.TO).  Those are
    #  large, real, healthy companies and a factor-10 or factor-100 cut WOULD REFUSE THEIR
    #  ROWS -- the over-reach the brief warns about, caught by measurement not by argument.
    #      cut 100 -> 10 rows      cut 500 -> 7 rows      cut 1,000 -> 1 row
    #  THE CUT WAS 1,000 AND THAT WAS WRONG (review S5).  ALAQU.PA's six rows sit at 957.7,
    #  972.1, 972.5, 996.8, 998.0 and 999.8 -- ALL BELOW 1,000 -- so the limb fired on ONE row
    #  while this comment claimed seven, and 1,000 sat directly ON a cluster edge, slicing
    #  exactly the kind of population the spike rule is careful not to slice.  The empty band
    #  is 247.5 -> 957.7; 500 sits inside it, catches all seven, clears KakaoBank by 2x, and is
    #  the constant `SCALE_SPIKE_FACTOR` already uses.  COST 7 rows (0.011%).
    ('current_liabilities_within_liabilities',
     ('totalCurrentLiabilities',), ('totalLiabilities',), 500.0, False,
     ('totalCurrentLiabilities', 'totalLiabilities')),
)

#  ---- ISOLATED SCALE SPIKE -- one period disagreeing with BOTH its neighbours -------------
#  The relations above are cross-field at one instant.  This is the same defect seen along
#  TIME, and it is what catches the single corrupt cell no identity contains (RDZN's SG&A).
#  A value is refused when it differs from BOTH the preceding and the following period, IN
#  THE SAME DIRECTION, by at least `SCALE_SPIKE_FACTOR`.
#
#  "ISOLATED" IS THE COMMON SHAPE, NOT THE ONLY ONE, and pretending otherwise would misdescribe
#  what ships.  MEASURED, several names ALTERNATE: `NRP.AS` reports PP&E as 537,000 / 1.54e9 /
#  606,000 / 2.04e9 ... every six months for eight years (14 rows refused on that one name),
#  and `IMDA.PA`, `WHA.AS` and `ARBB.L` do the same.  Each row still disagrees with both of its
#  neighbours by >=500x, so the rule fires on all of them -- correctly: no year-over-year index
#  can be computed across two incompatible units, and abstaining on every such row is the
#  honest answer, not a bug in the rule.
#
#  Requiring both sides and one direction is what makes it a SPIKE rather than a LEVEL CHANGE: a SPAC merger, a rights
#  issue or a shell starting to trade moves the level and STAYS there (SOFI's totalAssets
#  4.66e5 -> 8.56e9 -> 8.06e8, a SPAC merger; CRML's equity 1.42e4 -> 1.51e8 -> 1.51e8), and
#  NEITHER OF THOSE TWO CELLS is refused.  Stated precisely because it is easy to overclaim:
#  a DIFFERENT SOFI cell (totalCurrentAssets, 2021-01) IS refused, so "SOFI is untouched"
#  would be false -- what the rule leaves alone is the LEVEL CHANGE, not the name.  Growth is likewise untouched: GXAI's revenue rises 256 -> 6,005,051 over three
#  years without a single period disagreeing with both its neighbours by 1,000x.
#
#  THE FACTOR IS 500, AND IT IS READ OFF THE DENSITY -- the same argument the AQI floor was
#  rebuilt on, and it is NOT 1,000.  MEASURED on 382,720 interior comparisons over the field
#  set below (both neighbours present, all three values non-zero), |log10| of the smaller of
#  the two neighbour ratios, in quarter-decade bins.  THE DENOMINATOR IS THE FULL INTERIOR
#  POPULATION, not the 181,760 same-side subset an earlier draft divided by -- every
#  PERCENTAGE in that draft was ~2.3x too large, though the raw counts were right and no
#  conclusion moved (review S7):
#      [10^1.00,10^1.25) 336   [10^2.00,10^2.25)  78   [10^3.00,10^3.25) 55
#      [10^1.25,10^1.50) 206   [10^2.25,10^2.50)  73   [10^3.25,10^3.50) 29
#      [10^1.50,10^1.75) 159   [10^2.50,10^2.75)  57   [10^3.50,10^3.75)  8
#      [10^1.75,10^2.00) 149   [10^2.75,10^3.00)  88   [10^3.75,10^4.00)  1
#  The body decays monotonically 336 -> 57 and then RISES to 88 before falling away to
#  8 and 1.  That rise is the degenerate population -- the vendor's THOUSANDS-vs-UNITS error --
#  and it STRADDLES 10^3 rather than starting there, because the ratio is taken against
#  neighbours that are themselves moving, so a true x1,000 error lands anywhere in roughly
#  [333, 3000].  A cut AT 1,000 therefore slices that population down the middle and refuses
#  only its upper half; the excess BEGINS at 10^2.75 = 562.  500 is that onset rounded to a
#  readable constant, placed just OUTSIDE the excess rather than inside it.
#      cut 100    413 cells (0.108%)     cut   500  215 cells (0.056%)   <- SHIPPED
#      cut 1,000  117 cells (0.031%)     cut 3,162   33 cells (0.009%)
#      cut 10,000  24 cells (0.006%)
#  A cut at 1,000 leaves the whole 88-observation excess bin in the data; 500 costs 98 extra
#  cells (0.026% of comparisons) to take it out.
#
#  THE FIELD SET IS RESTRICTED TO BALANCE-SHEET STOCKS, AND THAT RESTRICTION IS THE WHOLE
#  DEFENCE.  Applied to FLOWS the rule over-reaches immediately and measurably: BMV.L earns
#  GBP 24 in one quarter between two GBP 1-3M quarters, VIVK's operating cash flow passes
#  through 35 between 1.6M and 7.0M, ALK.L's EBITDA oscillates through 0.025.  A flow
#  legitimately passes near zero; a company's total assets do not teleport to a millionth of
#  themselves for exactly one quarter and back.  `sellingGeneralAndAdministrativeExpenses` is
#  included but UP-SPIKE ONLY, on the same asymmetry: an expense that momentarily rounds to
#  nothing is odd (a shell), whereas one that is 1,000x its own neighbours on both sides
#  while revenue and every other line continue normally is not a quarter any going concern
#  has.  It catches RDZN (1.006e7 -> 1.090059e13 -> 1.542e7), JSG.L, SHI.L and ETG.TO.
#
#  THE CORRUPTION IS NOT CONFINED TO MICRO-CAPS, which is the finding that most justifies
#  shipping this.  Adjudicated refusals on the 2026-08-13 panel include `CME` (current
#  liabilities 5.58e7 for one quarter between two ~1.5e11 quarters -- CME Group holds ~$50bn
#  of clearing-member deposits, so the 5.58e7 is the wrong one), `ABN.AS` (1.41e8 between two
#  ~2.8e11 quarters), `UL`/`ULVR.L`/`UNA.AS` (Unilever's three listings, all three carrying the
#  same 1.19e10 SG&A row between two ~1e7 rows) and `OTEX` (PP&E 6.57e11 against total assets
#  of 1.31e10).  Before this, every one of those fed a Beneish index.
#  STRUCTURALLY BLIND ON EVERY SOURCE'S NEWEST AND OLDEST ROW, and that is a real limit, not
#  a detail: `ok` requires BOTH neighbours, so a row with no successor can never fire -- 5,258
#  of 61,354 panel rows (8.6%), and the newest row is the one that drives every current-period
#  metric.  JHX's corruption is on its newest row and survived only because the IDENTITY limb
#  caught it; SSRM's is on its newest row and is missed entirely.  NOT REPAIRED HERE,
#  deliberately: a one-sided endpoint test cannot distinguish a corrupt endpoint from a
#  genuine level change (a SPAC merger, a rights issue, a disposal) landing on the newest row,
#  which is exactly the discrimination the two-sided form buys.  The identity limbs are what
#  cover the endpoint today; closing the rest of the gap needs a different instrument.
SCALE_SPIKE_FACTOR = 500.0
#  ONE HOME FOR THE RELATION LABEL.  It was built inline as a format string in exactly one
#  place and is now READ BACK by `_drop_relation_hits_the_spike_rule_already_explained`, which
#  identifies spike hits BY THIS PREFIX.  Two literals would be this repo's recorded worst bug
#  class (one fact stated twice, drifting apart) on a string that silently decides whether the
#  coupling guard fires at all -- a typo would make it a no-op that no assertion would notice.
SCALE_SPIKE_RELATION_PREFIX = 'isolated_scale_spike:'


def scale_spike_relation(field):
    """The relation label the isolated-scale-spike rule reports for `field`."""
    return SCALE_SPIKE_RELATION_PREFIX + str(field)


#  field -> allowed spike direction: 'both' (a stock cannot move either way) or 'up'.
SCALE_SPIKE_FIELDS = {
    'totalAssets': 'both',
    'totalLiabilities': 'both',
    'totalStockholdersEquity': 'both',
    'totalCurrentAssets': 'both',
    'totalCurrentLiabilities': 'both',
    'propertyPlantEquipmentNet': 'both',
    'sellingGeneralAndAdministrativeExpenses': 'up',
}

#  ---- PRICE-SCALE CONTRADICTION -- the third rule, and it is NOT an identity ---------------
#  A row whose `price` is a vanishing fraction of its OWN `bookValuePerShare` is not a
#  valuation, it is a units error.  Both quantities are per-share and both are in the
#  company's reporting currency, so every FX effect and every minor-unit convention cancels
#  and what is left is a price-to-book multiple.
#
#  READ THE `IMPOSSIBLE_RELATIONS` PREAMBLE BEFORE MOVING THIS RULE INTO THAT TABLE.  It says,
#  correctly, that every relation there is a definitional containment or the balance-sheet
#  identity, so a company cannot fail one BY BEING UNUSUAL -- and it records two statistical
#  ratios (SG&A/revenue, revenue/totalAssets) that were MEASURED AND REFUSED for exactly the
#  reason that a legitimate tail overlaps the corrupt population.  Price-to-book is a
#  statistical rule of that second kind, not an identity, so it is kept SEPARATE and carries
#  its own evidence.  Folding it into that table would quietly weaken what the table means.
#
#  0.02 IS A PROVISIONAL CONSERVATIVE FLOOR, NOT A THRESHOLD, AND THE DIFFERENCE IS THE WHOLE
#  JUSTIFICATION (review, 2026-09-01).  An earlier version of this note defended the number as
#  "one definition of contaminated" -- shared with `price_scale_audit`'s `PB_ALARM`.  That is an
#  argument about CONSISTENCY, and consistency was never the difficulty here: a REPORTING
#  threshold and a REFUSING threshold have ASYMMETRIC COSTS, so the same number is not
#  automatically right for both jobs.  Over-reach in the detector costs one line in a log.
#  Over-reach HERE invents an adverse judgement -- `calcScore.calcByTier` scores a NaN as a FAIL
#  (`calcScore.calcByTier's `Sign * val > 0` pass test`), so a wrongly-refused row does not abstain, it marks a real company down.
#  WHAT ACTUALLY SUPPORTS 0.02 is that the two errors differ in KIND, and the earlier wording
#  here -- "under-reaching costs nothing" -- was the weaker claim and simply false.
#  UNDER-REFUSING LEAVES A CONTAMINATED NAME READING AS CHEAP IN THE CEO'S LIST, which is the
#  entire defect this rule exists to remove, so it costs exactly what Q-48 costs.  OVER-REFUSING
#  invents a FAIL against a real company on evidence nobody has.  Both are real; what separates
#  them is VISIBILITY.  An under-refusal leaves the pipeline where it already was, on a name the
#  detector still reports; an over-refusal creates a NEW wrong answer that nothing downstream
#  reports at all.  That is what puts the cut at the conservative end -- and it is why the cut is
#  EXPECTED TO MOVE OUTWARD once the conjunction below is measured, rather than treated as
#  settled.  It is still shared with
#  `price_scale_audit` -- defined here, imported there -- so the reporting and the refusing sides
#  can never name different rows; that sharing is worth having, it is simply not the reason the
#  number is 0.02.  Derivation of the number itself, unchanged, from the module that set it: "a
#  1000x under-scale maps the ORDINARY price/book range [0.5, 10] onto [0.0005, 0.01], so an
#  alarm at 0.02 covers a true price/book up to 20 ... a real distressed equity bottoms out
#  around 0.05-0.10".
#
#  WHAT THE THRESHOLD DOES *NOT* HAVE, stated because every other cut in this module has one:
#  A MEASURED EMPTY BAND.  Row-level log10(price/book) on the 2026-08-29 CUR6K panel (255,090
#  computable rows) decays smoothly through the cut -- 628 rows in [0.056,0.100), 351 in
#  [0.032,0.056), then 127, 109, 107, 50, 45, 16 -- with no gap anywhere near 0.02.  So this is
#  NOT the density argument `SCALE_SPIKE_FACTOR` and the AQI floor rest on and must not be
#  described as one.
#
#  THE EVIDENCE THAT IT IS NEVERTHELESS THE RIGHT KIND OF ROW is an INDEPENDENT WITNESS: the
#  share count on the row against the source's OWN median share count.  It is REPORTED here and
#  NOT gated on -- and the reason first given for that was WRONG, so it is corrected rather than
#  quietly dropped.  It said gating on the witness would be "a second definition of
#  contaminated".  IT WOULD NOT: A CONJUNCTION IS A NARROWER DEFINITION, NOT A SECOND ONE, and
#  the witness is computable exactly where this rule runs -- `tempfund` at `the refusal hook in getData_fmp.getFundamentalsData`
#  is one ticker's whole history, so the source's own median share count is already in hand.
#  THE REAL REASON IT IS DEFERRED IS SCOPE: `marketCap/equity < 0.10 AND shares >= 5x off own
#  median` would reach the 0.02-0.10 band and roughly TRIPLE the coverage -- a change in how much
#  of the universe this rule touches, not a units-error repair -- and its false-refusal rate has
#  not been measured.  Ship the floor, widen deliberately.  SCHEDULED, NOT DECLINED.  Share-count corruption is what produces this shape when
#  the price is sound.  Share of rows sitting >= 5x off their own source's median share count,
#  by price/book band, same panel:
#      [0.000,0.005)   151 rows  31.8%       [0.020,0.030)    93 rows  24.7%
#      [0.005,0.010)   119 rows  20.2%       [0.030,0.050)   306 rows  32.0%
#      [0.010,0.020)   129 rows  20.9%       [0.050,0.100)   687 rows  22.6%
#      [0.100,0.200) 2,886 rows   9.3%       whole population 255,090 rows  3.45%
#  A 6-9x enrichment over the base rate inside the cut -- AND THE SAME ENRICHMENT PERSISTS
#  ABOVE IT.  So this rule UNDER-REACHES BY CONSTRUCTION: it refuses a SUBSET of the
#  contaminated rows, and rows between 0.02 and 0.10 carry the signature at the same rate and
#  are LEFT ALONE.  That is this module's over-reach line taken in the conservative direction;
#  it is NOT a claim that the population above the cut is clean.
#  Adjudicated by hand on the 08-29 panel, every one a vendor scale break rather than a
#  valuation: PARR (2.9M shares against $490M of equity, with `price` pinned at exactly 2.20
#  for eight consecutive quarters), BACTI-B.ST (10,000 shares against SEK 122M of equity),
#  ZEN.L (6.3M shares against 104M), ANOT.ST (9.3M against 1.10bn), 001230.KS (9.0M for one
#  quarter between two ~45M quarters), QBY0.DE / 0CHZ.L (199,326 against 24,915,897 -- one
#  company, two listings, the same break on both).
#
#  WHAT THE CONTAMINATION IS WORTH, so severity is judged from a number and not an impression.
#  Every Stage-1 criterion whose value is a function of a refused field, with its tier weight
#  (S=1.0, A=0.75, B=0.5, C=0.3, D=0.1, N=0), against a Sigma-w of 17.85 over all five scoring
#  dicts:
#      mEarningsYield             earningsYield   S  1.00      mSalesToMarketCap   N  0.00
#      mFreeCashFlowToMarketCap   marketCap       S  1.00      uGrahamNumberToPrice N 0.00
#      mBookToPrice               marketCap       B  0.50
#      dBookToPrice               marketCap       B  0.50
#      dCFOtoMarketCap            marketCap       B  0.50
#      PEG (via calcMetrics.peg_local)  price     C  0.30
#  TOTAL 3.80 of 17.85 = 21.3% OF THE STAGE-1 GATE.  Recorded here because it was first
#  reported as 2.80 / 15.7% -- an arithmetic slip that dropped the two Tier-B DIFF criteria
#  (`dBookToPrice` and `dCFOtoMarketCap`, 0.50 each) and understated the exposure by 36%.
#  `bookToPrice`, the criterion the issue register names, is the FOURTH largest of the eight.
#
#  COST on the 2026-08-29 CUR6K panel: 352 rows over 75 of 4,934 sources.  (The per-share form
#  this rule was first written in fired on 399 rows / 85 sources; see `price_scale_hits` for why
#  the balance-sheet form is narrower and better founded.)
#
#  THE MARKET-CAP SIDE IS REFUSED AND THE BALANCE SHEET IS NOT.  THREE shapes produce this one
#  signature, and it is the multiplicity -- not the absence of a decade -- that rules out a
#  corrective factor: there is no single number to multiply by.
#    * THE ATRI SHAPE, a REAL decade, and it is settled to a traded price (Q-43: bought at
#      $675.07 "after correcting FMP's 1000x scaling").  FMP serves `price` and `marketCap` at
#      1/1000 of the tape while the share count and the balance sheet stay sound.  Do not read
#      the multiplicity as "the decade shape does not exist" -- it does, and it is the case this
#      whole line of work started from.
#    * THE QBY0.DE SHAPE.  The SHARE COUNT is ~100x too small on the older rows, so `marketCap`
#      (= price x shares) is 100x too small and `bookValuePerShare` (= equity / shares) is ~100x
#      too large, while `price` and `totalStockholdersEquity` are both CORRECT across the break
#      (equity 92.34M -> 94.17M and price 4.34 -> 3.47 over the same quarter in which marketCap
#      goes 0.865M -> 86.5M and the share count goes 199,326 -> 24,915,897).
#    * THE CCM SHAPE, which is NOT a scaling defect at all: negative book equity carrying a
#      sign-DISAGREEING `bookValuePerShare` (+12,783 against equity -2.10bn).  The balance-sheet
#      form of the test excludes it; the per-share form did not.
#  WHY THE REFUSAL IS ONE-SIDED, by evidence rather than by ignorance.  `totalStockholdersEquity`
#  already carries TWO guards in this module -- `balance_sheet_identity` and the
#  isolated-scale-spike rule both name it -- and it runs continuous across every adjudicated
#  break.  `marketCap` carried NONE.  So the contradiction is read against the leg two other
#  rules already vouch for, and only the cap side, plus the quantities derived from it, abstain.
#
#  `earningsYield` RIDES WITH THEM because it is a VENDOR field carrying the same price in its
#  denominator -- verified on this panel: `earningsYield` equals `netIncomePerShare / price` to
#  within 1% on 94.9% of 264,601 rows, median ratio 1.000000 -- and it is Stage-1's Tier-S
#  (w = 1.0) cheapness criterion `mEarningsYield`.  Refusing the price while leaving the
#  vendor's price-derived yield behind would fix the smaller exposure and keep the larger one.
#
#  WHAT IS DELIBERATELY *NOT* REFUSED, so the residual is named rather than implied:
#    * `weightedAverageShsOut` -- the broken field in the QBY0.DE shape and SOUND in the ATRI
#      shape, and the contradiction does not identify it.  Refusing it would take out
#      `dSharesOutstanding` (Tier B) and every per-share vendor field on a name whose defect may
#      be entirely on the price side.
#    * `totalStockholdersEquity` -- the leg the test is taken AGAINST, guarded twice already in
#      this module, measured continuous across every adjudicated break.
#    * `netIncomePerShare`, `revenue` -- measured sound across the break on the names adjudicated
#      above; refusing them would remove a correct number.
#    * STAGE-2 IS NOT MADE CONSERVATIVE BY THIS RULE, AND THAT ASYMMETRY IS DELIBERATE.  Stage-1
#      scores a NaN as a FAIL (`calcScore.calcByTier's `Sign * val > 0` pass test`), so a refusal there costs the name.  Stage-2
#      imputes a missing metric to the COLUMN MEDIAN, so a refusal there costs it NOTHING -- it
#      is a mild reward relative to a bad reading.  That is the right treatment and not an
#      oversight: a name only reaches the Stage-2 pool by surviving Stage-1, where the refusal
#      already bit, and inside a 100-name RANKING "no opinion" is what an absent measurement
#      means.  Penalising it twice would double-count.  Stage-2 metrics that go absent on a
#      refused name: `earnYield`, `freeCashFlowYield`, `bVpRatio`, `tbVpRatio`,
#      `grahamNumberToPrice`, `priceGrowth`, Altman's `x4`, `marketCapRevQuants` (via
#      `stage2_metrics._mcap_for_quants` -> `MCAP_QUANT_MISSING = 0.0`, i.e. neutral) and --
#      the one that reaches the price side through NO price field at all --
#      `stage2_metrics.nav_per_share_growth`, whose only contaminated input is
#      `bookValuePerShare`.  It is an ENDPOINT PAIR (`bvps.iloc[0]` against `bvps.iloc[-1]`), so
#      ONE refused row at either edge of its window kills the whole metric for that name.
#    * `grahamNumber` -- built from the RAW `bookValuePerShare` at `getData_fmp.stamp_frequency_and_graham`, which
#      runs BEFORE the hook at `:178`, so it is NOT refused.  Harmless today only because both of
#      its consumers divide by `price`, which is.  NAMED AS AN UNDEFENDED INVARIANT: a future
#      consumer of `grahamNumber` that does not divide by price would read a contaminated number
#      with nothing to stop it.
#
#  THE DETECTOR CANNOT SEE WHAT THIS RULE REMOVES, and that is handled rather than noted: check A
#  reads `price` and `bookValuePerShare`, this rule refuses BOTH, so it finds nothing on those rows and would print
#  a CLEAN REPORT over a defect it used to name -- "a detector blind to its own motivating case
#  is worse than none", in that module's own words.  `price_scale_audit.run_audit` therefore
#  reads the `SANITY_REFUSED_COLUMN` stamp and reports refused-upstream sources by name, so
#  "found nothing" and "already refused" can never print as the same line.
#  ---- THE WIDENING (Q-75), AND THE FORM IT COULD *NOT* TAKE -----------------------------
#  THE CEO RULED: ship the conjunction -- `marketCap/equity < 0.10` AND a share count >= 5x off
#  the source's own median -- on the argument that TWO conditions are NARROWER PER ROW than one,
#  so false refusals should fall even as coverage rises.  The first half of that is true.  THE
#  SECOND HALF IS FALSE, AND IT IS FALSE IN THE DIRECTION THAT MATTERS: a conjunction cannot be
#  a superset of one of its own conjuncts, so `pb < 0.10 AND witness` does not WIDEN `pb < 0.02`
#  -- it REPLACES it with something narrower on the rows they share.
#  MEASURED, five saved panels, rows refused:
#      panel                 pb<0.02   CONJUNCTION   UNION (shipped)
#      resdic_2026-07-17        265         160            354
#      CUR3K_2026-08-11          59          48             94
#      CUR3K_2026-08-07          67          53            101
#      NA1_EU1_2026-01-08       599         318            713
#      NA1_EU1_2025-12-09       636         342            779
#  The conjunction alone LOSES 46-437 rows per panel, and the rows it loses are THIS RULE'S OWN
#  HEADLINE CASES.  Hand-checked on `resdic_2026-07-17`:
#    * QBY0.DE -- 22 of its 24 rows sit at pb 0.006-0.013 with a share count of ~199,326.  The
#      CORRUPTION IS THE MAJORITY OF THE HISTORY, so 199,326 *is* the source's own median: the
#      witness ratio is 1.000 on all 22 contaminated rows and 125.0 on the TWO SOUND ones
#      (2025-10 and 2026-01, shares 24,915,897).  The witness does not merely miss here, it
#      points at the wrong rows.  Under the conjunction QBY0.DE is refused on ZERO rows.
#      *** THOSE FIGURES ARE FROM `resdic_2026-07-17` AND THE PANEL WAS NOT NAMED (Q-76).  On
#      the 2026-08-29 CUR6K panel the same source carries 28 rows: 25 at pb 0.0055-0.0134 with
#      shares ~171,520-225,493, three SOUND rows at 24,915,897 (witness 125.0), and the witness
#      on the contaminated block reads exactly 1.000 on 7 rows and 1.00-1.16 on the other 18
#      because the vendor's own count wobbles slightly.  The conclusion is UNCHANGED -- the
#      conjunction still refuses zero rows, since all three witnessed rows sit at pb 0.91-0.94
#      -- but the counts are panel-specific and must be quoted with their panel. ***
#    * 0CHZ.L -- the SAME company's other listing carries the SOUND share count (24,915,897)
#      throughout and the SAME low `marketCap`, so pb is 0.006-0.013 on 22 rows with a witness
#      ratio of 1.000 everywhere.  This is the ATRI shape: the price side is broken, the share
#      count is not, and there is no share-count evidence to find.  Under the conjunction, ZERO.
#      (CORRECTION, because the note beside `PRICE_SCALE_REFUSE` has this wrong: QBY0.DE and
#      0CHZ.L are NOT "the same break on both".  They differ in EXACTLY the share count --
#      199,326 against 24,915,897, a factor of 125 -- while carrying IDENTICAL `marketCap` and
#      `totalStockholdersEquity` on every matching date.  So the cap side is contaminated on
#      BOTH listings and the share count on only one, which is why `marketCap = price x shares`
#      cannot be the whole mechanism on that pair.)
#    * CMCM -- share count flat at 574k-620k (witness ratio <= 1.11 on every row), equity
#      $1.5-3.8bn, marketCap $8-44M, pb 0.0024-0.016 on all 23 rows.  Conjunction: ZERO rows.
#  Two shipped fixtures pin exactly this: `test_the_ATRI_shape_is_refused...` and
#  `test_the_QBY0_shape_refuses_only_the_contaminated_ROWS...`.  The conjunction fails both.
#
#  SO THE SHIPPED FORM IS THE UNION, AND IT IS ONE RULE WITH TWO LEVELS -- NOT TWO DEFINITIONS
#  OF CONTAMINATED, AND NOT ONE NUMBER EITHER.  Said plainly, because the brief asked for one
#  definition and this is what one definition actually costs here:
#      refuse iff  pb < PRICE_SCALE_PB_ALARM                       (the unconditional floor)
#              or (pb < PRICE_SCALE_PB_WIDE and the witness fires) (the witnessed band)
#  The DEFINITION of contaminated is unchanged and singular -- "the market-cap side contradicts
#  this company's own balance sheet".  What the witness buys is a WEAKER price/book requirement,
#  because it supplies independent evidence for the same conclusion.  There is no way to widen
#  only-where-a-witness-fires with a single number, and pretending otherwise would be the
#  drifting-constant defect this module keeps recording.  Both numbers are exported and both are
#  pinned to `price_scale_audit` by `test_there_is_exactly_one_definition_of_contaminated`, so
#  the reporting side and the refusing side still cannot name different rows.
#
#  THE WITNESS IS THE SOURCE'S OWN MEDIAN SHARE COUNT, computed from `weightedAverageShsOut`
#  which is ALREADY ON THE FRAME -- no fetch, no new vendor field.  `PRICE_SCALE_WITNESS_MIN_ROWS`
#  exists because a median over one or two rows cannot separate the outlier from the level: with
#  two rows and a 100x break the median is the midpoint and BOTH rows land 10x off it, so the
#  rule would refuse the sound one too.  Measured cost of the minimum: 0 rows on all five panels
#  (every source there carries 16-24 rows), so it guards a shape the panels happen not to hold.
#
#  IT INTRODUCES NO NEW READ/REFUSE COUPLING, which is the one thing that could have made it
#  unsafe.  `weightedAverageShsOut` is refused by NO producer in this module -- not in
#  `PRICE_SCALE_REFUSE`, not in `SCALE_SPIKE_FIELDS`, named in no relation's refuse tuple -- so
#  the witness cannot read a cell this same pass has already rejected.
#  `test_the_witness_field_is_refused_by_NO_producer` pins that, because it is one edit away
#  from being false.
#
#  MEASURED FALSE-REFUSAL RATE OF THE WIDENED BAND -- 35 newly-refused rows over 19 sources on
#  CUR3K_2026-08-11, EVERY ONE ADJUDICATED BY HAND against the source's own share, price, equity
#  and book-value series:
#      24 rows / 14 sources  GENUINE VENDOR BREAK
#         WDH        2 rows, and the single best case for widening: shares 361.9M -> 36.1M
#                    (exactly 10x) on the NEWEST TWO ROWS with `price` flat at 13.45 -> 13.29 and
#                    equity flat at 5.1bn.  pb is 0.093 and 0.079, so THE CURRENT RULE MISSES IT
#                    ENTIRELY, and the spike rule is structurally blind on a newest row.  A real
#                    ~$400M company whose current-period market cap is 10x too low, feeding
#                    21.3% of the Stage-1 gate, with no existing guard able to see it.
#         MTVA       6 rows, share count 6,183-10,099 against an own-median of 460,674 with
#                    `price` pinned at exactly 27.83 for 21 consecutive quarters.  THREE of its
#                    rows were already refused at pb<0.02; the widening picks up six contiguous
#                    siblings of the same break, which is the shape the floor half-caught.
#         AGMR.TO    3 rows, 186M -> 22.9M shares with `price` unchanged at ~0.05.
#         025560.KS  2 rows, isolated 5-6x dips against 16.8-22.4M, `price` continuous.
#         CHLL.L     2 rows, the alternating 38,057 / 69,085 shape (cf. NRP.AS above).
#         058650.KS  1 row, 432,000 shares for one quarter against 3.896M in all 23 others.
#         003380.KQ  1 row, 16.9M against 97.3M, `price` continuous 7,340 -> 10,630 -> 13,550.
#         DLCG.TO    1 row, 784,240 between 52.8M and 78.3M, `price` continuous.
#         PYC.L      1 row, 2.0M between 135M and 276M, `price` continuous.
#         0QAU.L / VMX.PA / VK.PA  1 row each -- one company, three listings, the same isolated
#                    8x share-count break on 2025-10.
#         BLNE       1 row; this name's vendor share count is chaotic throughout (211,600 ->
#                    1.86M -> 9.8M -> 193,018 -> 27.9M) and no row of it is usable.
#         LAT.PA     1 row, genuinely broken (mcap 8.2M against 100.9M of equity, for a real
#                    aerospace supplier) but flagged for the WRONG REASON -- see ramp mechanism
#                    1 below.  Counted sound in OUTCOME, not in EVIDENCE.
#       4 rows /  2 sources  FALSE REFUSAL, both by one mechanism: ALDBT.PA 3, URU.L 1.
#       7 rows /  3 sources  UNRESOLVED, named rather than counted as wins:
#         XNET       5 rows.  Shares fall 63.5M -> 12.5M, a factor of 5.06 -- the witness fires
#                    by 1.2% -- and stay there while `price` roughly triples.  That is the
#                    signature of a REAL 1-for-5 ADS-ratio change, not a break, and a
#                    simultaneous equity restatement (318M -> 1.05bn) muddies it further.
#         VIVK 1, VEEE 1 -- both on the ramp mechanism, and on both the FLAGGED row is
#                    plausibly the CORRECT one rather than the broken one.
#  So 24 sound / 4 false / 7 unresolved: a false-refusal rate of 11.4% on the rows I can call,
#  and 31.4% if every unresolved row is counted against it.  For comparison, the balance-sheet
#  restatement's own 14 newly-refused rows adjudicated 10 unambiguous / 1 earned / 1
#  misattributed / 3 unresolved -- so the widened band sits in the same range and slightly
#  worse.  THIS IS NOT A CLEAN CHANGE AND MUST NOT BE REPORTED AS ONE.
#
#  THE TWO MECHANISMS THAT PRODUCE THE FALSE REFUSALS, because a rate with no mechanism cannot
#  be improved:
#    1. MONOTONE DILUTION RAMPS -- the dominant one; 5 of the 6 non-genuine sources.  A source
#       whose share count grows more than 5x ACROSS ITS WHOLE HISTORY has BOTH ENDS >= 5x off
#       its own median with NO row anomalous: ALDBT.PA ramps 1,440 -> 5.02M (3,500x), URU.L
#       138,000 -> 59.1M (430x), LAT.PA 1.15M -> 12.5bn, VEEE and VIVK ~22x.  The witness is
#       measuring the ramp, not a break.  URU.L is the clearest demonstration that the 5x cut
#       then slices ARBITRARILY: six adjacent early rows all sit at pb 0.02-0.05 with witness
#       ratios 2.4-5.6, and exactly the one row whose ratio crosses 5.0 is refused while five
#       indistinguishable siblings are not.
#    2. LEGITIMATE >= 5:1 REVERSE SPLITS AND ADS-RATIO CHANGES -- XNET, at 5.06x.  Any real
#       consolidation of 5:1 or more puts one half of a history >= 5x off its own median.
#
#  A NEIGHBOUR-RELATIVE RAMP GUARD WAS BUILT, MEASURED AND REJECTED; the numbers are recorded so
#  nobody spends a day rediscovering it.  The candidate: additionally require the row to be
#  FURTHER off its source's own median than BOTH of its date-adjacent rows are -- true for an
#  isolated break, false on a ramp where every row is a similar distance out.  MEASURED on
#  CUR3K_2026-08-11 it took the 35 new rows to 17, and the split is fatal:
#      adjudicated GENUINE     24 -> 13        adjudicated FALSE  4 -> 2
#      adjudicated UNRESOLVED   7 ->  2
#  It kills WDH's 2025-10 row, five of MTVA's six and two of AGMR.TO's three, while KEEPING half
#  the false refusals.  THE REASON IS STRUCTURAL, not a tuning miss: THE CORRUPTION USUALLY
#  ARRIVES AS A CONTIGUOUS BLOCK OF ROWS, so each broken row's neighbour is broken too and
#  nothing "stands out".  That is the same fact that makes the spike rule blind on endpoints,
#  restated one field along.  NOT SHIPPED.
#  WHAT WOULD PROBABLY WORK AND IS *NOT* MEASURED, so it is a lead and not a plan: a share-count
#  break moves `marketCap` while leaving `price` CONTINUOUS (WDH: shares /10, price 13.45 ->
#  13.29), a real reverse split multiplies `price` by the split factor and leaves `marketCap`
#  continuous, and a dilution ramp moves both gradually.  A price-vs-shares consistency witness
#  would separate all three where the median witness cannot.  Do not ship it on this paragraph.
#
#  WHAT THE WIDENING STILL MISSES, because it under-reaches in named directions:
#    * THE MAJORITY-CORRUPT SOURCE.  QBY0.DE's 22 contaminated rows are held ONLY by the pb<0.02
#      floor and carry a witness ratio of 1.000 on every one.  The median cannot see a defect
#      that IS the median, so raising the floor would lose them to nothing.
#    * THE SOUND-SHARE-COUNT SHAPE (ATRI, 0CHZ.L, CMCM).  No share-count evidence exists, so the
#      witnessed band cannot reach these at all -- only the floor can.
#    * THE 0.10-0.20 BAND, which still carries the witness at 7.5-12.4% against a whole-panel
#      base rate of 1.1-1.8% (measured, five panels).  A 5-8x enrichment left deliberately
#      untouched: a real equity CAN trade at 15% of book, and an over-refusal here invents a
#      Stage-1 FAIL that nothing downstream reports.
#    * The widening touches NO source in the saved panel's own deployed top-100 (checked against
#      `resdic_2026-07-17`'s `postRank`; the current rule touches none either), so it does not
#      move the CEO's list on that panel and did not need a rescore to ship.  That is a fact
#      about THAT PANEL, not a property of the rule.
#  WHAT THE WIDENING DOES DOWNSTREAM, measured because it lands on the number the CEO's list is
#  banded by.  `carveOut.marketcap_usd_by_source` takes the latest NON-NaN market cap, so
#  refusing a source's NEWEST one does not make it unknown -- it silently becomes an earlier
#  quarter's, and `carveOut.marketcap_fallback_report` exists to record exactly that.  The
#  widening gives that report MORE ROWS: sources with a refused newest market cap go 33 -> 40 on
#  resdic_2026-07-17 and 7 -> 10 on CUR3K_2026-08-11.  Every added case, with where `last()` then
#  lands:
#      WDH      402.0M -> 4.870bn (2 quarters back)   0QAU.L  2.540M -> 21.98M (1)
#      XNET      70.0M ->  54.97M (4)                 MPL.L   1.069M -> 6.912M (3)
#      NXTT      18.3M ->  61.28M (2)                 KTTA/KTTAW 5.216M -> 9.070M (1)
#      ALDBT.PA 169.2k ->  1.857M (2)
#  WDH is the case that matters and the fallback is RIGHT: 4.87bn is the pre-break market cap, so
#  the name moves out of a micro band it never belonged in.  ALDBT.PA is one of the two
#  adjudicated FALSE refusals and its fallback moves a nano-cap 11x, from 169k to 1.86M -- still
#  a nano-cap, so it reaches no band the CEO reads, but it is the shape an over-refusal takes
#  downstream and is named rather than netted off against WDH.
#  NOTE FOR WHOEVER OWNS `carveOut`: that function's docstring records "seven sources have a
#  refused newest market cap" from the 2026-08-29 CUR6K panel.  That figure is now LOW by about
#  40% and needs re-measuring on the next panel; it was not edited here because this change does
#  not own that file.
PRICE_SCALE_PB_ALARM = 0.02

#  ---- THE WITNESSED BAND IS **ARMED**, AND THIS BLOCK IS WHAT IT COSTS (Q-76) --------------
#  *** CEO RULING, 2026-09-07: ARM IT AND ACCEPT THE FALSE REFUSALS.  He was shown the AIG case
#  in full -- both limbs satisfied by SOUND facts, the 1:20 reverse split, the Treasury
#  conversion twelve quarters later, the flat share count, the 21 band-only sources with over
#  $1bn of book equity, the 28 whose witness never exceeds 10x, and that the temporal-shape
#  alternative loses WDH -- and CHOSE COVERAGE OVER THE FALSE-REFUSAL COST, knowing what it
#  costs.  This is an ACCEPTED RISK with a name and a date on it, not a clean rule. ***
#
#  THE PROVENANCE, BECAUSE THE ARGUMENT AGAINST ARMING IS THE MOST USEFUL THING IN THIS FILE.
#  Everything below was measured while the band was DISARMED (2026-09-07, same day) on the
#  ground that it refuses a real company; the disarm was surfaced to the CEO rather than shipped
#  past his Q-75 ratification, and he overruled it ON THE MERITS.  NOTHING BELOW IS SOFTENED TO
#  SUIT THE ARMED STATE.  A reader of this rule must be able to find its strongest
#  counter-example without hunting, so the counter-example stays first and stays whole.
#  RE-DISARMING IS ONE LINE (`PRICE_SCALE_WITNESS_BAND_ARMED = False`) and the cost of doing it
#  is recorded at the end of this block.
#  THE BAND HAD NEVER RUN WHEN THIS WAS MEASURED, AND THAT IS CHECKED RATHER THAN ASSERTED --
#  which is why every containment and adjudication claim ABOVE this block was made on the FLOOR
#  rule and must not be read as evidence about the band.  The union shipped at
#  `24ff8f4` -- "Widen the vendor-units refusal to a union, because the ruled conjunction refused
#  nothing", committed 2026-09-03 18:17:37 -- while the last fetch's own artifacts are stamped
#  2026-09-01 16:40 (`InputSanityRefusals_2026-09-01.csv`) and 16:43 (the `Boresults_dic`
#  pickle).  That report is therefore FLOOR-ONLY -- 839 refused
#  rows / 109 sources, 3,356 cells, and EVERY ONE has `ratio < 0.02` (max 0.019946, measured).
#  THE FIRST FETCH AFTER THIS RULING IS THEREFORE THE BAND'S FIRST LIVE RUN.  Expect the refusal
#  report to roughly DOUBLE in sources and to carry `wide-band + witness` rows for the first
#  time (Q-74's level token exists to make that visible in the artifact rather than inferred).
#
#  WHAT IT DOES WHEN IT RUNS, measured offline on the 2026-08-29 CUR6K panel (268,248 rows /
#  4,934 sources) and the 2026-08-11 CUR3K panel (61,255 / 2,624):
#      panel        floor rows/src    UNION rows/src    band-ONLY rows/src
#      08-29 CUR6K     352 /  75         612 / 150          260 /  90
#      08-11 CUR3K      59 /  21          94 /  36           35 /  19
#  So the band DOUBLES the number of sources the rule touches, on a population of which SIX
#  names have ever been adjudicated by hand.
#  HOW MUCH OF THAT POPULATION COULD BE AIG-SHAPED IS THE OPEN QUESTION, AND IT IS SIZED RATHER
#  THAN GUESSED.  Of the 90 band-only sources on 08-29: 21 have a median `totalStockholdersEquity`
#  above $1bn (so they are not micro-caps where a vendor break is the prior), and 28 have a
#  MAXIMUM witness ratio below 10x -- the range in which a reverse split or an issuance is a
#  perfectly ordinary explanation (AIG 6.4x, XNET 5.1-7.1x, WDH 10.1x, AGMR.TO 11.9x).  88 of the
#  260 rows sit below 10x.  NO RATE IS CLAIMED from that: it bounds where the AIG shape can hide,
#  not how often it does.  Adjudicating a sample of the 28 is the measurement that would settle
#  whether the band can be rescued, and it has not been done.
#
#  *** AND IT REFUSES `AIG`, WHERE BOTH LIMBS ARE SATISFIED BY SOUND FACTS.  THIS IS THE RULE'S
#  KNOWN, MEASURED, CEO-ACCEPTED FALSE REFUSAL -- the single strongest argument against the
#  configuration that ships, kept first and kept whole for that reason.  Nine rows, 2008-10 ->
#  2010-10 (08-29 panel): marketCap
#  $2.39-6.96bn against equity $45.8-85.3bn, so pb 0.048-0.082 -- inside the band, outside the
#  floor -- with a witness ratio of 6.35-6.50.  BOTH numbers are RIGHT:
#    * the ~1.35e8 share count is FMP's split-adjusted count for the period, and it is correct
#      (AIG did a 1:20 reverse split in June 2009).  The 6.4x gap to the source's own median of
#      8.67e8 is created by the JANUARY 2011 Treasury conversion, which took the count to
#      1.56e9 in one quarter -- a genuine corporate action, twelve quarters after the rows the
#      band refuses.  Verified on the panel: shares are ~1.26-1.37e8 across ALL of 2006-2010
#      (max/min 1.023 across the nine refused rows) and 1.5577e9 at 2011-01 -- a 11.4x jump in
#      ONE quarter.  AND THE SERIES IS CONSISTENTLY SPLIT-ADJUSTED ABOUT THE 1-FOR-20, which is
#      the evidence that settles it: 2006-07 shares x 20 = 2.607e9, AIG's real pre-split count,
#      and 2006-07 price / 20 = \$58.64, its real 2006 price -- while 2009-07 onward needs no
#      multiplier because it is already post-split.
#      *** DO NOT re-add "and `marketCap = price x shares` reconciles" as support.  `price` IS
#      `marketCap / weightedAverageShsOut` (`getData_fmp.stamp_price`), so that ratio is 1.0 BY
#      CONSTRUCTION -- error exactly 0.0 on all 80 rows -- and quoting it proves nothing.  It is
#      the same tautology `price_scale_hits`' own docstring deletes 200 lines above, and it was
#      in the first version of this block. ***
#    * a post-bailout common trading at 5-8% of book is a REAL valuation, not a units error.
#  THE CONJUNCTION OF TWO TRUE FACTS CONCLUDES CORRUPTION.  That is not a threshold that needs
#  moving; it is an instrument that does not measure what it claims to.
#  `test_price_scale_refusal.test_AIG_is_a_KNOWN_FALSE_REFUSAL_...` asserts the nine rows ARE
#  refused and asserts the EVIDENCE that they should not be, so the accepted cost stays visible
#  in the suite instead of decaying into a passing test nobody reads.
#
#  IT IS THE OBJECTIVE'S OWN FAILURE MODE, AND THE CEO OVERRULED THAT ARGUMENT KNOWINGLY.  A
#  refused row scores as a FAIL on 21.3% of the Stage-1 gate, so the band can EXCLUDE a real
#  deep-discount-to-book name after a corporate action -- which is exactly the shape this filter
#  exists to find.  A missed break leaves the pipeline where it already was; this invents a wrong
#  answer nothing downstream reports.  That asymmetry is REAL and is not withdrawn; the ruling is
#  that the coverage below is worth paying it for.  WHAT WOULD REOPEN IT: an AIG-shaped name
#  appearing in a band the CEO actually reads (general top-20, or a market-cap band's top-5).
#  The check is cheap -- the level token in `InputSanityRefusals_<date>.csv` names every
#  `wide-band + witness` row, so cross it against the run's own `postRank` after the first live
#  fetch.
#
#  THE BAND IS ALSO RAGGED, INDEPENDENTLY OF AIG -- it is a pb-driven slice through a
#  share-count-driven population.  Measured on 08-29, rows with a witness at >= 5x and how many
#  of them the band cannot reach because pb >= 0.10:
#      ENH.OL   15 rows witnessed, 13 of them pb >= 0.10  ->  2 refused; NINE of those rows
#               carry the SAME ~790x break (2015-04 -> 2017-04) and only 2 of the 9 are reached
#      SEA1.OL  20 rows witnessed, 20 of them pb >= 0.10  ->  0 refused by the band
#      AGMR.TO   5 rows witnessed,  5 of them pb >= 0.10  ->  0 refused by the band
#      AIG      18 rows witnessed,  9 of them pb >= 0.10  ->  9 refused
#  ENH.OL is IN the source pool and its 2015-2017 share count of 35,133-41,582 against a median
#  of 32,632,937 (~790x) is unambiguously corrupt.  The band refuses two of those nine rows and
#  leaves seven, which then carry price up to 563.68 and bookValuePerShare up to 918.74 into the
#  panel and the pool median.  Refusing 2 of 9 rows of ONE uniform break, chosen by a quantity
#  that is not the evidence, is arbitrary in the same way URU.L's ratio-crossing is (see the ramp
#  note above) -- now measured across the population.
#  *** ITS RANK WAS REPORTED AS 32 AND THAT DOES NOT REPRODUCE.  Measured on the 08-29 and the
#  09-01 CUR6K panels, ENH.OL is `postRank` rank 93 OF 97 (AggScore -0.4732), rank 96 of 100
#  pre-dedup, and identical on both panels.  Rank 7 exists only in `postScoreMetric`, which is
#  the UNSORTED Stage-2 metric frame -- a row position, not a rank.  The correction matters to
#  the argument: ENH.OL is in the 100-name pool the CEO's list is drawn FROM, four names above
#  the cut, and NOT near the top-20 he reads.  The raggedness is still a defect; "on a name near
#  the pick" overstates it. ***
#
#  TEMPORAL SHAPE WAS THE PROPOSED DISCRIMINATOR.  IT WAS BUILT, MEASURED AND DOES NOT SEPARATE
#  THEM; the numbers are recorded so nobody re-derives it.  The candidate: require the share
#  count's departure from its own median to be an EPISODE (it departs AND returns) rather than a
#  STEP that runs to an end of the series -- a vendor break is transient, a split or an issuance
#  is permanent.  Applied to the band-only population:
#      band-only rows       260 -> 121 (08-29)      35 -> 12 (08-11)
#      AIG          9 -> 0   SAVED, as intended
#      ALDBT.PA     3 -> 0   SAVED (one of the two adjudicated FALSE refusals)
#      URU.L        7 -> 0   SAVED (the other one)
#      XNET         6 -> 0   SAVED (the unresolved real 1-for-5 ADS-ratio change)
#      WDH          2 -> 0   *** LOST -- the strongest genuine case for widening ***
#      ENH.OL       2 -> 0   *** LOST -- a genuine ~790x break on a source-pool name ***
#      MTVA         8 -> 7 on 08-29 but 6 -> 0 on 08-11  *** PANEL-UNSTABLE ***
#  TWO FATAL PROBLEMS, either alone sufficient.  (1) A genuine break that arrives on the NEWEST
#  rows is a step, so it is structurally indistinguishable from a corporate action -- the same
#  endpoint blindness the spike rule has, one field along.  (2) Whether a run is "bounded on
#  both sides" depends on where the panel's newest row happens to fall, so the verdict for MTVA
#  FLIPS between two panels 18 days apart.  A refusal rule whose answer changes with the fetch
#  date is not a rule.  NOT SHIPPED.
#
#  THE NEXT CANDIDATE, AND ITS PROBLEM STATED UP FRONT.  The evidence in every genuine case is
#  the SHARE COUNT, not price/book, so the instrument should be a share-count-scale rule that
#  refuses the leg the evidence indicts -- `weightedAverageShsOut` and the per-share quantities
#  derived from it -- with a magnitude cut, and no pb term at all.  Adjudicated witness ratios
#  separate by an order of magnitude: corporate actions sit at 5-12x (AIG 6.4, XNET 5.1-7.1,
#  WDH 10.1, AGMR.TO 11.9) while vendor breaks sit at 75-930x (URU.L 76, ALDBT.PA 109, QBY0.DE
#  125, MTVA 74-223, ENH.OL 790).  BUT THE DENSITY GIVES IT NO EMPTY BAND, which is the one
#  thing `SCALE_SPIKE_FACTOR` and the AQI floor both rest on.  Witness-ratio distribution,
#  08-29 CUR6K, 265,206 computable rows:
#      [1,1.5) 221,583   [5,7.5) 2,681   [20,30)  915   [100,150) 289   [500,1e3)   164
#      [1.5,2)  16,561   [7.5,10) 1,432  [30,50)  722   [150,200) 135   [1e3,1e4)   209
#      [2,3)    10,798   [10,15)  1,556  [50,75)  444   [200,300) 247   [1e4,+)      13
#      [3,5)     6,157   [15,20)    943  [75,100) 206   [300,500) 151
#  A smooth decay with no gap anywhere: 289 rows sit in [100,150) and 164 in [500,1000).  So the
#  cut would have to be justified by ADJUDICATING A SAMPLE, not by a density argument, and it
#  would additionally have to answer the ALMDG.PA wrong-leg question (which leg to blank when
#  the contradiction does not identify it).  RECORDED AS A LEAD, NOT A PLAN.  Do not ship it on
#  this paragraph.
#
#  *** THE SIZING BELOW IS ON PRUNED PANELS AND IS THEREFORE A FLOOR, NOT A PREDICTION.  Every
#  count in this block is measured on a SAVED `cdx_df`, i.e. after `data_quality`'s prefix
#  removal.  The same floor rule that gives 352 rows / 75 sources on the pruned 08-29 panel
#  produced 839 rows / 109 sources AT FETCH TIME on 09-01 -- a ratio of about 2.4x in rows and
#  1.5x in sources.  So the band's first live armed run should be expected to refuse materially
#  MORE than the 260 rows / 90 sources quoted above.  The live figure is UNMEASURED and cannot
#  be measured from a saved panel; read 260 as "at least". ***
#
#  WHAT ARMING BUYS, WHICH IS WHAT THE RULING IS PAYING FOR.  The floor alone does not reach WDH
#  at all (pb 0.079-0.093, ~4x the floor) -- a real ~$400M company whose current-period market
#  cap is 10x too low, on its NEWEST rows, where no other guard in this module can see it -- and
#  reaches only 3 of MTVA's 9 broken rows on 08-11 (5 of 13 on 08-29).  Those are the real breaks
#  the floor leaves in the data, and the band takes them out.
#
#  WHAT RE-DISARMING WOULD COST, so the next ruling is informed too: the floor's own coverage is
#  352 rows / 75 sources on 08-29 and 59 / 21 on 08-11, so flipping the flag back gives up 260
#  rows / 90 sources on 08-29 and 35 / 19 on 08-11 -- including WDH entirely and 6 of MTVA's 9.
#
#  THE FLAG IS KEPT RATHER THAN THE ARMED STATE HARD-CODED, deliberately: the decision has been
#  taken twice in one day in opposite directions on the same evidence, so it is a DIAL with a
#  documented cost on each setting, not a fact about the world.  Both settings are exercised by
#  the suite -- every band test reads `PRICE_SCALE_PB_WIDE_PROPOSED` explicitly for the mechanism
#  and `PRICE_SCALE_PB_WIDE` for what ships, so flipping this line cannot leave a test asserting
#  a configuration that is no longer live.
#  HISTORY, one line each so the audit trail survives a re-read:
#      2026-09-01  CEO ruling Q-75: ship the CONJUNCTION (`pb < 0.10 AND witness`).
#      2026-09-03  Union shipped instead (`24ff8f4`), because the conjunction refuses ZERO rows
#                  on QBY0.DE / 0CHZ.L / CMCM -- the floor's own headline cases.
#      2026-09-07  DISARMED on the AIG measurement below, and surfaced rather than shipped past.
#      2026-09-07  CEO: RE-ARM, accepting the false refusals with the AIG case in hand.
PRICE_SCALE_WITNESS_BAND_ARMED = True
#  The widened band's upper edge AS PROPOSED (Q-75).  Kept with its evidence rather than
#  deleted, because the coverage argument for it is real -- what failed is the instrument, not
#  the aspiration.
PRICE_SCALE_PB_WIDE_PROPOSED = 0.10
#  THE EDGE THE REFUSAL ACTUALLY USES -- the PROPOSED edge while the band is armed, and the floor
#  when it is not.  Derived from the flag rather than typed, so `price_scale_audit` -- which
#  IMPORTS this name -- reports exactly the population the refusal acts on at either setting,
#  with no edit of its own.  Two numbers that must agree but are set in two places is this
#  repo's most-logged defect; one name, read by both sides, is the whole guard.
PRICE_SCALE_PB_WIDE = (PRICE_SCALE_PB_WIDE_PROPOSED if PRICE_SCALE_WITNESS_BAND_ARMED
                       else PRICE_SCALE_PB_ALARM)
#  THE RELATION LABEL SAYS WHAT THE RULE COMPUTES, AND UNTIL 2026-09-07 IT DID NOT (Q-76).
#  `price_scale_hits` tests `marketCap / totalStockholdersEquity`; the label said
#  `price_vs_bookValuePerShare`, which is the PER-SHARE form the restatement deliberately moved
#  AWAY from (see that function's docstring: `bookValuePerShare` is a raw vendor field and is
#  sign-wrong on CCM, which is why the balance-sheet form is the correct one).  So all 3,356
#  price-scale cells in `InputSanityRefusals_2026-09-01.csv` carry a `ratio` computed one way
#  and a `relation` naming the other -- FALSE INFORMATION ON A SHIPPED ARTIFACT that a reader
#  cannot detect from the file.
PRICE_SCALE_RELATION = 'price_scale:marketCap_vs_totalStockholdersEquity'
#  The string the label carried from the rule's first version until 2026-09-07.  Recorded, not
#  deleted: it is the only key by which the 2026-09-01 refusal CSV (and any earlier one) can be
#  filtered, and an audit of those files has to match on it.
PRICE_SCALE_RELATION_LEGACY = 'price_scale:price_vs_bookValuePerShare'
PRICE_SCALE_REFUSE = ('price', 'marketCap', 'bookValuePerShare', 'earningsYield')

#  ---- WHICH LEVEL FIRED, AND WHETHER A WITNESS CORROBORATED IT (Q-74) --------------------
#  THE CASE.  SEA1.OL is refused by the FLOOR alone; its share count sits AT the source's own
#  median (witness ratio 1.000), so there is no independent evidence either way, and a shipping
#  name at 1.1M of market cap against 86M of book equity is as plausibly a genuine
#  deep-distress reading as a vendor break.  The CEO ratified the floor as UNCONDITIONAL, so
#  the rule does not change.  What changes is that the refusal now SAYS SO: an unresolvable
#  adjudication becomes a DISCLOSED one.
#
#  IT CANNOT BE RECONSTRUCTED AFTERWARDS, WHICH IS WHY IT IS RECORDED AT THE MOMENT OF REFUSAL.
#  Measured on the shipped 2026-09-01 artifact: of its 839 refused rows, only 353 still exist
#  in the saved panel -- `data_quality`'s prefix removal deleted the rest, 17 sources entirely.
#  So 486 of 839 (58%) refusals can NEVER have their witness evaluated from the panel.  A
#  disclosure that has to be reconstructed is a disclosure that does not exist for the majority
#  of cases.
#
#  MEASURED COMPOSITION of that artifact, on the 353 rows still reachable:
#      floor-only, the witness did NOT corroborate   252 rows
#      floor + witness                                97 rows
#      floor-only, the witness is NOT COMPUTABLE       4 rows
#      (and 486 rows whose row is gone from the panel, so unassessable post hoc)
#  SEA1.OL is refused on 46 rows on the 08-29 basis, ALL floor-only, with witness ratios
#  1.000-3.116 -- never corroborated on any of them.  The register names three of its rows
#  (2020-04, 2020-10, 2021-01); they are three of a 40-row block of the same kind.
#
#  FOUR TOKENS, NOT THREE, AND THE FOURTH IS THE HOUSE RULE ABOUT UNOBSERVED-vs-ZERO.  "The
#  witness looked and did not corroborate" and "the witness could not look" are different facts
#  about a refusal -- the second is what an absent or non-positive share count produces (2,710
#  NaN + 332 non-positive of 268,248 rows on 08-29) -- and collapsing them into "no witness"
#  would report an unmeasured case as a measured one.
PRICE_SCALE_LEVEL_FLOOR_NO_WITNESS = 'floor-only, no witness'
PRICE_SCALE_LEVEL_FLOOR_WITNESS_UNKNOWN = 'floor-only, witness not computable'
PRICE_SCALE_LEVEL_FLOOR_WITNESS = 'floor + witness'
PRICE_SCALE_LEVEL_WIDE_WITNESS = 'wide-band + witness'
PRICE_SCALE_LEVELS = (PRICE_SCALE_LEVEL_FLOOR_NO_WITNESS,
                      PRICE_SCALE_LEVEL_FLOOR_WITNESS_UNKNOWN,
                      PRICE_SCALE_LEVEL_FLOOR_WITNESS,
                      PRICE_SCALE_LEVEL_WIDE_WITNESS)
#  THE LEVEL GETS ITS OWN STAMP COLUMN AND IS **NOT** FOLDED INTO `SANITY_REFUSED_COLUMN`.
#  That column is a pipe-joined list of FIELD NAMES and five separate consumers parse it as
#  one -- `refused_fields_mask`, `carveOut.marketcap_usd_by_source`, `data_quality`'s
#  per-row restore intersection, `postBo`'s P/E refusal watch and `getData_gen`'s ingest
#  passthrough.  Putting a level token in it would make every one of them read a level as a
#  field name.  So the disclosure is additive, in its own column, and the field list keeps its
#  single meaning.
SANITY_REFUSAL_LEVEL_COLUMN = 'sanityRefusalLevel'
#  The witness: this field, against the SOURCE'S OWN median of it.  Refused by no producer.
PRICE_SCALE_WITNESS_FIELD = 'weightedAverageShsOut'
PRICE_SCALE_WITNESS_FACTOR = 5.0
PRICE_SCALE_WITNESS_MIN_ROWS = 4
#  THE FETCH-TIME WITNESS, PERSISTED (fix 2026-12-15).  At fetch the rule runs on one ticker's
#  WHOLE history; `data_quality` then deletes a prefix of some histories, so a replay that
#  re-derives the median from the SAVED panel uses a DIFFERENT median and refuses cells the
#  fetch accepted (MTVA 8 dates and PTAL.L 2017-10-01 on the 2026-12-15 panel, 36 cells).
#  The fetch now records `{source: (median, usable-row count)}` under this panel-dict key
#  and the replay reuses it, so both read the SAME witness.  Kept in the panel dict rather
#  than as a cdx column: it is one number per source, and a new column would ride through
#  every cdx consumer.
SHARE_COUNT_WITNESS_STATS_KEY = 'shareCountWitnessStats'


def share_count_witness_stats(df):
    """(median, usable-row count) of ONE source's share count -- the numbers the witness
    compares each row against.  Computed exactly as `share_count_witness_ratio` does."""
    if PRICE_SCALE_WITNESS_FIELD not in df.columns:
        return (np.nan, 0)
    sh = pd.to_numeric(df[PRICE_SCALE_WITNESS_FIELD], errors='coerce')
    sh = sh.where(sh > 0)
    return (float(sh.median()) if sh.count() else np.nan, int(sh.count()))


def share_count_witness_ratio(df, source_col='source', fetch_stats=None):
    """Series: how many times off its SOURCE'S OWN median each row's share count sits.

    Symmetric -- `max(shares/median, median/shares)` -- because a break can be in either
    direction and the witness asserts nothing about which.  NaN where the ratio is not
    computable: an absent or non-positive share count, or a source with fewer than
    `PRICE_SCALE_WITNESS_MIN_ROWS` usable rows, where a median cannot separate an outlier from
    the level.

    A frame with no `source` column is treated as ONE source, which is exactly what it is on
    the live path: the hook in `getData_fmp.getFundamentalsData` passes `tempfund`, one
    ticker's whole history, so the source's own median is already in hand with no groupby.

    `fetch_stats` -- `{source: (median, count)}` recorded at FETCH (see
    `SHARE_COUNT_WITNESS_STATS_KEY`).  A source found there is measured against its
    fetch-time median and count instead of the (possibly pruned) frame's own; any other source
    is computed from the frame as before.
    """
    if PRICE_SCALE_WITNESS_FIELD not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype='float64')
    sh = pd.to_numeric(df[PRICE_SCALE_WITNESS_FIELD], errors='coerce')
    sh = sh.where(sh > 0)
    if source_col in df.columns:
        grp = df[source_col].astype(str)
        med = sh.groupby(grp).transform('median')
        cnt = sh.groupby(grp).transform('count')
        if fetch_stats:
            have = grp.isin(set(map(str, fetch_stats)))
            if bool(have.any()):
                _fs = {str(k): v for k, v in fetch_stats.items()}
                med = med.where(~have, grp.map(lambda g: _fs.get(g, (np.nan, 0))[0])
                                .astype('float64'))
                cnt = cnt.where(~have, grp.map(lambda g: _fs.get(g, (np.nan, 0))[1])
                                .astype('float64'))
    else:
        med = pd.Series(sh.median(), index=df.index, dtype='float64')
        cnt = pd.Series(float(sh.count()), index=df.index, dtype='float64')
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = pd.concat([sh / med, med / sh], axis=1).max(axis=1)
    ratio = ratio.replace([np.inf, -np.inf], np.nan)
    return ratio.where(cnt >= PRICE_SCALE_WITNESS_MIN_ROWS)


def price_scale_hits(df, pb_alarm=None, pb_wide=None, source_col='source', witness_stats=None,
                     witness_available=True):
    """DataFrame [row, relation, ratio, fields] -- one row per price-scale contradiction.

    `ratio` is the price/book multiple itself, so the refusal CSV carries the number that
    caused the refusal and a reader can argue with the cut without re-deriving anything.

    THE RATIO IS `marketCap / totalStockholdersEquity`, NOT `price / bookValuePerShare`, AND THE
    REASON IS THE OPPOSITE OF THE ONE FIRST GIVEN (review 2, 2026-09-01).  The first version of
    this note argued the two forms are ALGEBRAICALLY the same quantity and the restatement
    therefore costs nothing -- and then, one sentence later, that `bookValuePerShare` is
    sign-wrong on CCM.  BOTH CANNOT BE TRUE.  `bookValuePerShare` is a RAW FMP FIELD, not
    `equity / shares` recomputed, so `price / bvps == marketCap / equity` is an EMPIRICAL
    AGREEMENT that holds where the vendor is self-consistent, not an identity that holds
    always -- `price` itself IS `marketCap / weightedAverageShsOut`, so `price / (marketCap /
    shares)` is 1.0 BY CONSTRUCTION and quoting its agreement rate proves nothing.  (An earlier
    draft cited "98.71% within 0.1%" as evidence; it was a tautology dressed as a measurement
    and is deleted rather than softened.)  The real asymmetry is that `bookValuePerShare` is a
    RAW VENDOR FIELD while `totalStockholdersEquity` is the statement line it is supposed to be
    derived from, so the two forms diverge exactly where the vendor is wrong.  THE RESTATEMENT
    IS RIGHT *BECAUSE* THEY DIVERGE THERE, not because they agree elsewhere.  The balance-sheet form is the one that does not route the rule's own
    domain limb through a field the vendor has already corrupted on the rows under test.  `bookValuePerShare` is a raw FMP field, and it is
    MEASURED WRONG on this rule's own headline live case: CCM carries `bookValuePerShare`
    +12,783 against `totalStockholdersEquity` -2.10bn -- disagreeing in SIGN.  On the per-share
    form the `> 0` limb, whose whole job is to keep the rule off genuinely book-insolvent
    companies, was passed by that sign-wrong number, so the rule fired on all 38 of CCM's rows
    including its NEWEST.  On the balance-sheet form CCM fires on ZERO rows, which is correct:
    it is book-insolvent, not mis-scaled.  This is the house's "compute, don't consume vendor
    fields" applied to the one field the rule's correctness hinged on.
    MEASURED COST OF THE RESTATEMENT on the 08-29 CUR6K panel: 399 rows / 85 sources -> 352 rows
    / 75 sources (338 rows common, 61 dropped, 14 added).  Both motivating shapes are preserved
    unchanged (0CHZ.L 25, QBY0.DE 25, CMCM 23 rows in both), as are PARR, KWS.DE and RBY.TO.

    ALL FOURTEEN NEWLY-REFUSED ROWS ADJUDICATED BY HAND, because a change that ADDS refusals
    cannot rest on the old population's adjudication.  [Panel: 2026-08-29 CUR6K, 268,248 rows /
    4,934 sources, throughout this paragraph.]
      NINE are unambiguous share-count or scale breaks -- ABVX 2013-10 (bvps 4,919 against a
        source whose real bvps runs 1-10), BEWI.OL 2016-01 and 2017-01 (shares 100,374 and
        102,999 against 191-236M, bvps reported as exactly 0.0), BTTC 2018-10 (19,933 shares
        against ~5M), COST.L 1986-10, KEN.L 2016-04 (marketCap 177,060 against equity 10.35M),
        PPBT 2020-07 and 2020-10 (3,160 and 13,925 shares against a ~137k median), ZAL.DE
        2013-01 (221,000 shares, bvps 0.0).
      ONE is caught for the right reason by the new form and was INVISIBLE to the old one:
        PARR 2010-07 carries a NEGATIVE `bookValuePerShare` (-169.49) against POSITIVE equity
        (545.6M) -- the CCM defect with the sign reversed -- so the per-share form's `bvps > 0`
        limb suppressed it.  This is the restatement earning its keep in the other direction.
      ONE IS ATTRIBUTED TO THE WRONG LEG, and it is a real limitation of the one-sided
        refusal: ALMDG.PA 2007-10 reports equity 16.18bn, i.e. it is the BALANCE SHEET that is
        out by ~three decades, not the market cap.  The row is still a units error and the
        contaminated cheapness RATIO is still suppressed (marketCap is refused, so
        `mBookToPrice` and its siblings go absent), but the field this rule blanks is the sound
        one.
        *** THE RECORDED REASON THE SPIKE GUARD MISSES IT WAS WRONG AND IS CORRECTED (Q-76).
        It said "the break is 134x, under `SCALE_SPIKE_FACTOR`'s 500".  Both halves are wrong.
        The 120-145M equity band this compared against does not appear until 2019-04 --
        TWELVE YEARS LATER; the ADJACENT sound row is 2009-10 at 18.899M, so the break is
        16.1769e9 / 18.899e6 = **856x** for 2007-10 and 19.1739e9 / 18.899e6 = **1,014x** for
        2008-10 (measured, 08-29 CUR6K panel).  Both are comfortably OVER 500.  The spike rule
        misses it for a STRUCTURAL reason instead: `scale_spike_hits` requires BOTH neighbours,
        2007-10 is the source's OLDEST row and can never fire, and 2008-10's older neighbour is
        2007-10 -- ITSELF CORRUPT at 1.6177e10 -- so the down-spike test `prev >= k * v` fails
        on that side.  The corruption spans TWO CONSECUTIVE ROWS, which an isolated-spike test
        cannot catch AT ANY FACTOR.  This matters because "raise the factor" was a live
        inference from the old wording and it would not have worked. ***
      THREE ARE GENUINELY AMBIGUOUS and are named rather than counted as wins: SEA1.OL
        2020-04, 2020-10 and 2021-01.  Their share count is AT the source's own median
        (witness ratio 1.000), so there is no share-count evidence at all; a shipping name at
        marketCap 1.1M against 86M of book equity is a plausible deep-distress reading as well
        as a plausible break.  Their `bookValuePerShare` and `totalStockholdersEquity`
        disagree by 1.7x, which is the only thing pointing at corruption.
    So: 9 unambiguous + 1 earned (PARR) = 10 of 14 SOUND, 1 right-outcome-wrong-attribution
    (ALMDG.PA), 3 unresolved (SEA1.OL).  *** THE ARITHMETIC HERE WAS WRONG AND IS CORRECTED
    (Q-76): this paragraph said "TEN are unambiguous" and "11 of 14 sound", which sum to 15 on
    a set of 14.  Counting the rows it actually names -- ABVX 1, BEWI.OL 2, BTTC 1, COST.L 1,
    KEN.L 1, PPBT 2, ZAL.DE 1 -- gives NINE, and 9 + 1 + 1 + 3 = 14. ***

    STRICTLY POSITIVE ON BOTH LEGS.  NEGATIVE book equity is insolvency -- a real state of a
    real company, scored as such everywhere else in this pipeline (see the `bookToPrice`
    mean-dict entry: "A negative book yield is a true measurement of a real company ... it
    belongs in the ruler").  A non-positive `marketCap` is already handled by the primary limbs.
    Neither is a units error, so neither fires here.

    THE ASYMMETRY IS NOW BY EVIDENCE RATHER THAN BY IGNORANCE, and that is worth stating because
    the earlier version of this rule refused BOTH legs on the ground that the panel could not say
    which was wrong.  It can.  `totalStockholdersEquity` already has TWO guards in this module --
    `balance_sheet_identity` and the `isolated_scale_spike` rule both name it -- and it runs
    CONTINUOUS across every break adjudicated by hand (QBY0.DE 92.34M -> 94.17M over the quarter
    in which `marketCap` goes 0.865M -> 86.5M).  The market-cap side had NO guard at all.  So the
    contradiction is read as "the cap side cannot be trusted against a balance sheet that two
    other rules already vouch for", and only the cap side and the quantities derived from it are
    refused.

    ROW-LEVEL, NOT SOURCE-LEVEL, AND THAT IS THE SUBSTANTIVE CHOICE.  `price_scale_audit`
    aggregates to a per-source MEDIAN over the whole history because it is REPORTING a name;
    refusing on that basis would refuse a name's CORRECT current cheapness readings for a break
    in rows nobody scores.  Measured on the 08-29 panel: of the eight sources that module flags,
    four (BGMS, ENDUR.OL, IPOK.DE, SEA1.OL) are clean inside the newest-8 Stage-1 window and
    would have had a sound criterion refused.  A refusal scores as a FAIL in Stage-1, so that is
    not a neutral over-reach -- it invents an adverse judgement.
    """
    empty = pd.DataFrame([], columns=['row', 'relation', 'ratio', 'fields', 'level'])
    if 'marketCap' not in df.columns or 'totalStockholdersEquity' not in df.columns:
        return empty
    cut = PRICE_SCALE_PB_ALARM if pb_alarm is None else float(pb_alarm)
    wide = PRICE_SCALE_PB_WIDE if pb_wide is None else float(pb_wide)
    mcap = pd.to_numeric(df['marketCap'], errors='coerce')
    equity = pd.to_numeric(df['totalStockholdersEquity'], errors='coerce')
    with np.errstate(divide='ignore', invalid='ignore'):
        pb = (mcap / equity).replace([np.inf, -np.inf], np.nan)
    #  THE DOMAIN LIMB IS FACTORED OUT OF BOTH LEVELS, deliberately: the witness widens the
    #  price/book requirement and NOTHING ELSE.  Strictly positive on both legs, so negative
    #  book equity (insolvency -- a real state of a real company) and a non-positive market cap
    #  (already a primary limb) still never fire here, at either level.
    domain = ((mcap > 0) & (equity > 0) & pb.notna()).fillna(False)
    #  ONE RULE, TWO LEVELS -- and the second is DISARMED today (`PRICE_SCALE_WITNESS_BAND_ARMED
    #  = False`, so `wide` defaults to the floor and the second disjunct can never add a row).
    #  Read the block above the constants for the measurement that disarmed it, what it costs,
    #  and why the temporal-shape discriminator was built and rejected.  The parameter is kept
    #  so a test can exercise the mechanism explicitly (`pb_wide=PRICE_SCALE_PB_WIDE_PROPOSED`)
    #  without arming it for the run.
    #  `witness_available=False` is the REPLAY of a panel whose fetch ran this witness but did
    #  not record its median (panels fetched 2026-09-07 .. 2026-12-15): the witnessed band was
    #  already applied there on the FULL history, and re-deriving it from the pruned panel is
    #  the over-refusal this flag exists to stop.  Only the band is skipped; the floor is
    #  row-local and still runs, and a floor hit is labelled "witness unknown".
    wr = (share_count_witness_ratio(df, source_col=source_col, fetch_stats=witness_stats)
          if witness_available else pd.Series(np.nan, index=df.index, dtype='float64'))
    witness = (wr >= float(PRICE_SCALE_WITNESS_FACTOR)).fillna(False)
    bad = (domain & ((pb < cut) | ((pb < wide) & witness))).fillna(False)
    if not bool(bad.any()):
        return empty
    #  WHICH LEVEL FIRED AND WHETHER THE WITNESS CORROBORATED IT (Q-74).  Recorded HERE, at the
    #  moment of refusal, because it cannot be reconstructed later: 486 of the 839 rows in the
    #  shipped 2026-09-01 refusal report no longer exist in the saved panel (`data_quality`
    #  deleted them), so a post-hoc audit can reach only 42% of the refusals.  The three states
    #  the CEO asked to distinguish, plus a fourth for "the witness could not look" -- an absent
    #  or non-positive share count -- because reporting an unmeasured case as a measured one is
    #  the failure this whole disclosure exists to remove.
    def _level(idx):
        if not bool(pb.loc[idx] < cut):
            return PRICE_SCALE_LEVEL_WIDE_WITNESS
        if bool(witness.loc[idx]):
            return PRICE_SCALE_LEVEL_FLOOR_WITNESS
        if not np.isfinite(wr.loc[idx]):
            return PRICE_SCALE_LEVEL_FLOOR_WITNESS_UNKNOWN
        return PRICE_SCALE_LEVEL_FLOOR_NO_WITNESS
    rows = [{'row': idx, 'relation': PRICE_SCALE_RELATION,
             'ratio': float(pb.loc[idx]), 'fields': PRICE_SCALE_REFUSE,
             'level': _level(idx)}
            for idx in df.index[bad]]
    return pd.DataFrame(rows, columns=['row', 'relation', 'ratio', 'fields', 'level'])


#  `level` (Q-74) IS THE ONLY ADDITION SINCE THE REPORT SHIPPED, and it is APPENDED so a reader
#  of an older `InputSanityRefusals_<date>.csv` sees the same first seven columns in the same
#  order.  It is EMPTY for every producer except the price-scale rule, which is the only one
#  with more than one level to be at; an empty string there means "this relation has one level",
#  not "the level was not recorded".
_SANITY_REPORT_COLS = ['source', 'date', 'occ', 'relation', 'ratio', 'field', 'value', 'level']


def _sum_fields(df, fields):
    s = None
    for f in fields:
        if f not in df.columns:
            return None
        v = pd.to_numeric(df[f], errors='coerce')
        s = v if s is None else (s + v)
    return s


def impossible_relation_hits(df):
    """DataFrame [row, relation, ratio, fields] -- one row per (row, relation) that fires.

    A relation whose fields are not all present is SKIPPED, not failed: this runs on the
    per-ticker frame during the fetch, where a ragged payload can genuinely lack a column,
    and refusing cells because a column is absent would convert a coverage gap into a
    corruption finding.
    """
    out = []
    for name, num_f, den_f, factor, two_sided, refuse in IMPOSSIBLE_RELATIONS:
        num = _sum_fields(df, num_f)
        den = _sum_fields(df, den_f)
        if num is None or den is None:
            continue
        #  |num| / |den|, so a SIGN error cannot hide inside a magnitude test and a negative
        #  equity (legitimate) is compared on size, not on sign.
        ratio = (num.abs() / den.abs()).replace([np.inf, -np.inf], np.nan)
        bad = ratio.notna() & (ratio >= float(factor))
        if two_sided:
            #  The reciprocal limb.  JHX's totalAssets is (L+E)/1e6, i.e. ratio 1e-6: without
            #  this the case the change exists for goes uncaught.  `> 0` because a zero
            #  numerator is an ABSENT line, not a contradicted one -- section 1 already owns
            #  totalAssets <= 0 and would eject it.
            bad = bad | (ratio.notna() & (ratio > 0) & (ratio <= 1.0 / float(factor)))
        for idx in df.index[bad]:
            out.append({'row': idx, 'relation': name, 'ratio': float(ratio.loc[idx]),
                        'fields': refuse})
    return pd.DataFrame(out, columns=['row', 'relation', 'ratio', 'fields'])


def scale_spike_hits(df, date_col='date'):
    """DataFrame [row, relation, ratio, fields] for the isolated-spike rule.

    `df` is ONE SOURCE's rows in any order; the comparison is against the date-adjacent
    periods, found by sorting, so the caller's orientation (this repo carries both
    newest-first and oldest-first frames) cannot change the answer.
    """
    empty = pd.DataFrame([], columns=['row', 'relation', 'ratio', 'fields'])
    if date_col not in df.columns or len(df) < 3:
        return empty
    order = pd.to_datetime(df[date_col], errors='coerce').sort_values().index
    out = []
    for field, direction in SCALE_SPIKE_FIELDS.items():
        if field not in df.columns:
            continue
        v = pd.to_numeric(df.loc[order, field], errors='coerce').abs()
        prev, nxt = v.shift(1), v.shift(-1)
        ok = v.notna() & prev.notna() & nxt.notna() & (v > 0) & (prev > 0) & (nxt > 0)
        k = float(SCALE_SPIKE_FACTOR)
        up = (v >= k * prev) & (v >= k * nxt)
        down = (prev >= k * v) & (nxt >= k * v)
        bad = (ok & (up if direction == 'up' else (up | down))).fillna(False)
        for idx in v.index[bad]:
            r = max(float(v.loc[idx] / prev.loc[idx]), float(prev.loc[idx] / v.loc[idx]))
            out.append({'row': idx, 'relation': scale_spike_relation(field),
                        'ratio': r, 'fields': (field,)})
    return pd.DataFrame(out, columns=['row', 'relation', 'ratio', 'fields']) if out else empty


#  ---- Q-92: A DERIVED FIELD MUST NOT OUTLIVE THE CELL IT WAS COMPUTED FROM ---------------
#  THE ORDERING.  `getData_fmp.fillPreReqdf` stamps `price`, `epsTTM` and `grahamNumber` from
#  the raw statement fields, and `refuse_impossible_cells` runs AFTER that.  So a derived cell
#  computed from a raw cell this pass then disowns keeps a finite value, and every consumer of
#  it reads a number the pipeline has already judged corrupt.
#
#  MEASURED, five panels [CUR3K 2026-08-11, CUR3K 2026-08-13, NA1_EU1 2026-01-08, 2026-01-09,
#  2025-12-10], rows where a refused input leaves a finite derived value:
#      `price` from a refused `marketCap`               0    0    0    0    0
#      `grahamNumber` from a refused `bookValuePerShare` 35   35  248  171  279
#      `epsTTM` from a refused `netIncome` / shares      0    0    0    0    0
#  *** SO THE REGISTER'S OWN FRAMING OF Q-92 IS WRONG ON ITS HEADLINE CASE, AND SAYING SO IS
#  PART OF THE FIX.  `price` is IN `PRICE_SCALE_REFUSE` -- the only producer that refuses
#  `marketCap` refuses `price` on the same row, so the derived price never survives its cap.
#  Re-deriving it post-refusal changes ZERO cells on all five panels.  The live leak is
#  `grahamNumber`, which this module already named as an undefended invariant beside
#  `PRICE_SCALE_REFUSE` and which is built from a `bookValuePerShare` the price-scale rule
#  does refuse. ***
#  `epsTTM` is unreachable today for a different reason: `netIncome` and `weightedAverageShsOut`
#  are refused by NO producer in this module.  That is a property of today's three rule tables,
#  not of the design -- which is exactly why the fix is structural rather than a patch on
#  `grahamNumber`.
#
#  WHAT THE LEAK COSTS TODAY: nothing numeric.  All four consumers of `grahamNumber`
#  (`createDicts`'s `grahamNumberToPrice` unity criterion, `stage2_metrics.postbm_metric`,
#  `postBo._graham_to_price_table` and `pick_log`'s entry valuation) divide it by `price`, which
#  IS refused, so the ratio is NaN either way -- the invariant this module already recorded as
#  UNDEFENDED beside `PRICE_SCALE_REFUSE`.  (Four consumers, not the two that note claims; the
#  property it asserts holds for all four.)  What DOES leak is the RUN'S OWN EVIDENCE:
#  `grahamUndefinedReason` reads '' -- "Graham is defined" -- on all 35 rows, which is false,
#  and `graham_adverse_mask` and the `GRAHAM UNDEFINED` incidence banner both read that column.
#  A future consumer of `grahamNumber` that does not divide by price would read the contaminated
#  number with nothing to stop it.
#
#  THE FIX'S DELTA, MEASURED AS A CONTROLLED DIFFERENCE, and the two numbers differ for a reason
#  worth stating.  A saved panel's `epsTTM`/`grahamNumber` were computed AT FETCH TIME on the
#  full history, and `data_quality` has pruned rows since -- so re-deriving on the panel changes
#  values for reasons that have nothing to do with the refusal.  Re-deriving BOTH sides (once on
#  the pre-refusal frame, once on the post-refusal frame, both newest-first as the live path
#  requires) cancels that entirely.  Per CUR3K panel, 2026-08-11 / 2026-08-13:
#      `grahamNumber` finite -> NaN            25 / 25 rows
#      `epsTTM`       finite -> NaN             0 /  0 rows   (no producer refuses its inputs)
#      `price`        finite -> NaN            58 / 56 rows   -- and these are ALREADY NaN in
#          the shipped pipeline, because `price` is itself in `PRICE_SCALE_REFUSE`.  The
#          re-derivation makes them NaN for the RIGHT reason instead of by coincidence.
#      no cell anywhere changes from one number to a DIFFERENT number, and none goes NaN ->
#          finite: the sweep was run in both directions.
#      `grahamUndefinedReason` changes on 58 / 56 rows: 25/25 from '' (a false "defined"),
#          22/20 from `graham_undefined_negative_eps` and 11/11 from `graham_missing_inputs`,
#          all to `GRAHAM_REASON_INPUT_REFUSED`.
#      `graham_adverse_mask` rows UNCHANGED -- 19,068 -> 19,068 on CUR3K 08-11 and
#          75,353 -> 75,353 on CUR6K 08-29, at BOTH arming settings.  It was -22 / -20 in the
#          first version of this change and that delta was the F-1 defect: the reason precedence
#          stripped `graham_undefined_negative_eps` off 371 rows / 97 sources (armed) and moved
#          each from the 0.0 metric floor to the column median.  With the precedence corrected
#          the re-stamp is score-neutral on the boundary decision, which is what a fix that only
#          blanks a stale derived value should be.
#      20 / 19 sources touched on the CUR3K panels, and zero of THOSE are in that panel's
#          deployed top-100.  *** "NO TOP-100 EXPOSURE" WAS MEASURED ON CUR3K AND STATED AS
#          GENERAL, WHICH IT IS NOT (review F-4).  On the CUR6K 2026-08-29 basis the deployed
#          pool DOES intersect: `{ENH.OL}`, one source, whose 2016-04 and 2016-07
#          `bookValuePerShare` (906.58 and 884.88, against 0.45-0.49 on its recent rows) are
#          refused.
#          THE **EFFECT** ON ITS SCORE IS NIL, AND THAT IS MEASURED, NOT ASSUMED.  Those two
#          rows sit at POSITIONS 37 AND 38 of its 43-row newest-first frame, while the Stage-2
#          scoring window is `head(16)` -- positions 0-15.  The refusal never enters the window:
#          `grahamNumberToPrice` is 1.2609098919 both before and after the re-stamp, which is
#          bit-for-bit the value the panel's own `postScoreMetric_raw` already carries.
#          A review of this work reported the move as `35.608 -> 0.0`; THAT DOES NOT REPRODUCE
#          on this panel through the real Stage-2 path, and it is recorded as not-reproduced
#          rather than repeated -- the review's CORRECTION (the intersection is not empty) is
#          right and is taken; the magnitude attached to it is not.
#          NET: one deployed-pool SOURCE is touched, zero deployed-pool SCORES move. ***
#  THE DIRECT MEASUREMENT OF THE DEFECT is the 35 rows above -- rows carrying a refused
#  `bookValuePerShare` and a finite SHIPPED `grahamNumber`.  The controlled delta is 25 because
#  on 10 of those 35 the re-derived baseline is itself NaN (post-prune history).  Both numbers
#  are real; they answer different questions and are quoted with which.
#
#  THE FIX IS RE-DERIVATION, NOT A DEPENDENCY TABLE, and the difference matters for `epsTTM`:
#  its TTM leg is a ROLLING SUM over `rpy` rows, so a refused `netIncome` on row k makes the
#  metric undefined on rows k..k+rpy-1, not just row k.  A "blank the derived cell on the same
#  row" table would under-propagate the moment `netIncome` acquires a refuser.  Running the same
#  derivation code again on the blanked frame is correct by construction for any dependency
#  shape, and it keeps ONE definition of each formula.
#
#  AND THE RE-DERIVED BLANKS MUST BE RECORDED, WHICH IS WHAT THIS FUNCTION IS FOR.  A cell that
#  goes NaN without a report record and a stamp is INVISIBLE to `refusal_restore_map`, and
#  `data_quality` PASS 1 reads that map to see pre-refusal values -- so an unrecorded blank
#  would silently suppress a prefix deletion.  That is the second-order effect this file has
#  already been bitten by twice (the refusal blinding `data_quality`'s deletion pass; the
#  ingest coercion destroying the stamp), so the derived blanks join the same two artifacts the
#  primary refusals use rather than getting a third mechanism.
DERIVED_REFUSAL_RELATION_PREFIX = 'derived_from_refused:'


def derived_refusal_relation(field):
    """The relation label recorded for a derived cell blanked by re-derivation."""
    return DERIVED_REFUSAL_RELATION_PREFIX + str(field)


def record_derived_refusals(post, pre, fields, source_col='source', date_col='date'):
    """Report rows for every `fields` cell that re-derivation turned NaN.  STAMPS `post`.

    `pre` is the frame as it stood BEFORE the refusal pass (so `value` is the number a reader
    has to be able to argue with) and `post` is the re-derived frame.  A cell counts only if it
    was finite before and is NaN after: a cell that was already absent is a coverage gap, not
    an abstention, and calling it one would inflate the refusal count with vendor holes.

    ONLY NUMERIC DERIVED FIELDS BELONG HERE.  `grahamUndefinedReason` is re-derived alongside
    `grahamNumber` and is deliberately NOT recorded: it is a LABEL that is always defined --
    after re-derivation it reads `graham_missing_inputs`, which is the truthful statement that
    an input is absent -- so there is no pre-refusal value to restore and nothing for
    `data_quality` to read back.

    Returns a frame in `_SANITY_REPORT_COLS` shape (empty, correctly-columned, when nothing
    changed) for the caller to concatenate onto the pass's own report.
    """
    rec = []
    if post is None or pre is None or not len(post):
        return pd.DataFrame([], columns=_SANITY_REPORT_COLS)
    #  OCCURRENCE INDEX, counted in frame order on the same key the primary records use --
    #  `(source, date)` is NOT unique on this panel, so a restore map keyed without it hands
    #  one twin the other's numbers (see `refusal_restore_map`).
    occ, seen = {}, {}
    if source_col in post.columns and date_col in post.columns:
        for i, s, d in zip(post.index, post[source_col].astype(str),
                           pd.to_datetime(post[date_col], errors='coerce')):
            k = (s, d)
            occ[i] = seen.get(k, 0)
            seen[k] = occ[i] + 1
    newly = {}
    for f in fields:
        if f not in post.columns or f not in pre.columns:
            continue
        a = pd.to_numeric(pre[f], errors='coerce')
        b = pd.to_numeric(post[f], errors='coerce')
        for idx in post.index[a.notna() & b.isna()]:
            rec.append({'source': (post.at[idx, source_col]
                                   if source_col in post.columns else ''),
                        'date': (post.at[idx, date_col] if date_col in post.columns else ''),
                        'occ': occ.get(idx, 0),
                        'relation': derived_refusal_relation(f),
                        'ratio': np.nan, 'field': f, 'value': a.at[idx],
                        'level': ''})
            newly.setdefault(idx, set()).add(f)
    if newly:
        existing = (post[SANITY_REFUSED_COLUMN].astype('object')
                    if SANITY_REFUSED_COLUMN in post.columns
                    else pd.Series('', index=post.index, dtype='object'))
        #  Refused rows only; every other row keeps its stamp as it was (NaN stays NaN).
        for idx, fs in newly.items():
            prev = {t for t in refused_stamp(existing.at[idx]).split(_SANITY_REFUSED_SEP) if t}
            existing.at[idx] = _SANITY_REFUSED_SEP.join(sorted(prev | fs))
        post[SANITY_REFUSED_COLUMN] = existing
    return pd.DataFrame(rec, columns=_SANITY_REPORT_COLS)


def refusal_restore_map(report, source_col='source', date_col='date'):
    """{(source, normalised date): {field: PRE-REFUSAL value}} from a refusal report.

    WHY THIS EXISTS.  A section-5 refusal is an ABSTENTION for SCORING -- the metrics that read
    the cell go NaN.  It must NOT be an abstention for the DATA-QUALITY GATE, because that gate
    is what DELETES corrupt history, and a check that is skipped because its input is NaN does
    not abstain, it PASSES.  `data_quality.check_price_sanity` reads five fields and this
    module's price-scale rule blanks three of them (`price`, `marketCap`, `earningsYield`), so
    on a refused row checks 3, 5 and 6 all skip and the row -- previously deleted, with its
    whole prefix -- comes back merely blanked.  Reproduced end to end on an ATRI-shape fixture:
    PASS 1 flagged two `mcap_step_break` rows before and none after, and the rows PASS 3 would
    delete went 7 -> 0.

    THE REPORT ALREADY CARRIES THE PRE-REFUSAL VALUES.  `refuse_impossible_cells` records
    `value` per refused cell precisely so a refusal can be argued with, and that report reaches
    the run as `inputSanityRefusals`.  So the fix needs NO shadow column, NO schema change and
    NO second copy of the fact -- it reads the artifact that already exists.

    THE KEY CARRIES AN OCCURRENCE INDEX, NOT JUST (source, date).  The panel has duplicate
    `(source, date)` rows -- 296 over 76 sources on the 2026-08-11 CUR3K panel, AAPL among
    them -- and a two-part key COLLAPSES when both twins are refused, handing twin 0 twin 1's
    pre-refusal numbers.  `check_price_sanity`'s step check compares ADJACENT market caps, so
    a borrowed value can create or suppress a break and therefore a prefix deletion; the
    twins are NOT interchangeable.  The per-row stamp intersection in `data_quality` fixes
    WHICH FIELDS to restore and cannot fix WHICH ROW, so the key has to carry it.
    RESIDUAL ASSUMPTION, AND THE FIRST VERSION OF THIS NOTE NAMED THE WRONG MECHANISM.  It
    said the two sides agree "while a source's rows keep their ingest order ... a re-sort
    between the two would silently mis-pair the twins".  THERE IS A RE-SORT -- `data_quality`
    sorts by `(source, date)` before the pass that consumes this map.  What actually makes the
    pairing hold is that the sort is STABLE: pandas' default preserves the relative order of
    rows sharing a key, so duplicate `(source, date)` twins keep their ingest order THROUGH
    the sort and both sides still count them the same way.  The assumption is on the sort's
    STABILITY, not on its absence -- narrower, checkable, and the thing a future reader needs
    to know if they ever change that sort's `kind`.

    IT DELIBERATELY RESTORES RATHER THAN ESCALATING.  The alternative -- treating a refused row
    as a PASS-1 corruption outright -- would have been simpler and is WRONG: PASS 3 removes the
    whole prefix at or before the newest corrupt date, so it would delete far more history than
    the pre-refusal pipeline ever did (PARR alone carries 19 scattered refused rows in 80).
    Restoring the values reproduces the pre-refusal deletion set EXACTLY -- no more, no less --
    which is the actual requirement: a refusal must not suppress a deletion that would otherwise
    have happened.
    """
    out = {}
    if report is None or not len(report):
        return out
    cols = getattr(report, 'columns', [])
    if not all(c in cols for c in (source_col, date_col, 'field', 'value')):
        return out
    for r in report.itertuples(index=False):
        key = (str(getattr(r, source_col)),
               _normalise_refusal_date(getattr(r, date_col)),
               int(getattr(r, 'occ', 0) or 0))
        out.setdefault(key, {})[getattr(r, 'field')] = getattr(r, 'value')
    return out


def _normalise_refusal_date(v):
    """A hashable date key that matches however the panel carries its `date`.

    The report's date comes off the frame it was built from and the panel's comes off the
    frame being filtered; both are Timestamps on the live path, but a CSV round-trip makes one
    a string.  Normalising both through `pd.Timestamp` is what stops a silent all-miss -- and
    a silent all-miss here reads exactly like "nothing was refused", which is the failure this
    whole function exists to prevent.
    """
    try:
        t = pd.Timestamp(v)
        return None if pd.isna(t) else t.normalize()
    except Exception:
        return str(v)



#  ---- Q-72: THE SEVENTEEN OTHER READ/REFUSE COUPLINGS, MEASURED --------------------------
#  Every producer in this pass is computed on the SAME PRE-BLANKING FRAME, so one producer can
#  read a field another producer in the same call has already condemned.  The sweep is DERIVED,
#  not enumerated by hand: a coupling is (P reads f, Q refuses f, Q != P), taken over the four
#  `IMPOSSIBLE_RELATIONS` and the price-scale rule as READERS.  It finds 19.  Two are the
#  price-scale rule reading `totalStockholdersEquity`, closed by
#  `_drop_price_scale_on_already_refused_equity`.  SEVENTEEN WERE LIVE.
#
#  THE COUNTERFACTUAL IS EXACT, WHICH IS WHY THESE COUNTS MEAN SOMETHING.  Every producer's
#  fire test is `ratio.notna() & ...`, so a producer CANNOT fire on a row whose input is already
#  NaN.  Therefore every row in (Q refuses f) AND (P fires) is a row where P's blanking would
#  NOT HAVE HAPPENED had the pass been ordered -- not "might have differed".
#
#  MEASURED INCIDENCE, five saved panels [resdic_2026-07-17 176,781 rows / 7,729 sources;
#  CUR3K_2026-08-11 61,255 / 2,624; CUR3K_2026-08-07 61,007 / 2,613; NA1_EU1_2026-01-08 211,978
#  / 9,012; NA1_EU1_2025-12-09 215,288 / 9,155], rows summed across all five:
#      READER                                  READS                      REFUSED BY          n
#      ppe_within_assets                       totalAssets                spike:totalAssets  31
#      balance_sheet_identity                  totalAssets                ppe_within_assets  26
#      ppe_within_assets                       totalAssets                balance_sheet_id.  26
#      balance_sheet_identity                  totalAssets                spike:totalAssets  24
#      current_assets_within_assets            totalAssets                ppe_within_assets  18
#      ppe_within_assets                       totalAssets                current_assets_wa  18
#      balance_sheet_identity                  totalAssets                current_assets_wa  15
#      current_assets_within_assets            totalAssets                balance_sheet_id.  15
#      balance_sheet_identity                  totalLiabilities           current_liab_wl    12
#      current_liabilities_within_liabilities  totalLiabilities           balance_sheet_id.  12
#      ppe_within_assets                       propertyPlantEquipmentNet  spike:PPE          11
#      current_assets_within_assets            totalAssets                spike:totalAssets  10
#      current_assets_within_assets            totalCurrentAssets         spike:TCA           9
#      current_liabilities_within_liabilities  totalCurrentLiabilities    spike:TCL           4
#      balance_sheet_identity                  totalLiabilities           spike:totalLiabs.   2
#      balance_sheet_identity                  totalStockholdersEquity    spike:TSE           2
#      current_liabilities_within_liabilities  totalLiabilities           spike:totalLiabs.   0
#  SO "LEAVE IT, INCIDENCE IS ZERO" WAS NOT AVAILABLE: sixteen of the seventeen fire on real
#  rows, on every panel.  The recorded number for the seventeenth is 0 and it stays -- that is
#  evidence for the next reader, not a hunch.
#
#  THE SEVENTEEN SPLIT CLEANLY INTO TWO KINDS, AND ONLY ONE OF THEM IS AN ORDERING PROBLEM.
#    NINE have the SPIKE RULE as the refuser.  The spike rule is the only producer in this
#    module that IDENTIFIES A SINGLE CELL: its evidence is the field's own value against its two
#    date-adjacent periods, so it reads NONE of the sibling fields and refuses EXACTLY the one
#    field its evidence names -- it has no collateral at all.  That makes spike-before-relations
#    a well-founded and ACYCLIC order: a containment hit can be dropped because the spike
#    condemned its input, and the spike hit can never be dropped in return.
#    EIGHT are containment/identity pairs reading EACH OTHER (bsi <-> ca_in_a, bsi <-> ppe_in_a,
#    ca_in_a <-> ppe_in_a on `totalAssets`; bsi <-> cl_in_l on `totalLiabilities`).  THESE ARE
#    MUTUAL AND ORDERING IS NOT THE INSTRUMENT FOR THEM.  Whichever side you drop, the other's
#    read was equally corrupt; drop both and the refusal disappears entirely, which is worse
#    than the coupling.  They are LEFT, with the numbers above, and what the fix would need is
#    stated below rather than guessed at.
#
#  WHAT THE FIX BUYS, MEASURED per panel -- hits kept, and distinct (row, field) cells no longer
#  blanked:
#      resdic_2026-07-17    hits 674 -> 658 (-16)   cells 1,510 -> 1,490  (20 cells spared)
#      CUR3K_2026-08-11     hits 319 -> 298 (-21)   cells   528 ->   500  (28 cells spared)
#      CUR3K_2026-08-07     hits 329 -> 308 (-21)   cells   563 ->   535  (28 cells spared)
#      NA1_EU1_2026-01-08   hits 1,235 -> 1,220 (-15) cells 3,123 -> 3,104 (19 cells spared)
#      NA1_EU1_2025-12-09   hits 1,325 -> 1,305 (-20) cells 3,336 -> 3,314 (22 cells spared)
#  Spared cells by field on CUR3K_2026-08-11: propertyPlantEquipmentNet 9, totalLiabilities 9,
#  totalStockholdersEquity 7, totalAssets 2, totalCurrentAssets 1.  Hits dropped by relation:
#  ppe_within_assets 10, balance_sheet_identity 8, current_assets_within_assets 2,
#  current_liabilities_within_liabilities 1.
#  THE WORKED CASE, so "spared" is a fact and not a hope.  `081580.KQ` 2020-10 is one of the
#  three Korean KOSDAQ names the `ppe_within_assets` note already describes as "totalAssets is
#  the 1,000x-too-small cell the identity limb also flags".  BEFORE: the spike rule refuses
#  `totalAssets`, and on the same pre-blanking frame `balance_sheet_identity` divides by that
#  same corrupt `totalAssets` and blanks `totalLiabilities` and `totalStockholdersEquity`, while
#  `ppe_within_assets` divides by it and blanks `propertyPlantEquipmentNet` -- four cells, three
#  of them sound.  AFTER: only `totalAssets` is refused, by the producer whose evidence actually
#  names it.  Three sound cells recovered on one row.
#
#  IT ALSO PARTLY RESOLVES THE MUTUAL EIGHT, as a side effect and not by design: when a spike
#  hit is present it breaks the tie for every relation on that row, so the mutual incidence
#  falls too -- 4 -> 0, 50 -> 32, 52 -> 34, 16 -> 0, 20 -> 0 on the five panels in the order
#  above.  The residual is the rows where two containment relations fire with NO spike witness,
#  and there ordering genuinely cannot help.
#  ---- Q-94: THE REMAINING EIGHT, DECIDED.  THE UNION STANDS, AND HERE IS WHY ------------
#  THE ESCALATED QUESTION: when two containment/identity producers fire on the same row and
#  their refused-field sets INTERSECT, should the pass refuse the INTERSECTION -- the field
#  both name -- instead of the UNION?  (With `reads == refuses` for every relation in this
#  table, "the intersection of their named fields" and "the field both name" are the SAME rule;
#  they were escalated as two options and are one.)
#
#  ANSWER: NO, FOR ALL FOUR PAIRS -- AND IT IS AN ADJUDICATION, NOT A PREFERENCE.  Measured
#  over five panels [CUR3K 2026-08-11 61,255 rows / 2,624 sources; CUR3K 2026-08-13 61,354 /
#  2,629; NA1_EU1 2026-01-08 211,978 / 9,012; NA1_EU1 2026-01-09 186,722 / 8,106; NA1_EU1
#  2025-12-10 215,288 / 9,155], rows on which BOTH members of a pair fire:
#      PAIR (both directions are the same rows)                 pre-guard   post-guard
#      balance_sheet_identity <-> current_liab_within_liab            12         12
#      balance_sheet_identity <-> current_assets_within_assets        16          8
#      balance_sheet_identity <-> ppe_within_assets                   28          6
#      current_assets_within_assets <-> ppe_within_assets             19          6
#  "post-guard" is after `_drop_relation_hits_the_spike_rule_already_explained`, which already
#  breaks the tie wherever the spike rule has a verdict.  The eight directed couplings in the
#  table above are these four pairs read both ways.
#
#  *** THE RESIDUAL POPULATION IS ONE SOURCE.  Twelve rows across the five panels carry two or
#  more firing relations, and every one of them is `ALAQU.PA` -- the SAME six rows, on both
#  CUR3K panels, and ZERO such rows on all three NA1_EU1 panels.  So the intersection rule
#  would be a semantics change to the whole pass, decided by six rows of one nano-cap. ***
#
#  AND ON THOSE SIX ROWS THE INTERSECTION IS WRONG, WHICH IS THE ACTUAL FINDING.  ALAQU.PA's
#  defect is MULTI-CELL: `totalAssets` AND `totalLiabilities` are both divided by 1,000 while
#  `totalStockholdersEquity`, `totalCurrentAssets` and `totalCurrentLiabilities` are full-scale.
#  Read 2015-10-01 (values verbatim):
#      A       8,309          L    5,557.8        E   2,751,580
#      TCA 7,312,510          TCL  5,546,770      PPE   148,596
#  A x 1000 = 8.31e6 and L x 1000 + E = 5.56e6 + 2.75e6 = 8.31e6 -- the identity closes EXACTLY
#  when BOTH of A and L are multiplied back, and closes for neither alone.  The intersection
#  rule therefore fails in both of its two available shapes:
#    * bsi + cl_in_l (2014-10, 2015-04).  Global intersection = {totalLiabilities}, so the rule
#      refuses `totalLiabilities` and SPARES `totalAssets`.  But `totalAssets` is
#      independently indicted on the same row by the producers' own evidence: A = 7,914 against
#      L + E = 2.93e6, and TCA = 7.06e6 exceeds A by 892x.  THAT IS AN OVER-SPARE, and it is
#      the exact failure mode the escalation asked about.
#    * bsi + ca_in_a + cl_in_l + ppe_in_a (2015-10, 2016-04, 2017-04) and bsi + ca_in_a +
#      cl_in_l (2016-10).  Global intersection = EMPTY.  A naive global intersection refuses
#      NOTHING and the refusal disappears entirely -- strictly worse than the coupling.
#  A PAIRWISE variant (each relation refuses the union of its intersections with the others)
#  was built and measured: it spares 21 cells per CUR3K panel -- totalStockholdersEquity 6,
#  totalCurrentLiabilities 6, totalCurrentAssets 4, propertyPlantEquipmentNet 3, totalAssets 2
#  -- and keeps 10 (totalLiabilities 6, totalAssets 4).  The two spared `totalAssets` cells are
#  the adjudicated over-spare above; on the alternating rows (2014-10, 2016-10) `PPE` is ALSO
#  divided by 1,000 -- it escapes `ppe_within_assets` only because A is scaled by the same
#  factor, which the ratio cancels -- so some of the spared TCA/TCL/PPE cells are corrupt too.
#
#  WHY THE INTERSECTION FAILS **IN PRINCIPLE** HERE, not just on this name: the rule's premise
#  is that ONE corrupt cell explains both contradictions.  On a MULTI-CELL scale break it does
#  not, and a multi-cell break is the common shape -- the same fact that makes the spike rule
#  blind on contiguous corruption (see the rejected neighbour-relative ramp guard, and the
#  ALMDG.PA note below where two consecutive rows are corrupt).
#
#  PER PAIR, THEN, WITH THE REASON:
#    bsi <-> cl_in_l          UNION.  Both of its measured rows are the adjudicated over-spare:
#                             the intersection is {totalLiabilities} and it spares a
#                             `totalAssets` the same row's other numbers indict.
#    bsi <-> ca_in_a          UNION.  Never fires alone on the measured population -- always
#                             inside a 3- or 4-relation row whose global intersection is EMPTY,
#                             where the rule has no answer.
#    bsi <-> ppe_in_a         UNION.  Same, and additionally `PPE` is itself corrupt on two of
#                             the rows where the relation does NOT fire, so sparing it on the
#                             rows where it does would be sparing a cell we can show is wrong.
#    ca_in_a <-> ppe_in_a     UNION.  Intersection {totalAssets} is the one case that looks
#                             right in isolation -- but it never occurs in isolation here, and
#                             refusing only `totalAssets` would leave the 892x TCA excess
#                             unremarked while `data_quality` reads TCA as sound.
#  A CONDITIONAL FORM WAS ALSO MEASURED AND IS NOT SHIPPED: refuse the intersection only when
#  repairing that field via the identity (A* = |L+E|) clears every other firing relation on the
#  row -- a genuine joint-explanation test rather than a coincidence of labels.  It holds on
#  ZERO of the twelve rows, so it would ship as a no-op with an unmeasured false-spare surface.
#  Recorded so the next reader does not rebuild it.
#
#  WHAT NONE OF THIS SETTLES: the union's collateral damage is REAL and is not being denied.
#  `ppe_within_assets` still blanks a sound `propertyPlantEquipmentNet` off a corrupt
#  `totalAssets` wherever the spike rule has no verdict.  What the measurement says is that the
#  proposed remedy is worse on the only population that exists, not that there is no problem.
#  `test_input_sanity.test_the_UNION_stands_on_the_mutual_containment_pairs` pins the
#  adjudication as an executable fixture, so an intersection patch cannot ship silently.
#
#  THE SECOND DIRECTION, SWEPT.  This guard runs BEFORE
#  `_drop_price_scale_on_already_refused_equity`, and the order is load-bearing: that guard asks
#  "did another producer refuse this row's equity", and dropping a `balance_sheet_identity` hit
#  can REMOVE the only such refusal, so a price-scale hit that used to be dropped now STANDS.
#  MEASURED: +2 price-scale hits on NA1_EU1_2026-01-08 (596 -> 598) and +2 on NA1_EU1_2025-12-09
#  (633 -> 635); zero change on the other three panels.  That is the CORRECT outcome, not a
#  regression -- the equity was never independently condemned, only condemned by a verdict that
#  itself rested on a corrupt `totalAssets` -- but it is a real behaviour change and is reported
#  rather than absorbed.  Run in the other order the guard would read a stale hit set.
#  NO NEW EJECT PATH, checked in both directions: a dropped hit means a cell keeps its RAW
#  value, and `_limb_fails` reads a raw value, not a blank, so no primary limb newly sees an
#  absence.  The only field where that could bite is `totalAssets` under `SANITY_IMPOSSIBLE`
#  (`<= 0`), and a hit is dropped ONLY when the spike rule refused that same field -- which
#  leaves it blanked AND stamped, so `refused_fields_mask` still subtracts it.
#  `test_the_coupling_guard_does_not_change_which_sources_are_EJECTED` pins that.
#
#  WHAT THIS GUARD CANNOT DETECT: it is keyed on a field a spike hit NAMES, so a corrupt cell
#  the spike rule misses -- which is every source's newest and oldest row, 8.6% of panel rows --
#  leaves its coupling wide open.  The guard makes the ordering honest where evidence exists; it
#  does not manufacture evidence.
IMPOSSIBLE_RELATION_READS = {
    #  DERIVED FROM THE TABLE, never typed alongside it: a relation reads exactly its numerator
    #  and denominator fields.  A new relation is therefore covered by the guard the moment it
    #  is added to `IMPOSSIBLE_RELATIONS`, which is the failure mode the price-scale note calls
    #  "re-arms silently the moment any future relation names a primary field".
    name: tuple(num_f) + tuple(den_f)
    for name, num_f, den_f, _factor, _two_sided, _refuse in IMPOSSIBLE_RELATIONS
}


def _drop_relation_hits_the_spike_rule_already_explained(hits, verbose=False):
    """Drop a containment/identity hit whose READ field the spike rule refused on that row.

    Q-72.  See the block above `IMPOSSIBLE_RELATION_READS` for the measured per-coupling
    incidence, which nine of the seventeen this closes, why the other eight are left, and the
    second-direction sweep.

    ASYMMETRIC AND ACYCLIC, for the same reason
    `_drop_price_scale_on_already_refused_equity` is: the spike rule refuses only the one field
    its own evidence names and reads none of the sibling fields, so it has no collateral and is
    never itself a drop target.  The containment relations refuse BOTH legs and assert nothing
    about which is sound -- so when a spike hit names one of those legs, the OTHER leg's
    blanking is collateral off a cell this same pass has condemned.
    """
    if hits is None or not len(hits) or 'relation' not in getattr(hits, 'columns', []):
        return hits
    rel = hits['relation'].astype(str)
    is_spike = rel.str.startswith(SCALE_SPIKE_RELATION_PREFIX)
    if not bool(is_spike.any()):
        return hits
    #  {row: fields the SPIKE rule refused on it}
    spiked = {}
    for h in hits[is_spike].itertuples(index=False):
        spiked.setdefault(h.row, set()).update(h.fields or ())
    if not spiked:
        return hits
    reads = IMPOSSIBLE_RELATION_READS
    drop = pd.Series(
        [(r in reads) and bool(set(reads[r]) & spiked.get(row, set()))
         for r, row in zip(rel, hits['row'])],
        index=hits.index).fillna(False)
    n = int(drop.sum())
    if not n:
        return hits
    if verbose:
        print('INPUT SANITY: %d relation hit(s) DROPPED -- a field the relation DIVIDES BY or '
              'SUMS was already refused on that row by the isolated-scale-spike rule, which '
              'names one cell rather than a contradictory pair, so the relation\'s other leg '
              'would have been blanked off a number this pass has itself rejected.'
              % n, flush=True)
    return hits[~drop].reset_index(drop=True)


#  The one field the price-scale rule DIVIDES BY that another producer in the same pass can
#  reject.  Named once, here, so the guard below and the rule's own commentary cannot drift.
PRICE_SCALE_DIVISOR = 'totalStockholdersEquity'


def _drop_price_scale_on_already_refused_equity(hits, verbose=False):
    """Remove price-scale hits whose row has ALREADY had its equity refused by another rule.

    THE PREMISE THIS ENFORCES WAS PROSE ONLY UNTIL NOW, AND IT IS THE PREMISE THE WHOLE
    ONE-SIDED DESIGN RESTS ON.  `price_scale_hits` refuses the market-cap side and NOT the
    balance sheet, on the stated ground that `totalStockholdersEquity` "already carries two
    guards in this module and runs continuous across every adjudicated break".  But all three
    producers are computed on the SAME PRE-BLANKING FRAME, so the rule divided by raw equity
    even on rows where `balance_sheet_identity` or the spike rule had -- in the very same call
    -- already declared that equity contradictory.  The rule was citing guards it then ignored.

    WHAT THAT COST, on a row with a SOUND price side and an inflated equity: four cells
    (`price`, `marketCap`, `bookValuePerShare`, `earningsYield`) refused on the strength of a
    number the pass had already rejected, each scoring as a FAIL in `calcScore.calcByTier` --
    3.80 of 17.85 of the Stage-1 gate, for no evidential reason.

    THE TWO RULES ARE POSITIVELY COUPLED, NOT INDEPENDENT, so this is a region and not a
    corner: with assets and liabilities sound and equity inflated by k, the identity (factor
    100) fires around k >~ 200 for a normal equity/assets ~ 0.5, while `marketCap/equity <
    0.02` needs only k >~ 50-150 at an ordinary price/book of 1-3.  Every sufficiently large
    inflated-equity break therefore manufactured a price-scale hit mechanically.

    DROPPING, NOT DOWNGRADING, and only this direction.  A row whose equity is already refused
    needs no second opinion from a rule that divides by it; the balance-sheet cells stay
    refused, because the producer that judged them is unaffected.  This is deliberately NOT
    symmetric -- the price side has no rule vouching for it, so a price-scale hit on a row with
    SOUND equity still stands.

    IT IS THE ONLY COUPLING THAT CAN FALSIFY A PRODUCER'S OWN PREMISE, AND THAT -- NOT THE
    FIELD FAMILY -- IS THE LINE.  A derived sweep finds 19 read/refuse couplings; 17 are
    pre-existing among the identity relations and the spike rule.  An earlier version of this
    note drew the line at "the other seventeen stay inside the balance sheet", and that does
    not survive pressure: `ppe_within_assets` can blank a perfectly sound
    `propertyPlantEquipmentNet` off a corrupt `totalAssets`, which is collateral damage to a
    sound cell however the fields are grouped.
    THE DISTINCTION THAT HOLDS IS ABOUT PREMISES.  The seventeen are SYMMETRIC containment
    tests: each says "these two numbers contradict each other" and refuses BOTH, asserting
    nothing about which is sound -- so a second rule rejecting one of them cannot contradict
    anything the first claimed.  The price-scale rule is the only producer whose design
    ASSERTS that one leg is sound and refuses only the other, on the strength of guards it
    names.  It is therefore the only one a coupling can FALSIFY: when those guards fire, the
    premise the asymmetry rests on is gone and the rule was still acting on it.  That is why
    this one is closed and the other seventeen are reported rather than changed.
    """
    if hits is None or not len(hits) or 'relation' not in getattr(hits, 'columns', []):
        return hits
    ps = hits['relation'] == PRICE_SCALE_RELATION
    if not bool(ps.any()):
        return hits
    #  Rows any OTHER producer refused the divisor on.
    other = hits[~ps]
    bad_rows = {h.row for h in other.itertuples(index=False)
                if PRICE_SCALE_DIVISOR in (h.fields or ())}
    if not bad_rows:
        return hits
    drop = ps & hits['row'].isin(bad_rows)
    n = int(drop.sum())
    if n and verbose:
        print('INPUT SANITY: %d price-scale hit(s) DROPPED -- their `%s` was already refused '
              'by another rule on the same row, so the divisor the price-scale test rests on '
              'is one this pass has itself rejected.' % (n, PRICE_SCALE_DIVISOR), flush=True)
    return hits[~drop].reset_index(drop=True)


def refuse_impossible_cells(df, date_col='date', source_col='source', verbose=False,
                            witness_stats=None, witness_available=True):
    """Replace every cell a relation contradicts with NaN.  Returns (frame, report).

    THIS IS AN ABSTENTION, NOT AN EJECTION.  The row stays, the source stays, the name still
    scores on everything the refused cells do not feed; the metrics that DO read them become
    NaN and are reported as 'data-incomplete: dig-deeper' by the same machinery the Beneish
    base guards already use.  It never deletes a row and never touches a source's membership.

    BOTH SIDES OF A VIOLATED RELATION ARE REFUSED, deliberately.  When
    `totalCurrentLiabilities` is 982,186x `totalLiabilities`, the panel does not say which of
    the two is wrong -- and using either one as if it were the sound half is exactly the
    assumption that produced the finding in the first place.  Abstaining on both is the
    honest reading of "these numbers contradict each other".

    `df` may hold one source (the live call site, inside the fetch loop) or many (a saved
    panel); the spike rule is applied PER SOURCE either way.

    `witness_stats` / `witness_available` are forwarded to `price_scale_hits`; the replay
    (`getData_fmp.sanitize_loaded_panel`) sets them so a saved panel reads the fetch's witness.

    UNTOUCHED ROWS ARE RETURNED BIT-IDENTICAL, stamp columns included (fix 2026-12-15): the
    stamps are written on refused rows only.  The merge used to rewrite the whole column and
    turn every NaN stamp into '' (~279k rows of the 12-15 panel on replay).
    """
    if df is None or len(df) == 0:
        return df, pd.DataFrame([], columns=_SANITY_REPORT_COLS)
    #  POSITIONAL INTERNALLY (review S9).  `ratio.loc[idx]` and `out.at[...]` assume UNIQUE
    #  labels; on a duplicated index they raise `TypeError: cannot convert the series to
    #  <class 'float'>`.  In the fetch that is caught by the per-ticker guard, so the ticker
    #  would keep its RAW values with a warning -- the abstention silently not happening, which
    #  is the worst of the three outcomes.  The caller's index is restored before returning, so
    #  no caller sees a reindexed frame.
    _orig_index = df.index
    df = df.reset_index(drop=True)
    #  THREE RULE PRODUCERS, ALL POSITIONALLY INDEXED AGAINST THE SAME RESET FRAME:
    #  cross-field impossibility at one instant, the isolated scale spike along TIME, and
    #  the price-scale contradiction.  The third is per-ROW and needs no neighbours, so it
    #  runs on the whole frame like the first rather than per source like the spike rule.
    parts = [impossible_relation_hits(df),
             price_scale_hits(df, source_col=source_col, witness_stats=witness_stats,
                              witness_available=witness_available)]
    if source_col in df.columns and df[source_col].nunique() > 1:
        for _, sub in df.groupby(source_col, sort=False):
            parts.append(scale_spike_hits(sub, date_col=date_col))
    else:
        parts.append(scale_spike_hits(df, date_col=date_col))
    parts = [p for p in parts if len(p)]
    if not parts:
        if verbose:
            print('INPUT SANITY: 0 cell(s) refused -- no cross-field impossibility in '
                  '%d row(s).' % len(df), flush=True)
        df.index = _orig_index
        return df, pd.DataFrame([], columns=_SANITY_REPORT_COLS)
    hits = pd.concat(parts, ignore_index=True)
    #  Position of each row among the rows sharing its (source, date), in frame order.
    _occ = {}
    if source_col in df.columns and date_col in df.columns:
        _seen = {}
        for _i, _s, _d in zip(df.index, df[source_col].astype(str),
                              pd.to_datetime(df[date_col], errors='coerce')):
            _k = (_s, _d)
            _occ[_i] = _seen.get(_k, 0)
            _seen[_k] = _occ[_i] + 1
    #  ORDER IS LOAD-BEARING (Q-72).  The spike-priority guard runs FIRST because the
    #  equity guard below asks "did another producer refuse this row's equity", and dropping a
    #  `balance_sheet_identity` hit can remove the only such refusal.  Run the other way round,
    #  the equity guard would answer from a hit set that no longer ships.  Measured effect of
    #  the coupling: +2 price-scale hits on each NA1_EU1 panel, 0 on the other three.
    hits = _drop_relation_hits_the_spike_rule_already_explained(hits, verbose=verbose)
    hits = _drop_price_scale_on_already_refused_equity(hits, verbose=verbose)
    #  EVERY PRODUCER MUST OFFER THE COLUMN, or `itertuples` yields rows with no `level`
    #  attribute for the ones that do not and the report's own column goes ragged.  Filled with
    #  '' rather than NaN so the CSV reads as "no level" and not as a missing measurement.
    if 'level' not in hits.columns:
        hits['level'] = ''
    else:
        hits['level'] = hits['level'].fillna('')
    out = df.copy()
    rec = []
    refused_by_row = {}
    level_by_row = {}
    for h in hits.itertuples():
        for f in h.fields:
            if f not in out.columns:
                continue
            #  READ THE ORIGINAL VALUE FROM `df`, NOT FROM `out` (review S4).  `out` is the
            #  frame this loop is ALREADY MUTATING, so a cell refused by two relations had its
            #  value logged as NaN by the second -- 29 of 326 records on the 2026-08-13 panel,
            #  including every ALAQU.PA containment row and RDZN's spike row.  That defeats the
            #  CSV's whole purpose, which is that a refusal can be ARGUED WITH.
            rec.append({'source': (df.at[h.row, source_col]
                                   if source_col in df.columns else ''),
                        'date': (df.at[h.row, date_col] if date_col in df.columns else ''),
                        #  OCCURRENCE INDEX WITHIN (source, date).  `(source, date)` IS NOT
                        #  UNIQUE on this panel -- 296 duplicate-key rows over 76 sources on
                        #  the 2026-08-11 CUR3K panel -- so a restore map keyed on it alone
                        #  COLLAPSES when both twins are refused and hands twin 0 twin 1's
                        #  numbers.  That is not harmless: `check_price_sanity`'s step check
                        #  compares ADJACENT market caps, so a borrowed value can create or
                        #  suppress a break and therefore a whole prefix deletion.
                        'occ': _occ.get(h.row, 0),
                        'relation': h.relation, 'ratio': h.ratio, 'field': f,
                        'value': df.at[h.row, f],
                        'level': getattr(h, 'level', '') or ''})
            out.at[h.row, f] = np.nan
            refused_by_row.setdefault(h.row, set()).add(f)
            _lvl = getattr(h, 'level', '') or ''
            if _lvl:
                level_by_row.setdefault(h.row, set()).add(_lvl)
    #  STAMP WHAT WAS REFUSED, so a downstream reader can tell an abstention from an absence.
    #  Merged with any existing value rather than overwritten: this function is idempotent by
    #  design (a refused cell is already NaN, so no relation fires on it a second time) and
    #  `data_quality.filter_invalid_data` runs TWICE on the live path.
    #  ONLY THE REFUSED ROWS ARE WRITTEN (fix 2026-12-15).  An existing column keeps every
    #  other row exactly as it was -- NaN stays NaN, '' stays '' -- so a replay leaves an
    #  untouched row bit-identical, as `sanitize_loaded_panel` promises.  A column CREATED
    #  here is '' on the other rows, unchanged from before (the per-ticker fetch path).
    if refused_by_row:
        existing = (out[SANITY_REFUSED_COLUMN].astype('object')
                    if SANITY_REFUSED_COLUMN in out.columns
                    else pd.Series('', index=out.index, dtype='object'))
        for row, fields in refused_by_row.items():
            prev = {t for t in refused_stamp(existing.at[row]).split(_SANITY_REFUSED_SEP) if t}
            existing.at[row] = _SANITY_REFUSED_SEP.join(sorted(prev | fields))
        out[SANITY_REFUSED_COLUMN] = existing
    #  THE LEVEL STAMP (Q-74), in its OWN column -- see `SANITY_REFUSAL_LEVEL_COLUMN` for why it
    #  is not folded into the field list.  Merged with any existing value on the same
    #  idempotence grounds as the field stamp above.
    if level_by_row:
        _ex = (out[SANITY_REFUSAL_LEVEL_COLUMN].astype('object')
               if SANITY_REFUSAL_LEVEL_COLUMN in out.columns
               else pd.Series('', index=out.index, dtype='object'))
        for row, levels in level_by_row.items():
            prev = {t for t in refused_stamp(_ex.at[row]).split(_SANITY_REFUSED_SEP) if t}
            _ex.at[row] = _SANITY_REFUSED_SEP.join(sorted(prev | levels))
        out[SANITY_REFUSAL_LEVEL_COLUMN] = _ex
    report = pd.DataFrame(rec, columns=_SANITY_REPORT_COLS)
    if verbose and len(report):
        print('INPUT SANITY: refused %d cell(s) on %d row(s) across %d source(s) -- the '
              'vendor numbers contradict each other, so the metrics reading them ABSTAIN '
              'rather than score a corrupt value.'
              % (len(report), hits['row'].nunique(), report['source'].nunique()), flush=True)
        for rel, k in report['relation'].value_counts().items():
            print('    %-46s %5d cell(s)' % (rel, k), flush=True)
        #  THE LEVEL BREAKDOWN (Q-74).  Printed only when a producer records one, and printed
        #  as ROWS rather than cells because the level is a property of the row's refusal, not
        #  of each of the four cells it blanks.
        _lv = report[report['level'].astype(str) != '']
        if len(_lv):
            _rows = _lv.drop_duplicates(['source', 'date', 'occ', 'relation'])
            print('    by level (rows, not cells -- one level per refused row):', flush=True)
            for lv, k in _rows['level'].value_counts().items():
                print('        %-38s %5d row(s) over %4d source(s)'
                      % (lv, k, _rows.loc[_rows['level'] == lv, 'source'].nunique()),
                      flush=True)
    out.index = _orig_index
    return out, report
