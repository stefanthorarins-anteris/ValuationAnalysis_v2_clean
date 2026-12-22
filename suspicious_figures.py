"""SUSPICIOUS FIGURES -- a detector and a report, nothing more (CEO, 2026-12-22).

WHAT IT DOES.  Over each company's newest `WINDOW_ROWS` (8) statement rows -- the Stage-1 scoring
window, INCLUDING the newest row -- it looks for figures that are probably wrong, and writes them
down.  It changes NOTHING: no value is blanked, no score, rank or list membership moves.  That is
deliberate.  In Stage-1 a missing value scores as a FAIL, so blanking a suspect figure would punish
the company for its vendor's mistake.  Whether to go on and CORRECT values is a separate decision,
taken on the impact measurement in the build note, not here.

THREE CLASSES OF FINDING.

  CONTRADICTION -- figures of the SAME period that do not add up.  The line says they do not add
  up and gives them; it does NOT name which one is wrong unless the row proves it (review M1).
    gp_equals_revenue   gross profit equals revenue while cost of revenue is material
    gp_above_revenue    gross profit above revenue (named: cost reported negative, when it is)
    gp_mismatch         gross profit, revenue and cost of revenue do not add up
    fcf_mismatch        free cash flow is not operating cash flow + capital spending AS REPORTED
    interest_vs_debt    one period's interest expense implausible against its total debt (the
                        largest of this and the adjacent periods, review M2)
    eps_vs_net_income   earnings per share x shares far from net income
  BREAK -- one figure far out of line with the company's OWN other periods AND material against
  its size.  These MAY BE REAL (a reclassification, an acquisition, a split) and say so.
    break_<field>       interest expense, D&A, SG&A, revenue, shares, total debt
    break_cost_ratio    cost of revenue as a share of revenue (says how revenue and cost each moved)
    capex_positive      capital spending reported positive where the company usually reports it
                        negative -- a year-to-date true-up can do this (review H1).  No value is
                        implied, and FCF that agrees with it is not a contradiction.
  GAP -- gross profit and cost of revenue BOTH reported as zero while revenue is not and the
  company reports them in its other periods: missing data, not a contradiction.

THE TIGHTENINGS (each measured in the build note, reports/suspicious-figures-build-2026-12-22):
    financial    banks and insurers (the sector map's financial sectors) skip the rules whose
                 relation is undefined for them: the gross-profit rules, the cost-ratio break,
                 interest-against-debt (a bank's interest is on deposits, not on `totalDebt`)
                 and the revenue break (their revenue swings with markets, review H2).
                 Companies with no usable sector are not excluded; the CSV says which
                 (`sector_known`) and how many.
    semiannual   interest against debt is ANNUALISED with the company's own rows-per-year, so a
                 half-year's interest is not read as a quarter's.
    materiality  a finding must matter against the company's size: `MATERIAL_SHARE` of its scale
                 (its median revenue, or 2% of its median total assets if larger).
    convention   a relation must HOLD in the company's own other periods for its failure in one
                 period to be a finding.  A gap that is there in every period is the vendor's
                 definition for this company, not a wrong figure.  For breaks: at most
                 `BREAK_MAX_ROWS` (2) periods out of line (more is a second level, not an odd
                 period), and for debt and interest only an ISOLATED period, never the newest or
                 oldest row -- those two move with financing, and at the window's edge a real
                 step (an acquisition, a raise, a pay-down) looks exactly like a break.

HOW OFTEN IT IS RIGHT.  The cold review's sample (20 + 20, seed 20261222, taken BEFORE the review
fixes, judged against neighbouring rows, not filings): contradictions 14 clearly wrong figures,
2 probably real, 4 unclear; breaks 5 wrong, 10 probably real, 5 unclear.  Breaks are therefore
"something odd", about half of them real events, and every break line says "may be real".  Debt
breaks are DEMOTED (CSV only, no deck line).  A finding on a field no score reads (SG&A, the
statement EPS) is CSV only too (`scored`, `deck` columns); SG&A and D&A do feed the Beneish
M-score shown on the page, which is listed under `other_readers`.

WHO READS THE FIELD.  Each finding lists the Stage-1 criteria and Stage-2 metrics that read the
field (directly or through a vendor ratio built from it) -- `FIELD_READERS`, pinned against
createDicts / stage2_metrics by the tests so it cannot drift silently.

SWITCH AND FAILURE.  `ENABLED = True`.  `run` never raises: a failure prints a loud line, writes
a DETECTOR_FAILED row to the CSV and returns a `failed` summary, and the run goes on.  OFF writes
nothing and adds nothing.
"""
import os

import numpy as np
import pandas as pd

import reporting_period as rp

#  THE SWITCH.  Read at call time so a test or a replay can flip it.
ENABLED = True

#  The Stage-1 scoring window: head(8) rows, unscaled for half-yearly filers (calcScore).
WINDOW_ROWS = 8

CLASS_CONTRADICTION = 'contradiction'
CLASS_BREAK = 'break'
#  A GAP: figures reported as zero where the company reports them elsewhere -- missing data, not a
#  contradiction and not a break (review M1: "both reported as zero").
CLASS_GAP = 'gap'

#  The figures a multi-figure rule involves.  A contradiction does not say WHICH figure is wrong
#  unless the row proves it (review M1), so its `field` lists all of them and its readers are the
#  union of theirs.
F_GP = 'grossProfit; revenue; costOfRevenue'
F_FCF = 'freeCashFlow; netCashProvidedByOperatingActivities; capitalExpenditure'
F_EPS = 'netIncomePerShare; weightedAverageShsOut; netIncome'
F_EPS_STMT = 'eps; weightedAverageShsOut; netIncome'

STEP_FINANCIAL = 'financial'
STEP_SEMIANNUAL = 'semiannual'
STEP_MATERIALITY = 'materiality'
STEP_CONVENTION = 'convention'
STEPS_ALL = (STEP_FINANCIAL, STEP_SEMIANNUAL, STEP_MATERIALITY, STEP_CONVENTION)

# ---- thresholds -------------------------------------------------------------------------
EQUAL_TOL = 0.001          # "equal" = within 0.1% of revenue
MISMATCH_SHARE = 0.05      # an identity off by more than 5% of revenue (of scale for FCF)
MATERIAL_SHARE = 0.05      # a break must move the figure by 5% of the company's scale
ASSET_SCALE = 0.02         # scale = max(median |revenue|, 2% of median |total assets|)
CONVENTION_SHARE = 0.01    # the relation "holds" when its median gap elsewhere is under 1%
MIN_OTHER_ROWS = 3         # a company's "other periods" need at least 3 usable rows
INTEREST_RATE_MAX = 1.00   # annualised interest above 100% of total debt is implausible
INTEREST_SELF_MULT = 3.0   # ... AND 3x the company's own usual interest
EPS_FACTOR = 5.0           # EPS x shares vs net income off by 5x either way
BREAK_FACTOR = 5.0         # a break is 5x (or 1/5) the company's own median
COST_RATIO_SHIFT = 0.30    # cost/revenue moved by 30 points AND
COST_RATIO_FACTOR = 3.0    # by 3x (or 1/3) against the company's own median ratio

BREAK_MAX_ROWS = 2         # at most 2 periods of the window out of line (else a regime)
STOCK_FIELDS = ('totalDebt',)   # a stock's break must be material against TOTAL ASSETS
SPIKE_ONLY_FIELDS = ('interestExpense', 'totalDebt')   # isolated periods only (see scan)
#  DEMOTED: kept in the CSV, NOT given a line on the deck page.  A debt break was a real step
#  (a raise, a pay-down, an acquisition) in about half the hand-checked cases even after the
#  isolated-period rule (build note, section 3).
DECK_DEMOTED_RULES = ('break_totalDebt',)
#  Breaks that banks and insurers skip (review H2: 73 of 323 revenue breaks were at financials,
#  whose revenue swings with markets).
FINANCIAL_SKIP_BREAKS = ('revenue',)

BREAK_FIELDS = ('interestExpense', 'depreciationAndAmortization',
                'sellingGeneralAndAdministrativeExpenses', 'revenue', 'weightedAverageShsOut',
                'totalDebt')

CSV_NAME = 'SuspiciousFigures_%s.csv'
#  `implied`: for a contradiction, what the same row's OTHER figures give for the first listed
#  field (gross profit = revenue - cost; FCF = CFO + capex as reported; EPS = net income / shares)
#  -- an arithmetic consequence, not a claim that the first field is the wrong one; blank where
#  the row implies nothing (interest, a negative cost).  For a break, the company's usual level;
#  blank for positive capex, where no value is implied (review H1).
CSV_COLUMNS = ('status', 'source', 'date', 'period_end', 'row', 'newest_row', 'rule', 'rule_class', 'field',
               'value', 'implied', 'measure', 'plain', 'stage1_readers', 'stage2_readers',
               'other_readers', 'scored', 'deck', 'reporting_frequency', 'financial',
               'sector_known', 'note')

#  field -> (Stage-1 criteria, Stage-2 metrics, other readers).  "(via X)" = read through the
#  vendor ratio X, which the vendor builds from this field.  Pinned by the tests against
#  createDicts.getDicts() and stage2_metrics.STAGE2_METRIC_SPEC.
_VIA_GPM = ' (via grossProfitMargin)'
_VIA_FCF = ' (via freeCashFlow)'
#  Not a score: the Beneish M-score SHOWN on the deck page reads these fields (review L3).
_MSCORE = 'Beneish M-score on the deck page'
FIELD_READERS = {
    'grossProfit': (('dGrossProfitToAssets', 'dGrossProfit', 'mGrossProfitMargin' + _VIA_GPM,
                     'dGrossProfitMargin' + _VIA_GPM),
                    ('grossProfitMargin' + _VIA_GPM, 'Piotroski' + _VIA_GPM), (_MSCORE,)),
    'costOfRevenue': ((), (), ()),
    'revenue': (('mSalesToMarketCap', 'dSalesToInventory', 'dSalesToAssets', 'dRevenue',
                 'mGrossProfitMargin' + _VIA_GPM, 'dGrossProfitMargin' + _VIA_GPM,
                 'mNetProfitMargin (via netProfitMargin)'),
                ('revenueGrowth', 'Altman-Z', 'Piotroski', 'grossProfitMargin' + _VIA_GPM),
                (_MSCORE,)),
    'freeCashFlow': (('mFreeCashFlowToMarketCap', 'dFreeCashFlowToEquity'),
                     ('freeCashFlowYield', 'freeCashFlowPerShareGrowth'), ()),
    'capitalExpenditure': (('capitalExpenditureCoverageRatio (via the vendor ratio)',
                            'mFreeCashFlowToMarketCap' + _VIA_FCF,
                            'dFreeCashFlowToEquity' + _VIA_FCF),
                           ('freeCashFlowYield' + _VIA_FCF,
                            'freeCashFlowPerShareGrowth' + _VIA_FCF), ()),
    'interestExpense': (('uInterestCoverage',), ('interestCoverage',),
                        ('flag filter interest cover',)),
    'eps': ((), (), ()),
    'netIncome': (('returnOnAssets', 'CFOlessEarnings', 'dReturnOnAssets (via returnOnAssets)',
                   'mNetProfitMargin (via netProfitMargin)', 'mEarningsYield (via earningsYield)',
                   'returnOnEquity (via the vendor ratio)'),
                  ('incomeQuality', 'EPStoEPSmean', 'CycleHeat', 'earningsVsHistory', 'Piotroski',
                   'RoA (via returnOnAssets)', 'earnYield (via earningsYield)'), (_MSCORE,)),
    'netIncomePerShare': (('dNetIncomePerShare', 'dEPS', 'PEG'), (), ()),
    'weightedAverageShsOut': (('dSharesOutstanding',),
                              ('shareCountChange', 'EPStoEPSmean', 'CycleHeat', 'Piotroski',
                               'freeCashFlowPerShareGrowth'), ()),
    'depreciationAndAmortization': (('netDebtToEBITDA',), (), (_MSCORE,)),
    'sellingGeneralAndAdministrativeExpenses': ((), (), (_MSCORE,)),
    'netCashProvidedByOperatingActivities': (('CFO', 'CFOlessEarnings', 'dCFOtoMarketCap'),
                                             ('incomeQuality', 'Piotroski'), (_MSCORE,)),
    'totalDebt': (('mDebtEquityRatio (via debtEquityRatio)',
                   'netDebtToEBITDA (via the vendor ratio)'), (), ()),
}

_FIELD_WORDS = {
    'grossProfit': 'gross profit', 'costOfRevenue': 'cost of revenue', 'revenue': 'revenue',
    'freeCashFlow': 'free cash flow', 'capitalExpenditure': 'capital spending',
    'interestExpense': 'interest expense', 'eps': 'EPS', 'netIncomePerShare': 'EPS',
    'weightedAverageShsOut': 'share count', 'netIncome': 'net income', 'depreciationAndAmortization': 'D&A',
    'sellingGeneralAndAdministrativeExpenses': 'SG&A', 'totalDebt': 'total debt',
}


# ------------------------------------------------------------------------------------------
#  helpers
# ------------------------------------------------------------------------------------------
def _fmt(x):
    """A figure in plain words: 1.2bn, 308M, 29.3k, 0.45."""
    if x is None or not np.isfinite(x):
        return 'n/a'
    a = abs(x)
    for div, suf in ((1e12, 'tn'), (1e9, 'bn'), (1e6, 'M'), (1e3, 'k')):
        if a >= div:
            return '%s%.3g%s' % ('-' if x < 0 else '', a / div, suf)
    return '%.3g' % x


def _pct(x):
    return 'n/a' if not np.isfinite(x) else '%.0f%%' % (100.0 * x)


def _period(d):
    try:
        return pd.Timestamp(d).strftime('%Y-%m')
    except Exception:
        return str(d)


def _times(x):
    if x is None or not np.isfinite(x):
        return 'n/a'
    #  "1/N of" only for a real fall (below half); 0.5-1 reads as a multiple ("0.9x").
    return ('%.1fx' % x) if x >= 0.5 else ('1/%.0f of' % (1 / x)) if x > 0 else '%.2gx' % x


def _break_words(what, period, value, ratio, usual):
    """A break in plain words.  A NEGATIVE figure is called negative, not worded by size
    (review L1: "revenue (-299k) is 1/7 of the usual level" read as a small positive)."""
    if np.isfinite(value) and value < 0:
        return ('%s in %s is negative (%s) against a usual level of %s -- may be real'
                % (what, period, _fmt(value), _fmt(usual)))
    return ('%s in %s (%s) is %s the company\'s usual level (%s) -- may be real'
            % (what, period, _fmt(value),
               ('%.0fx' % ratio) if ratio >= 1 else ('1/%.0f of' % (1 / ratio)), _fmt(usual)))


def readers(field):
    """(Stage-1, Stage-2, other) readers of a field, or of every field in a '; '-joined list."""
    parts = [f.strip() for f in str(field).split(';') if f.strip()]
    out = ([], [], [])
    for f in parts:
        for k, names in enumerate(FIELD_READERS.get(f, ((), (), ()))):
            for nm in names:
                if nm not in out[k]:
                    out[k].append(nm)
    return tuple(tuple(x) for x in out)


def window(cdx_df, rows=WINDOW_ROWS):
    """Each source's newest `rows` rows, NEWEST FIRST, with `row` = 0 for the newest.

    The saved panel is oldest-first and the live build newest-first, so the order is taken from
    the dates (stable, so tied dates keep their order); unparseable dates sort last."""
    w = cdx_df.copy()
    w['_d'] = pd.to_datetime(w['date'], errors='coerce')
    w['_pos'] = np.arange(len(w))
    w = w.sort_values(['source', '_d', '_pos'], ascending=[True, False, True],
                      na_position='last', kind='mergesort')
    w['row'] = w.groupby('source', sort=False).cumcount()
    w = w[w['row'] < rows].drop(columns=['_pos'])
    return w.reset_index(drop=True)


def _num(w, f):
    if f not in w.columns:
        return pd.Series(np.nan, index=w.index, dtype='float64')
    return pd.to_numeric(w[f], errors='coerce').astype('float64')


def _loo(values, groups, fn='median', valid=None):
    """Leave-one-out per-group statistic: for each row, `fn` of the OTHER rows of its source
    (only rows where `valid`), and the count of those rows.  Windows are <= 8 rows."""
    v = np.asarray(values, dtype='float64')
    ok = np.isfinite(v) if valid is None else (np.asarray(valid, bool) & np.isfinite(v))
    codes, _u = pd.factorize(np.asarray(groups))
    pos = pd.Series(codes).groupby(codes).cumcount().values
    mat = np.full((len(_u), int(pos.max()) + 1 if len(pos) else 1), np.nan)
    mat[codes, pos] = np.where(ok, v, np.nan)
    out = np.full(len(v), np.nan)
    cnt = np.zeros(len(v), dtype='int64')
    import warnings
    for j in range(mat.shape[1]):
        rows = np.flatnonzero(pos == j)
        if not len(rows):
            continue
        m = mat.copy()
        m[:, j] = np.nan
        n = np.isfinite(m).sum(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            st = np.nanmedian(m, axis=1) if fn == 'median' else np.nanmean(m, axis=1)
        out[rows] = st[codes[rows]]
        cnt[rows] = n[codes[rows]]
    return pd.Series(out), pd.Series(cnt)


def _group_median(values, groups, valid=None):
    s = pd.Series(np.asarray(values, dtype='float64'))
    if valid is not None:
        s = s.where(np.asarray(valid, bool))
    return s.groupby(np.asarray(groups)).transform('median')


def _financial_by_source(sources, sector_map):
    """({source: is_financial}, map available, {sources with no usable sector}) by the house
    sector map (banks / insurers / REITs are financial)."""
    if sector_map is None:
        try:
            import carveOut as _co
            sector_map = _co._load_sector_map()
        except Exception:
            sector_map = {}
    sector_map = dict(sector_map or {})
    import forensicFlags as _ff
    fin = {s: bool(_ff._classify_financial(sector_map.get(s))[0]) for s in sources}
    no_sector = {s for s in sources if _sector_unknown(sector_map.get(s))}
    return fin, bool(sector_map), no_sector


def _sector_unknown(sector):
    return (sector is None or (isinstance(sector, float) and np.isnan(sector))
            or str(sector).strip() in ('', 'Unspecified', 'Unknown', 'nan', 'None'))


def _rpy_by_source(w, freq_map=None):
    if freq_map is None:
        try:
            freq_map = rp.frequency_by_source(w)
        except Exception:
            freq_map = {}
    return {s: rp.rows_per_year(freq_map, s) for s in w['source'].unique()}, freq_map


# ------------------------------------------------------------------------------------------
#  the scan
# ------------------------------------------------------------------------------------------
def scan(cdx_df, sector_map=None, freq_map=None, steps=STEPS_ALL, rows=WINDOW_ROWS):
    """All findings over every source's newest `rows` rows -> DataFrame (one row per finding).

    `steps` selects the tightenings (STEPS_ALL in production; fewer only to MEASURE what each
    one removes).  Read-only: `cdx_df` is not modified."""
    steps = set(steps)
    w = window(cdx_df, rows)
    if w.empty:
        return _empty_hits()
    src = w['source'].values
    fin_map, map_ok, no_sector = _financial_by_source(list(pd.unique(src)), sector_map)
    rpy_map, fmap = _rpy_by_source(w, freq_map)
    fin = np.array([fin_map.get(s, False) for s in src]) if STEP_FINANCIAL in steps \
        else np.zeros(len(w), bool)
    rpy = np.array([rpy_map.get(s, 4) for s in src], dtype='float64')

    rev, cost, gp = _num(w, 'revenue'), _num(w, 'costOfRevenue'), _num(w, 'grossProfit')
    cfo, capex, fcf = (_num(w, 'netCashProvidedByOperatingActivities'),
                       _num(w, 'capitalExpenditure'), _num(w, 'freeCashFlow'))
    ie, debt, ni = _num(w, 'interestExpense'), _num(w, 'totalDebt'), _num(w, 'netIncome')
    ta = _num(w, 'totalAssets')
    arev = rev.abs()
    scale = np.maximum(_group_median(arev, src, arev > 0).fillna(0),
                       ASSET_SCALE * _group_median(ta.abs(), src, ta.abs() > 0).fillna(0))
    scale = pd.Series(np.asarray(scale, dtype='float64'))
    #  The page names a period by the month it ENDED, as the rest of the deck does; `date` is the
    #  start of that calendar quarter and stays the CSV's key.
    ends = rp.period_end_month(w['periodEndDate'] if 'periodEndDate' in w.columns
                               else [None] * len(w), w['date'])
    _when = lambda i: 'the period to ' + (ends.iat[i] or 'an unknown month')
    mat_on = STEP_MATERIALITY in steps
    conv_on = STEP_CONVENTION in steps
    H = []

    def add(rule, klass, field, mask, value, expected, measure, plain_fn):
        m = np.asarray(mask.fillna(False) if hasattr(mask, 'fillna') else mask, bool)
        for i in np.flatnonzero(m):
            H.append({'source': src[i], 'date': w['date'].iat[i], 'period_end': ends.iat[i],
                      'row': int(w['row'].iat[i]),
                      'rule': rule, 'rule_class': klass, 'field': field,
                      'value': float(value.iat[i]),
                      'implied': float(expected.iat[i]) if expected is not None else np.nan,
                      'measure': float(measure.iat[i]), 'plain': plain_fn(i)})

    def holds_elsewhere(gap_share, valid):
        """The relation's median gap (share of revenue) in the company's OTHER periods is small
        -- with at least MIN_OTHER_ROWS of them.  Always True when the step is off."""
        if not conv_on:
            return pd.Series(True, index=w.index)
        med, n = _loo(gap_share.abs(), src, valid=valid)
        return (n >= MIN_OTHER_ROWS) & (med < CONVENTION_SHARE)

    pos = rev > 0
    nan_ = pd.Series(np.nan, index=w.index)
    # --- gross profit ------------------------------------------------------------------
    #  NO CULPRIT IS NAMED unless the row proves it (review M1): when gross profit, revenue and
    #  cost do not add up, the line says so and gives the figures; it does not guess which one
    #  is wrong.  `implied` is what the row's OTHER figures give for gross profit.
    gp_gap = (gp - (rev - cost)) / arev
    zero_pair = pos & (gp == 0) & (cost == 0)          # missing data, not a contradiction
    gp_valid = pos & gp.notna() & cost.notna() & ~zero_pair
    eq_rev = pos & ((gp - rev).abs() <= EQUAL_TOL * arev)
    m_eq = eq_rev & (cost > (MISMATCH_SHARE * arev if mat_on else 0)) & ~fin
    add('gp_equals_revenue', CLASS_CONTRADICTION, F_GP, m_eq, gp, rev - cost, cost / arev,
        lambda i: ('gross profit equals revenue in %s although cost of revenue is %s of revenue'
                   % (_when(i), _pct(cost.iat[i] / arev.iat[i]))))
    m_above = pos & (gp > (1 + EQUAL_TOL) * rev) & ~fin
    if mat_on:
        m_above &= (gp - rev) > MISMATCH_SHARE * arev
    #  Gross profit above revenue BECAUSE cost is reported negative (GP = revenue - cost holds):
    #  here the row does prove which figure is odd -- the negative cost (review L2).
    neg_cost = (cost < 0) & ((gp - (rev - cost)).abs() <= MISMATCH_SHARE * arev)
    add('gp_above_revenue', CLASS_CONTRADICTION, F_GP, m_above,
        gp, (rev - cost).where((cost >= 0) & (cost <= rev)), gp / arev,
        lambda i: (('gross profit (%s) is above revenue (%s) in %s because cost of revenue is '
                    'reported negative (%s)'
                    % (_fmt(gp.iat[i]), _fmt(rev.iat[i]), _when(i),
                       _fmt(cost.iat[i]))) if neg_cost.iat[i] else
                   ('gross profit (%s) is above revenue (%s) in %s'
                    % (_fmt(gp.iat[i]), _fmt(rev.iat[i]), _when(i)))))
    m_mis = gp_valid & (gp_gap.abs() > (MISMATCH_SHARE if mat_on else EQUAL_TOL)) & ~fin \
        & ~m_eq & ~m_above & ~eq_rev
    m_mis &= holds_elsewhere(gp_gap, gp_valid)
    add('gp_mismatch', CLASS_CONTRADICTION, F_GP, m_mis, gp, rev - cost, gp_gap,
        lambda i: ('gross profit (%s), revenue (%s) and cost of revenue (%s) do not add up in %s'
                   % (_fmt(gp.iat[i]), _fmt(rev.iat[i]), _fmt(cost.iat[i]),
                      _when(i))))
    #  Both reported as zero while the company reports them elsewhere: a GAP, not a contradiction.
    zp_other, zp_n = _loo(((gp != 0) | (cost != 0)).astype(float), src, fn='mean',
                          valid=pos & gp.notna() & cost.notna())
    m_zero = zero_pair & ~fin & (zp_n >= MIN_OTHER_ROWS) & (zp_other >= 0.5) if conv_on \
        else zero_pair & ~fin
    add('gp_cost_zero', CLASS_GAP, F_GP, m_zero, gp, nan_, gp,
        lambda i: ('gross profit and cost of revenue are both reported as zero in %s although '
                   'revenue is %s' % (_when(i), _fmt(rev.iat[i]))))
    # --- free cash flow and capex ------------------------------------------------------
    #  FCF is checked against the figures AS REPORTED (review H1): CFO + capex, which is
    #  CFO - |capex| for the usual negative capex and CFO + capex for a positive one.  A positive
    #  capex whose FCF agrees with it is therefore NOT a contradiction; the positive capex is
    #  reported once, as a break that may be real.
    fcf_exp = cfo + capex
    fcf_gap = (fcf - fcf_exp) / scale.where(scale > 0)
    fcf_valid = fcf.notna() & cfo.notna() & capex.notna() & (scale > 0)
    m_fcf = fcf_valid & (fcf_gap.abs() > (MISMATCH_SHARE if mat_on else 0)) \
        & ((fcf - fcf_exp).abs() > 1.0)
    m_fcf &= holds_elsewhere(fcf_gap, fcf_valid)
    add('fcf_mismatch', CLASS_CONTRADICTION, F_FCF, m_fcf, fcf, fcf_exp, fcf_gap,
        lambda i: ('free cash flow (%s), operating cash flow (%s) and capital spending (%s) do '
                   'not add up in %s' % (_fmt(fcf.iat[i]), _fmt(cfo.iat[i]), _fmt(capex.iat[i]),
                                         _when(i))))
    #  POSITIVE CAPEX: a BREAK, "may be real" -- a quarter derived from year-to-date totals can
    #  carry a true-up.  More than one positive period is allowed; the company must report it
    #  negative in most of its other non-zero periods.  No value is implied.
    neg_share, n_cx = _loo((capex < 0).astype(float), src, fn='mean',
                           valid=capex.notna() & (capex != 0))
    m_cx = (capex > 0) & ((n_cx >= MIN_OTHER_ROWS) & (neg_share > 0.5) if conv_on else True)
    if mat_on:
        m_cx &= capex > 0.005 * scale
    add('capex_positive', CLASS_BREAK, 'capitalExpenditure', m_cx, capex, nan_,
        capex / scale.where(scale > 0),
        lambda i: ('capital spending is reported positive (+%s) in %s; the company usually '
                   'reports it negative -- %s'
                   % (_fmt(capex.iat[i]), _when(i),
                      #  Exactly minus operating cash flow (126 of 532 findings on 12-15): that is
                      #  a filled-in figure's pattern, not a true-up's.
                      'it is exactly operating cash flow with the sign reversed, so it looks '
                      'filled in rather than reported' if capex.iat[i] == -cfo.iat[i] else
                      'may be real (e.g. a year-to-date true-up)')))
    # --- interest against debt ---------------------------------------------------------
    #  THE LARGEST DEBT OF THIS AND THE ADJACENT PERIODS (review M2): debt repaid during the
    #  period leaves a small period-end figure that makes normal interest look impossible.
    ann = rpy if STEP_SEMIANNUAL in steps else np.full(len(w), 4.0)
    _dg = debt.groupby(src)
    debt_ref = pd.concat([debt, _dg.shift(1), _dg.shift(-1)], axis=1).max(axis=1)
    rate = ie * ann / debt_ref.where(debt_ref > 0)
    ie_med, ie_n = _loo(ie, src, valid=ie > 0)
    m_int = (debt_ref > 0) & (ie > 0) & (rate > INTEREST_RATE_MAX) & ~fin
    if mat_on:
        m_int &= ie > 0.01 * scale
    if conv_on:
        m_int &= (ie_n >= MIN_OTHER_ROWS) & (ie > INTEREST_SELF_MULT * ie_med)
    add('interest_vs_debt', CLASS_CONTRADICTION, 'interestExpense', m_int, ie, nan_,
        ie / debt_ref,
        lambda i: ('interest expense in %s (%s) is %.1fx the company\'s total debt (%s, the '
                   'largest of this and the adjacent periods) and %.0fx its usual interest'
                   % (_when(i), _fmt(ie.iat[i]), ie.iat[i] / debt_ref.iat[i],
                      _fmt(debt_ref.iat[i]),
                      ie.iat[i] / ie_med.iat[i] if ie_med.iat[i] > 0 else np.nan)))
    # --- EPS x shares against net income ------------------------------------------------
    #  The SCORED per-share figure is `netIncomePerShare` (dEPS, dNetIncomePerShare, PEG); the
    #  statement `eps` stands in only where it is missing.  NO CULPRIT is named (review M1): the
    #  three figures do not agree, and which one is wrong is not proven by the row.
    sh = _num(w, 'weightedAverageShsOut')
    e = _num(w, 'netIncomePerShare')
    e_is_stmt = e.isna()
    e = e.fillna(_num(w, 'eps'))
    r = (e * sh) / ni
    ok = (ni != 0) & e.notna() & (sh > 0) & ((e * sh) != 0) & (np.sign(e * sh) == np.sign(ni))
    lr = np.log(r.where(ok & (r > 0)))
    m_eps = ok & (lr.abs() > np.log(EPS_FACTOR))
    if mat_on:
        m_eps &= ni.abs() > 0.01 * scale
    if conv_on:
        med, n = _loo(lr.abs(), src, valid=ok)
        m_eps &= (n >= MIN_OTHER_ROWS) & (med < np.log(1.25))
    for stmt, field in ((False, F_EPS), (True, F_EPS_STMT)):
        add('eps_vs_net_income', CLASS_CONTRADICTION, field, m_eps & (e_is_stmt == stmt), e,
            ni / sh, r,
            lambda i: ('EPS (%s) x shares (%s) is %.3gx net income (%s) in %s: the three do not '
                       'agree' % (_fmt(e.iat[i]), _fmt(sh.iat[i]), r.iat[i], _fmt(ni.iat[i]),
                                  _when(i))))
    # --- BREAKS ------------------------------------------------------------------------
    for f in BREAK_FIELDS:
        v = _num(w, f)
        v_ok = (v > 0) if f == 'interestExpense' else (v.abs() > 0)
        av = v.abs()
        med, n = _loo(av, src, valid=v_ok)
        ratio = av / med.where(med > 0)
        out = v_ok & (n >= MIN_OTHER_ROWS) & ((ratio > BREAK_FACTOR) | (ratio < 1 / BREAK_FACTOR))
        #  ONE OR TWO PERIODS, NOT A REGIME.  When more than `BREAK_MAX_ROWS` of the window are
        #  out of line, the company has two levels (a vendor reclassification half-way through
        #  the window, a debt paid down) and no single period is the odd one.
        m_b = out & (out.groupby(src).transform('sum') <= BREAK_MAX_ROWS) if conv_on else out
        if conv_on and f in SPIKE_ONLY_FIELDS:
            #  DEBT AND INTEREST MOVE WITH FINANCING.  In the hand-check (build note) every
            #  interest break and 4 of 6 debt breaks were a real step -- an acquisition, a raise,
            #  a pay-down -- seen at the edge of the window.  For these two fields only an
            #  ISOLATED period counts: both neighbours in line, so not the newest or oldest row.
            #  A newest-row interest figure that cannot be right is still caught by
            #  `interest_vs_debt`.
            rows_ = w['row'].values
            last = pd.Series(rows_).groupby(src).transform('max').values
            prev_in = ~out.groupby(src).shift(1, fill_value=True).astype(bool)
            next_in = ~out.groupby(src).shift(-1, fill_value=True).astype(bool)
            m_b &= (rows_ > 0) & (rows_ < last) & prev_in & next_in \
                & v_ok.groupby(src).shift(1, fill_value=False).astype(bool) \
                & v_ok.groupby(src).shift(-1, fill_value=False).astype(bool)
        if f == 'interestExpense':
            m_b &= ~m_int          # already a contradiction
        if f in FINANCIAL_SKIP_BREAKS:
            m_b &= ~fin            # a bank's or insurer's revenue swings are normal (review H2)
        if mat_on and f in STOCK_FIELDS:
            m_b &= (av - med).abs() > MATERIAL_SHARE * ta.abs()
        elif mat_on and f != 'weightedAverageShsOut':
            m_b &= (av - med).abs() > MATERIAL_SHARE * scale
        add('break_' + f, CLASS_BREAK, f, m_b, v, med, ratio,
            lambda i, f=f, v=v, med=med, ratio=ratio: _break_words(
                _FIELD_WORDS[f], _when(i), v.iat[i], ratio.iat[i], med.iat[i]))
    cr = cost / arev
    cr_valid = pos & cost.notna() & (cost >= 0)
    if STEP_FINANCIAL in steps:
        cr_valid &= ~fin
    crm, crn = _loo(cr, src, valid=cr_valid & (cost > 0))
    shift = (cr - crm).abs()
    rel = cr / crm.where(crm > 0)
    out_cr = cr_valid & (cost > 0) & (crn >= MIN_OTHER_ROWS) & (shift > COST_RATIO_SHIFT) \
        & ((rel > COST_RATIO_FACTOR) | (rel < 1 / COST_RATIO_FACTOR))
    m_cr = (out_cr & (out_cr.groupby(src).transform('sum') <= BREAK_MAX_ROWS)) if conv_on \
        else out_cr
    #  WHICH FIGURE MOVED is stated, not guessed (review M1, DTE.DE): revenue and cost each
    #  against their own usual level.
    rv_med, _rn = _loo(arev, src, valid=pos)
    co_med, _cn = _loo(cost, src, valid=cost > 0)
    add('break_cost_ratio', CLASS_BREAK, 'costOfRevenue', m_cr, cost, crm * arev, cr,
        lambda i: ('cost of revenue is %s of revenue in %s against %s in the company\'s other '
                   'periods (revenue %s its usual level, cost of revenue %s its usual level) '
                   '-- may be real '
                   '(e.g. a reclassification)'
                   % (_pct(cr.iat[i]), _when(i), _pct(crm.iat[i]),
                      _times(arev.iat[i] / rv_med.iat[i] if rv_med.iat[i] > 0 else np.nan),
                      _times(cost.iat[i] / co_med.iat[i] if co_med.iat[i] > 0 else np.nan))))

    if not H:
        hits = _empty_hits()
        hits.attrs.update(sector_map_available=map_ok, no_sector=len(no_sector),
                          n_companies=int(len(pd.unique(src))))
        return hits
    hits = pd.DataFrame(H)
    hits['newest_row'] = hits['row'] == 0
    hits['financial'] = hits['source'].map(lambda s: bool(fin_map.get(s, False)))
    hits['reporting_frequency'] = hits['source'].map(lambda s: fmap.get(s, '')
                                                     if isinstance(fmap, dict) else '')
    #  A cost-of-revenue break moves the gross margin with it, so it is read where gross
    #  profit is read.
    rd = hits.apply(lambda r: readers('grossProfit' if r['rule'] == 'break_cost_ratio'
                                      else r['field']), axis=1)
    hits['stage1_readers'] = rd.map(lambda t: '; '.join(t[0]))
    hits['stage2_readers'] = rd.map(lambda t: '; '.join(t[1]))
    hits['other_readers'] = rd.map(lambda t: '; '.join(t[2]))
    #  `scored`: a Stage-1 criterion or Stage-2 metric reads the field.  The deck's Beneish
    #  M-score is listed as an OTHER reader (review L3) but does not by itself earn a line.
    hits['scored'] = rd.map(lambda t: bool(t[0] or t[1]))
    #  On the deck page only when a score reads the field and the rule is not demoted.
    hits['deck'] = hits['scored'] & ~hits['rule'].isin(DECK_DEMOTED_RULES)
    #  Whether the sector map knew the company (review L5): the financial exclusion cannot apply
    #  to a company with no usable sector.
    hits['sector_known'] = hits['source'].map(lambda s: s not in no_sector)
    hits.attrs['sector_map_available'] = map_ok
    hits.attrs['no_sector'] = len(no_sector)
    hits.attrs['n_companies'] = int(len(pd.unique(src)))
    return hits.sort_values(['source', 'row', 'rule_class', 'rule'],
                            kind='mergesort').reset_index(drop=True)


def _empty_hits():
    return pd.DataFrame(columns=['source', 'date', 'period_end', 'row', 'rule', 'rule_class', 'field', 'value',
                                 'implied', 'measure', 'plain', 'newest_row', 'financial',
                                 'reporting_frequency', 'stage1_readers', 'stage2_readers',
                                 'other_readers', 'scored', 'deck', 'sector_known'])


# ------------------------------------------------------------------------------------------
#  outputs
# ------------------------------------------------------------------------------------------
def _evidence_dir():
    try:
        import transfer_utils as _tu
        return _tu.EVIDENCE_DIR
    except Exception:
        return '.'


def _csv_path(path, run_date):
    if path is not None:
        return path
    stamp = run_date or pd.Timestamp.today().strftime('%Y-%m-%d')
    return os.path.join(_evidence_dir(), CSV_NAME % stamp)


def _sector_note(hits):
    """The CSV/RUN wording for the sector map: none at all, or companies it does not know."""
    a = hits.attrs
    if not a.get('sector_map_available', True):
        return ('NO SECTOR MAP: banks and insurers were NOT excluded from the gross-profit, '
                'interest, cost-ratio and revenue rules.')
    n = a.get('no_sector', 0)
    if n:
        return ('%d of %d companies have no usable sector, so the financial exclusion could not '
                'apply to them (column sector_known).' % (n, a.get('n_companies', 0)))
    return ''


def write_csv(hits, n_companies, path=None, run_date=None, note=''):
    """One FINDING row per finding, all companies, and one RUN row.  Returns the path, or None.
    Never raises."""
    try:
        path = _csv_path(path, run_date)
        t = hits.copy()
        t['status'] = 'FINDING'
        t['date'] = t['date'].map(_period)
        t['note'] = ''
        run = {'status': 'RUN', 'note': ('detector ran over %d companies (newest %d rows each): '
                                         '%d finding(s) at %d company(ies). Report only -- no '
                                         'value, score or rank was changed. %s'
                                         % (n_companies, WINDOW_ROWS, len(hits),
                                            hits['source'].nunique() if len(hits) else 0,
                                            note)).strip()}
        out = pd.concat([t, pd.DataFrame([run])], ignore_index=True)
        out.reindex(columns=list(CSV_COLUMNS)).to_csv(path, index=False)
        return path
    except Exception as _e:
        print('WARNING: could not write the suspicious-figures CSV (%s: %s)'
              % (type(_e).__name__, _e), flush=True)
        return None


def write_failure_csv(reason, path=None, run_date=None):
    try:
        path = _csv_path(path, run_date)
        pd.DataFrame([{'status': 'DETECTOR_FAILED',
                       'note': 'the suspicious-figures detector did NOT run; nothing was '
                               'checked this run. Reason: %s' % reason}],
                     columns=list(CSV_COLUMNS)).to_csv(path, index=False)
        return path
    except Exception as _e:
        print('WARNING: could not write the suspicious-figures CSV (%s: %s)'
              % (type(_e).__name__, _e), flush=True)
        return None


#  Per-name deck lines: contradictions first, then gaps, then breaks; newest period first; at
#  most this many, plus one "and N more" line.
MAX_LINES_PER_NAME = 3
_CLASS_ORDER = {CLASS_CONTRADICTION: 0, CLASS_GAP: 1, CLASS_BREAK: 2}


def lines_by_source(hits, sources=None, max_lines=MAX_LINES_PER_NAME, csv_written=True):
    """{source: [plain line, ...]} -- the deck's 'Check this figure' lines.

    The "and N more" line points to the CSV only when the CSV was written (review L4)."""
    if hits is None or not len(hits):
        return {}
    h = hits if sources is None else hits[hits['source'].isin(set(sources))]
    #  A finding on a field no score reads (SG&A, the statement EPS) and a demoted rule stay in
    #  the CSV but do not take a line on the page.
    if 'deck' in h.columns:
        h = h[h['deck'].astype(bool)]
    h = h.assign(_c=h['rule_class'].map(_CLASS_ORDER).fillna(9))
    h = h.sort_values(['source', '_c', 'row'], kind='mergesort')
    out = {}
    for s, g in h.groupby('source', sort=False):
        out[s] = list(dict.fromkeys(g['plain']))[:max_lines]
        extra = g['plain'].nunique() - len(out[s])
        if extra > 0:
            out[s].append(('and %d more in the SuspiciousFigures CSV' % extra) if csv_written
                          else ('and %d more (the SuspiciousFigures CSV could not be written '
                                'this run)' % extra))
    return out


def summary_for_resdic(hits, n_companies, sources=None, csv=None, sector_map_available=True):
    by_rule = ({} if not len(hits) else
               {r: {'findings': int(len(g)), 'companies': int(g['source'].nunique()),
                    'class': str(g['rule_class'].iat[0])}
                for r, g in hits.groupby('rule')})
    by_class = ({} if not len(hits) else
                {c: {'findings': int(len(g)), 'companies': int(g['source'].nunique())}
                 for c, g in hits.groupby('rule_class')})
    return {'enabled': True, 'n_companies': int(n_companies), 'n_findings': int(len(hits)),
            'n_flagged': int(hits['source'].nunique()) if len(hits) else 0,
            'by_rule': by_rule, 'by_class': by_class,
            'lines': lines_by_source(hits, sources, csv_written=bool(csv)), 'csv': csv,
            'sector_map_available': bool(sector_map_available),
            'sector_note': _sector_note(hits)}


def run(cdx_df, sources=None, run_date=None, csv_path=None, sector_map=None, verbose=True):
    """THE PRODUCTION ENTRY POINT (postBo).  Returns the summary for the saved result, or None
    when OFF.  NEVER RAISES and never touches `cdx_df`: a failure is a loud line, a
    DETECTOR_FAILED CSV row and a `failed` summary.  `sources` limits the deck lines kept in
    the summary (the CSV always covers every company)."""
    if not ENABLED:
        if verbose:
            print('SUSPICIOUS FIGURES: OFF (suspicious_figures.ENABLED = False) -- nothing '
                  'checked.', flush=True)
        return None
    try:
        n_comp = int(cdx_df['source'].nunique())
        hits = scan(cdx_df, sector_map=sector_map)
        map_ok = hits.attrs.get('sector_map_available', True)
        path = write_csv(hits, n_comp, path=csv_path, run_date=run_date,
                         note=_sector_note(hits))
        summary = summary_for_resdic(hits, n_comp, sources=sources, csv=path,
                                     sector_map_available=map_ok)
    except Exception as e:
        reason = '%s: %s' % (type(e).__name__, e)
        path = write_failure_csv(reason, path=csv_path, run_date=run_date)
        print('WARNING: SUSPICIOUS-FIGURES DETECTOR FAILED (%s) -- nothing was checked this '
              'run; the run goes on unchanged. Record -> %s' % (reason, path or '<not written>'),
              flush=True)
        return {'enabled': True, 'failed': reason, 'csv': path}
    if verbose:
        bc = summary['by_class']
        n_of = lambda c: bc.get(c, {}).get('findings', 0)
        print('SUSPICIOUS FIGURES: %d finding(s) at %d of %d companies (%d contradiction(s), %d '
              'break(s), %d gap(s)); report only, nothing changed -> %s%s'
              % (summary['n_findings'], summary['n_flagged'], n_comp,
                 n_of(CLASS_CONTRADICTION), n_of(CLASS_BREAK), n_of(CLASS_GAP),
                 path or '<not written>',
                 (' ' + summary['sector_note']) if summary['sector_note'] else ''), flush=True)
    return summary
