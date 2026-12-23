"""VENDOR REPAIRS -- corrects figures the company's own other figures prove wrong (Stefan, 2026-12-23).

PRINCIPLE.  REPAIR a figure only where the company's own other figures prove both that it is wrong
and what the right value is.  FLAG what is only suspicious.  Do not blank: a missing value scores as
a fail.  ONE EXCEPTION, rule `impossible`: a figure proven wrong whose right value nobody can tell is
LEFT OUT (empty, stamped as refused like `nan_policy`'s cells), or it would lift the company.  Every repair is listed with the vendor's value, the value used and the proof.  A false
repair is worse than a missed error, so every condition below fails towards a flag.

WHERE IT RUNS.  First thing in `postBo.postBoWrapper`, so in the home run and in a replay, before
any score, filter, list or page reads the panel.  It works on a copy and swaps the repaired frames
into the run's dictionary at the very end.  The saved Bometric panel keeps the vendor's figures.
`suspicious_figures` is given the frame from BEFORE the repairs: it reports on the vendor.

RULES (thresholds beside the code; measured in reports/vendor-errors-2026-12-23/README.md):
  year_total     FIRST, where the run holds the company's yearly statements (`YEARLY_KEY`; without
                 them nothing here runs).  The quarters of a finished year are added up against the
                 yearly figure.  They add up: no other rule may move that sum.  They do not, and one
                 quarter explains it (it holds the running year, cancels the quarters before it, has
                 its sign turned; for half-yearly filers a halved row): that quarter becomes the year
                 minus the others, PROVEN BY THE YEAR, if some line shows that the year covers all
                 its quarters and the new figure makes sense for that quarter (`_objection`).
                 Anything else is a flag with its size
                 (reports/yearly-check-2026-12-23/README.md).
  us_line        before all others: Toronto listings of US companies (module `us_line`).
  half_row       half-yearly filers.  A half-year with half the income statement: revenue 42-58% of
                 the same season the year before AND the year after, profit lines halved with it, a
                 next half that fits, and at least one independent witness.  The halved lines are
                 doubled.  Where the missing half sits in the NEXT row it is taken out there, line
                 by line: the vendor does not treat every line alike (HEIA.AS carried revenue over
                 and net income not), so lines must satisfy revenue = cost + gross profit and
                 profit before tax - tax = net income, or nothing is repaired.
  share_count    reported shares against net income / EPS, where the company's other rows agree,
                 the implied count fits the nearest GOOD rows and the reported one does not.  The
                 vendor's own net income per share tells whether the market cap is price x the
                 wrong count (it moves too) or right (only the count and the price move).
  payment_mirror dividends, buybacks, share issues, interest: a quarter that is minus the sum of
                 the quarters before it in its fiscal year (the vendor's year-to-date figure was
                 missing).  When the next quarter can hold the whole year to date, that amount is
                 taken out there.  Always an ESTIMATE, said so: that quarter may be right as it is
                 (MCK 2025-09), and even where the sum of the year is right, the split between the
                 two quarters is assumed.  Else `_missing_payment`.
  payment_repeat dividends, buybacks: a quarter that repeats the sum of the quarters before it,
                 where at least 3 earlier years all show no payment in that quarter -> 0.
  impossible     two figures that cannot be right (reports/category-errors-2026-12-23/README.md).
                 NET INCOME that is really the number of shares: within 10% of the share count, far
                 above operating profit and profit before tax, while equity moved as if it had never
                 been earned (a real sale or tax credit shows up in equity).  Half-yearly filers: the
                 other half of that year holds the year minus the wrong half, and goes with it.
                 OPERATING CASH FLOW, not at financials: above revenue, 5 times the company's usual, 3 times
                 the same season of other years, and 3 times all it can have come from (profit, assets that shrank, liabilities that grew).
                 Often the whole row is SHIFTED: 'profit before tax' holds the EPS and 'operating
                 profit' the net income.  Share count x EPS = that figure proves it, whatever the
                 size; it becomes the net income (an estimate unless equity or the year agrees within
                 25%), and operating profit, profit before tax and tax of the row are LEFT OUT.
                 Otherwise the value is: the year minus the others where the yearly rows give it; for net income
                 else profit before tax - tax, if the company's other rows obey that and its EPS or
                 equity agrees; else LEFT OUT.  Net income as far off WITHOUT the share-count sign is a
                 flag only: spin-offs and tax credits look like that.
FLAG ONLY: US yearly figures that the company's own SEC filing contradicts (`sec_check`, live runs only);
a halved newest half-year (no later season to prove it), halved cash flow with a full
income statement, pay in shares reported as zero, shares against the vendor's own profile
(`carveOut.profile_map_for_run`), and every candidate of the rules above that failed a condition.

FIELDS BUILT FROM A REPAIRED FIGURE.  `FORMULAS` holds what each vendor ratio is (checked on the
panel: median 1.0000).  A ratio is moved by formula(after) / formula(before), so the vendor's own
convention stays.  `price`, `epsTTM`, `grahamNumber` and Stage-1 come from getData_fmp's own code.

BACKTESTS.  A backtest at a date may use only what was provable then.  Each repaired row carries the
vendor's figures (`ORIGINAL`); `vendor_panel` puts them back before a saved run is handed to a
backtest, and `run`, given a repaired panel that has been cut, starts again from them.

SWITCH.  `ENABLED`.  OFF changes nothing.  `run` never raises: a failure is a loud line and the
panel is left as it was.  The same panel is never repaired twice.
"""
import itertools
import json
import os

import numpy as np
import pandas as pd

import nan_policy as npol
import reporting_period as rp
import suspicious_figures as sf
import us_line

ENABLED = True
COLUMN = 'vendorRepairs'            # per row: 'field:rule; field:rule', '' when untouched
ORIGINAL = 'vendorOriginal'         # per row: the vendor's figures that were replaced (JSON), or ''
STAMP = npol.SANITY_REFUSED_COLUMN    # 'left out on purpose', as the fetch marks a refused cell
KEY = 'vendor_repairs'              # the summary in the run's dictionary
CSV_NAME = 'VendorRepairs_%s.csv'
YEARS = 5                           # the longest history a score reads

HALF, SHARES, MIRROR, REPEAT = 'half_row', 'share_count', 'payment_mirror', 'payment_repeat'
IMPOSSIBLE = 'impossible'
YEAR = 'year_total'
CURRENCY = 'us_line'                # Canadian dollars labelled USD, corrected before all else (`us_line`)
YEARLY_KEY = 'yearly_statements'    # the run's yearly rows (getData_fmp.fetch_yearly_statements)
REPAIR_RULES = (CURRENCY, YEAR, HALF, SHARES, MIRROR, REPEAT, IMPOSSIBLE)
HALF_NEWEST, HALF_CASH, SBC, PROFILE = ('half_row_newest', 'half_cash_flow', 'pay_in_shares',
                                        'profile_shares')
FILING, FILING_SMALL = 'sec_filing', 'sec_filing_minor'   # flags of `sec_check`; the small ones: CSV only
FILED = "the company's own filing says"      # in the text of every such flag
SEC_KEY = 'sec_answers'             # the run's SEC figures (sec_check.fetch)
YEAR_SMALL = 'year_total_minor'     # CSV only: small, in no score, or the yearly figure is no use
REPAIR, FLAG, LEFT_OUT = 'REPAIR', 'FLAG', 'LEFT OUT'
PROVEN, ESTIMATE, BY_YEAR = 'proven', 'estimate', 'proven by the year'
COLUMNS = ['status', 'source', 'period_end', 'date', 'row', 'rule', 'field', 'vendor_value',
           'value_used', 'kind', 'proof', 'also_moved']

REV, COGS, GP, OPI, EBT, TAX, NI = ('revenue', 'costOfRevenue', 'grossProfit', 'operatingIncome',
                                    'incomeBeforeTax', 'incomeTaxExpense', 'netIncome')
EBITDA, INT, DA, SGA, RND = ('ebitda', 'interestExpense', 'depreciationAndAmortization',
                             'sellingGeneralAndAdministrativeExpenses', 'researchAndDevelopmentExpenses')
EPS, EPSD, SH, SHD, MC, MCU = ('eps', 'epsdiluted', 'weightedAverageShsOut',
                               'weightedAverageShsOutDil', 'marketCap', 'marketCap_usd')
CFO, CAPEX, FCF, CFF = ('netCashProvidedByOperatingActivities', 'capitalExpenditure', 'freeCashFlow',
                        'netCashUsedProvidedByFinancingActivities')
DIV, BUY, ISSUED, PAYSH = ('dividendsPaid', 'commonStockRepurchased', 'commonStockIssued',
                           'stockBasedCompensation')
EQ, TA, NIPS = 'totalStockholdersEquity', 'totalAssets', 'netIncomePerShare'
INCOME = (REV, COGS, GP, OPI, EBT, TAX, NI)
PER_SHARE = (NIPS, 'bookValuePerShare', 'tangibleBookValuePerShare', 'capexPerShare', 'grahamNetNet')
WORDS = {REV: 'revenue', COGS: 'cost of revenue', GP: 'gross profit', OPI: 'operating profit',
         EBT: 'profit before tax', TAX: 'tax', NI: 'net income', EBITDA: 'EBITDA', INT: 'interest',
         DA: 'depreciation', SGA: 'selling and administration', RND: 'research', EPS: 'EPS',
         EPSD: 'diluted EPS', SH: 'share count', SHD: 'diluted share count', MC: 'market cap',
         CFO: 'operating cash flow', CAPEX: 'capital spending', FCF: 'free cash flow',
         CFF: 'financing cash flow', DIV: 'dividends', BUY: 'buybacks', ISSUED: 'share issues',
         PAYSH: 'pay in shares'}
RULE_WORDS = {CURRENCY: 'Canadian dollars labelled USD', YEAR: 'yearly figure', FILING: "the company's own filing",
              HALF: 'half-year row',
              SHARES: 'share count', MIRROR: 'mirrored payment quarter',
              REPEAT: 'repeated payment', IMPOSSIBLE: 'impossible figure',
              HALF_NEWEST: 'newest half-year may be half',
              HALF_CASH: 'cash flow may be half', SBC: 'pay in shares missing',
              PROFILE: 'share count against the profile'}

#  vendor ratio -> (fields read, formula).  Checked on the 12-22 panel (reports/.../README.md).
FORMULAS = {
    'earningsYield': (NI, MC), 'pbRatio': (MC, EQ), 'pfcfRatio': (MC, FCF),
    'dividendYield': (DIV, MC), 'payoutRatio': (DIV, NI), 'capitalExpenditureCoverageRatio': (CFO, CAPEX),
    'daysOfInventoryOutstanding': ('inventory', COGS), 'daysSalesOutstanding': ('netReceivables', REV),
    'effectiveTaxRate': (TAX, EBT), 'grossProfitMargin': (GP, REV), 'incomeQuality': (CFO, NI),
    'netProfitMargin': (NI, REV), 'returnOnAssets': (NI, TA), 'returnOnEquity': (NI, EQ),
    'returnOnCapitalEmployed': (OPI, None), 'returnOnTangibleAssets': (NI, None),
    'netDebtToEBITDA': (None, EBITDA), NIPS: (NI, None), 'capexPerShare': (CAPEX, None)}
#  Balance figures behind None never move, so only the leg that can move is named there.
RAW = tuple(dict.fromkeys(
    INCOME + (EBITDA, INT, DA, SGA, RND, EPS, EPSD, SH, SHD, MC, MCU, CFO, CAPEX, FCF, CFF, DIV, BUY,
              ISSUED, PAYSH, EQ, TA, 'inventory', 'netReceivables') + PER_SHARE + tuple(FORMULAS)))
TL, TCA, CASH = 'totalLiabilities', 'totalCurrentAssets', 'cashAndCashEquivalents'
READ_ONLY = (TL, TCA, CASH)         # evidence for `_impossible_cash`; never moved


# ---------------------------------------------------------------------------------------------
#  one company
# ---------------------------------------------------------------------------------------------
class _Company:
    """One company's rows, newest first, as arrays; repairs are written here and recorded."""

    def __init__(self, source, g, rpy):
        self.source, self.rpy, self.n = source, int(rpy), len(g)
        self.v = {f: pd.to_numeric(g[f], errors='coerce').to_numpy(dtype='float64', copy=True)
                  for f in RAW + READ_ONLY if f in g.columns}
        self.vendor = {f: a.copy() for f, a in self.v.items()}
        self.period = ([str(p) for p in g['period']] if 'period' in g.columns else [''] * self.n)
        self.currency = (g['reportedCurrency'].tolist() if 'reportedCurrency' in g.columns
                         else [None] * self.n)
        self.date = list(g['date'])
        pe = (pd.to_datetime(g['periodEndDate'], errors='coerce').fillna(g['_d'])
              if 'periodEndDate' in g.columns else g['_d'])
        self.month = np.array([p.year * 12 + p.month if pd.notna(p) else np.nan for p in pe])
        self.ends = rp.period_end_month(g['periodEndDate'] if 'periodEndDate' in g.columns
                                        else [None] * self.n, g['date']).tolist()
        self.pe = list(pe)
        self.records, self.marks, self.per_share_moves = [], {}, set()
        self.left_out = {}          # {row: fields emptied by rule `impossible`}
        self.years = []             # the finished years that could be compared (`_years`)

    def a(self, f):
        return self.v[f] if f in self.v else np.full(self.n, np.nan)

    def at(self, f, i):
        return float(self.v[f][i]) if f in self.v and 0 <= i < self.n else np.nan

    def set(self, i, f, value, rule, proof, estimate=False):
        if f not in self.v or not np.isfinite(value) or value == self.v[f][i]:
            return
        kind = ESTIMATE if estimate else BY_YEAR if rule == YEAR else PROVEN
        self.records.append({**self._rec(REPAIR, i, rule, f, self.v[f][i], value, proof), 'kind': kind})
        self.v[f][i] = value
        self.marks.setdefault(i, []).append('%s:%s%s' % (f, rule, ':estimate' if estimate else ''))

    def flag(self, i, rule, f, why, value=None):
        self.records.append(self._rec(FLAG, i, rule, f, self.at(f, i) if value is None else value,
                                      np.nan, why))

    def leave_out(self, i, f, why):
        if f not in self.v or not np.isfinite(self.v[f][i]):
            return
        self.records.append(self._rec(LEFT_OUT, i, IMPOSSIBLE, f, self.v[f][i], np.nan, why))
        self.v[f][i] = np.nan
        self.left_out.setdefault(i, []).append(f)
        self.marks.setdefault(i, []).append('%s:%s:left out' % (f, IMPOSSIBLE))

    def _rec(self, status, i, rule, f, old, new, proof):
        return {'status': status, 'source': self.source, 'period_end': self.ends[i],
                'date': str(self.date[i])[:10], 'row': i, 'rule': rule, 'field': f,
                'vendor_value': old, 'value_used': new, 'kind': '', 'proof': proof, 'also_moved': ''}


    def fits_the_year(self, changes):
        """May a pattern rule make these changes, [(row, field, new value)]?  Not where they move a
        year further from its yearly figure.  A move INSIDE a year leaves its sum alone, so it may."""
        for y in self.years:
            for f, total in y['total'].items():
                move = sum(x - self.at(f, i) for i, g, x in changes if g == f and i in y['rows'])
                gap = total - self.v[f][y['rows']].sum()
                if move and abs(gap - move) > abs(gap) + .001 * abs(total):
                    return False
        return True


    def nearer_the_year(self, i, f, x, than):
        """Does `x` in row `i` bring its year nearer to the yearly figure than `than` does?"""
        for y in self.years:
            if i in y['rows'] and f in y['total']:
                left = y['total'][f] - self.v[f][y['rows']].sum() + self.at(f, i)
                return abs(left - x) < abs(left - than)
        return False


def is_estimate(mark, field):
    """Does a row's `COLUMN` text say that `field` is an estimate?"""
    return isinstance(mark, str) and any('%s:%s:estimate' % (field, rule) in mark.split('; ')
                                         for rule in (MIRROR, YEAR))


def _amt(x):
    if not np.isfinite(x):
        return 'n/a'
    for div, suf in ((1e12, 'tn'), (1e9, 'bn'), (1e6, 'm'), (1e3, 'k')):
        if abs(x) >= div:
            return '%.4g%s' % (x / div, suf)
    return '%.4g' % x


def _between(x, lo, hi):
    return bool(np.isfinite(x) and lo <= x <= hi)


def _div(a, b):
    return a / b if np.isfinite(a) and np.isfinite(b) and b != 0 else np.nan


# ---------------------------------------------------------------------------------------------
#  0. THE YEAR
# ---------------------------------------------------------------------------------------------
YEAR_FIELDS = INCOME + (EBITDA, INT, DA, SGA, RND, CFO, CAPEX, CFF, DIV, BUY, ISSUED, PAYSH)
SIGNS = {REV: 1, SGA: 1, RND: 1, INT: 1, DA: 1, PAYSH: 1, ISSUED: 1, CAPEX: -1, DIV: -1, BUY: -1}
SAME_END = 10                       # days between the two period ends (52/53-week years)
YEAR_DAYS = (350, 380)              # to the yearly report before: else the fiscal year was changed
STEP = {4: (75, 125), 2: (160, 205)}    # days between two reports of a year
ADDS_UP = 0.01                      # of the yearly figure (or 2 rounding units)
EXACT, EXACT_MOST = 1e-3, 0.01      # an explanation must fit to 0.1%, or 2 rounding units up to 1%
STANDS_OUT = 5                      # ... and the gap must be this many times that
SEEN = 0.05                         # a quarter of 5% of the year would be missed in it
WHOLE_YEAR = INCOME + (EBITDA, SGA)  # lines that show whether the yearly report covers the year
LUMPY = (BUY, ISSUED)               # lines without a usual level
MOST_OF_NEAR = 5                    # a repaired quarter against the largest around it
OUT_OF_SEASON = 2                   # ... and against the range of its season
TO_DATE = 2                         # a year to date is this many times the largest of its season
SCALE = 30                          # a yearly figure this far from its quarters has a wrong scale
LINES_ADD = 0.01                    # revenue = cost + gross profit; free cash flow = cash - capex
#  Read by a stage-1 or stage-2 score, the flag filter or new filter 3 (pinned by a test).  A yearly
#  gap in any other line, or a small one, is in the CSV only.
SCORED = (REV, GP, OPI, EBT, NI, EBITDA, INT, DA, CFO, CAPEX, DIV, BUY, ISSUED)
PUBLISHED_AFTER, YEAR_LAG = 10, 120     # days: a filing date this close to the year end is no date


CANCELS = 'it only cancels the quarters before it'
WHOLE = 'it holds the whole year to date (%s)'


def published(yearly):
    """When each yearly row was public: its filing date, unless that is (nearly) the year end itself,
    as the vendor gives for some markets; then the year end + a long lag."""
    end = pd.to_datetime(yearly['date'], errors='coerce')
    out = pd.Series(pd.NaT, index=yearly.index, dtype='datetime64[ns]')
    for f in ('acceptedDate', 'fillingDate'):
        if f in yearly.columns:
            day = pd.to_datetime(yearly[f], errors='coerce')
            out = out.fillna(day.where(day >= end + pd.Timedelta(days=PUBLISHED_AFTER)))
    return out.fillna(end + pd.Timedelta(days=YEAR_LAG))


def _match_years(c, yearly):
    """[{'end', 'rows' (newest first), 'yearly' (field -> figure)}] for every finished year that has
    all its quarters, or both halves, in the panel and in the currency of the yearly report."""
    out = []
    ends = pd.to_datetime(yearly['date'], errors='coerce')
    order = np.argsort(-ends.to_numpy().astype('int64'), kind='stable')
    for k, o in enumerate(order):
        end = ends.iloc[o]
        if pd.isna(end) or (ends == end).sum() != 1:
            continue
        if k + 1 < len(order) and pd.notna(ends.iloc[order[k + 1]]) \
                and not _between((end - ends.iloc[order[k + 1]]).days, *YEAR_DAYS):
            continue                # a changed fiscal year
        at = [i for i, p in enumerate(c.pe) if pd.notna(p) and abs((p - end).days) <= SAME_END]
        if len(at) != 1:
            continue
        i, n = at[0], c.rpy
        if n not in STEP or i + n > c.n:
            continue
        steps = [(c.pe[j] - c.pe[j + 1]).days if pd.notna(c.pe[j]) and pd.notna(c.pe[j + 1]) else 0
                 for j in range(i, i + n - 1)]
        if not all(_between(d, *STEP[n]) for d in steps):
            continue
        row = yearly.iloc[o]
        if any(x != row.get('reportedCurrency') for x in c.currency[i:i + n]):
            continue
        out.append({'end': end, 'rows': list(range(i, i + n)), 'total': {}, 'state': {}, 'why': {},
                    'yearly': {f: float(pd.to_numeric(row.get(f), errors='coerce'))
                               for f in YEAR_FIELDS + (FCF,)}})
    return out


def _not_usable(c, y, f, q, total):
    """Why the yearly figure itself cannot be right, or None."""
    size = np.abs(q).sum()
    if total == 0:
        return 'the yearly figure is zero while the quarters are not'
    if size > 0 and (abs(total) > SCALE * size or (f in SIGNS and abs(total) < size / SCALE)):
        return 'the yearly figure (%s) is on another scale' % _amt(total)
    if f in SIGNS and total * SIGNS[f] < 0:
        return 'the yearly figure (%s) has the wrong sign' % _amt(total)
    #  Lines that belong together: the quarters fit each other and the yearly figures do not.
    for lines, off in (((REV, COGS, GP), lambda a: a[0] - a[1] - a[2]),
                       ((CFO, CAPEX, FCF), lambda a: a[0] + a[1] - a[2])):
        if f in lines and all(x in c.v for x in lines):
            year = [y['yearly'][x] for x in lines]
            here = [c.v[x][y['rows']].sum() for x in lines]
            if np.isfinite(year + here).all() and abs(off(year)) > LINES_ADD * np.abs(year).max() \
                    and abs(off(here)) <= LINES_ADD * np.abs(here).max():
                return 'the yearly figures of %s do not add up themselves' % ', '.join(WORDS[x] for x in lines)
    return None


def _fit(total, unit):
    """How exactly an explanation must meet the yearly figure."""
    return max(EXACT * abs(total), min(2 * (unit or 0), EXACT_MOST * abs(total)))


def _short(c, y, unit):
    """Does the yearly figure leave out the first quarters?  New books after a buyout or a bankruptcy:
    then revenue, or two other income lines, miss exactly what those quarters had, and no yearly line
    can be used.  (A year to date left in the income statement itself looks the same: not repaired.)"""
    def misses(f):
        total, q = y['yearly'][f], c.a(f)[y['rows']][::-1]
        if not np.isfinite(total) or not np.isfinite(q).all() or not total \
                or abs(total - q.sum()) < STANDS_OUT * _fit(total, unit):
            return []
        return [k for k in range(1, len(q)) if abs(total - q[k:].sum()) <= _fit(total, unit)]
    found = {f: misses(f) for f in WHOLE_YEAR}
    return bool(found[REV]) or any(sum(k in x for x in found.values()) >= 2 for k in range(1, len(y['rows'])))


def _covers(c, y):
    """Does an income line prove that the yearly figures cover every quarter: it adds up, and no quarter
    is too small in it to be missed?"""
    for f in WHOLE_YEAR:
        q = np.abs(c.a(f)[y['rows']])
        if y['state'].get(f) == 'adds' and q.min() >= SEEN * abs(y['yearly'][f]):
            return True
    return False


def _seasons(c, f, i, n):
    """The same quarter of the two years on each side of row `i`."""
    x = np.array([c.at(f, i + s * n) for s in (-2, -1, 1, 2)])
    return x[np.isfinite(x)]


def _explained(c, y, f, q, total, unit):
    """{position: (new value, what happened)}: the quarters that alone explain the gap.  `q` is the
    year oldest first.  The new value is always the year minus the other quarters."""
    gap, fit, sign, out = total - q.sum(), _fit(total, unit), SIGNS.get(f), {}
    if abs(gap) < STANDS_OUT * fit:
        return {}
    for k in range(len(q)):
        new, before = q[k] + gap, q[:k]
        s = before.sum()
        if sign and new * sign < 0:
            continue
        if k and s != 0 and not (sign and s * sign < 0) and (before * s >= 0).all() \
                and abs(q[k] + s) <= MIRROR_TOL * abs(s):
            out[k] = (new, CANCELS + ' (%s): the vendor had no year-to-date figure' % _amt(s))
        elif k and s != 0 and q[k] != 0 and abs(q[k] - s - new) <= fit:
            out[k] = (new, WHOLE % _amt(q[k]))
        elif q[k] != 0 and abs(new + q[k]) <= fit and not (sign and q[k] * sign > 0):
            out[k] = (new, 'its sign was turned')
    return out


def _twin(q, k):
    """Two of the other quarters are the same odd amount: one of them is likely wrong as well."""
    x = [abs(v) for j, v in enumerate(q) if j != k and v != 0]
    return any(a == b and a / 10 ** np.floor(np.log10(a)) * 10 % 1 > 1e-9
               for a, b in itertools.combinations(x, 2))


def _size(c):
    """The company's size a period, as `suspicious_figures` has it: usual revenue, or a share of assets."""
    usual = lambda f: np.abs(c.a(f)[:sf.WINDOW_ROWS])
    rev, assets = (x[x > 0] for x in (usual(REV), usual(TA)))
    return max(np.median(rev) if len(rev) else 0.0,
               sf.ASSET_SCALE * np.median(assets) if len(assets) else 0.0)


def _objection(c, y, f, k, new, what):
    """Why quarter `k` of the year (oldest first) should not become `new`, or None.  The year proves a
    sum; what it leaves for one quarter must also make sense for that quarter by itself."""
    rows, n = y['rows'][::-1], len(y['rows'])
    q = c.a(f)[rows]
    others = [j for j in range(n) if j != k]
    if f not in (DIV, INT, DA) and _twin(q, k):
        return 'two of its other quarters are the same amount, so one more may be wrong'
    #  A quarter that is missing beside it: then the rest belongs to two quarters.
    for j in others:
        seasons = _seasons(c, f, rows[j], n)
        paid = len(seasons) >= 2 and (seasons != 0).mean() > .5
        if q[j] == 0 and (paid or f not in LUMPY + (DIV,)):
            return 'another of its quarters is zero, so the rest may belong to two quarters'
    #  Or the quarters before it are the wrong ones: only the company's other years can tell.
    if what.startswith(WHOLE.split('(')[0]):
        for j in range(k):
            seasons = _seasons(c, f, rows[j], n)
            if q[j] != 0 and not (len(seasons) >= 2 and (seasons != 0).mean() > .5):
                return 'the quarters before it may be the wrong ones: other years do not show the line then'
    seasons = _seasons(c, f, rows[k], n)
    near = np.array([c.at(f, j) for j in range(max(0, rows[-1] - 8), min(c.n, rows[0] + 9)) if j != rows[k]])
    near = near[np.isfinite(near)]
    usual = seasons if len(seasons) >= 2 else near
    if len(usual) < 2:
        return 'there are no other years to compare it with'
    if abs(new) > MOST_OF_NEAR * np.abs(near).max():
        return 'the year would leave %s for it, far above every quarter around it' % _amt(new)
    if f in SIGNS and what.startswith(WHOLE.split('(')[0]) \
            and not abs(new - np.median(usual)) < abs(q[k] - np.median(usual)):
        return 'its size does not say whether the quarter or the yearly figure is wrong'
    #  The income statement cannot vouch for a yearly cash flow statement that leaves out the first
    #  quarter: then every quarter is right, and this one has its usual size.
    if f in SIGNS and f not in LUMPY and what.startswith(WHOLE.split('(')[0]) \
            and abs(q[k]) < TO_DATE * np.abs(usual).max():
        return 'it is not large enough for a whole year to date, so the yearly figure may leave out a quarter'
    if f in LUMPY:
        return None
    if f in SIGNS:
        sizes = np.abs(usual[usual != 0])
        if new == 0:
            return None if (usual == 0).mean() > .5 else 'the year would leave nothing for it, against other years'
        if not len(sizes) or not _between(abs(new), sizes.min() / OUT_OF_SEASON, sizes.max() * OUT_OF_SEASON):
            return 'the year would leave %s for it, unlike the same quarter of other years' % _amt(new)
        return None
    #  a line of either sign: inside what the quarters around it had, with half the span to spare
    lo, hi = near.min(), near.max()
    if not _between(new, lo - (hi - lo) / 2, hi + (hi - lo) / 2):
        return 'the year would leave %s for it, unlike the quarters around it' % _amt(new)
    return None


def _half_of_the_year(c, y, unit):
    """Half-yearly filers.  (row, {field: new value}, {field: new value of the next row}, None) where
    revenue and at least two more income lines are half of what the year leaves for the row; a reason
    in place of None where the next row may hold the missing half and its own year does not settle every
    line: then neither row is changed here.  None: no halved row."""
    for i in y['rows']:
        new = {}
        for f in YEAR_FIELDS:
            total = y['total'].get(f)
            if total is None or c.at(f, i) == 0:
                continue
            fit = _fit(total, unit)
            left = total - c.v[f][y['rows']].sum() + c.at(f, i)
            if abs(left - 2 * c.at(f, i)) <= 2 * fit < abs(c.at(f, i)) / STANDS_OUT:
                new[f] = left
        if REV not in new or sum(f in new for f in INCOME) < 3:
            continue
        if i != y['rows'][0] or i == 0:
            return i, new, {}, None         # the rest of its year is in the sum, or nothing follows yet
        #  It closes its year.  BOTH ROWS OR NONE: the other half may have gone into the next one.
        after = next((z for z in c.years if z['rows'][-1] == i - 1), None)
        nxt = {}
        for f in new:
            half, total = new[f] - c.at(f, i), after['yearly'][f] if after else np.nan
            gap = total - c.v[f][after['rows']].sum() if after else np.nan
            if np.isfinite(gap) and abs(gap + half) <= min(_fit(total, unit), abs(half) / STANDS_OUT):
                nxt[f] = c.at(f, i - 1) + gap
            elif not (np.isfinite(gap) and abs(gap) <= ADDS_UP * abs(total)) and _carry(c, i, f) is not False:
                return i, new, {}, ('the half-year is halved, but the next one may hold the missing half of %s '
                                    'and no yearly figure settles that' % WORDS[f])
        return i, new, nxt, None
    return None


def _year_moves(c, y, i, new):
    """[(field, new value, proven)] of what has to move with the repaired figures of row `i`: free cash
    flow, and EPS where the vendor built it from the wrong net income.  Free cash flow is proven only
    if both its lines are, and if its own year then adds up."""
    more = []
    if (CFO in new or CAPEX in new) and FCF in c.v \
            and abs(c.at(FCF, i) - c.at(CFO, i) - c.at(CAPEX, i)) <= LINES_ADD * abs(c.at(CFO, i)):
        x = new.get(CFO, c.at(CFO, i)) + new.get(CAPEX, c.at(CAPEX, i))
        total, rest = y['yearly'][FCF], c.v[FCF][y['rows']].sum() - c.at(FCF, i)
        lines = all(f in new or y['state'].get(f) == 'adds' for f in (CFO, CAPEX))
        size = max(abs(total), abs(y['yearly'][CFO])) if np.isfinite(total) else np.nan
        more.append((FCF, x, bool(lines and not abs(total - rest - x) > ADDS_UP * size)))
    for f, s in ((EPS, SH), (EPSD, SHD)):
        if NI in new and _between(_div(c.at(f, i) * c.at(s, i), c.at(NI, i)), .9, 1.1):
            more.append((f, c.at(f, i) * new[NI] / c.at(NI, i), True))
    return more


def _years(c, yearly):
    """Add the quarters of every finished year up against the yearly figure; see RULES above."""
    if yearly is None or not len(yearly):
        return
    c.years = _match_years(c, yearly)
    for y in reversed(c.years):     # oldest first, so a repaired year helps to judge the next
        _year(c, y)


def _year(c, y):
    i, unit = y['rows'][0], _unit(c, y['rows'][0])
    name = 'year to %s' % y['end'].date()
    why, doubt = {}, {}
    short = _short(c, y, unit)
    for f in YEAR_FIELDS:
        total = y['yearly'][f]
        q = c.a(f)[y['rows']][::-1]
        if not np.isfinite(total) or not np.isfinite(q).all():
            continue
        gap = total - q.sum()
        if abs(gap) <= max(ADDS_UP * abs(total), 2 * (unit or 0)) and (total or not q.any()):
            y['total'][f], y['state'][f] = total, 'adds'
            continue
        bad = 'the yearly figures leave out the first quarters (the income statement shows it)' if short \
            else _not_usable(c, y, f, q, total)
        y['state'][f] = 'unusable' if bad else 'open'
        why[f] = bad or 'the %d %s add up to %s, the yearly figure is %s, a gap of %s' % (
            len(q), 'quarters' if len(q) == 4 else 'halves', _amt(q.sum()), _amt(total), _amt(gap))
        if not bad:
            y['total'][f] = total
    if short:
        y['total'] = {}             # it binds no other rule either
    plan = {}                       # {row: {field: (new value, proof)}}
    half = _half_of_the_year(c, y, unit) if c.rpy == 2 and not short else None
    if half:
        j, new, nxt, no = half
        if no:
            doubt.update({f: no for f in new})
        else:
            plan[j] = {f: (x, 'half of what the %s leaves for this half-year (%s minus the other half)'
                           % (name, _amt(y['total'][f]))) for f, x in new.items()}
            plan[j - 1] = {f: (x, 'the missing half of the period to %s was added here; its own year has the '
                                  'rest, minus the other half' % c.ends[j]) for f, x in nxt.items()}
    elif 'open' in y['state'].values() and not _covers(c, y):
        doubt.update({f: 'no line shows that the yearly figures cover every quarter'
                      for f, state in y['state'].items() if state == 'open'})
        y['total'] = {f: x for f, x in y['total'].items() if y['state'][f] == 'adds'}
    else:
        plan = _one_quarter(c, y, unit, name, doubt)
    for j, new in plan.items():
        values = {f: x for f, (x, _) in new.items()}
        more = _year_moves(c, y, j, values)
        for f, (x, proof) in new.items():
            c.set(j, f, x, YEAR, proof)
            if f in y['state'] and j in y['rows']:
                y['state'][f] = 'repaired'
        for f, x, proven in more:
            c.set(j, f, x, YEAR, 'moves with the repaired %s' % ('net income' if f in (EPS, EPSD) else 'cash flow')
                  + ('' if proven else '; ESTIMATE: operating cash flow or capital spending of the year is '
                     'itself in doubt'), estimate=not proven)
    for f, state in y['state'].items():
        if state in ('open', 'unusable'):
            gap = abs(y['yearly'][f] - c.v[f][y['rows']].sum())
            matters = (state == 'open' and f in SCORED and i < YEARS * c.rpy
                       and gap > sf.MATERIAL_SHARE * c.rpy * _size(c))
            c.flag(i, YEAR if matters else YEAR_SMALL, f, '%s, %s: %s%s' % (
                name, WORDS[f], why[f], '; ' + doubt[f] if f in doubt else ''))


def _one_quarter(c, y, unit, name, doubt):
    """{row: {field: (new value, proof)}}: the lines where one quarter explains the gap and nothing speaks
    against it.  A line that may have either sign also needs a line ACCEPTED here for the same quarter."""
    plan, later = {}, {}
    for f, state in y['state'].items():
        if state != 'open':
            continue
        q = c.v[f][y['rows']][::-1]
        found = _explained(c, y, f, q, y['total'][f], unit)
        if len(found) != 1:
            if found:
                doubt[f] = 'more than one quarter could explain it'
            continue
        (k, (new, what)), = found.items()
        no = _objection(c, y, f, k, new, what)
        if no:
            doubt[f] = no
            continue
        (plan if f in SIGNS else later).setdefault(y['rows'][::-1][k], {})[f] = (
            new, '%s %s: %s; the %s has %s, minus the other quarters' % (
                WORDS[f], _amt(q[k]), what, name, _amt(y['total'][f])))
    for j, new in plan.items():     # revenue = cost + gross profit must not break where the row held it
        lines = [f for f in (REV, COGS, GP) if f in new or f in later.get(j, {})]
        both = {**later.get(j, {}), **new}
        off = lambda x: abs(x[0] - x[1] - x[2]) / abs(x[0]) if x[0] else np.nan
        if lines and off([c.at(f, j) for f in (REV, COGS, GP)]) <= LINES_ADD \
                < off([both[f][0] if f in both else c.at(f, j) for f in (REV, COGS, GP)]):
            for f in lines:
                doubt[f] = 'after the repair revenue, cost and gross profit would not fit'
                new.pop(f, None)
                later.get(j, {}).pop(f, None)
    for j, new in later.items():
        other = next(iter(plan.get(j, ())), None)
        for f, (x, proof) in new.items():
            if other:
                plan[j][f] = (x, proof + '; confirmed by the same quarter\'s %s, repaired as well' % WORDS[other])
            else:
                doubt[f] = 'the period to %s could explain it, but no other line of it confirms that' % c.ends[j]
    return plan


# ---------------------------------------------------------------------------------------------
#  0b. IMPOSSIBLE FIGURES
# ---------------------------------------------------------------------------------------------
SHIFTED, SHIFTED_ROUNDING = 0.01, 5e-5   # share count x EPS = profit: to 1%, or the rounding of an EPS
TINY = 1e-3                          # 'profit before tax' that is an EPS, against the share count
IS_SHARES = (0.90, 1.10)             # net income against the share count
FAR = 2.0                            # net income is off by this many times the larger profit line
NOT_IN_EQUITY = 0.25                 # equity moved as profit after tax says, to this share of the gap
OBEYS, OBEYS_ROWS = 0.02, 0.80       # net income = profit before tax - tax, in this share of other rows
WITNESS, ROUGHLY = (0.90, 1.10), (0.50, 2.0)    # a second figure against the new value: proof / estimate
SAME_MOVE, DILUTED = (0.75, 1.25), (0.50, 1.02)  # equity against a net income found; diluted / basic EPS
CASH_SOURCES, CASH_USUAL = 3.0, 5.0  # operating cash flow against its sources / the usual level
CASH_SOURCES_FLAG, CASH_USUAL_FLAG = 2.0, 3.0
LOOKS_BACK = 11                      # years: the longest a score reads net income
CASH_SEASON = 3.0                    # ... and this many times the same season of other years
CASH_SIZE = 0.10                     # ... and at least this share of the company's size


def _next_to(c, i):
    """Are rows `i` and `i + 1` two reports in a row?"""
    return bool(i + 1 < c.n and pd.notna(c.pe[i]) and pd.notna(c.pe[i + 1]) and c.rpy in STEP
                and c.currency[i] == c.currency[i + 1]
                and _between((c.pe[i] - c.pe[i + 1]).days, *STEP[c.rpy]))


def _by_year(c, i, f, others_bad=()):
    """(new value, proof) the yearly figure leaves for row `i`, or None."""
    for y in c.years:
        if i in y['rows'] and f in y['total'] and not set(others_bad) & (set(y['rows']) - {i}):
            k = y['rows'][::-1].index(i)
            new = y['total'][f] - c.v[f][y['rows']].sum() + c.at(f, i)
            if np.isfinite(new) and _objection(c, y, f, k, new, '') is None:
                return new, '; the year to %s has %s, minus the other periods' % (y['end'].date(), _amt(y['total'][f]))
    return None


def _shifted(c):
    """Rows whose profit columns are shifted: 'net income' holds the share count, 'profit before tax'
    the EPS and 'operating profit' the net income.  The three prove it: count x EPS = net income."""
    if not {OPI, EBT} <= set(c.vendor):
        return np.zeros(c.n, dtype=bool)
    count, eps, profit = c.vendor[NI], c.vendor[EBT], c.vendor[OPI]
    return ((count > 0) & (eps != 0) & (profit != 0) & (np.abs(eps) < TINY * count)
            & (np.abs(count * eps - profit) <= np.maximum(SHIFTED * np.abs(profit), SHIFTED_ROUNDING * count)))


def _impossible_income(c):
    if not {NI, SH, EQ} <= set(c.v) or c.n < 2:
        return
    shifted = _shifted(c) & (c.a(NI) == c.vendor[NI])
    zero = lambda f: np.nan_to_num(c.a(f))
    ni, shares, size = c.a(NI), c.a(SH), _size(c)
    after = zero(EBT) - zero(TAX)
    top = np.maximum(np.abs(zero(EBT)), np.abs(zero(OPI)))
    gap = ni - after
    earned = np.full(c.n, np.nan)       # what equity says was earned: its move without payments
    earned[:-1] = c.a(EQ)[:-1] - c.a(EQ)[1:] - (zero(DIV) + zero(BUY) + zero(ISSUED))[:-1]
    known = np.isfinite(c.a(EBT)) | np.isfinite(c.a(OPI))
    far = known & (np.abs(ni) > top) & (np.abs(gap) >= FAR * top) & (np.abs(gap) > sf.MATERIAL_SHARE * size)
    absent = far & (np.abs(earned - after) <= NOT_IN_EQUITY * np.abs(gap))
    absent = np.array([bool(absent[i]) and i < LOOKS_BACK * c.rpy and _next_to(c, i) for i in range(c.n)])
    is_count = shifted | (absent & (ni >= IS_SHARES[0] * shares) & (ni <= IS_SHARES[1] * shares))
    half = {}                           # {wrong row: the other half of its year, which offsets it}
    for a in np.flatnonzero(is_count) if c.rpy == 2 else ():
        q = _quarter(c.period[a])
        b = a + 1 if q == 4 else a - 1 if q == 2 else -1
        if 0 <= b < c.n and _next_to(c, min(a, b)) and absent[b] and ni[a] * ni[b] < 0 \
                and abs(ni[a] + ni[b]) < abs(ni[a]) / 2:
            half[int(a)] = int(b)
    bad = sorted(set(np.flatnonzero(is_count)) | set(half.values()))
    good = [j for j in range(c.n) if j not in bad and not far[j] and zero(EBT)[j] != 0 and np.isfinite(ni[j])]
    obeys = len(good) >= 4 and np.mean([abs(gap[j]) <= OBEYS * abs(c.at(EBT, j)) for j in good]) >= OBEYS_ROWS

    def kind(i, x):
        """How well EPS or equity confirms `x`: (kind, words), or None."""
        eps = _div(c.at(EPS, i) * shares[i], x)
        if _between(eps, *WITNESS):
            return PROVEN, 'EPS x shares gives the same'
        if _between(_div(earned[i], x), *WITNESS):
            return PROVEN, 'equity moved by the same'
        if _between(_div(earned[i], x), *ROUGHLY):
            return ESTIMATE, 'ESTIMATE: equity moved by %s' % _amt(earned[i])
        return None

    def put(i, x, rule, proof, estimate):
        old = ni[i]
        c.set(i, NI, x, rule, proof, estimate=estimate)
        for f, s in ((EPS, SH), (EPSD, SHD)):
            if _between(_div(c.at(f, i) * c.at(s, i), old), *WITNESS):
                c.set(i, f, x / c.at(s, i), rule, 'moves with the repaired net income', estimate=estimate)

    def unshift(i):
        """Net income and EPS from the cells they are in -> (net income, kind).  The figures that belong
        in those cells are nowhere in the row, so they are left out."""
        x, eps, diluted = c.at(OPI, i), c.at(EBT, i), c.at(TAX, i)
        year = _by_year(c, i, NI, bad)
        said = ('the year leaves the same' if year and _between(_div(year[0], x), *WITNESS) else
                'equity moved by %s before payments to owners' % _amt(earned[i])
                if _next_to(c, i) and _between(_div(earned[i], x), *SAME_MOVE) else None)
        kind_ = ESTIMATE if said is None else PROVEN
        c.set(i, NI, x, IMPOSSIBLE, 'the columns are shifted: net income %s is the number of shares, profit before '
              'tax %s is the EPS, and operating profit %s is the net income (shares x EPS gives it); %s' % (
                  _amt(ni[i]), _amt(eps), _amt(x), said or 'ESTIMATE: equity does not confirm it (moved by %s before '
                  'payments to owners)' % _amt(earned[i])), estimate=said is None)
        #  The vendor's share count may be adjusted for a later split; its EPS then has to follow.
        basic = x / shares[i] if shares[i] > 0 else eps
        c.set(i, EPS, basic, IMPOSSIBLE, 'moves with the repaired net income', estimate=said is None)
        c.set(i, EPSD, basic * diluted / eps if _between(diluted / eps, *DILUTED) else basic, IMPOSSIBLE,
              'moves with the repaired net income', estimate=said is None)
        for f, holds in ((OPI, 'the net income'), (EBT, 'the EPS'), (TAX, 'the diluted EPS, or belongs to a row '
                                                                    'whose columns are shifted')):
            c.leave_out(i, f, 'the columns are shifted: this cell holds %s. No figure shows the right one' % holds)
        return x, kind_

    vendor, done = ni.copy(), set()
    for a in map(int, np.flatnonzero(is_count)):
        if shifted[a]:
            x, sure = unshift(a)
            done.add(a)
            b = half.get(a)
            rest = vendor[a] + vendor[b] - x if b is not None else np.nan
            also = kind(b, rest) if b is not None and b not in done else None
            if also:
                put(b, rest, IMPOSSIBLE, 'net income %s only offsets the wrong one of the other half-year; the '
                    'two together stay %s; %s' % (_amt(vendor[b]), _amt(vendor[a] + vendor[b]), also[1]),
                    ESTIMATE in (sure, also[0]))
                done.add(b)
            continue
        why = ('net income %s is the number of shares (%s), not a profit: operating profit is %s, profit before '
               'tax %s, and equity moved by %s before payments to owners' % (
                   _amt(vendor[a]), _amt(shares[a]), _amt(c.at(OPI, a)), _amt(c.at(EBT, a)), _amt(earned[a])))
        year = _by_year(c, a, NI, bad)
        b = half.get(a)
        if year and abs(year[0]) <= FAR * max(top[a], abs(after[a])):
            put(a, year[0], YEAR, why + year[1], False)
            done.add(a)
            continue
        x, how = after[a], None
        if obeys and zero(EBT)[a] != 0:
            how = kind(a, x)
        rest = vendor[a] + vendor[b] - x if b is not None else np.nan
        moves = [(a, NI, x)] + ([(b, NI, rest)] if b is not None else [])
        if how and c.fits_the_year(moves):
            put(a, x, IMPOSSIBLE, '%s; profit before tax - tax is %s, which its other periods obey; %s' % (
                why, _amt(x), how[1]), how[0] == ESTIMATE)
            done.add(a)
            if b is not None and b not in done:
                also = kind(b, rest)
                if also:
                    put(b, rest, IMPOSSIBLE, 'net income %s only offsets the wrong one of the other half-year; the '
                        'two together stay %s; %s' % (_amt(vendor[b]), _amt(vendor[a] + vendor[b]), also[1]),
                        ESTIMATE in (how[0], also[0]))
                    done.add(b)
    for i in bad:
        if i in done:
            continue
        a = next((a for a, b in half.items() if b == i), None)
        c.leave_out(i, NI, 'it is the number of shares (%s), not a profit: operating profit is %s and equity moved '
                    'by %s before payments to owners. No figure shows the right one' % (
                        _amt(shares[i]), _amt(c.at(OPI, i)), _amt(earned[i])) if a is None else
                    'it only offsets %s in the other half-year, which is the number of shares' % _amt(vendor[a]))
    for i in map(int, np.flatnonzero(absent)):
        if i not in bad and i < YEARS * c.rpy:
            c.flag(i, IMPOSSIBLE, NI, 'net income %s is far from profit before tax - tax (%s), and equity does not '
                   'show it. It may be real: a business given to the owners, or a tax effect' % (
                       _amt(ni[i]), _amt(after[i])))


def _impossible_cash(c, financial):
    """`financial`: True = skip (a bank's cash flow follows deposits), None = unknown: flag only."""
    if financial or not {CFO, REV, TA, TL, TCA, CASH} <= set(c.v):
        return
    zero = lambda f: np.abs(np.nan_to_num(c.a(f)))
    cash, size = c.a(CFO), _size(c)
    profit = np.maximum.reduce([zero(f) for f in (NI, EBITDA, EBT)]) + zero(DA) + zero(PAYSH)
    for i in range(min(c.n - 1, YEARS * c.rpy)):
        x = cash[i]
        if not (x > zero(REV)[i] and x > CASH_SIZE * size) or not _next_to(c, i):
            continue
        others = np.abs(np.delete(cash[:YEARS * c.rpy], i))
        others = others[np.isfinite(others)]
        shrank = max(0.0, c.at(TA, i + 1) - c.at(CASH, i + 1) - c.at(TA, i) + c.at(CASH, i),
                     c.at(TCA, i + 1) - c.at(CASH, i + 1) - c.at(TCA, i) + c.at(CASH, i))
        #  max() drops a NaN; a missing balance figure is no evidence
        if len(others) < 4 or not np.isfinite([c.at(f, j) for f in (TA, TL, TCA, CASH) for j in (i, i + 1)]).all():
            continue
        source = profit[i] + shrank + max(0.0, c.at(TL, i) - c.at(TL, i + 1))
        usual = np.median(others)
        season = [abs(cash[j]) for j in range(i % c.rpy, c.n, c.rpy) if j != i and np.isfinite(cash[j])]
        if x < CASH_SOURCES_FLAG * source or x < CASH_USUAL_FLAG * usual:
            continue
        why = ('operating cash flow %s against revenue of %s and a usual %s: profit, assets that shrank and '
               'liabilities that grew give at most %s' % (_amt(x), _amt(c.at(REV, i)), _amt(usual), _amt(source)))
        if financial is None or x < CASH_SOURCES * source or x < CASH_USUAL * usual \
                or (season and x < CASH_SEASON * max(season[:YEARS])):
            c.flag(i, IMPOSSIBLE, CFO, why + (', but its sector is not known' if financial is None
                                             else ', which is odd but may be real'))
            continue
        built = abs(c.at(FCF, i) - x - np.nan_to_num(c.at(CAPEX, i))) <= LINES_ADD * x
        year = _by_year(c, i, CFO)
        if year and abs(year[0]) < x / CASH_SOURCES:
            c.set(i, CFO, year[0], YEAR, why + year[1])
            if built:
                c.set(i, FCF, year[0] + np.nan_to_num(c.at(CAPEX, i)), YEAR, 'moves with the repaired cash flow; '
                      'ESTIMATE: capital spending may be wrong too', estimate=True)
            continue
        c.leave_out(i, CFO, why + '. No figure shows the right one; the other cash flow lines of the period may '
                    'be wrong as well')
        if built:
            c.leave_out(i, FCF, 'built from the operating cash flow that was left out')


# ---------------------------------------------------------------------------------------------
#  1. HALF ROW
# ---------------------------------------------------------------------------------------------
HALF_LO, HALF_HI = 0.42, 0.58        # of the same season
SEASONS_ALIKE = (0.74, 1.35)         # the seasons on both sides, against each other
NEXT_FITS = (0.70, 1.40)             # the next half after the repair, against its own season
CARRIED, NOT_CARRIED = (0.65, 2.20), 0.35
CARRY_SIZE = 0.30                    # the missing half must stand out from normal change
CASH_HALF = (0.44, 0.62)             # (free cash flow - capex) / operating cash flow
EBITDA_FITS = 0.05                   # the vendor's EBITDA against the sum of its lines
DA_LOW = 0.60                        # depreciation against the same season
TAX_GAP = 0.20                       # profit before tax - tax - net income, against the usual gap


def _unit(c, i):
    """The rounding of the company's reported figures (1e6, 1e5, ...), from the rows around `i`."""
    rows = [j for j in range(max(0, i - 8), min(c.n, i + 9)) if j != i]
    x = np.concatenate([c.a(f)[rows] for f in INCOME])
    x = np.abs(x[np.isfinite(x) & (x != 0)])
    for u in (1e6, 1e5, 1e4, 1e3):
        if len(x) >= 10 and np.mean(np.abs(x / u - np.round(x / u)) < 1e-6) >= 0.95:
            return u
    return None


def _is_half_unit(x, u):
    """x is k + 1/2 of the company's rounding unit: no reported figure can be, a halved one can."""
    return bool(u and np.isfinite(x) and abs(x / u - np.floor(x / u) - 0.5) < 1e-6)


def _carry(c, i, f, hi=CARRIED[1]):
    """Is the missing half of `f` in the next row?  True / False / None (cannot tell)."""
    x, nxt, usual = c.at(f, i), c.at(f, i - 1), c.at(f, i + 1)
    if not np.isfinite(x) or x == 0 or not np.isfinite(nxt):
        return False
    if not np.isfinite(usual):
        return None
    r = (nxt - usual) / x
    if r <= NOT_CARRIED or (usual != 0 and abs(x) < CARRY_SIZE * abs(usual)):
        return False
    return True if CARRIED[0] <= r <= hi else None


def _cash_halved(c, i):
    """The row's free cash flow was built from HALF its operating cash flow, which the company's
    other rows never do: the vendor halved the cash-flow row too."""
    s = np.array([_div(c.at(FCF, j) - c.at(CAPEX, j), c.at(CFO, j)) for j in range(c.n)])
    oth = np.delete(s, i)[:12]
    oth = oth[np.isfinite(oth)]
    return bool(_between(s[i], *CASH_HALF) and len(oth) >= 4 and _between(np.median(oth), .98, 1.02))


def _half_plan(c, i):
    """(None, why not) or ({row: {field: new value}}, proof, doubt about EBITDA or None) for row
    `i`, whose revenue is about half of the same season on both sides."""
    ratio = {f: _div(c.at(f, i), (c.at(f, i - 2) + c.at(f, i + 2)) / 2) for f in RAW if f in c.v}
    side = lambda f: [_div(c.at(f, i), c.at(f, j)) for j in (i - 2, i + 2)]
    both = lambda f: all(_between(r, HALF_LO, HALF_HI) for r in side(f))
    if not _between(_div(c.at(REV, i - 2), c.at(REV, i + 2)), *SEASONS_ALIKE):
        return None, 'the seasons before and after differ too much from each other'
    unit = _unit(c, i)
    half_unit = {f for f in RAW if f in c.v and _is_half_unit(c.at(f, i), unit)}
    profits = [ratio.get(f, np.nan) for f in (OPI, EBT, NI)]
    halved = sum(_between(r, .35, .65) for r in profits) >= 2 and not any(r >= .8 for r in profits)
    arithmetic = len(half_unit & set(INCOME)) >= 3 and REV in half_unit
    if not (halved or arithmetic):
        return None, 'the profit lines did not halve with revenue, so it may be a real change'
    #  The minority share of profit after tax: the same in this row as in the company's others.
    gap = lambda e, t, n: _div(e - t - n, abs(e))
    others = [gap(c.at(EBT, j), c.at(TAX, j), c.at(NI, j)) for j in range(min(c.n, 12))
              if j not in (i, i - 1)]
    others = [g for g in others if np.isfinite(g)]
    usual_gap = np.median(others) if others else 0.0
    if not abs(gap(c.at(EBT, i), c.at(TAX, i), c.at(NI, i)) - usual_gap) <= TAX_GAP:
        return None, 'profit before tax, tax and net income of the row do not fit together'

    #  WHERE IS THE MISSING HALF, line by line
    carry = {f: _carry(c, i, f) for f in INCOME}
    if carry[REV] is None:
        return None, 'cannot tell whether the next half-year holds the missing half'
    left = lambda f, taken: c.at(f, i - 1) - (c.at(f, i) if taken else 0.0)
    rev = left(REV, carry[REV])
    fits = [(k, g) for k, g in itertools.product((False, True), repeat=2)
            if abs(rev - left(COGS, k) - left(GP, g)) <= .01 * abs(rev)]
    if not fits:
        return None, 'revenue, cost and gross profit of the next half-year do not add up'
    carry[COGS], carry[GP] = min(fits, key=lambda kg: (kg[0] is not carry[COGS]) + (kg[1] is not carry[GP]))
    #  a line that could be decided keeps its answer; the others take the one that adds up
    options = [t for t in itertools.product((False, True), repeat=3)
               if all(carry[f] in (None, x) for f, x in zip((EBT, TAX, NI), t))]
    miss = lambda t: abs(gap(*(left(f, x) for f, x in zip((EBT, TAX, NI), t))) - usual_gap)
    options = [t for t in options if miss(t) <= TAX_GAP]
    if not options:
        return None, 'profit before tax, tax and net income of the next half-year do not fit together'
    carry[EBT], carry[TAX], carry[NI] = min(options, key=miss)
    carry[OPI] = bool(carry[OPI])
    near = [c.at(REV, j) for j in (i + 1, i - 3) if np.isfinite(c.at(REV, j))]
    if not _between(_div(rev, np.mean(near)), *NEXT_FITS):
        return None, 'the next half-year does not fit its own season'

    #  INDEPENDENT WITNESSES
    cash = _cash_halved(c, i)
    lines = sum(_between(ratio.get(f, np.nan), .40, .60) for f in INCOME + (EBITDA, INT, DA))
    eps_full = _between(_div(c.at(EPS, i) * c.at(SH, i), 2 * c.at(NI, i)), .9, 1.1)
    why = []
    if carry[REV]:
        why.append('the next half-year holds the missing half')
    if len(half_unit & set(INCOME)) >= 2:
        why.append('%s end in half a rounding unit, which only a halved figure does'
                   % ', '.join(WORDS[f] for f in INCOME if f in half_unit))
    if cash:
        why.append('free cash flow was built from half the operating cash flow')
    if eps_full:
        why.append('EPS x shares gives twice the net income')
    if lines >= 6:
        why.append('%d of 10 income lines halved together' % lines)
    if not why:
        return None, 'no second figure confirms the halving'

    #  THE NEW VALUES
    now, nxt = {f: 2 * c.at(f, i) for f in INCOME}, {}
    also = {}
    one_side = lambda f: (any(_between(r, HALF_LO, HALF_HI) for r in side(f))
                          and all(_between(r, HALF_LO, HALF_HI) or not np.isfinite(r) for r in side(f)))
    for f in (SGA, RND):
        if f in half_unit or one_side(f):
            also[f] = _carry(c, i, f, 1.5) is True and carry[GP]
    for f in (DA, INT):
        if f in half_unit or both(f):
            also[f] = _carry(c, i, f, 1.5) is True
    if CAPEX in half_unit or cash:
        also[CAPEX] = _carry(c, i, CAPEX, 1.5) is True
    if DIV in half_unit or both(DIV) or (cash and any(_between(r, HALF_LO, .62) for r in side(DIV))):
        also[DIV] = _carry(c, i, DIV, 1.5) is True
    for f in (BUY, ISSUED, PAYSH, CFF):
        if f in half_unit:
            also[f] = False
    now.update({f: 2 * c.at(f, i) for f in also})
    for f, taken in list(carry.items()) + list(also.items()):
        if taken:
            nxt[f] = left(f, True)
    #  EBITDA is a sum: profit before tax + interest + depreciation, or operating profit +
    #  depreciation, whichever the vendor's own row fits.  It moves by what those lines moved, in
    #  the next row too, where the vendor's figure held the halves.  So the year keeps its total.
    odd = None
    if np.isfinite(c.at(EBITDA, i)):
        full = lambda j, new: {f: new.get(f, c.at(f, j)) for f in (OPI, EBT, INT, DA)}
        total = lambda x, legs: sum(np.nan_to_num(x[f]) for f in legs)
        miss = lambda j, x, legs: abs(c.at(EBITDA, j) - total(x, legs))
        legs = min(((EBT, INT, DA), (OPI, DA)), key=lambda q: miss(i, full(i, {}), q))
        now[EBITDA] = c.at(EBITDA, i) + total(full(i, now), legs) - total(full(i, {}), legs)
        if miss(i - 1, full(i - 1, {}), legs) < miss(i - 1, full(i - 1, nxt), legs):
            nxt[EBITDA] = (c.at(EBITDA, i - 1) + total(full(i - 1, nxt), legs)
                           - total(full(i - 1, {}), legs))
        low = _div(now.get(DA, c.at(DA, i)), (c.at(DA, i - 2) + c.at(DA, i + 2)) / 2)
        if miss(i, full(i, {}), legs) > EBITDA_FITS * abs(c.at(EBITDA, i)):
            odd = 'the vendor\'s EBITDA is not the sum of its own lines'
        elif low < DA_LOW:
            odd = ('depreciation is only %.0f%% of the same season, so EBITDA is probably still '
                   'too low' % (100 * low))
    if np.isfinite(c.at(FCF, i)) and (CAPEX in also):
        now[FCF] = c.at(CFO, i) + now[CAPEX]
    if CAPEX in nxt and np.isfinite(c.at(FCF, i - 1)):
        nxt[FCF] = c.at(CFO, i - 1) + nxt[CAPEX]
    #  EPS follows net income only where it was halved with it
    for f, s in ((EPS, SH), (EPSD, SHD)):
        if _between(_div(c.at(f, i) * c.at(s, i), c.at(NI, i)), .9, 1.1):
            now[f] = 2 * c.at(f, i)
        target = _div(nxt.get(NI, c.at(NI, i - 1)), c.at(s, i - 1))
        e, x = c.at(f, i - 1), c.at(f, i)
        if f in now and np.isfinite(target) and abs(e - x - target) < abs(e - target):
            nxt[f] = e - x
    proof = ('revenue %s is %.0f%% and %.0f%% of the same half-year a year earlier and later, with '
             'the profit lines halved too; %s' % (_amt(c.at(REV, i)), 100 * side(REV)[1],
                                                  100 * side(REV)[0], '; '.join(why)))
    return {i: now, i - 1: nxt}, proof, odd


def _half_rows(c):
    if c.rpy != 2 or REV not in c.v:
        return
    year_apart = lambda i, j: (0 <= j < c.n and 11 <= abs(c.month[i] - c.month[j]) <= 13
                               and c.currency[i] == c.currency[j])
    for i in range(min(c.n - 1, YEARS * 2) - 1, -1, -1):
        rev, old, new = c.at(REV, i), c.at(REV, i + 2), c.at(REV, i - 2)
        if not (rev > 0 and year_apart(i, i + 2) and _between(_div(rev, old), HALF_LO, HALF_HI)):
            continue
        if i < 2:
            c.flag(i, HALF_NEWEST, REV, 'revenue %s is %.0f%% of the same half-year a year earlier; '
                   'there is no later year yet to prove an error, so it may be real'
                   % (_amt(rev), 100 * rev / old))
            continue
        if not (year_apart(i, i - 2) and _between(_div(rev, new), HALF_LO, HALF_HI)):
            continue
        plan, proof, *odd = _half_plan(c, i)
        if plan is None:
            c.flag(i, HALF, REV, 'revenue %s is about half of the same half-year on both sides, but '
                   '%s' % (_amt(rev), proof))
            continue
        #  THE YEAR: a half that moved inside its year leaves the year's sum alone.
        moves = [(j, f, x) for j, new in plan.items() for f, x in new.items() if f in c.v]
        if not all(c.fits_the_year([m for m in moves if m[1] == f]) for f in INCOME):
            c.flag(i, HALF, REV, 'revenue %s is about half of the same half-year on both sides, but the '
                   'yearly figures say otherwise' % _amt(rev))
            continue
        for f in {f for _, f, _ in moves} - set(INCOME):
            if not c.fits_the_year([m for m in moves if m[1] == f]):
                for new in plan.values():
                    new.pop(f, None)
        for f, x in plan[i].items():
            c.set(i, f, x, HALF, proof if f != EBITDA else proof + '; EBITDA moved by what its lines moved',
                  estimate=f == EBITDA)
        for f, x in plan[i - 1].items():
            c.set(i - 1, f, x, HALF, 'the missing half of the period to %s was added here and is '
                  'taken out again' % c.ends[i], estimate=f == EBITDA)
        if odd[0]:
            c.flag(i, HALF, EBITDA, 'EBITDA was moved with the repaired lines, but ' + odd[0])


def _half_cash_flags(c):
    if c.rpy != 2 or not {FCF, CAPEX, CFO} <= set(c.v):
        return
    for i in range(min(c.n, 8)):
        if i not in c.marks and _cash_halved(c, i):
            c.flag(i, HALF_CASH, FCF, 'free cash flow %s was built from about half the operating cash '
                   'flow (%s); capital spending and dividends of the row may be half too'
                   % (_amt(c.at(FCF, i)), _amt(c.at(CFO, i))))


# ---------------------------------------------------------------------------------------------
#  2. SHARE COUNT
# ---------------------------------------------------------------------------------------------
OFF = (0.80, 1.25)                  # reported / implied outside this is a candidate
OFF_CLOSE = (0.87, 1.15)            # ... or outside this, if the implied count fits within 5%
AGREES = 0.05                       # a GOOD row: reported and implied within 5%
MIN_GOOD = 4
FIT = (0.85, 1.15)                  # against the nearest good rows
EPS_ROUNDING = 0.03                 # EPS is given to 0.01: at most 3% of rounding
EPS_ROUNDING_TWIN = 0.05            # ... or 5% beside a repaired row with the same wrong count
SAME_COUNT = 1.10                   # two reported counts this close are the same count
NEAR_ROWS = 4                       # a good row further away proves nothing
PRICE_JUMP = 2.5                    # the kept price against the good rows around it
PRICE_MARGIN = 0.05                 # the changed price must fit better than the old by this (log)
REAL_CHANGE = 0.30                  # cash raised or spent that would explain the gap


def _share_count(c):
    """Judge every odd row, then flag instead where the same wrong count would stay in rows that
    cannot be proven: repairing only some of them would invent a buyback or an issue."""
    if not {SH, EPS, NI, MC} <= set(c.v):
        return
    sh, eps, ni, mc = (c.a(f).copy() for f in (SH, EPS, NI, MC))
    rows, window = min(c.n, YEARS * c.rpy + NEAR_ROWS), min(c.n, YEARS * c.rpy)
    with np.errstate(divide='ignore', invalid='ignore'):
        implied = np.where(sh > 0, ni / eps, np.nan)
        implied = np.where(implied > 0, implied, np.nan)
        ratio = sh / implied
        rounding = .005 / np.abs(eps)
    good = (np.abs(ratio - 1) <= AGREES) & (rounding <= EPS_ROUNDING)
    usable = np.isfinite(ratio[:rows]) & (rounding[:rows] <= EPS_ROUNDING)
    if good[:rows].sum() < MIN_GOOD or good[:rows].sum() < .5 * usable.sum():
        return
    near = lambda a, b: _between(_div(a, b), 1 / SAME_COUNT, SAME_COUNT)
    judged, count, solid, notes = {}, sh.copy(), good.copy(), {}    # solid: good, or judged repairable
    #  A row judged newer than another confirms it like a good one, so repeat until nothing is added.
    while True:
        n_judged, notes = len(judged), {}
        for i in range(window - 1, -1, -1):
            if i in judged or not np.isfinite(ratio[i]) or OFF_CLOSE[0] <= ratio[i] <= OFF_CLOSE[1]:
                continue
            older = next((j for j in range(i + 1, min(c.n, i + 1 + NEAR_ROWS)) if solid[j]), None)
            newer = next((j for j in range(i - 1, max(-1, i - 1 - NEAR_ROWS), -1) if solid[j]), None)
            if older is None or _between(sh[i] / count[older], *FIT) \
                    or not _between(implied[i] / count[older], *FIT):
                continue                # the reported count is no odder than the EPS: nothing to say
            if OFF[0] <= ratio[i] <= OFF[1] and abs(implied[i] / count[older] - 1) > AGREES:
                continue
            twin = older in judged and near(sh[i], sh[older])
            if rounding[i] > (EPS_ROUNDING_TWIN if twin else EPS_ROUNDING):
                continue
            #  EPS leaves out preferred dividends and the like, so the good rows' own gap is kept; with
            #  good rows on both sides that agree, the middle one of the three.
            around_ok = [ratio[j] for j in range(max(0, i - 8), min(c.n, i + 9)) if good[j]]
            new = float(implied[i] * (np.median(around_ok) if around_ok else 1.0))
            if newer is not None and abs(count[newer] / count[older] - 1) <= AGREES:
                new = float(np.median([new, count[newer], count[older]]))
            why = ('reported %s shares; net income / EPS gives %s, and the period to %s had %s'
                   % (_amt(sh[i]), _amt(new), c.ends[older], _amt(count[older])))

            def no(text):
                notes[i] = why + '; but ' + text
            if newer is not None and not _between(implied[i] / count[newer], *FIT):
                no('the later periods do not confirm it')
                continue
            if any(good[j] and near(sh[i], sh[j]) for j in range(
                    max(0, i - NEAR_ROWS), min(c.n, i + NEAR_ROWS + 1)) if j != i):
                no('another period on file supports the reported count')
                continue
            before = next((j for j in range(older + 1, min(c.n, older + 1 + NEAR_ROWS)) if solid[j]), None)
            if newer is None and (before is None or not _between(count[older] / count[before], *FIT)):
                no('the share count was already changing fast and no later period confirms it')
                continue
            #  THE PRICE: market cap / shares of the good rows around it, against the two readings
            around = [np.log(mc[j] / sh[j]) for j in (older, newer)
                      if j is not None and good[j] and mc[j] > 0]
            if not around and older in judged:
                around = [judged[older]['price']]
            per_share = _div(_div(c.at(NI, i), c.at(NIPS, i)), sh[i])      # 1: vendor used the wrong count
            if not around or not mc[i] > 0 or not np.isfinite(per_share):
                no('there is no price to check it against')
                continue
            #  WHICH ERROR.  The vendor's own net income per share says which count it used elsewhere:
            #  the wrong one -> its market cap is price x wrong count (checked: in every such newest
            #  row the profile's price is the row's price);  the right one -> the market cap is right.
            as_is = abs(np.log(mc[i] / sh[i]) - np.mean(around))
            fixed = abs(np.log(mc[i] / new) - np.mean(around))
            if abs(per_share - 1) <= .03 and as_is <= np.log(PRICE_JUMP):
                cap_wrong = True
            elif abs(per_share * ratio[i] - 1) <= .07 and fixed < as_is - PRICE_MARGIN:
                cap_wrong = False
            else:
                no('the price does not say whether the market cap is wrong with it')
                continue
            #  A SPLIT in the newest rows looks the same while EPS is still on the old basis: the price
            #  drops, the market cap does not.  A later row settles it; until then, flag.
            times = max(ratio[i], 1 / ratio[i])
            if cap_wrong and newer is None and fixed < as_is:
                no('the market cap did not jump with the count, so it may be a split')
                continue
            if not cap_wrong and round(times) >= 2 and abs(times / round(times) - 1) <= .03:
                no('the gap is a whole number, so it may be a split')
                continue
            #  A REAL raise, takeover or buyback leaves money or equity behind
            value = abs(sh[i] - new) * mc[i] / (sh[i] if cap_wrong else new)
            grown = c.at(EQ, i) - c.at(EQ, i + 1) - c.at(NI, i)
            money = (max(np.nan_to_num(c.at(ISSUED, i)), np.nan_to_num(grown)) if ratio[i] > 1
                     else abs(np.nan_to_num(c.at(BUY, i))))
            if money >= REAL_CHANGE * value:
                no('%s of new or returned capital in the period may explain it' % _amt(money))
                continue
            judged[i] = {'new': new, 'cap_wrong': cap_wrong, 'why': why,
                         'price': np.log(mc[i] / (sh[i] if cap_wrong else new))}
            solid[i], count[i] = True, new
        if len(judged) == n_judged:
            break
    for i in sorted(notes, reverse=True):
        c.flag(i, SHARES, SH, notes[i])
    for i in sorted(judged, reverse=True):
        x = judged[i]
        left = [j for j in range(window) if j != i and not good[j] and near(sh[i], sh[j])
                and j not in judged]
        if left:
            c.flag(i, SHARES, SH, x['why'] + '; but the period to %s has the same count and cannot '
                   'be proven wrong' % c.ends[left[0]])
            continue
        if x['cap_wrong']:
            c.per_share_moves.add(i)
            c.set(i, MC, mc[i] * x['new'] / sh[i], SHARES, 'the vendor multiplied the price by the wrong share '
                  'count; price %s kept' % _amt(mc[i] / sh[i]))
        else:
            x['why'] += '; the market cap fits the right count and is kept'
        if _between(c.at(SHD, i) / sh[i], .9, 1.1):
            c.set(i, SHD, c.at(SHD, i) * x['new'] / sh[i], SHARES, 'the same error as in the share count')
        c.set(i, SH, x['new'], SHARES, x['why'])
    #  An odd count between two repaired or good rows that EPS cannot settle: say that it stays.
    now = c.a(SH)
    for i in range(1, window - 1):
        a, b = now[i - 1], now[i + 1]
        if (i not in c.marks and not good[i] and {i - 1, i + 1} & set(c.marks)
                and _between(_div(a, b), .95, 1.05)
                and not _between(_div(now[i], a), *FIT)
                and not any(x['row'] == i and x['rule'] == SHARES for x in c.records)):
            c.flag(i, SHARES, SH, 'reported %s shares between periods of %s and %s; EPS does not settle it, so '
                   'the vendor\'s count stays' % (_amt(now[i]), _amt(b), _amt(a)))


# ---------------------------------------------------------------------------------------------
#  3. PAYMENTS
# ---------------------------------------------------------------------------------------------
MIRROR_FIELDS = {DIV: -1, BUY: -1, ISSUED: 1, INT: 1}     # field -> its normal sign
MIRROR_TOL, REPEAT_TOL = 1e-3, 5e-3
PAST_YEARS = 3                      # all of them, at least 2, must pay in the season
REPEAT_YEARS = 3                    # earlier paying years that must all skip the quarter
REPEAT_NOTHING = 0.02               # up to 2% of the payment counts as no payment
REPEAT_SIZE = (0.75, 1.60)          # the payment against last year's: a split payment is smaller


def _quarter(p):
    return int(p[1]) if len(p) == 2 and p[0] == 'Q' and p[1] in '1234' else 0


def _missing_payment(a, q, i, before):
    """(estimate, how) of a payment the vendor lost.  `before`: this fiscal year's earlier quarters.
    The ONLY guess in the payment rules: yearly statements would replace it by arithmetic.
    Two or more payments before it: the middle one by size (the smaller of two).  One: never copied.
    It counts only if the company's own PAST years pay in this season, and then the smaller of the
    two levels."""
    if (before != 0).sum() != 1:
        return (float(before[np.argsort(np.abs(before))[(len(before) - 1) // 2]]),
                'the %s of those quarters' % ('smaller' if len(before) == 2 else 'middle one'))
    paid = float(before[before != 0][0])
    past = []
    for j in range(i + 4, min(len(a), i + 4 * PAST_YEARS + 1), 4):
        if q[j] != q[i]:
            break
        past.append(a[j])
    past = np.array(past)
    regular = len(past) >= 2 and (past * paid > 0).all()
    if not regular:
        return 0.0, 'nothing, as the past years do not pay regularly in this quarter'
    return (min(paid, float(np.median(past)), key=abs),
            'past years pay in this quarter; the smaller of their usual level and this year\'s payment')


def _mirrors(c):
    if c.rpy != 4:
        return
    q = [_quarter(p) for p in c.period]
    for f, sign in MIRROR_FIELDS.items():
        if f not in c.v:
            continue
        a = c.v[f]                  # oldest first, so a repaired quarter is what the next one sees
        for i in range(min(c.n - 1, (YEARS + 1) * 4) - 1, -1, -1):
            k = q[i]
            if k < 2 or i + k > c.n or q[i + 1:i + k] != list(range(k - 1, 0, -1)):
                continue
            before = a[i + 1:i + k]
            s = before.sum()
            if not (np.isfinite(a[i] + s) and s != 0 and (before * s >= 0).all()
                    and abs(a[i] + s) <= MIRROR_TOL * abs(s)):
                continue
            base = '%s %s is exactly minus the quarters before it in its year (%s): the vendor had no ' \
                   'year-to-date figure' % (WORDS[f], _amt(a[i]), _amt(s))
            if s * sign < 0:
                if i < 8:
                    c.flag(i, MIRROR, f, base + '; but those quarters have the unusual sign '
                           'themselves, so either may be the wrong one')
                continue
            if k < 4 and i > 0 and q[i - 1] == k + 1 and a[i - 1] * s > 0 \
                    and abs(a[i - 1]) >= (1 - MIRROR_TOL) * abs(s):
                if not c.fits_the_year([(i - 1, f, a[i - 1] - s), (i, f, 0.0)]):
                    continue
                c.set(i - 1, f, a[i - 1] - s, MIRROR, 'ESTIMATE: taken to hold the whole year to date '
                      '(%s); the quarters before it had %s of that' % (_amt(a[i - 1]), _amt(s)), estimate=True)
                c.set(i, f, 0.0, MIRROR, base + '; ESTIMATE: the next quarter is taken to hold the whole '
                      'year to date', estimate=True)
            else:
                value, how = _missing_payment(a, q, i, before)
                if value and c.nearer_the_year(i, f, 0.0, value):
                    value, how = 0.0, 'nothing, as that comes nearer to the yearly figure'
                if not c.fits_the_year([(i, f, value)]):
                    c.flag(i, MIRROR, f, base + '; an estimate would take the year further from its '
                           'yearly figure, so the vendor\'s figure stays')
                    continue
                c.set(i, f, value, MIRROR, base + '; ESTIMATE: ' + how, estimate=True)


def _repeats(c):
    if c.rpy != 4:
        return
    q = [_quarter(p) for p in c.period]
    for f in (DIV, BUY):
        if f not in c.v:
            continue
        a = c.v[f]
        for i in range(min(c.n, YEARS * 4)):
            k = q[i]
            if k < 2 or i + k > c.n or q[i + 1:i + k] != list(range(k - 1, 0, -1)):
                continue
            before = a[i + 1:i + k]
            s = before.sum()
            if not (np.isfinite(a[i] + s) and s < 0 and (before <= 0).all()
                    and abs(a[i] - s) <= REPEAT_TOL * abs(s)):
                continue
            #  every other year on file, by its own quarters
            years = []
            for j in list(range(i - 4, -1, -4)) + list(range(i + 4, c.n, 4)):
                if q[j] != k:
                    break
                lo = j - (4 - k)
                if lo >= 0 and j + k <= c.n:
                    years.append((j > i, a[lo:j + k][::-1]))          # Q1..Q4
            older = [y for past, y in years if past][:YEARS]
            paid = [y for y in older if np.isfinite(y).all() and y.sum() < 0]
            skips = [abs(y[k - 1]) <= REPEAT_NOTHING * abs(s) for _, y in years[:YEARS + 1]]
            if len(paid) < 2 or not all(skips):
                continue            # it does pay in that quarter, or has no history: ordinary
            words = '%s %s repeats the sum of the quarters before it in its year (%s)' % (
                WORDS[f], _amt(a[i]), _amt(s))
            now = set(np.flatnonzero(before[::-1] < .05 * s))
            same = all(set(np.flatnonzero(y < .05 * y.sum())) == now for y in paid)
            size = _div(s, paid[0].sum())
            #  one digit and zeros (-1m) can repeat by rounding alone
            exact = abs(s) / 10 ** np.floor(np.log10(abs(s))) % 1 > 1e-9
            if not c.fits_the_year([(i, f, 0.0)]):
                continue            # the yearly figure needs this payment
            if len(paid) >= REPEAT_YEARS and len(paid) == len(older) and same and exact \
                    and _between(size, *REPEAT_SIZE):
                c.set(i, f, 0.0, REPEAT, words + '; in each of the %d earlier years on file it paid '
                      'in the same earlier quarter and next to nothing in this one' % len(paid))
            elif i < 8:
                c.flag(i, REPEAT, f, words + '; the earlier years skip this quarter but do not prove '
                       'an error (%s)' % (
                           'the payment may be split in two' if size < REPEAT_SIZE[0]
                           else 'a round amount can repeat by chance' if not exact
                           else 'its payments follow no fixed pattern'))


def _pay_in_shares(c):
    if PAYSH not in c.v:
        return
    x = c.a(PAYSH)[:12]
    gone = ~np.isfinite(x) | (x == 0)
    rows = [int(i) for i in np.flatnonzero(gone[:2 * c.rpy])]
    if rows and (~gone).sum() >= 4 and (~gone).mean() >= .5:
        c.flag(rows[0], SBC, PAYSH, 'pay in shares is zero or missing in %d of the last %d periods (%s) '
               'although the company reports it in others (usual %s a period)' % (
                   len(rows), min(c.n, 2 * c.rpy), ', '.join(str(c.ends[i]) for i in rows[:4])
                   + (' ...' if len(rows) > 4 else ''), _amt(np.median(x[~gone]))))


PROFILE_OFF = 1.5


def _profile(c, entry):
    """The vendor's profile: its own market cap / price = the shares today.  FLAG ONLY."""
    if not isinstance(entry, dict) or entry.get('isAdr') or not c.n:
        return
    if entry.get('currency') != c.currency[0]:
        return                      # another currency or pence: not the same figure
    try:
        shares = float(entry.get('mktCap')) / float(entry.get('price'))
    except (TypeError, ValueError, ZeroDivisionError):
        return
    r = _div(c.at(SH, 0), shares)
    if shares > 0 and np.isfinite(r) and r > 0 and max(r, 1 / r) > PROFILE_OFF:
        c.flag(0, PROFILE, SH, 'the newest row %s %s shares; the vendor\'s profile gives %s today '
               '(share classes or a recent issue can explain it)' % (
                   'uses' if 0 in c.marks else 'reports', _amt(c.at(SH, 0)), _amt(shares)))


# ---------------------------------------------------------------------------------------------
#  figures built from a repaired one
# ---------------------------------------------------------------------------------------------
def _derive(c):
    """Move every vendor ratio of the changed rows by formula(after) / formula(before)."""
    for i in sorted(c.marks):
        moved = []

        def scale(f, factor):
            if f in c.v and np.isfinite(c.v[f][i]) and np.isfinite(factor) and factor != 1:
                c.v[f][i] *= factor
                moved.append(f)
        leg = lambda f, book: 1.0 if f is None else (book[f][i] if f in book else np.nan)
        #  EBITDA holds interest: follow a repaired interest where the vendor's sum shows it
        d = c.at(INT, i) - c.vendor[INT][i] if INT in c.v else 0.0
        if d and EBITDA in c.v and c.at(EBITDA, i) == c.vendor[EBITDA][i] \
                and any(m.startswith(('%s:%s' % (INT, MIRROR), '%s:%s' % (INT, YEAR))) for m in c.marks[i]):
            total = c.at(EBT, i) + c.vendor[INT][i] + c.at(DA, i)
            if abs(c.v[EBITDA][i] - total) <= .005 * abs(total):
                c.v[EBITDA][i] += d
                moved.append(EBITDA)
        for f, (up, down) in FORMULAS.items():
            if f not in c.v:
                continue
            old, new = _div(leg(up, c.vendor), leg(down, c.vendor)), _div(leg(up, c.v), leg(down, c.v))
            if np.isfinite(old) and old != 0:
                scale(f, new / old)
            if np.isfinite(old) and np.isfinite(c.v[f][i]) and not np.isfinite(new) \
                    and {up, down} & set(c.left_out.get(i, ())):
                c.v[f][i] = np.nan      # built from a figure that was left out
                moved.append(f)
        if MC in c.v:
            scale(MCU, _div(c.at(MC, i), c.vendor[MC][i]))
        if i in c.per_share_moves:
            for f in PER_SHARE:
                scale(f, c.vendor[SH][i] / c.at(SH, i))
        for r in c.records:
            if r['status'] in (REPAIR, LEFT_OUT) and r['row'] == i:
                r['also_moved'] = ', '.join(dict.fromkeys(moved))


# ---------------------------------------------------------------------------------------------
#  the panel
# ---------------------------------------------------------------------------------------------
def repair_panel(cdx_df, as_of=None, profile_map=None, yearly=None, years=None, financial=None):
    """(repaired copy with `COLUMN`, records, {source: positions of its rows, newest first}).
    Rows not yet published on `as_of` are neither read nor changed.  A company whose repair raises is left alone
    and named in a flag.  `yearly`: the run's yearly statements, each used from its publication on;
    `financial`: {source: True / False / None = no usable sector}, for the cash flow rule; without
    it that rule only flags.  `years`, a list, collects what became of every year that was compared.  `price`, `epsTTM`, `grahamNumber` are re-stamped by getData_fmp's code."""
    import getData_fmp as gdf
    out = cdx_df.copy()
    w = pd.DataFrame({'source': out['source'].to_numpy(),
                      '_d': pd.to_datetime(out['date'], errors='coerce').to_numpy(),
                      '_pe': pd.to_datetime(out['periodEndDate'] if 'periodEndDate' in out.columns
                                            else out['date'], errors='coerce').to_numpy()})
    w['pos'] = np.arange(len(w))
    keep = w['_d'].notna()
    if as_of is not None:
        #  PUBLISHED by then, as the scorer cuts it: filing date, else period end + a long lag.
        from pit_slice import availability_date
        keep &= (availability_date(out) <= pd.Timestamp(as_of)).to_numpy()
    us, copied, alone, broken = {}, {}, [], []
    try:
        out, us, copied, alone = us_line.correct(out, keep.to_numpy())
        copied = dict(copied)
    except Exception as e:      # the other repairs go on, with the panel as it was
        broken = ['the correction of Canadian dollars labelled USD failed and was not applied (%s: %s)' % (type(e).__name__, e)]
        print('!!! TORONTO LISTINGS: ' + broken[0], flush=True)
    w = w[keep].sort_values(['source', '_d', '_pe', 'pos'], ascending=[True, False, False, True],
                            kind='mergesort')
    freq = rp.frequency_by_source(out)
    marks, undo = np.array([''] * len(out), dtype=object), {}
    records, touched, profile_map = [], {}, profile_map or {}
    records += [{**dict.fromkeys(COLUMNS, ''), 'status': FLAG, 'source': 'all .TO', 'row': 0, 'rule': 'repair_failed', 'proof': x}
                for x in broken]
    cols = [f for f in dict.fromkeys(RAW + READ_ONLY + ('period', 'reportedCurrency', 'date', 'periodEndDate'))
            if f in out.columns]
    view = out[cols]
    by_year = {}
    if yearly is not None and len(yearly):
        if as_of is not None:
            yearly = yearly[(published(yearly) <= pd.Timestamp(as_of)).to_numpy()]
        by_year = dict(tuple(yearly.groupby('source', sort=False)))
        by_year.update({s: by_year.get(u) for s, u in us.items()})      # the same company, in USD
    for source, g in w.groupby('source', sort=False):
        pos = g['pos'].to_numpy()
        sub = view.iloc[pos].copy()
        sub['_d'] = g['_d'].to_numpy()
        rpy = rp.rows_per_year(freq, source)
        c = _Company(source, sub, rpy)
        try:
            with np.errstate(all='ignore'):
                _years(c, by_year.get(source))
                _impossible_income(c)
                _impossible_cash(c, (financial or {}).get(source))
                _half_rows(c)
                _share_count(c)
                _mirrors(c)
                _repeats(c)
                _derive(c)
                _half_cash_flags(c)
                _pay_in_shares(c)
                _profile(c, profile_map.get(source))
            stamped = None
            if c.marks or any(p in copied for p in pos):
                pre, post = (x.iloc[pos].reset_index(drop=True) for x in (cdx_df, out))
                for f, a in c.v.items():
                    hit = np.flatnonzero(~((a == c.vendor[f]) | (np.isnan(a) & np.isnan(c.vendor[f]))))
                    if len(hit):
                        col = pd.to_numeric(post[f], errors='coerce').astype('float64')
                        col.iloc[hit] = a[hit]
                        post[f] = col
                if c.left_out and STAMP in post.columns:
                    for i, fields in c.left_out.items():
                        k = post.columns.get_loc(STAMP)
                        post[STAMP] = post[STAMP].astype('object')
                        post.iat[i, k] = npol.stamp_with(post.iat[i, k], fields)
                if {MC, SH, NI, 'bookValuePerShare'} <= set(post.columns):
                    post, _ = gdf._restamp_like_fetch(pre, post, rpy, False)
                stamped = (pre, post)
        except Exception as e:
            c.records = [c._rec(FLAG, 0, 'repair_failed', '', np.nan, np.nan,
                                'the repair of this company failed and was not applied (%s: %s)'
                                % (type(e).__name__, e))]
            stamped = None
            c.marks, c.years = {}, []
            for f in us_line.COPIED if source in us else ():     # its US figures go out as well
                if f in out.columns:
                    out.iloc[pos, out.columns.get_loc(f)] = cdx_df[f].iloc[pos].to_numpy()
        if stamped is not None:
            _us_line_records(c, pos, copied, us)
        c.records += [c._rec(FLAG, i, CURRENCY, NI, c.at(NI, i), np.nan, 'figures are %.3f times what the vendor\'s own '
                             'ratios say: Canadian dollars labelled USD; there is no US line to correct them' % r)
                      for i, p in enumerate(pos) for q, r in alone if p == q]
        records += c.records
        if years is not None:
            years += [(source, y['end'], f, state) for y in c.years for f, state in y['state'].items()]
        if stamped is not None:
            pre, post = stamped
            for i, m in c.marks.items():
                marks[pos[i]] = '; '.join(m)
            for f in post.columns:
                a, b = pre[f], post[f]
                hit = np.flatnonzero(~((a == b) | (a.isna() & b.isna())).to_numpy(dtype=bool))
                if len(hit):
                    if b.dtype == object and out[f].dtype != object:
                        out[f] = out[f].astype('object')
                    out.iloc[pos[hit], out.columns.get_loc(f)] = b.iloc[hit].to_numpy()
                    for k in hit:
                        x = a.iloc[k]
                        undo.setdefault(pos[k], {})[f] = x if isinstance(x, str) or x is None else float(x)
            touched[source] = pos
    out[COLUMN] = marks
    out[ORIGINAL] = [json.dumps(undo[k]) if k in undo else '' for k in range(len(out))]
    return out, pd.DataFrame(records, columns=COLUMNS), touched


def _us_line_records(c, pos, copied, us):
    """One record a quarter for `us_line`: revenue or the first figure, the others with old and new value."""
    for i, p in enumerate(pos):
        new = copied.get(p)
        if new:
            f = next(iter(new))
            c.records.append({**c._rec(REPAIR, i, CURRENCY, f, *new[f], 'Canadian dollars labelled USD; the US line '
                                       '%s has the same quarter in USD' % us[c.source]), 'kind': PROVEN, 'also_moved':
                              ', '.join('%s %s -> %s' % (g, _amt(a), _amt(b)) for g, (a, b) in new.items() if g != f)})
            c.marks[i] = ['%s:%s' % (g, CURRENCY) for g in new] + c.marks.get(i, [])


def vendor_figures(cdx_df):
    """(the panel with the vendor's own figures again, the sources that had been repaired).  Works on
    any cut of a repaired panel: every row carries what was replaced in it."""
    if ORIGINAL not in cdx_df.columns:
        return cdx_df, set()
    out = cdx_df.drop(columns=[COLUMN, ORIGINAL], errors='ignore').copy()
    hit = np.flatnonzero((cdx_df[ORIGINAL].fillna('') != '').to_numpy())
    cells = {}
    for k in hit:
        for f, x in json.loads(cdx_df[ORIGINAL].iloc[k]).items():
            cells.setdefault(f, []).append((k, x))
    for f, at in cells.items():
        out.iloc[[k for k, _ in at], out.columns.get_loc(f)] = [x for _, x in at]
    return out, set(cdx_df['source'].iloc[hit])


def _positions(cdx_df, sources):
    """{source: positions of its rows, newest first}, for `_rebuild_stage1`."""
    w = pd.DataFrame({'source': cdx_df['source'].to_numpy(), 'pos': np.arange(len(cdx_df)),
                      '_d': pd.to_datetime(cdx_df['date'], errors='coerce').to_numpy(),
                      '_pe': pd.to_datetime(cdx_df['periodEndDate'] if 'periodEndDate' in cdx_df.columns
                                            else cdx_df['date'], errors='coerce').to_numpy()})
    w = w[w['source'].isin(sources) & w['_d'].notna()].sort_values(
        ['source', '_d', '_pe', 'pos'], ascending=[True, False, False, True], kind='mergesort')
    return {s: g['pos'].to_numpy() for s, g in w.groupby('source', sort=False)}


def vendor_panel(dmdic):
    """A copy of a run's dictionary with the VENDOR's panel in it, for every backtest: cut at a date,
    it must see only the repairs that could be proven then, and `run` makes those afresh.  The
    dictionary itself is not changed; one without repairs comes back as it is."""
    cdx = dmdic.get('cdx_df')
    if cdx is None or ORIGINAL not in getattr(cdx, 'columns', ()):
        return dmdic
    old, sources = vendor_figures(cdx)
    out = {k: v for k, v in dmdic.items() if k != KEY}
    out['cdx_df'] = old
    if sources and dmdic.get('BoMetric_df') is not None:
        out['BoMetric_df'], n = _rebuild_stage1(dmdic['BoMetric_df'], cdx, old, _positions(old, sources))
        if n:
            import calcScore as csf
            out.update(csf.getAves2(out['BoMetric_df']))
    return out


def _rebuild_stage1(bm, old, new, touched):
    """The Stage-1 rows of the touched companies, from getData_fmp's own builder.  Built twice,
    before and after, and only the cells the repair moved are taken: every other cell keeps its
    saved value (the oldest saved rows were built on history the panel no longer holds)."""
    import createDicts as cdic
    import getData_fmp as gdf
    dd = cdic.getDicts()
    packed = (dd[2], dd[3], dd[5], dd[4], dd[6])
    freq = rp.frequency_by_source(old)
    where = bm.groupby('source', sort=False).indices
    out, n = bm.copy(), 0
    for source, pos in touched.items():
        rows = where.get(source)
        if rows is None:
            continue
        rpy = rp.rows_per_year(freq, source)
        built = []
        for frame in (old, new):
            tf = frame.iloc[pos].reset_index(drop=True)
            tmp = pd.DataFrame(columns=list(bm.columns))
            tmp['date'], tmp['source'] = tf['date'].values, source
            built.append(gdf.build_bometric_rows(tf, tmp, rpy, dicts=packed, trim=False))
        day = lambda s: pd.to_datetime(s, errors='coerce').to_numpy()
        saved, fresh = day(bm['date'].iloc[rows]), day(built[1]['date'])
        if len(set(saved)) == len(saved) and len(set(fresh)) == len(fresh):
            at = {d: k for k, d in enumerate(fresh)}
            pairs = [(r, at[d]) for r, d in zip(rows, saved) if d in at]
        else:                       # two reports on one date: the frames share their order
            order = np.argsort(-saved.astype('int64'), kind='stable')
            pairs = [(rows[o], k) for k, o in enumerate(order) if k < len(fresh)
                     and saved[o] == fresh[k]]
        if not pairs:
            continue
        to, frm = (np.array(x) for x in zip(*pairs))
        for f in bm.columns:
            if f in ('date', 'source') or f not in built[1].columns:
                continue
            a, b = (pd.to_numeric(x[f], errors='coerce').to_numpy(dtype='float64')[frm] for x in built)
            a, b = (np.where(np.isfinite(x), x, np.nan) for x in (a, b))
            hit = ~((a == b) | (np.isnan(a) & np.isnan(b)))
            if hit.any():
                out.iloc[to[hit], out.columns.get_loc(f)] = b[hit]
                n += int(hit.sum())
    return out, n


# ---------------------------------------------------------------------------------------------
#  outputs
# ---------------------------------------------------------------------------------------------
MAX_LINES = 4


def _lines(records):
    """{source: [plain line, ...]}: one line per repaired row and rule, then the flags."""
    out = {}
    for (source, rule, row), g in records[records['status'] == REPAIR].groupby(
            ['source', 'rule', 'row'], sort=False):
        first = g[g['field'] == SH].iloc[0] if (g['field'] == SH).any() else g.iloc[0]
        more = [WORDS.get(f, f) for f in g['field'] if f != first['field']]
        out.setdefault(source, []).append(
            '%s, period to %s: %s %s -> %s%s. Why: %s.' % (
                {BY_YEAR: 'Repaired, proven by the year', ESTIMATE: 'Repaired, estimated'}.get(
                    first['kind'], 'Repaired'),
                first['period_end'], WORDS.get(first['field'], first['field']),
                _amt(first['vendor_value']), _amt(first['value_used']),
                ' (also %s)' % ', '.join(more) if more else '', first['proof']))
    for (source, row), g in records[records['status'] == LEFT_OUT].groupby(['source', 'row'], sort=False):
        out.setdefault(source, []).append('Left out of the score, period to %s: %s %s cannot be right. Why: %s.' % (
            g['period_end'].iloc[0], WORDS[g['field'].iloc[0]], _amt(g['vendor_value'].iloc[0]), g['proof'].iloc[0]))
    flags = records[(records['status'] == FLAG) & ~records['rule'].isin([YEAR_SMALL, FILING_SMALL])]
    #  the newest years come first; the older ones of the same company are in the CSV
    for source, g in flags.groupby('source', sort=False):
        old = g['rule'].isin([YEAR, FILING]) & (g['row'] > g.groupby('rule')['row'].transform('min'))
        out.setdefault(source, []).extend(
            'Not repaired, check, period to %s: %s.' % (r.period_end, r.proof) for r in g[~old].itertuples())
    for x in out.values():          # the first line about the company's own filing is never cut off
        x.sort(key=lambda t, first=next((t for t in x if FILED in t), None): t != first)
    return {s: x[:MAX_LINES] + (['and %d more in the VendorRepairs CSV' % (len(x) - MAX_LINES)]
                                if len(x) > MAX_LINES else []) for s, x in out.items()}


def lines_for(summary, source):
    return list(((summary or {}).get('lines') or {}).get(source) or []) if isinstance(summary, dict) else []


def _market(source):
    return '.' + source.rsplit('.', 1)[1] if '.' in str(source) else 'US'


def _year_counts(years):
    """{market: [years checked, all adding up, repaired, flagged]}.  A company-year is 'repaired' if a
    figure of it was, else 'flagged' if one stays open, else it adds up (yearly figures of no use aside)."""
    out, seen = {}, {}
    for source, end, _, state in years:
        seen.setdefault((source, end), set()).add(state)
    for (source, _), states in seen.items():
        if states == {'unusable'}:
            continue
        x = out.setdefault(_market(source), [0, 0, 0, 0])
        x[0] += 1
        x[2 if 'repaired' in states else 3 if 'open' in states else 1] += 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1][0]))


def _year_note(counts):
    """One log line: how the vendor's quarters did against its own yearly statements, per market."""
    if not counts:
        return ''
    total = [sum(x[k] for x in counts.values()) for k in range(4)]
    text = lambda x: '%d years checked, %d add up, %d repaired, %d flagged' % tuple(x)
    return 'YEARLY CHECK: %s. By market: %s.' % (
        text(total), '; '.join('%s %d/%d/%d/%d' % ((m,) + tuple(x)) for m, x in counts.items()))


def _write_csv(records, note, path, run_date):
    try:
        if path is None:
            import transfer_utils as _tu
            path = os.path.join(_tu.EVIDENCE_DIR,
                                CSV_NAME % (run_date or pd.Timestamp.today().strftime('%Y-%m-%d')))
        run = pd.DataFrame([{'status': 'RUN', 'proof': note}], columns=COLUMNS)
        frames = [records, run] if len(records) else [run]
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        return path
    except Exception as e:
        print('WARNING: could not write the vendor-repairs CSV (%s: %s)' % (type(e).__name__, e), flush=True)
        return None


def _profile_map(dmdic):
    """This panel's own profile capture, or {}.  Asked for by run (`carveOut` owns the file)."""
    try:
        import carveOut as co
        day = str(dmdic.get('panel_fetch_date') or '')[:10]
        for folder in (co._MODULE_DIR, '.'):
            got = co.profile_map_for_run(folder, day) if day else {}
            if got:
                return got
    except Exception:
        pass
    return {}


def _financial(cdx_df):
    """{source: financial?} from the run's own sector map; None where it has no usable sector."""
    try:
        names = list(cdx_df['source'].unique())
        fin, known, unknown = sf._financial_by_source(names, None)
        return {s: None if s in unknown else fin[s] for s in names} if known else {}
    except Exception:
        return {}


def run(dmdic, as_of=None, run_date=None, csv_path=None, profile_map=None, verbose=True):
    """THE PRODUCTION ENTRY POINT.  Swaps the repaired `cdx_df`, `BoMetric_df` and their medians into
    `dmdic` and returns the summary (also under `KEY`), or None when OFF.  NEVER RAISES."""
    if not ENABLED:
        if verbose:
            print('VENDOR REPAIRS: OFF -- the vendor\'s figures are used as they are.', flush=True)
        return None
    cdx = dmdic.get('cdx_df')
    done = dmdic.get(KEY)
    if cdx is not None and COLUMN in getattr(cdx, 'columns', ()) and isinstance(done, dict) \
            and done.get('scope') == (len(cdx), str(as_of)):
        if verbose:
            print('VENDOR REPAIRS: this panel is already repaired -- nothing more changed.', flush=True)
        return done
    try:
        #  A repaired panel that comes back cut (a backtest on a saved run): its repairs may rest on
        #  rows that are gone, so start again from the vendor's figures it carries.
        vendor, before = vendor_figures(cdx)
        years = []
        new, records, touched = repair_panel(
            vendor, as_of=as_of, profile_map=_profile_map(dmdic) if profile_map is None else profile_map,
            yearly=dmdic.get(YEARLY_KEY), years=years, financial=_financial(vendor))
        filed = ''
        if dmdic.get(SEC_KEY) and as_of is None and profile_map is None:     # a live run, never a backtest
            try:
                import sec_check
                found, filed = sec_check.records(new, dmdic[SEC_KEY], dmdic.get(YEARLY_KEY))
                records = pd.concat([records, found], ignore_index=True) if len(records) and len(found) else \
                    found if len(found) else records
            except Exception as e:
                filed = 'SEC CHECK FAILED (%s: %s): no figure was compared.' % (type(e).__name__, e)
        update = {'cdx_df': new}
        bm = dmdic.get('BoMetric_df')
        n_stage1 = 0
        if before:
            touched = _positions(new, before | set(touched))
        if touched and bm is not None and len(bm):
            fixed, n_stage1 = _rebuild_stage1(bm, cdx, new, touched)
            if n_stage1:
                import calcScore as csf
                update['BoMetric_df'] = fixed
                update.update(csf.getAves2(fixed))
        gone = records[records['status'] == LEFT_OUT]
        fixes, flags = records[records['status'] == REPAIR], records[records['status'] == FLAG]
        count = lambda t, r: (int(t.loc[t['rule'] == r, ['source', 'row']].drop_duplicates().shape[0]),
                              int(t.loc[t['rule'] == r, 'source'].nunique()))
        by_rule = {r: count(fixes, r) for r in REPAIR_RULES}
        flagged = {r: count(flags, r) for r in dict.fromkeys(flags['rule'])}
        guessed = {r: int(((fixes['rule'] == r) & (fixes['kind'] == ESTIMATE)).sum()) for r in REPAIR_RULES}
        text = '; '.join('%s %d rows at %d companies%s' % (
            (RULE_WORDS[r],) + by_rule[r] + (', %d figures estimated' % guessed[r] if guessed[r] else '',))
            for r in REPAIR_RULES if r != YEAR or years)
        note = ('%d figures repaired at %d of %d companies (%s); %d flags at %d companies, not changed.'
                % (len(fixes), fixes['source'].nunique(), new['source'].nunique(), text, len(flags),
                   flags['source'].nunique()))
        if len(gone):
            note += ' %d impossible figures left out at %d companies.' % (len(gone), gone['source'].nunique())
        by_market = _year_counts(years)
        summary = {'years': by_market, 'enabled': True, 'n_repaired': len(fixes), 'n_left_out': len(gone), 'n_companies': int(fixes['source'].nunique()),
                   'by_rule': by_rule, 'estimates': guessed, 'scope': (len(cdx), str(as_of)),
                   'flags': flagged, 'stage1_cells': n_stage1, 'note': note,
                   'lines': _lines(records), 'records': records}
        checked = ' '.join(x for x in (_year_note(by_market), filed) if x)
        summary['csv'] = _write_csv(records, ' '.join((note, checked)).strip(), csv_path, run_date)
    except Exception as e:
        reason = '%s: %s' % (type(e).__name__, e)
        print('!' * 78 + '\n!!! VENDOR REPAIRS FAILED (%s) -- NOTHING was repaired; the vendor\'s figures '
              'are used as they are.\n' % reason + '!' * 78, flush=True)
        _write_csv(pd.DataFrame(columns=COLUMNS), 'FAILED, nothing repaired: ' + reason, csv_path, run_date)
        return {'enabled': True, 'failed': reason, 'lines': {}}
    dmdic.update(update)
    dmdic[KEY] = summary
    if verbose:
        print('VENDOR REPAIRS: %s -> %s' % (note, summary['csv'] or '<not written>'), flush=True)
        if checked:
            print(checked, flush=True)
    return summary
