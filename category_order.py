"""THE ORDER OF THE CATEGORY LISTS (Stefán, 2026-12-23: "All, with own versions").

ONE SWITCH, `CATEGORY_ORDER`: BY_CATEGORY (the default) or AGGSCORE, the order before this module
and one Mining list again (`carveOut.mining_or_materials`; Materials has the rules of Mining).
The rules are DESIGN.md of reports/category-scoring-2026-12-23, sections 1 to 4, in code:

  score = plain average of a few parts, 0 to 1, highest first; ties: stage-1 score, then ticker.
  EVERY company that passes the yes/no tests is ranked; the first 25 are published.

A part is one of
  stage1   the place of the stage-1 score;
  joint    the place of 'how many are no better on EVERY measure named' (`new_filter3._joint`);
  nested   joint places of the 1st measure, 1st + 2nd, ... all, added up; the place of that sum;
  place    the place on one measure;
  mark     the measure itself.

YEARS.  Up to 10, newest first, counted by DATE back from the newest report: a period the vendor does
not have, or has in another reporting currency than the newest, is blank.  One blank period loses the year.  Lost and missing years are
ESTIMATED (`_fill`), so a blank can never help a company's worst year.  Under 3 usable years: not
ranked, and named with the reason.  Any other missing measure takes the middle place and is named.
Investment vehicles use 3 years and no estimates.

PRICE: `marketCap` of the newest reported period, never today's.

IF THE ORDER CANNOT BE WORKED OUT the list ships as before this module (first 25 on stage 1, in
AggScore order), loudly, with the reason in `FALLBACK_COLUMN`.

AggScore is computed on the published names and is information only.  NOT TESTED ON PAST RETURNS:
the backtest has no property, mining or financial names.
"""

import os

import numpy as np
import pandas as pd

import new_filter3 as nf3
import vendor_repairs as vr

AGGSCORE, BY_CATEGORY = 'aggscore', 'by_category'
CATEGORY_ORDER = BY_CATEGORY

PUBLISHED = 25
MAX_YEARS, VEHICLE_YEARS, MIN_YEARS = 10, 3, 3
MIN_FULL = 10                     # companies with all years needed for the usual shape of the years
BEFORE_PRODUCTION = 0.10          # of last year's revenue
SAME_EQUITY = (0.8, 1.25)         # with a share count outside nf3.SHARE_RATIO: a split
CLIENT_MONEY_YEARS, OWNED_ABOVE = 3.0, 0.10
UNTESTED = 'This order has not been tested on past returns.'

#  ---- the columns ------------------------------------------------------------------------
SCORE, PLACE, OF = 'cat_score', 'cat_place', 'cat_companies_ranked'
STAGE1, OWNERS, PRIORITY = 'cat_stage1_pct', 'cat_worst_year_owners_pct', 'cat_priority_pct'
NORMAL_PCT, CYCLE = 'cat_normal_year_pct', 'cat_cycle_mark'
CHEAP_PCT, ISSUES_PCT, DEBT_PCT = 'cat_cheap_and_growing_pct', 'cat_share_issues_pct', 'cat_debt_pct'
WORST, PAID, RETURN, KEPT = 'cat_worst_year_yield', 'cat_paid_to_owners', 'cat_lowest_return', 'cat_kept'
CASH, DEBT, NORMAL = 'cat_cash_yield', 'cat_debt_left', 'cat_normal_year_yield'
COVER, CAPITAL, TANGIBLE = 'cat_dividend_cover', 'cat_capital', 'cat_tangible_book'
EARNINGS, DISCOUNT, GROWTH, ISSUED = 'cat_earnings_yield', 'cat_book_to_price', 'cat_book_growth', 'cat_share_issues'
MOAT = 'moat'                     # the joint place of RETURN and KEPT
WORST_END, ESTIMATED, MISSING = 'cat_worst_year_end', 'cat_years_estimated', 'cat_missing'
KIND, NOTE, PAID_NOTE, WARNING = 'cat_kind', 'cat_note', 'cat_paid_note', 'cat_data_warning'
FALLBACK_COLUMN = 'cat_fallback_reason'
LOWER_IS_BETTER = [DEBT, ISSUED]

ES, MINING, MANAGER, REIT, BANK, VEHICLE = ('EnergyShipping', 'Mining', 'FinManager', 'REIT',
                                            'BalanceSheetFin', 'InvestmentVehicle')
MATERIALS = 'Materials'           # the rules of MINING, ranked by itself
MINES = (MINING, MATERIALS)
_ES_PARTS = [(STAGE1, 'stage1', None), (OWNERS, 'joint', [WORST, PAID]),
             (PRIORITY, 'nested', [MOAT, CASH, DEBT, WORST])]
PARTS = {
    ES: _ES_PARTS,
    MINING: _ES_PARTS + [(NORMAL_PCT, 'place', [NORMAL]), (CYCLE, 'mark', [CYCLE])],
    MANAGER: [(OWNERS, 'joint', [WORST, PAID]), (PRIORITY, 'nested', [MOAT, CASH, DEBT, WORST])],
    REIT: [(OWNERS, 'joint', [WORST, PAID]), (PRIORITY, 'nested', [MOAT, CASH, DEBT, COVER])],
    BANK: [(OWNERS, 'joint', [WORST, PAID]),
           (PRIORITY, 'nested', [MOAT, CAPITAL, TANGIBLE, EARNINGS])],
    VEHICLE: [(CHEAP_PCT, 'joint', [DISCOUNT, GROWTH]), (ISSUES_PCT, 'place', [ISSUED]),
              (DEBT_PCT, 'place', [DEBT])],
}

#  ---- plain words --------------------------------------------------------------------------
RULE = {
    ES: 'Ordered by the average of three places: the stage-1 score; what the worst of ten years still '
        'earns on the full price, together with cash paid to owners; and moat, then free cash flow, '
        'then little debt, then that worst year.',
    MINING: 'Ordered by the average of five parts: the stage-1 score; the worst of ten years with cash '
            'paid to owners; moat, free cash flow and little debt; what a normal year earns on the full '
            'price; and a lower mark when last year was far better than normal.',
    MANAGER: 'Ordered by the average of two places, both on net income to shareholders: the worst of ten '
             'years on the price with cash paid to owners; and moat, then cash earnings, then little '
             'debt, then that worst year.',
    REIT: 'Ordered by the average of two places, both on operating cash flow, because profit holds '
          'revaluations: the worst of ten years on the price with cash paid to owners; and moat, then '
          'the usual cash yield, then little debt, then how well the dividend is covered.',
    BANK: 'Ordered by the average of two places: the worst of ten years\' net income on the price with '
          'cash paid to owners; and moat, then capital against companies of the same kind, then tangible '
          'book for the price, then the usual earnings.',
    VEHICLE: 'Ordered by the average of three places: a low price against book value together with book '
             'per share that grew over three years; few new shares; and little net debt.'}
_BASE = {ES: 'operating profit', MINING: 'operating profit', MANAGER: 'net income',
         REIT: 'operating cash flow', BANK: 'net income'}
_PRICE_WORDS = {ES: 'the full price', MINING: 'the full price', REIT: 'the price with minority interest'}
_KEPT_ON = {ES: 'operating margin', MINING: 'operating margin', MANAGER: 'net margin',
            REIT: 'operating cash flow', BANK: 'return on equity'}
_RETURN_ON = {ES: 'operating profit / (assets - cash)', MINING: 'operating profit / (assets - cash)',
              MANAGER: 'net income / (debt + equity)', REIT: 'operating cash flow / (assets - cash)',
              BANK: 'net income / equity'}
PART_WORDS = {STAGE1: 'stage-1 score', OWNERS: 'worst year and cash to owners',
              NORMAL_PCT: 'normal-year yield', CYCLE: 'cycle mark',
              CHEAP_PCT: 'cheap against book, and book growing', ISSUES_PCT: 'few new shares',
              DEBT_PCT: 'little net debt'}
_PRIORITY_WORDS = {ES: 'moat, free cash flow, debt and worst year',
                   MANAGER: 'moat, cash earnings, debt and worst year',
                   REIT: 'moat, cash yield, debt and dividend cover',
                   BANK: 'moat, capital, tangible book and earnings'}
_PRIORITY_WORDS[MINING] = _PRIORITY_WORDS[ES]
MEASURE_WORDS = {
    WORST: 'worst-year yield', PAID: 'cash paid to owners', RETURN: 'lowest yearly return',
    KEPT: 'what the worst year kept of the usual one', CASH: 'cash flow yield', DEBT: 'debt',
    NORMAL: 'normal-year yield', CYCLE: 'cycle mark', COVER: 'dividend cover', CAPITAL: 'capital',
    TANGIBLE: 'tangible book', EARNINGS: 'usual earnings yield', DISCOUNT: 'book against price',
    GROWTH: 'growth of book per share', ISSUED: 'change in share count'}

#  ---- what is read ---------------------------------------------------------------------------
_FLOWS = {'netIncome', 'netCashProvidedByOperatingActivities', 'depreciationAndAmortization'}
WHOLE_YEAR = set(nf3.WHOLE_YEAR) | _FLOWS
CELL_WORDS = {**nf3.CELL_WORDS, 'netIncome': 'net income', 'totalStockholdersEquity': 'equity',
              'netCashProvidedByOperatingActivities': 'operating cash flow',
              'depreciationAndAmortization': 'depreciation', 'goodwillAndIntangibleAssets': 'goodwill'}
_BALANCE = ['marketCap', 'totalDebt', 'cashAndCashEquivalents', 'totalAssets', 'weightedAverageShsOut',
            'minorityInterest']
_CFO, _EQ, _SH = 'netCashProvidedByOperatingActivities', 'totalStockholdersEquity', 'weightedAverageShsOut'
CELLS = {
    ES: nf3.CELLS, MINING: nf3.CELLS,
    MANAGER: ['netIncome', 'depreciationAndAmortization', _CFO, 'freeCashFlow', 'revenue', _EQ,
              'marketCap', 'totalDebt', _SH] + nf3.PAYOUT,
    REIT: [_CFO] + _BALANCE + nf3.PAYOUT,
    BANK: ['netIncome', _EQ, 'totalAssets', 'goodwillAndIntangibleAssets', 'marketCap', _SH] + nf3.PAYOUT,
    VEHICLE: [_EQ, 'marketCap', 'totalDebt', 'cashAndCashEquivalents', 'totalAssets', _SH, 'dividendsPaid'],
}
for _rules in (PARTS, RULE, _BASE, _PRICE_WORDS, _KEPT_ON, _RETURN_ON, _PRIORITY_WORDS, CELLS):
    _rules[MATERIALS] = _rules[MINING]
_INFO = ['totalLiabilities', 'minorityInterest']      # page notes only


class CategoryOrderError(RuntimeError):
    """The order of one category list cannot be worked out."""


def on(value=None):
    v = CATEGORY_ORDER if value is None else value
    if v not in (AGGSCORE, BY_CATEGORY):
        raise CategoryOrderError('unknown category order %r; use %s or %s' % (v, AGGSCORE, BY_CATEGORY))
    return v == BY_CATEGORY


#  ---- one company: everything but the price ----------------------------------------------------
def _ratio(up, down, at_zero=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(down > 0, up / down, np.where(np.isnan(down) | np.isnan(up), np.nan, at_zero))


def _foreign(currency):
    """Per row: is it in another reporting currency than the newest?  A blank one is not."""
    known = [c if isinstance(c, str) and c else None for c in currency or []]
    now = next(filter(None, known), None)
    return [c is not None and c != now for c in known]


def _calendar(v, ends, rpy, notes, currency):
    """The rows of `nf3.company_rows` with one place for every period back from the newest, blank where
    the vendor has none or has it in another currency than the newest (the share count has no currency).
    Two reports in one place (a wrong end date): the older one goes to the next place if that is empty."""
    month = [int(e[:4]) * 12 + int(e[5:7]) - 1 for e in ends]
    wanted = [int((month[0] - m) * rpy / 12 + .5) for m in month]
    at = {}                           # {place: row}
    for i, p in enumerate(wanted):
        at.setdefault(p + 1 if p in at and p + 1 not in wanted else p, i)
    n, place, row = max(at) + 1, np.array(list(at)), np.array(list(at.values()))
    foreign = np.array(_foreign(currency) or [False] * len(ends))
    out = {}
    for c, a in v.items():
        out[c] = np.full(n, np.nan)
        out[c][place] = a[row] if c == _SH else np.where(foreign[row], np.nan, a[row])
    was = {p: month[i] for p, i in at.items()}
    whole = [was.get(p, month[0] - p * 12 // rpy) for p in range(n)]
    return (out, ['%d-%02d' % (m // 12, m % 12 + 1) for m in whole], rpy,
            None if notes is None else [notes[at[p]] if p in at else '' for p in range(n)])


def _company(v, ends, rpy, notes, label):
    """{'series': {name: yearly figures, newest first, NaN = no usable year}, plus the newest figures}."""
    v = dict(v)
    if notes is None:                                 # not mended by vendor_repairs: as nf3 does
        for c in ('dividendsPaid', 'interestExpense'):
            if c in v:
                v[c] = nf3._mend_quarter(v[c], rpy)[0]
    years = VEHICLE_YEARS if label == VEHICLE else MAX_YEARS
    n = min(len(v['marketCap']) // rpy, years)
    pad = lambda a: np.concatenate([a, np.full(years - len(a), np.nan)])
    block = lambda c, i: v[c][i * rpy:(i + 1) * rpy]
    yearly = lambda c: pad(np.array([block(c, i).sum() for i in range(n)], dtype=float))
    at_end = lambda c: pad(np.array([nf3._first(block(c, i)) for i in range(n)], dtype=float))
    now = lambda c: float(nf3._first(v[c][:rpy])) if c in v else np.nan
    size = lambda c: float(np.nansum(np.abs(v[c][:rpy]))) if np.isfinite(v[c][:rpy]).any() else np.nan
    p = {'label': label, 'cap': now('marketCap'), 'debt': now('totalDebt'), 'cash': now('cashAndCashEquivalents'),
         'minority': np.nan_to_num(now('minorityInterest')), 'assets': now('totalAssets'), 'equity': now(_EQ),
         'dividends': size('dividendsPaid'), 'series': {}, 'ends': [ends[i * rpy] for i in range(n)],
         'left_out': _left_out(notes, ends, CELLS[label], years * rpy)}
    if label == VEHICLE:
        p['cap'] = v['marketCap'][0]                  # the newest report alone
        return _vehicle(p, v, rpy)
    shares = at_end(_SH)
    with np.errstate(divide='ignore', invalid='ignore'):
        per_share = shares[0] / shares
    per_share = np.where((per_share >= nf3.SHARE_RATIO[0]) & (per_share <= nf3.SHARE_RATIO[1]), per_share, 1.0)
    held = lambda x: np.clip(x, -nf3.MARGIN_LIMIT, nf3.MARGIN_LIMIT)
    working = lambda: at_end('totalAssets') - np.nan_to_num(at_end('cashAndCashEquivalents'))
    if label == ES or label in MINES:
        profit, revenue = yearly('operatingIncome'), yearly('revenue')
        if label in MINES:
            gone = _before_production(revenue)
            profit, revenue = np.where(gone, np.nan, profit), np.where(gone, np.nan, revenue)
        fcf = np.where(np.isnan(profit), np.nan, yearly('freeCashFlow')) if label in MINES else yearly('freeCashFlow')
        p['series'] = {'base': profit * per_share, 'return': _ratio(profit, working()),
                       'kept': held(_ratio(profit, revenue)), 'cash': fcf * per_share}
        p['interest'] = float(abs(v['interestExpense'][:rpy].sum()))
        p['working'] = p['assets'] - np.nan_to_num(p['cash'])
    elif label == MANAGER:
        ni = yearly('netIncome')
        spent = np.abs(yearly(_CFO) - yearly('freeCashFlow'))
        p['series'] = {'base': ni * per_share, 'return': _ratio(ni, at_end('totalDebt') + at_end(_EQ)),
                       'kept': held(_ratio(ni, yearly('revenue'))),
                       'cash': (ni + yearly('depreciationAndAmortization') - spent) * per_share}
        other = now('totalLiabilities') - np.nan_to_num(p['debt'])
        everyone = p['equity'] + p['minority']
        p['note'] = '; '.join(
            (['client money: liabilities other than debt are over %d years of revenue' % CLIENT_MONEY_YEARS]
             if other > CLIENT_MONEY_YEARS * v['revenue'][:rpy].sum() else [])
            + (['owned companies: outside owners hold %.0f%% of all equity' % (100 * p['minority'] / everyone)]
               if everyone > 0 and p['minority'] / everyone > OWNED_ABOVE else []))
    elif label == REIT:
        cfo = yearly(_CFO)
        p['series'] = {'base': cfo * per_share, 'return': _ratio(cfo, working()), 'kept': cfo * per_share}
    else:
        ni, equity = yearly('netIncome'), at_end(_EQ)
        roe = _ratio(ni, equity, at_zero=-np.inf)
        p['series'] = {'base': ni * per_share, 'return': roe, 'kept': roe}
        p['goodwill'] = now('goodwillAndIntangibleAssets')
    #  Years of profit but no revenue to speak of: there is no margin to keep, so the worst place.
    if 'kept' in p['series'] and np.isfinite(p['series']['base']).sum() >= MIN_YEARS > np.sum(
            ~np.isnan(p['series']['kept'])):
        p['series']['kept'] = np.full(years, -np.inf)
    return p


def _before_production(revenue):
    """The oldest unbroken run of years with revenue below a tenth of last year's."""
    out = np.zeros(len(revenue), dtype=bool)
    known = np.flatnonzero(np.isfinite(revenue))
    for i in range(known[-1], 0, -1) if len(known) else ():
        if not revenue[i] < BEFORE_PRODUCTION * revenue[0]:
            break
        out[i] = True
    return out


def _vehicle(p, v, rpy):
    """Newest report against the one three years before it."""
    back = VEHICLE_YEARS * rpy
    p['years'] = len(v[_EQ]) > back
    if not p['years']:
        return p
    p['equity'] = v[_EQ][0]
    shares, old, was = v[_SH][0], v[_SH][back], v[_EQ][back]
    change, book = (_ratio(a, b).item() for a, b in ((shares, old), (p['equity'], was)))
    split = (np.isfinite(change) and not nf3.SHARE_RATIO[0] <= change <= nf3.SHARE_RATIO[1]
             and SAME_EQUITY[0] <= book <= SAME_EQUITY[1])
    count = np.full(back, shares) if split else v[_SH][:back]
    paid = np.nansum(_ratio(np.abs(v['dividendsPaid'][:back]), count))
    p['issued'] = 0.0 if split else change - 1
    p['growth'] = (float((p['equity'] / shares + paid) / (was / (shares if split else old)) - 1)
                   if was > 0 and shares > 0 and old > 0 else np.nan)
    return p


def _left_out(notes, ends, cells, rows):
    """The figures `vendor_repairs` emptied as impossible, among those this list reads."""
    out = []
    for note, end in list(zip(notes or [], ends))[:rows]:
        for c in cells:
            if '%s:%s:left out' % (c, vr.IMPOSSIBLE) in str(note):
                out.append('%s to %s' % (CELL_WORDS[c], end))
    return out


#  ---- the missing years ---------------------------------------------------------------------------
def _fill(rows):
    """`rows`: one yearly series, companies x years, newest first.  Every missing year of a company with
    at least 3 becomes base x the usual size of that year, where base = the average of its newest 3 and
    the usual size = the median of (year / base) over the companies with all years and a base above 0,
    never above 1.  Base 0 or less, or under 10 such companies: its own worst year."""
    rows = np.array(rows, dtype=float)
    have = ~np.isnan(rows)
    base = np.array([r[h][:MIN_YEARS].mean() if h.sum() >= MIN_YEARS else np.nan for r, h in zip(rows, have)])
    full = have.all(axis=1) & (base > 0)
    usual = np.minimum(np.median(rows[full] / base[full, None], axis=0), 1.0) if full.sum() >= MIN_FULL else None
    for r, h, b in zip(rows, have, base):
        if not np.isnan(b) and not h.all():
            r[~h] = (b * usual)[~h] if b > 0 and usual is not None else r[h].min()
    return rows


#  ---- the measures, with the price ---------------------------------------------------------------
def _on(x, price):
    """x / price; a price of 0 or less: best when x is positive, worst when it is not."""
    if np.isnan(x) or np.isnan(price):
        return np.nan
    return float(x / price if price > 0 else np.inf if x > 0 else -np.inf)


def _kept(worst, middle):
    return np.nan if np.isnan(middle) else float(worst / middle) if middle > 0 else -np.inf


def measure(p, up=1.0):
    """The measures of one company from `prepare`, at `up` times its price."""
    zero, label = np.nan_to_num, p['label']
    cap = p['cap'] * up if p['cap'] > 0 else np.nan
    out = {PAID: p['paid'] / up if 'paid' in p else np.nan}
    if label == VEHICLE:
        return {DISCOUNT: _on(p['equity'], cap), GROWTH: p['growth'], ISSUED: p['issued'],
                DEBT: _on(zero(p['debt']) - zero(p['cash']), p['assets'])}
    worst = {k: r.min() for k, r in p['series'].items()}
    middle = {k: np.median(r) for k, r in p['series'].items()}
    out.update({RETURN: worst['return'], KEPT: _kept(worst['kept'], middle['kept'])})
    price = {ES: cap + zero(p['debt']) + p['minority'] - zero(p['cash']), REIT: cap + p['minority']}
    price = price.get(ES if label in MINES else label, cap)
    out[WORST] = _on(worst['base'], price)
    #  Low is good, and a company without assets (or, for managers, without capital) is not a good one.
    debt = lambda owed, of: np.nan if np.isnan(owed + of) else float(owed / of) if of > 0 else np.inf
    if label == ES or label in MINES:
        out[CASH] = _on(middle['cash'], price)
        out[DEBT] = debt(zero(p['debt']) - zero(p['cash']) - (worst['base'] - p['interest']), p['assets'])
    if label in MINES:
        usual, last = middle['return'], p['series']['return'][0]
        out[NORMAL] = _on(usual * p['working'], price)
        #  Last year itself lost: no mark can be given, so the middle one, not an estimate of an estimate.
        out[CYCLE] = (np.nan if np.isnan(usual) or p['no_last_year'] else 0.0 if usual <= 0
                      else 1.0 if last <= 0 else float(np.clip(usual / last, 0, 1)))
    if label == MANAGER:
        out[CASH] = _on(middle['cash'], cap)
        out[DEBT] = debt(p['debt'] - worst['base'], p['debt'] + p['equity'])
    if label == REIT:
        out[CASH] = _on(middle['base'], price)
        out[DEBT] = debt(zero(p['debt']) - zero(p['cash']) - worst['base'], p['assets'])
        out[COVER] = _on(worst['base'], p['dividends'])
    if label == BANK:
        out[CAPITAL] = _on(p['equity'], p['assets'])
        out[TANGIBLE] = _on(p['equity'] - p['goodwill'], cap)
        out[EARNINGS] = _on(middle['base'], cap)
    return out


def _kind(industry):
    s = str(industry or '')
    return 'bank' if s.startswith('Banks') else (
        'insurer' if s.startswith('Insurance') and 'Broker' not in s else 'other')


def prepare(cdx_df, sources, label, industry=None):
    """({source: company, ready for `measure`}, {source: why it is not ranked}, warning about blanks).
    RAISES when a needed column is absent or blank for too many."""
    cells, years = CELLS[label], VEHICLE_YEARS if label == VEHICLE else MAX_YEARS
    rows = nf3.company_rows(cdx_df, sources, cells, [c for c in _INFO if c not in cells])
    if label == REIT:                                 # exactly 0 is the vendor's blank
        for v, *_ in rows.values():
            v[_CFO] = np.where(v[_CFO] == 0, np.nan, v[_CFO])
    warning = nf3._blank_check({s: (v, rpy) for s, (v, _e, rpy, *_) in rows.items()}, len(sources),
                               cells, years, CELL_WORDS, WHOLE_YEAR)
    got = {s: _company(*_calendar(*rows[s]), label) for s in sources if s in rows}
    unranked = {s: 'no statements' for s in sources if s not in got}
    for s, p in got.items():
        _v, ends, rpy, _n, currency = rows[s]
        old = [e for e, other in list(zip(ends, _foreign(currency)))[:years * rpy + 1] if other]
        p['currency'] = 'periods to %s and before are in another currency and count as missing' % old[0] if old else ''
        usable = int(np.isfinite(p['series']['base']).sum()) if label != VEHICLE else 0
        if not p['cap'] > 0:                          # nothing can be set against a price
            unranked[s] = 'no market cap at the newest report'
        elif label == VEHICLE and not p['years']:
            unranked[s] = 'under 3 years of statements'
        elif label != VEHICLE and usable < MIN_YEARS:
            unranked[s] = '%d usable year(s) of %s; 3 are needed%s' % (
                usable, _BASE[label], '; ' + p['currency'] if p['currency'] else '')
    got = {s: p for s, p in got.items() if s not in unranked}
    if not got:
        raise CategoryOrderError('no company of this list has enough years')
    if label != VEHICLE:
        paid = {s: nf3._one(*_calendar(*r)) for s, r in nf3.company_rows(
            cdx_df, list(got), nf3.CELLS, nf3.INFO_CELLS).items()}
        for s, p in got.items():
            p['paid'], p['paid_note'] = paid[s][nf3.PAID], paid[s][nf3.PAID_STATUS]
            p['kind'] = _kind((industry or {}).get(s)) if label == BANK else ''
            p['no_last_year'] = bool(np.isnan(p['series']['return'][0]))
            p['estimated'] = max([int(np.isnan(r).sum()) for r in p['series'].values()
                                  if (~np.isnan(r)).sum() >= MIN_YEARS])
            p['known'] = ~np.isnan(p['series']['base'])
        for k in next(iter(got.values()))['series']:
            for p, r in zip(got.values(), _fill([p['series'][k] for p in got.values()])):
                p['series'][k] = r
    return got, unranked, warning


#  ---- the ranking ------------------------------------------------------------------------------------
def rank(measures, stage1, label, kinds=None):
    """The score and its parts, best first.  `measures`: one row per company; `stage1`: {source: score}."""
    m = measures
    used = [k for k in MEASURE_WORDS if k in m]
    place = {}
    for k in used:
        g = m[k].groupby(kinds.reindex(m.index)) if k == CAPITAL else m[k]
        r = g.rank(ascending=k not in LOWER_IS_BETTER, pct=True)
        place[k] = r.fillna(r.median()).fillna(0.5).to_numpy()
    spot = lambda x: pd.Series(x, index=m.index).round(nf3.DECIMALS).rank(pct=True)
    if RETURN in place:
        place[MOAT] = pd.Series(nf3._joint([place[RETURN], place[KEPT]])).rank().to_numpy()
    s1 = pd.Series({s: float(stage1[s]) for s in m.index}).round(nf3.DECIMALS)
    out = pd.DataFrame(index=m.index)
    for col, how, names in PARTS[label]:
        if how == 'stage1':
            out[col] = s1.rank(pct=True)
        elif how == 'joint':
            out[col] = spot(nf3._joint([place[k] for k in names]))
        elif how == 'nested':
            wanted = [place[k] for k in names]
            out[col] = spot(sum(spot(nf3._joint(wanted[:i])) for i in range(1, len(wanted) + 1)))
        elif how == 'place':
            out[col] = spot(place[names[0]])
        else:
            out[col] = m[names[0]].fillna(m[names[0]].median()).fillna(0.5)
    out.insert(0, SCORE, out.sum(axis=1) / len(PARTS[label]))
    if not np.isfinite(out[SCORE]).all():
        raise CategoryOrderError('the score is not a number for: %s'
                                 % ', '.join(map(str, out.index[~np.isfinite(out[SCORE])])))
    key = pd.DataFrame({'a': -out[SCORE].round(nf3.DECIMALS), 'b': -s1, 'c': out.index.astype(str)},
                       index=out.index)
    return out.loc[key.sort_values(['a', 'b', 'c'], kind='mergesort').index]


def ranking(cdx_df, pool_df, label, industry=None):
    """(table of every ranked company of the pool, best first, {not ranked: why}).
    `pool_df`: `source` and stage-1 `score` of everyone who passed the yes/no tests."""
    if label == BANK and not industry:
        raise CategoryOrderError('the vendor\'s industries are missing, and capital is compared within them')
    stage1 = dict(zip(pool_df['source'], pd.to_numeric(pool_df['score'], errors='coerce').astype(float)))
    got, unranked, warning = prepare(cdx_df, list(stage1), label, industry)
    raw = pd.DataFrame({s: measure(p) for s, p in got.items()}).T.astype(float)
    dead = [MEASURE_WORDS[k] for k in raw if raw[k].isna().all()]
    if dead:
        raise CategoryOrderError('no company has a value for: %s' % ', '.join(dead))
    kinds = pd.Series({s: p.get('kind', '') for s, p in got.items()})
    out = rank(raw, stage1, label, kinds)
    out.insert(1, PLACE, range(1, len(out) + 1))
    out.insert(2, OF, len(out))
    for k in raw:
        if k != CYCLE:
            out[k] = raw[k]
    each = lambda f: [f(got[s]) for s in out.index]
    out[KIND] = kinds
    if label != VEHICLE:
        out[ESTIMATED] = each(lambda c: c['estimated'])
        out[WORST_END] = each(_worst_end)
        out[PAID_NOTE] = each(lambda c: c['paid_note'])
    out[MISSING] = [', '.join(MEASURE_WORDS[k] for k in raw if np.isnan(raw.at[s, k])) for s in out.index]
    out[NOTE] = each(lambda c: '; '.join(
        [c[k] for k in ('note', 'currency') if c.get(k)]
        + (['the vendor figure was impossible and is left out: ' + ', '.join(c['left_out'])]
           if c['left_out'] else [])))
    out[WARNING] = warning
    out.insert(0, 'cat_list', label)
    return out.rename_axis('source').reset_index(), unranked


def _worst_end(p):
    i = int(np.argmin(p['series']['base']))
    return p['ends'][i] if p['known'][i] else 'an estimated year'


def columns(frame):
    return [c for c in getattr(frame, 'columns', ()) if str(c).startswith('cat_')]


def label_of(frame):
    """The list whose own rule ordered this frame; '' when AggScore did."""
    return str(frame['cat_list'].iloc[0]) if SCORE in getattr(frame, 'columns', ()) and len(frame) else ''


def fallback_reason(frame):
    return (str(frame[FALLBACK_COLUMN].iloc[0])
            if FALLBACK_COLUMN in getattr(frame, 'columns', ()) and len(frame) else '')


#  ---- the run -----------------------------------------------------------------------------------------
def choose(cdx_df, pool_df, label, industry=None):
    """What `postBo` needs for one list -> (the rows of `pool_df` to publish, order).  `order` goes to
    `publish`; None = the switch is off or the list has no rule, and nothing changes."""
    if not on() or label not in PARTS:
        return pool_df.head(PUBLISHED), None
    try:
        table, unranked = ranking(cdx_df, pool_df, label, industry)
    except Exception as e:
        #  In plain words where the rule itself stopped; any other error keeps its type in the log only.
        own = isinstance(e, (CategoryOrderError, nf3.NewFilter3Error))
        why = str(e).replace('in the reference set', 'in this list') if own else 'an error in the calculation, see the log'
        print('!' * 78 + '\nCATEGORY ORDER [%s] COULD NOT BE WORKED OUT (%s: %s).\nThis list ships in the old '
              'order: the first %d on the stage-1 score, by AggScore. Its page and CSV say so.\n'
              % (label, type(e).__name__, e, PUBLISHED) + '!' * 78, flush=True)
        return pool_df.head(PUBLISHED), {'failed': why}
    print('CATEGORY ORDER [%s]: %d of %d companies ranked, the first %d published. %s %s'
          % (label, len(table), len(pool_df), min(PUBLISHED, len(table)), RULE[label], UNTESTED), flush=True)
    if unranked:
        print('  NOT RANKED: ' + '; '.join('%s (%s)' % kv for kv in unranked.items()), flush=True)
    if table[WARNING].iloc[0]:
        print('!!! CATEGORY ORDER [%s] WARNING, unusually many blanks: %s !!!' % (label, table[WARNING].iloc[0]),
              flush=True)
    top = set(table['source'].head(PUBLISHED))
    return pool_df[pool_df['source'].isin(top)], {'table': table, 'unranked': unranked}


def publish(ranked_df, order):
    """A copy of Stage-2's frame in this order, with the score, its parts and its figures."""
    if order.get('failed'):
        return ranked_df.assign(**{FALLBACK_COLUMN: order['failed']})
    t = order['table'].set_index('source')
    absent = [s for s in ranked_df['source'] if s not in t.index]
    if absent:
        raise CategoryOrderError('not in the ranking: %s' % ', '.join(absent))
    out = ranked_df.reset_index(drop=True)
    out = pd.concat([out, t.reindex(out['source']).reset_index(drop=True)], axis=1)
    return out.sort_values(PLACE, kind='mergesort').reset_index(drop=True)


FILE = 'CategoryRanking_%s.csv'


def write_csv(orders, run_date, folder):
    """Every company of every list: its place and figures, or why it is not ranked.  Never raises."""
    try:
        frames = []
        for label, o in orders.items():
            if not o or 'table' not in o:
                continue
            frames.append(o['table'].assign(published=o['table'][PLACE] <= PUBLISHED, not_ranked_because=''))
            if o['unranked']:
                frames.append(pd.DataFrame({'source': list(o['unranked']), 'cat_list': label, 'published': False,
                                            'not_ranked_because': list(o['unranked'].values())}))
        if not frames:
            return None
        path = os.path.join(folder, FILE % run_date)
        pd.concat(frames, ignore_index=True).assign(note=UNTESTED).to_csv(path, index=False)
        return path
    except Exception as e:
        print('WARNING: the category ranking CSV was not written (%s: %s); the lists are not affected.'
              % (type(e).__name__, e), flush=True)
        return None


def basis_text(frame):
    """One or two sentences for a CSV or a page: what orders these rows."""
    label = label_of(frame)
    if label:
        warn = str(frame[WARNING].iloc[0] or '')
        return '%s %s%s' % (RULE[label], UNTESTED, ' WARNING, unusually many blanks: %s.' % warn if warn else '')
    why = fallback_reason(frame)
    return ('FALLBACK: the order of this list could not be worked out (%s). It is in AggScore order, from the '
            'first %d on the stage-1 score.' % (why, PUBLISHED) if why else 'AggScore sets the order')


def part_words(label):
    return {c: _PRIORITY_WORDS[label] if c == PRIORITY else PART_WORDS[c] for c, _h, _n in PARTS[label]}


def in_words(row):
    """{label: text} for one company; {} on a row this module did not order."""
    num = lambda c: float(pd.to_numeric(row.get(c, np.nan), errors='coerce'))
    if not np.isfinite(num(SCORE)):
        return {}
    label = str(row['cat_list'])
    none = 'no data, middle place used'

    def pct(c, tail='', odd=None):
        x = num(c)
        if np.isnan(x):
            return none
        return ('%.1f%%' % (100 * x) + tail if np.isfinite(x) else
                (odd or 'not a number: more cash than its whole price') + ', ranked ' + (
                    'worst' if (x > 0) == (c in LOWER_IS_BETTER) else 'best'))

    def owed(of, odd):
        x = num(DEBT)
        return ('none (%.1f%% of %s to spare)' % (-100 * x, of) if np.isfinite(x) and x <= 0
                else pct(DEBT, ' of ' + of, odd))
    price = ' of ' + _PRICE_WORDS.get(label, 'the price')
    out = {'Score and places': '%.3f, the average of: %s (1.00 = best); place %d of %d ranked' % (
        num(SCORE), '; '.join('%s %.2f' % (w, num(c)) for c, w in part_words(label).items()), num(PLACE), num(OF))}
    if label == VEHICLE:
        out['Book against price'] = pct(DISCOUNT, ' of the price at the newest report')
        out['Book per share over three years, dividends added'] = pct(GROWTH)
        out['Share count over three years'] = pct(ISSUED)
        out['Net debt'] = owed('total assets', 'no assets')
    else:
        base = _BASE[label]
        end = str(row.get(WORST_END) or '')
        out['Worst year'] = '%s, %s; %s' % (base, 'year to ' + end if end[:2] != 'an' else end, pct(WORST, price))
        note = str(row.get(PAID_NOTE) or '')
        out['Cash paid to owners last year'] = (note if note == nf3.NOT_REPORTED else pct(PAID, ' of market value')
                                                + (' (%s)' % note if note else ''))
        out['Moat'] = 'lowest %s %s; worst year kept %s of its usual %s' % (
            _RETURN_ON[label], pct(RETURN, odd='no equity'), pct(KEPT, odd='nothing (the usual year is zero or a loss)'),
            _KEPT_ON[label])
        if CASH in row and label != BANK:
            out[{MANAGER: 'Cash earnings, usual year', REIT: 'Operating cash flow, usual year'}.get(
                label, 'Free cash flow, usual year')] = pct(CASH, price)
        if label in MINES:
            out['Normal year'] = '%s; cycle mark %.2f (1 = last year was normal or worse)' % (
                pct(NORMAL, price), num(CYCLE))
        if label == REIT:
            x = num(COVER)
            out['Dividend cover in the worst year'] = none if np.isnan(x) else (
                '%.2f times' % x if np.isfinite(x) else 'no dividend, ranked ' + ('best' if x > 0 else 'worst'))
        if label == BANK:
            out['Capital'] = '%s (against: %s)' % (pct(CAPITAL, ' of total assets', 'no assets'),
                                                   {'bank': 'banks', 'insurer': 'insurers'}.get(
                                                       str(row.get(KIND)), 'other financial companies'))
            out['Tangible book'] = pct(TANGIBLE, price)
            out['Earnings, usual year'] = pct(EARNINGS, price)
        else:
            out['Debt after a bad year'] = owed('debt and equity' if label == MANAGER else 'total assets', 'no capital')
        n = int(num(ESTIMATED))
        out['Years'] = ('all 10 years reported' if not n else '%d of 10 years are estimates, not reported' % n)
    if str(row.get(MISSING) or ''):
        out['No data, middle place used'] = str(row[MISSING])
    if str(row.get(NOTE) or ''):
        out['Note'] = str(row[NOTE])
    return out
