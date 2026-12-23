"""THE NEW FILTER 3: the score that orders the general list (Stefán, 2026-12-22).

    score = plain average of THREE places within the general list (after the flag filter)
      1. the stage-1 score;
      2. BAD YEAR PAYS AND PAYS OWNERS, one joint term: the share of companies in the reference
         set that are no better on BOTH measures, then that share's place in the list;
      3. PRIORITY, Stefán's ranking of what he wants to see: moat, free cash flow, low debt,
         earnings.  Four joint places, {moat}, {moat, FCF}, {moat, FCF, debt} and all four, added
         up; the place of that sum in the list.  Moat is in four of them, earnings in one, so no
         weight is set by hand.

    bad-year yield = the lowest yearly operating profit over up to 5 full years (at least 3), each
                  year scaled to today's share count, / EV.
                  EV = market cap + debt + minority interest - cash.  Operating profit includes the
                  part of subsidiaries that others own, so the price must too.
                  EV <= 0: best when that profit is positive, worst when it is not.
    pays owners = (|dividends| + |buybacks| - |shares issued|) over the last year / market cap of
                  the newest row.  A missing cash-flow cell counts as 0; a company with ALL of last
                  year's payout cells blank also scores 0 and is named in `nf3_paid_status`.
                  A quarter that only cancels the other three is estimated, by `vendor_repairs`,
                  or by `_mend_quarter` on a panel that has not been through it.

The measures of part 3, over the same years (up to 5, at least 3 usable), share adjustment and EV:
    moat        = one joint place of two: RETURN HELD, the lowest yearly operating profit / (total
                  assets - cash); and MARGIN KEPT, the lowest yearly operating margin / the median
                  one (median <= 0: worst).  A year with revenue <= 0 has no margin and a year with
                  total assets <= cash has no return; those years are skipped.
    free cash flow yield = median yearly free cash flow / EV; EV <= 0 as for bad-year yield.
    debt left after a bad year = (debt - cash - (lowest yearly operating profit - last year's
                  interest)) / total assets; below 0 = nothing left.  A blank period of interest
                  makes it missing.  The data often holds a ZERO where interest is unknown; that
                  counts as zero.
    earnings    = the bad-year yield above.

REFERENCE SET = the first 800 general names by stage-1 score after the veto, plus every listed
name.  Ranks are taken there.  A MISSING measure takes the median rank of the reference set and is
named in `nf3_missing`, which the deck and the CSVs show.  `nf3_cash_note` is information only.

BROKEN INPUT.  A needed column that is absent, or blank in the last year for `BLANK_STOP` of the
reference set or more, raises.  From `BLANK_WARN` a sentence with the share goes in
`nf3_data_warning`, on every row.

Research versions: "bad year pays x pays owners" (stepwise, 2026-12-22) and V5 of
moat-fcf-2026-12-22, plus minority interest in EV.  Used by the live scorer (postBo -> postBoRank) and by baseline_tools/stage2_pit.py, so the two
cannot drift.  Nothing here is caught: `list_order` decides what a failure means.
"""

import numpy as np
import pandas as pd

import reporting_period as rp
import vendor_repairs as vr

REFERENCE_N = 800
MAX_YEARS, MIN_YEARS = 5, 3
SHARE_RATIO = (0.2, 5.0)          # outside this the share count is a data break: no adjustment
DECIMALS = 9                      # as list_order.SCORE_DECIMALS: float noise must not break ties

CELLS = ['operatingIncome', 'dividendsPaid', 'commonStockRepurchased', 'commonStockIssued',
         'marketCap', 'totalDebt', 'minorityInterest', 'cashAndCashEquivalents',
         'weightedAverageShsOut', 'freeCashFlow', 'revenue', 'totalAssets', 'interestExpense']
PAYOUT = ['dividendsPaid', 'commonStockRepurchased', 'commonStockIssued']
#  Many companies have no minority interest, so a blank there is 0 and never stops the score.
OPTIONAL = ['minorityInterest']
#  Yearly sums: one blank period loses the year, so the last year counts as blank when ANY is.
WHOLE_YEAR = ['operatingIncome', 'revenue', 'freeCashFlow', 'interestExpense']
#  A column blank for this share of the reference set is a data problem worth saying.  Normal, on
#  the 2026-08-31 and 2026-12-15 panels and seven backtest dates: at most 0.13% of companies have
#  no value in the last year (interest: none), and at most 0.37% of the five-year cells are blank.
#  From BLANK_STOP in the last year the order would rest on filled-in middle ranks: it falls back.
BLANK_WARN, BLANK_STOP = 0.02, 0.20
MARGIN_LIMIT = 2.0                # a yearly margin beyond +-200% says no more than 200%
CELL_WORDS = {'operatingIncome': 'operating profit', 'dividendsPaid': 'dividends',
              'commonStockRepurchased': 'buybacks', 'commonStockIssued': 'share issues',
              'marketCap': 'market cap', 'totalDebt': 'debt', 'minorityInterest': 'minority interest',
              'cashAndCashEquivalents': 'cash', 'weightedAverageShsOut': 'share count',
              'freeCashFlow': 'free cash flow', 'revenue': 'revenue',
              'totalAssets': 'total assets', 'interestExpense': 'interest'}
#  Read for the page's note only, so its absence costs the note and not the score.
INFO_CELLS = ['netIncome']
AVG_YEARS, AVG_MULTIPLE = 3, 2.0

SCORE = 'nf3_score'
STAGE1_PCT, JOINT_PCT, PRIORITY_PCT = ('nf3_stage1_pct', 'nf3_bad_year_owners_pct',
                                       'nf3_priority_pct')
PARTS = [STAGE1_PCT, JOINT_PCT, PRIORITY_PCT]
BAD_YEAR, BAD_PROFIT, BAD_PROFIT_ADJ = ('nf3_bad_year_end', 'nf3_bad_year_profit',
                                        'nf3_bad_year_profit_todays_shares')
BAD_YIELD, PAID, CASH_NOTE = 'nf3_bad_year_yield', 'nf3_paid_to_owners', 'nf3_cash_note'
PAID_STATUS, NOT_REPORTED = 'nf3_paid_status', 'not reported, counted as 0'
ESTIMATED = 'a quarter is an estimate: the vendor figure only cancels the quarters before it'
MINORITY_SHARE, MINORITY_NOTE_ABOVE = 'nf3_minority_share', 0.10
MISSING, DATA_WARNING = 'nf3_missing', 'nf3_data_warning'
MOAT_PCT, RETURN_HELD, MARGIN_KEPT = 'nf3_moat_pct', 'nf3_return_held', 'nf3_margin_kept'
FCF_YIELD, DEBT_LEFT = 'nf3_free_cash_flow_yield', 'nf3_debt_left_after_bad_year'
RAW = [BAD_YEAR, BAD_PROFIT, BAD_PROFIT_ADJ, BAD_YIELD, PAID, PAID_STATUS, CASH_NOTE,
       MINORITY_SHARE, MOAT_PCT, RETURN_HELD, MARGIN_KEPT, FCF_YIELD, DEBT_LEFT, MISSING,
       DATA_WARNING]
COLUMNS = [SCORE] + PARTS + RAW

#  Plain words for each measure, used wherever one is missing.
WORDS = {BAD_YIELD: 'worst-year yield', PAID: 'cash paid to owners',
         RETURN_HELD: 'lowest yearly return on assets', MARGIN_KEPT: 'margin kept in the worst year',
         FCF_YIELD: 'free cash flow yield', DEBT_LEFT: 'debt left after a bad year'}
LOWER_IS_BETTER = [DEBT_LEFT]
BLANK = {BAD_YEAR: '', BAD_PROFIT: np.nan, BAD_PROFIT_ADJ: np.nan, BAD_YIELD: np.nan, PAID: np.nan,
         PAID_STATUS: '', CASH_NOTE: '', MINORITY_SHARE: np.nan, RETURN_HELD: np.nan,
         MARGIN_KEPT: np.nan, FCF_YIELD: np.nan, DEBT_LEFT: np.nan, DATA_WARNING: ''}

#  One line per column, for a CSV read on its own.
LEGEND = {
    SCORE: 'SETS the order: plain average of the three parts beside it',
    STAGE1_PCT: 'part 1: place of the stage-1 score in the list, 1 = best',
    JOINT_PCT: 'part 2: worst-year yield AND cash paid to owners, one joint place, 1 = best',
    PRIORITY_PCT: 'part 3: moat first, then free cash flow yield, then low debt left after a bad '
                  'year, then earnings (the worst-year yield); one place, 1 = best',
    BAD_YEAR: 'month in which the worst of up to 5 years ended',
    BAD_PROFIT: 'operating profit of that year as reported, reporting currency',
    BAD_PROFIT_ADJ: 'the same at today\'s share count; the yield uses this one',
    BAD_YIELD: 'that profit / (market cap + debt + minority interest - cash)',
    PAID: 'dividends + buybacks - shares issued, last year, as a share of market cap',
    PAID_STATUS: 'says so when dividends, buybacks and share issues are all blank for the year, or '
                 'when one quarter had to be estimated',
    CASH_NOTE: 'INFORMATION ONLY, no effect on the score',
    MINORITY_SHARE: 'minority interest / market cap; when large, part of the cash paid may have '
                    'gone to other shareholders of subsidiaries',
    MOAT_PCT: 'moat: place in the list on the two measures beside it together, 1 = best',
    RETURN_HELD: 'moat: lowest yearly operating profit / (total assets - cash)',
    MARGIN_KEPT: 'moat: lowest yearly operating margin / the usual (median) one, 1 = never lower',
    FCF_YIELD: 'median yearly free cash flow / (market cap + debt + minority interest - cash)',
    DEBT_LEFT: '(debt - cash - worst-year operating profit + last year\'s interest) / total assets; '
               'below 0 = nothing left',
    MISSING: 'measures with no data; each took the middle rank',
    DATA_WARNING: 'a needed column is blank for an unusually large share of companies',
}


class NewFilter3Error(RuntimeError):
    """The new filter-3 score cannot be computed."""


def reference_sources(stage1_df, listed):
    """The first `REFERENCE_N` names of the post-veto general pool by stage-1 score (ties keep the
    pool's own order, the one its head(100) cut used), then any listed name not among them."""
    s = pd.to_numeric(stage1_df['score'], errors='coerce').round(DECIMALS)
    order = s.reset_index(drop=True).sort_values(ascending=False, kind='mergesort').index
    ref = list(dict.fromkeys(stage1_df['source'].iloc[order[:REFERENCE_N]]))
    have = set(ref)
    return ref + [t for t in dict.fromkeys(listed) if t not in have]


def _first(a):
    """The newest non-blank value of a year's cells."""
    ok = a[np.isfinite(a)]
    return ok[0] if len(ok) else np.nan


#  Paid or received in one direction only, so a year of them never nets to nothing.
ONE_WAY = PAYOUT + ['interestExpense']


def _mend_quarter(a, rpy):
    """(cells, rows mended).  The vendor makes the 4th quarter as full year minus nine months; when
    its full year is missing that leaves MINUS the other three (SNA 2025: dividends +335.5m, which is
    its nine-month total in its own report).  Such a quarter becomes the average of the other three,
    or 0 when only one of them has a figure: that was no regular payment, and the score adds sizes,
    so leaving it would count the one payment twice.
    Asked for: the newest-first order puts the three before it in time right after it; they sum to
    minus this one within 0.1% and share one sign."""
    if rpy != 4:
        return a, []
    out, rows = a.copy(), []
    for i in range(len(a) - 3):
        three = a[i + 1:i + 4]
        s = three.sum()
        if (np.isfinite(a[i] + s) and s != 0 and abs(a[i] + s) <= 1e-3 * abs(s)
                and (three * s >= 0).all()):
            out[i] = s / 3 if (three != 0).sum() >= 2 else 0.0
            rows.append(i)
    return out, rows


def _one(v, ends, rpy, repaired=None):
    """The raw figures of one company.  `v`: {cell: newest-first array}.  `repaired`: the rows'
    `vendor_repairs` notes; that module has then mended the quarters, so nothing is mended here."""
    v, mended = dict(v), []
    if repaired is not None:
        mended = [c for c in PAYOUT if any(vr.is_estimate(x, c) for x in repaired[:rpy])]
    for c in ONE_WAY if repaired is None else ():
        v[c], rows = _mend_quarter(v[c], rpy)
        mended += [c for i in rows if c in PAYOUT and i < rpy]
    n = min(len(v['operatingIncome']) // rpy, MAX_YEARS)
    block = lambda c, i: v[c][i * rpy:(i + 1) * rpy]
    total = lambda c, i: np.nansum(np.abs(block(c, i)))
    returned = lambda i: total('dividendsPaid', i) + total('commonStockRepurchased', i)
    paid = lambda i: returned(i) - total('commonStockIssued', i)
    out = dict(BLANK)

    cap = v['marketCap'][0]
    if np.isfinite(cap) and cap > 0:
        out[PAID] = float(paid(0) / cap)
        if not any(np.isfinite(block(c, 0)).any() for c in PAYOUT):
            out[PAID_STATUS] = NOT_REPORTED
        elif mended:
            out[PAID_STATUS] = ESTIMATED
        out[CASH_NOTE] = _cash_note(paid(0), returned,
                                    block('netIncome', 0).sum() if n else np.nan, n)
        out[MINORITY_SHARE] = float(np.nan_to_num(_first(block('minorityInterest', 0))) / cap)

    #  A year with a blank period sums to NaN and is skipped.
    yearly = lambda c: np.array([block(c, i).sum() for i in range(n)])
    at_end = lambda c: np.array([_first(block(c, i)) for i in range(n)])
    opi = yearly('operatingIncome')
    if n and np.isfinite(opi).sum() >= MIN_YEARS:
        #  Balance figures and share counts: the newest non-blank value within the year.
        shares = at_end('weightedAverageShsOut')
        with np.errstate(divide='ignore', invalid='ignore'):
            fac = shares[0] / shares
        fac = np.where((fac >= SHARE_RATIO[0]) & (fac <= SHARE_RATIO[1]), fac, 1.0)
        profit = opi * fac
        worst = int(np.nanargmin(profit))
        cap, debt, minority, cash = (_first(block(c, 0)) for c in (
            'marketCap', 'totalDebt', 'minorityInterest', 'cashAndCashEquivalents'))
        out[RETURN_HELD], out[MARGIN_KEPT] = _moat(
            opi, yearly('revenue'), at_end('totalAssets') - np.nan_to_num(at_end('cashAndCashEquivalents')))
        assets, interest = _first(block('totalAssets', 0)), abs(block('interestExpense', 0).sum())
        if np.isfinite(assets) and assets > 0:
            out[DEBT_LEFT] = float((np.nan_to_num(debt) - np.nan_to_num(cash)
                                    - (profit[worst] - interest)) / assets)
        if np.isfinite(cap) and cap > 0:
            ev = cap + np.nan_to_num(debt) + np.nan_to_num(minority) - np.nan_to_num(cash)
            over_ev = lambda x: float(x / ev if ev > 0 else (np.inf if x > 0 else -np.inf))
            out[BAD_YIELD] = over_ev(profit[worst])
            fcf = yearly('freeCashFlow') * fac
            if np.isfinite(fcf).sum() >= MIN_YEARS:
                out[FCF_YIELD] = over_ev(np.nanmedian(fcf))
            out[BAD_YEAR] = ends[worst * rpy]
            out[BAD_PROFIT], out[BAD_PROFIT_ADJ] = float(opi[worst]), float(profit[worst])
    return out


def _moat(profit, revenue, assets):
    """(return held, margin kept) from the yearly figures as reported; NaN under 3 usable years."""
    ratio = lambda below: np.divide(profit, below, out=np.full(len(profit), np.nan), where=below > 0)
    ret, margin = ratio(assets), np.clip(ratio(revenue), -MARGIN_LIMIT, MARGIN_LIMIT)
    held = kept = np.nan
    if np.isfinite(ret).sum() >= MIN_YEARS:
        held = float(np.nanmin(ret))
    if np.isfinite(margin).sum() >= MIN_YEARS:
        usual = np.nanmedian(margin)
        kept = float(np.nanmin(margin) / usual) if usual > 0 else -np.inf
    return held, kept


def _cash_note(cash, returned, net_income, n_years):
    """Why last year's cash to owners may not repeat; '' when neither test fires.  `cash` is after
    share issues.  The average is over the last 3 full years, last year included, and is of
    dividends and buybacks alone: an old share sale must not make a steady payer look unusual."""
    why = []
    if cash > 0 and np.isfinite(net_income) and cash > net_income:
        why.append("more than last year's net income")
    if cash > 0 and n_years >= AVG_YEARS and (
            returned(0) > AVG_MULTIPLE * np.mean([returned(i) for i in range(AVG_YEARS)])):
        why.append('dividends and buybacks more than twice their own three-year average')
    return ', and '.join(why)


def _blank_check(got, n, cells=CELLS, years=MAX_YEARS, words=CELL_WORDS, whole=WHOLE_YEAR):
    """RAISES when a needed column has no value in the last year for `BLANK_STOP` of the `n`
    companies or more; otherwise a sentence naming the columns that are blank for `BLANK_WARN` or
    more, '' if none.  A `WHOLE_YEAR` column has no value when any period of the year is blank.
    `got`: {source: ({cell: newest-first array}, rows per year)}.  The other arguments are for
    `category_order`, whose lists read other columns and years."""
    dead, high = [], []
    for c in cells:
        full = np.all if c in whole else np.any
        have = sum(bool(full(np.isfinite(v[c][:rpy]))) for v, rpy in got.values())
        seen = [np.isfinite(v[c][:years * rpy]) for v, rpy in got.values()]
        n_cells = sum(map(len, seen))
        #  (a - b) / n, not 1 - b / n: 1 - 8 / 10 is a hair under 0.20 and would miss the limit.
        last = (n - have) / n if n else 0.0
        older = (n_cells - sum(x.sum() for x in seen)) / n_cells if n_cells else 0.0
        if last >= BLANK_STOP and c not in OPTIONAL:
            dead.append('%s (%.0f%%)' % (words[c], 100 * last))
        elif max(last, older) >= BLANK_WARN:
            high.append('%s missing for %.0f%% of companies in the last year and in %.0f%% of '
                        '%s-year figures' % (words[c], 100 * last, 100 * older,
                                              {3: 'three', 5: 'five', 10: 'ten'}[years]))
    if dead:
        raise NewFilter3Error('too many companies in the reference set have no value in the last '
                              'year for: %s' % ', '.join(dead))
    return '; '.join(high)


def company_rows(cdx_df, sources, cells, info=()):
    """{source: ({cell: newest-first array}, period-end months, rows per year, the rows'
    `vendor_repairs` notes or None, their reporting currency or None)}.  RAISES when a column of `cells` is absent; one of `info` or
    `OPTIONAL` comes back blank."""
    absent = [c for c in ['source', 'date'] + list(cells)
              if c not in cdx_df.columns and c not in OPTIONAL]
    if absent:
        raise NewFilter3Error('the statement panel has no column %s' % ', '.join(absent))
    c = cdx_df[cdx_df['source'].isin(set(sources))].copy()
    c['date'] = pd.to_datetime(c['date'], errors='coerce')
    #  `date` is the START of a period, snapped to a quarter, so two reports can share one; the
    #  period END orders those.
    c['_pe'] = (pd.to_datetime(c['periodEndDate'], errors='coerce').fillna(c['date'])
                if 'periodEndDate' in c.columns else c['date'])
    c = c.sort_values(['source', 'date', '_pe'], ascending=[True, False, False], kind='mergesort')
    freq = rp.frequency_by_source(c)
    c['_end'] = rp.period_end_month(c['periodEndDate'] if 'periodEndDate' in c.columns
                                    else [None] * len(c), c['date']).to_numpy()
    names = list(cells) + list(info)
    for k in names:
        c[k] = (pd.to_numeric(c[k], errors='coerce').astype('float64') if k in c.columns
                else np.nan)
    return {s: ({k: g[k].to_numpy() for k in names}, g['_end'].tolist(),
                int(rp.rows_per_year(freq, s)),
                g[vr.COLUMN].tolist() if vr.COLUMN in g.columns else None,
                g['reportedCurrency'].tolist() if 'reportedCurrency' in g.columns else None)
            for s, g in c.groupby('source', sort=False)}


def measures(cdx_df, sources, check_blanks=False):
    """One row per name of `sources` (index = source) with the raw figures.  RAISES when a needed
    column is absent.  A name with no rows comes back all missing.  `check_blanks` applies
    `_blank_check` to these companies as one set."""
    got, cells = {}, {}
    for s, (v, ends, rpy, notes, _currency) in company_rows(cdx_df, sources, CELLS, INFO_CELLS).items():
        got[s], cells[s] = _one(v, ends, rpy, notes), (v, rpy)
    out = pd.DataFrame([got.get(s, BLANK) for s in sources], index=list(sources))
    if check_blanks:
        out[DATA_WARNING] = _blank_check(cells, len(out))
    return out


def reference(stage1_df, listed, cdx_df):
    """The raw figures of the whole reference set.  RAISES when a needed column is blank too often
    (`_blank_check`) or a measure is missing for EVERY company: that is a broken input, not a company without data."""
    ref = measures(cdx_df, reference_sources(stage1_df, listed), check_blanks=True)
    dead = [WORDS[k] for k in WORDS if ref[k].isna().all()]
    if dead:
        raise NewFilter3Error('no company in the reference set has a value for: %s'
                              % ', '.join(dead))
    return ref


def _joint(ranks):
    """For each row, the share of rows that are no better on EVERY column (itself included)."""
    a = np.column_stack(ranks)
    return np.array([np.mean((a <= x).all(axis=1)) for x in a])


def score(ref, stage1):
    """The score, its parts and the raw figures, one row per listed name (index = source).
    `ref` from `reference`; `stage1` = {listed source: stage-1 score}."""
    listed = list(stage1)
    absent = [s for s in listed if s not in ref.index]
    if absent:
        raise NewFilter3Error('%d listed name(s) are not in the reference set: %s'
                              % (len(absent), ', '.join(map(str, absent))))
    #  Higher = better.  `rank` averages ties; a missing measure takes the median rank.
    rank = {}
    for k in WORDS:
        r = ref[k].rank(ascending=k not in LOWER_IS_BETTER)
        rank[k] = r.fillna(r.median()).to_numpy()
    place = lambda ranks: pd.Series(_joint(ranks), index=ref.index).reindex(listed).rank(pct=True)
    moat = pd.Series(_joint([rank[RETURN_HELD], rank[MARGIN_KEPT]])).rank().to_numpy()
    wanted = [moat, rank[FCF_YIELD], rank[DEBT_LEFT], rank[BAD_YIELD]]
    nested = [place(wanted[:i]) for i in range(1, len(wanted) + 1)]
    s1 = pd.Series({s: float(v) for s, v in stage1.items()}).round(DECIMALS)
    out = pd.DataFrame({STAGE1_PCT: s1.rank(pct=True),
                        JOINT_PCT: place([rank[BAD_YIELD], rank[PAID]]),
                        PRIORITY_PCT: sum(nested).round(DECIMALS).rank(pct=True)}, index=listed)
    out.insert(0, SCORE, out[PARTS].sum(axis=1) / len(PARTS))
    for k in BLANK:
        out[k] = ref[k].reindex(listed)
    out[MOAT_PCT] = nested[0]
    out[MISSING] = [', '.join(WORDS[k] for k in WORDS if pd.isna(ref.at[s, k])) for s in listed]
    if not np.isfinite(out[SCORE]).all():
        raise NewFilter3Error('the score is not a number for: %s'
                              % ', '.join(map(str, out.index[~np.isfinite(out[SCORE])])))
    return out


def in_words(row):
    """One name's score, parts and part-3 measures in plain words -> {label: text}; {} on a row that
    this score did not order.  The XLSX prints all five; the deck prints the last three, having its
    own layout for the rest.  At most five: the XLSX has that many free rows."""
    num = lambda c: float(pd.to_numeric(row.get(c, np.nan), errors='coerce'))
    if not np.isfinite(num(SCORE)):
        return {}
    none = 'no data, middle rank used'
    held, kept, left = (num(c) for c in (RETURN_HELD, MARGIN_KEPT, DEBT_LEFT))

    def on_price(c):
        v = num(c)
        return none if np.isnan(v) else '%.1f%%' % (100 * v) if np.isfinite(v) else (
            'not a number: more cash than its whole price; ranked %s' % ('best' if v > 0 else 'worst'))
    ret = none if np.isnan(held) else '%.1f%%' % (100 * held)
    margin = none if np.isnan(kept) else ('its usual margin is zero or a loss, ranked worst'
                                          if np.isinf(kept) else '%.0f%% of its usual margin' % (100 * kept))
    return {
        'Score and places': '%.3f, the average of: stage-1 score %.2f; worst year and cash to owners '
                            '%.2f; moat, free cash flow, debt and earnings %.2f'
                            % tuple(num(c) for c in [SCORE] + PARTS),
        'Worst-year yield': '%s; cash paid to owners last year: %s' % (on_price(BAD_YIELD), (
            NOT_REPORTED if row.get(PAID_STATUS) == NOT_REPORTED else on_price(PAID) + ' of market value'
            + (' (%s)' % ESTIMATED if row.get(PAID_STATUS) == ESTIMATED else ''))),
        'Moat': 'place %.2f (lowest yearly return on assets without cash: %s; lowest yearly margin: %s)'
                % (num(MOAT_PCT), ret, margin),
        'Free cash flow yield': on_price(FCF_YIELD),
        'Debt left after a bad year': none if np.isnan(left) else '%.0f%% of total assets' % (100 * left)
                if left > 0 else 'none (%.0f%% of total assets to spare)' % (-100 * left)}
