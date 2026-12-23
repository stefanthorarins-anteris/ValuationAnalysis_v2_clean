"""CANADIAN DOLLARS LABELLED USD (Stefan, 2026-12-23): Toronto listings of US companies.

The vendor converted some of their figures into Canadian dollars, at the rate of the period end, and
left the label at USD.  Not whole quarters: in one quarter revenue may be in CAD and net income in
USD.  So neither a new label nor one conversion can mend a row.  But the same company's US line is in
the panel, with the same filing in USD, and gives every figure as filed.  `correct` copies it.

PROOF, from the panel alone, each part needed:
  * the same company and quarter: period end, market cap, return on equity and current ratio equal the
    US line's exactly (the vendor did not convert those, so they stay as they are);
  * a wrong currency: in at least `QUARTERS` quarters, `FIGURES` or more figures are the US line's times
    one rate, and another company's listing shows that same rate at that same period end.
Then every figure of `COPIED` that differs becomes the US line's, share counts included, in EVERY matched
quarter: the match is the same proof there, and the vendor's errors have other sizes too (a fourth quarter
that is a year in CAD less nine months in USD; the share count of the Canadian receipt beside the market cap
of the whole company).  So the listing is in effect the US line under its own ticker: price, 12-month
earnings and Graham number are re-stamped from these figures, and the price is that of one US share.
A figure that is missing, or zero at the US line, is left alone; so is a quarter the US line does not have.
A listing without a US line is flagged where its own ratios show the same (`NI` and `EQ`): net income
and equity both off by the rate the others show.  With `keep` (a backtest) only those rows are read.
"""
import numpy as np
import pandas as pd

FIGURES, QUARTERS = 3, 3
RATES = (1.05, 1.6)                 # Canadian dollars per US dollar since 2015: 1.2 to 1.46
SAME_RATE, SAME = 0.003, 1e-9
KEYS = ['end', 'marketCap', 'returnOnEquity', 'currentRatio']
AMOUNTS = (
    'revenue costOfRevenue grossProfit operatingIncome incomeBeforeTax incomeTaxExpense netIncome ebitda '
    'interestExpense depreciationAndAmortization sellingGeneralAndAdministrativeExpenses '
    'researchAndDevelopmentExpenses stockBasedCompensation netCashProvidedByOperatingActivities '
    'capitalExpenditure freeCashFlow netCashUsedProvidedByFinancingActivities dividendsPaid '
    'commonStockRepurchased commonStockIssued totalAssets totalCurrentAssets cashAndCashEquivalents '
    'inventory netReceivables otherCurrentAssets propertyPlantEquipmentNet goodwillAndIntangibleAssets '
    'totalLiabilities totalCurrentLiabilities accountPayables shortTermDebt longTermDebt totalDebt '
    'totalStockholdersEquity retainedEarnings minorityInterest').split()
COPIED = AMOUNTS + ['eps', 'epsdiluted', 'weightedAverageShsOut', 'weightedAverageShsOutDil']


def _rate(ratios):
    """(the ratio that most figures of one quarter share, how many)."""
    r = ratios[(ratios > RATES[0]) & (ratios < RATES[1])]
    if not len(r):
        return np.nan, 0
    n = (np.abs(r[:, None] / r[None, :] - 1) < SAME_RATE).sum(axis=0)
    return r[n.argmax()], int(n.max())


def _known(rates, end, rate, company):
    """Does the listing of ANOTHER company show this rate at this period end?"""
    return any(c != company and abs(rate / r - 1) < SAME_RATE for r, c in rates.get(end, ()))


def correct(cdx, keep=None):
    """(the corrected panel, {listing: its US line}, [(position, {figure: (old, new)})],
    [(position, rate)] of listings without a US line to flag, newest quarter only)."""
    figures = [f for f in COPIED if f in cdx.columns]
    if not {'marketCap', 'returnOnEquity', 'currentRatio', 'periodEndDate', 'reportedCurrency'} <= set(cdx.columns):
        return cdx, {}, [], []
    d = pd.DataFrame({'source': cdx['source'].astype(str).to_numpy(), 'pos': np.arange(len(cdx)),
                      'end': cdx['periodEndDate'].astype(str).str[:10].to_numpy()})
    for f in KEYS[1:]:
        d[f] = pd.to_numeric(cdx[f], errors='coerce').to_numpy()
    d = d[(cdx['reportedCurrency'] == 'USD').to_numpy() & (d['marketCap'] > 0) & (True if keep is None else np.asarray(keep))]
    d = d[d['source'].str.endswith('.TO') | ~d['source'].str.contains('.', regex=False)].dropna(subset=KEYS)
    here = d['source'].str.endswith('.TO')
    m = d[here].merge(d[~here], on=KEYS, suffixes=('', '_us'))
    if not len(m):
        return cdx, {}, [], []
    #  one US line each, the one with most quarters (share classes have the same statements)
    n = m.groupby(['source', 'source_us'])['pos'].nunique().reset_index().sort_values(['pos', 'source_us'], ascending=[False, True])
    us = n.drop_duplicates('source').set_index('source')['source_us'].to_dict()
    m = m[m['source_us'] == m['source'].map(us)].drop_duplicates('pos').reset_index(drop=True)
    value = cdx[figures].apply(pd.to_numeric, errors='coerce').to_numpy(dtype='float64')
    a, b = value[m['pos']], value[m['pos_us']]
    with np.errstate(all='ignore'):
        ratio = np.where(b != 0, a / b, np.nan)
    found = [_rate(r[np.isfinite(r)]) for r in ratio[:, [k for k, f in enumerate(figures) if f in AMOUNTS]]]
    rates = {}
    for (rate, n), end, company in zip(found, m['end'], m['source_us']):
        if n >= FIGURES:
            rates.setdefault(end, []).append((rate, company))
    #  a rate that only one company shows is no exchange rate
    rates = {end: [x for x in r if _known({end: r}, end, *x)] for end, r in rates.items()}
    m['rate'] = [rate if n >= FIGURES and _known(rates, end, rate, company) else np.nan
                 for (rate, n), end, company in zip(found, m['end'], m['source_us'])]
    proven = m.groupby('source')['rate'].count()
    proven = set(proven[proven >= QUARTERS].index)
    out, changes = cdx, []
    for k in np.flatnonzero(m['source'].isin(proven)):
        new = {f: (old, x) for f, old, x in zip(figures, a[k], b[k])
               if x != 0 and abs(old - x) > SAME * abs(x)}       # never where either is missing
        if new:
            changes.append((int(m['pos'][k]), new))
    if changes:
        out = cdx.copy()
        for f in figures:
            at = [(p, new[f][1]) for p, new in changes if f in new]
            if at:
                col = pd.to_numeric(out[f], errors='coerce').to_numpy(dtype='float64', copy=True)
                col[[p for p, _ in at]] = [x for _, x in at]
                out[f] = col
    #  no US line: the vendor's own ratios, which it did not convert, give net income and equity
    alone = d[here & ~d['source'].isin(us)].sort_values('end')
    num = lambda f: pd.to_numeric(cdx[f], errors='coerce').to_numpy(dtype='float64')[alone['pos']]
    flags = {}
    if {'earningsYield', 'pbRatio'} <= set(cdx.columns) and len(alone):
        with np.errstate(all='ignore'):
            ni = num('netIncome') / (num('earningsYield') * num('marketCap'))
            eq = num('totalStockholdersEquity') * num('pbRatio') / num('marketCap')
        for s, p, end, x, y in zip(alone['source'], alone['pos'], alone['end'], ni, eq):
            if RATES[0] < x < RATES[1] and abs(x / y - 1) < SAME_RATE and _known(rates, end, x, s):
                flags.setdefault(s, []).append((int(p), float(x)))
    return out, {s: us[s] for s in proven}, changes, [x[-1] for x in flags.values() if len(x) >= QUARTERS]
