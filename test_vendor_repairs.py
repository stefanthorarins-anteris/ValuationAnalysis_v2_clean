"""vendor_repairs: every rule repairs what is proven and leaves alone what is not."""
import os

import numpy as np
import pandas as pd
import pytest

import new_filter3 as nf3
import vendor_repairs as vr

_HERE = os.path.dirname(os.path.abspath(__file__))
FLOWS = dict(revenue=1000., costOfRevenue=600., grossProfit=400., operatingIncome=200., incomeBeforeTax=180.,
             incomeTaxExpense=45., netIncome=135., ebitda=260., interestExpense=20.,
             depreciationAndAmortization=60., sellingGeneralAndAdministrativeExpenses=200.,
             researchAndDevelopmentExpenses=0., netCashProvidedByOperatingActivities=190.,
             capitalExpenditure=-50., freeCashFlow=140., dividendsPaid=-40., commonStockRepurchased=0.,
             commonStockIssued=0., stockBasedCompensation=5.)
STOCKS = dict(totalStockholdersEquity=2000., totalAssets=5000., totalDebt=800., cashAndCashEquivalents=100.,
              inventory=300., netReceivables=250., totalCurrentAssets=900., totalCurrentLiabilities=500.,
              totalLiabilities=3000., longTermDebt=700., goodwillAndIntangibleAssets=400.,
              minorityInterest=0., bookValuePerShare=20.)
SHARES, PRICE = 100., 30.
_OURS = [vr.COLUMN, vr.ORIGINAL]


def _panel(rpy=4, years=6, source='AAA', **cells):
    """A steady company, newest first, everything consistent.  `cells`: {column: {row: value}}
    are applied BEFORE the vendor's ratios are built, as the vendor would."""
    n = rpy * years
    step = pd.DateOffset(months=12 // rpy)
    end = [pd.Timestamp('2026-09-30') - i * step + pd.offsets.MonthEnd(0) for i in range(n)]
    start = [(e - step + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)) for e in end]
    df = pd.DataFrame({'source': source, 'date': [s.strftime('%Y-%m-%d') for s in start],
                       'periodEndDate': [e.strftime('%Y-%m-%d') for e in end],
                       'period': ['Q%d' % (e.quarter if rpy == 4 else e.quarter) for e in end],
                       'reportingFrequency': 'quarterly' if rpy == 4 else 'semiannual',
                       'reportedCurrency': 'EUR'})
    #  a slow growth, so that no row is a copy of another
    g = 1.01 ** np.arange(n)[::-1]
    for f, x in FLOWS.items():
        df[f] = x * g
    for f, x in STOCKS.items():
        df[f] = x
    df['weightedAverageShsOut'] = df['weightedAverageShsOutDil'] = SHARES
    for f, at in cells.items():
        for i, x in at.items():
            df.loc[i, f] = x
    return _ratios(df)


def _ratios(df):
    if 'eps' not in df:
        df['eps'] = df['epsdiluted'] = df['netIncome'] / SHARES
    df['price'] = PRICE
    df['marketCap'] = PRICE * df['weightedAverageShsOut']
    df['marketCap_usd'] = 1.2 * df['marketCap']
    for f, (up, down) in _BOOK.items():
        df[f] = df[up] / df[down]
    df['dividendYield'] = -df['dividendsPaid'] / df['marketCap']
    df['epsTTM'] = df['grahamNumber'] = np.nan
    for f in ('grahamNetNet', 'debtEquityRatio', 'currentRatio', 'returnOnTangibleAssets',
              'returnOnCapitalEmployed', 'netDebtToEBITDA', 'capitalExpenditureCoverageRatio'):
        df[f] = 1.                  # Stage-1 needs the columns
    return df


_BOOK = {'earningsYield': ('netIncome', 'marketCap'), 'pbRatio': ('marketCap', 'totalStockholdersEquity'),
         'pfcfRatio': ('marketCap', 'freeCashFlow'), 'netProfitMargin': ('netIncome', 'revenue'),
         'grossProfitMargin': ('grossProfit', 'revenue'), 'returnOnEquity': ('netIncome', 'totalStockholdersEquity'),
         'returnOnAssets': ('netIncome', 'totalAssets'), 'netIncomePerShare': ('netIncome', 'weightedAverageShsOut'),
         'incomeQuality': ('netCashProvidedByOperatingActivities', 'netIncome'),
         'effectiveTaxRate': ('incomeTaxExpense', 'incomeBeforeTax')}


def _fix(df, **kw):
    out, rec, touched = vr.repair_panel(df, **kw)
    return out, rec[rec['status'] == vr.REPAIR], rec[rec['status'] == vr.FLAG]


def _consistent(df, rows):
    for f, (up, down) in _BOOK.items():
        np.testing.assert_allclose(df.loc[rows, f], df.loc[rows, up] / df.loc[rows, down], rtol=1e-9, err_msg=f)
    np.testing.assert_allclose(df.loc[rows, 'price'], df.loc[rows, 'marketCap'] / df.loc[rows, 'weightedAverageShsOut'])
    np.testing.assert_allclose(df.loc[rows, 'marketCap_usd'], 1.2 * df.loc[rows, 'marketCap'])


def test_a_sound_company_is_left_alone_bit_for_bit():
    for rpy in (4, 2):
        df = _panel(rpy)
        out, fixes, flags = _fix(df)
        assert not len(fixes) and not len(flags)
        pd.testing.assert_frame_equal(out.drop(columns=_OURS), df)
        assert (out[vr.COLUMN] == '').all()


# ---- 1. half row ------------------------------------------------------------- #
INCOME = ['revenue', 'costOfRevenue', 'grossProfit', 'operatingIncome', 'incomeBeforeTax', 'incomeTaxExpense',
          'netIncome']


def _halved(carry=(), keep=(), row=3):
    """Row 3 with half its income statement; `carry` lines have the missing half in row 2."""
    good = _panel(2)
    cells = {}
    for f in [x for x in INCOME + ['eps', 'epsdiluted'] if x not in keep]:
        half = good.loc[row, f] / 2
        cells[f] = {row: half}
        if f in carry:
            cells[f][row - 1] = good.loc[row - 1, f] + half
    df = good[[c for c in good if c not in _BOOK]].copy()
    for f, at in cells.items():
        for i, x in at.items():
            df.loc[i, f] = x
    return good, _ratios(df)


def test_a_half_year_whose_missing_half_is_NOWHERE_is_doubled():
    good, df = _halved()
    out, fixes, _ = _fix(df)
    assert set(fixes['row']) == {3} and (fixes['rule'] == vr.HALF).all()
    for f in INCOME + ['eps']:
        assert out.loc[3, f] == pytest.approx(good.loc[3, f]), f
    _consistent(out, [2, 3])
    assert out.loc[3, 'totalAssets'] == df.loc[3, 'totalAssets']
    assert out.loc[3, 'weightedAverageShsOut'] == SHARES
    assert out.loc[3, 'netCashProvidedByOperatingActivities'] == df.loc[3, 'netCashProvidedByOperatingActivities']


def test_a_missing_half_in_the_NEXT_row_is_taken_out_there_line_by_line():
    #  HEIA.AS: the next half-year carries every line except net income and EPS.
    good, df = _halved(carry=INCOME[:-1])
    out, fixes, _ = _fix(df)
    assert set(fixes['row']) == {2, 3}
    for f in INCOME + ['eps']:
        np.testing.assert_allclose(out[f], good[f], rtol=1e-9, err_msg=f)
    assert 'netIncome' not in set(fixes.loc[fixes['row'] == 2, 'field'])
    _consistent(out, [2, 3])


def test_a_real_collapse_or_a_newest_half_year_is_only_flagged():
    #  revenue halves but the profit lines do not
    _, df = _halved(keep=('operatingIncome', 'incomeBeforeTax', 'incomeTaxExpense', 'netIncome', 'eps', 'epsdiluted'))
    out, fixes, flags = _fix(df)
    assert not len(fixes) and list(flags['rule']) == [vr.HALF]
    #  no later season exists yet
    _, df = _halved(row=1)
    out, fixes, flags = _fix(df)
    assert not len(fixes) and vr.HALF_NEWEST in set(flags['rule'])


def test_a_next_row_that_does_not_add_up_blocks_the_repair():
    #  LI.PA: revenue of the next half-year carried the half, cost and gross profit cannot fit it
    good, df = _halved(carry=INCOME[:-1])
    df.loc[2, 'costOfRevenue'] *= 1.2
    out, fixes, flags = _fix(df)
    assert not len(fixes) and 'do not add up' in flags['proof'].iloc[0]


def test_half_the_cash_flow_under_a_full_income_statement_is_flagged():
    df = _panel(2)
    df.loc[1, 'capitalExpenditure'] /= 2
    df.loc[1, 'freeCashFlow'] = df.loc[1, 'netCashProvidedByOperatingActivities'] / 2 + df.loc[1, 'capitalExpenditure']
    out, fixes, flags = _fix(df)
    assert not len(fixes) and list(flags['rule']) == [vr.HALF_CASH]


def test_EBITDA_moves_with_its_lines_and_the_year_keeps_its_total():
    #  the vendor's EBITDA is the sum of its own (halved) lines in both rows: 0QQ6.L, CAP.PA
    good, df = _halved(carry=INCOME)
    for x in (good, df):
        x['ebitda'] = x['incomeBeforeTax'] + x['interestExpense'] + x['depreciationAndAmortization']
    out, fixes, flags = _fix(df)
    np.testing.assert_allclose(out['ebitda'], good['ebitda'])
    assert out.loc[2:3, 'ebitda'].sum() == pytest.approx(df.loc[2:3, 'ebitda'].sum())
    assert set(fixes.loc[fixes['field'] == 'ebitda', 'kind']) == {vr.ESTIMATE} and not len(flags)
    #  the next row's EBITDA never held the half: it stays
    df.loc[2, 'ebitda'] = good.loc[2, 'ebitda']
    assert _fix(df)[0].loc[2, 'ebitda'] == good.loc[2, 'ebitda']
    #  an EBITDA that is not the sum of its lines is said to be doubtful
    df.loc[3, 'ebitda'] *= 1.4
    assert list(_fix(df)[2]['field']) == ['ebitda']


# ---- 2. share count ---------------------------------------------------------- #
def test_a_wrong_share_count_moves_the_market_cap_and_all_built_on_it():
    df = _panel(weightedAverageShsOut={0: 230., 2: 60.}, weightedAverageShsOutDil={0: 230., 2: 60.})
    out, fixes, _ = _fix(df)
    good = _panel()
    assert set(fixes['row']) == {0, 2} and (fixes['rule'] == vr.SHARES).all()
    for f in ('weightedAverageShsOut', 'weightedAverageShsOutDil', 'marketCap', 'marketCap_usd', 'earningsYield',
              'pbRatio', 'pfcfRatio', 'netIncomePerShare', 'dividendYield', 'price'):
        np.testing.assert_allclose(out[f], good[f], rtol=1e-9, err_msg=f)
    assert out['netIncome'].equals(df['netIncome'])


def test_a_right_market_cap_is_kept_when_only_the_count_is_wrong():
    #  BNS, TD: the vendor's own per-share figures use the right count
    df = _panel()
    df.loc[0, ['weightedAverageShsOut', 'weightedAverageShsOutDil']] = 70.
    df.loc[0, 'price'] = df.loc[0, 'marketCap'] / 70
    out, fixes, _ = _fix(df)
    assert out.loc[0, 'weightedAverageShsOut'] == pytest.approx(100)
    assert out.loc[0, 'marketCap'] == df.loc[0, 'marketCap'] and out.loc[0, 'price'] == pytest.approx(PRICE)
    assert out.loc[0, 'netIncomePerShare'] == df.loc[0, 'netIncomePerShare']


@pytest.mark.parametrize('case', ['buyback', 'split', 'new split', 'raise', 'class', 'rounding', 'partial'])
def test_a_share_count_that_is_not_proven_wrong_is_left_alone(case):
    df = _panel()
    if case == 'buyback':                       # EPS follows the new count: nothing to say
        df = _panel(weightedAverageShsOut={i: 60. for i in range(3)})
        df.loc[:2, 'eps'] = df.loc[:2, 'netIncome'] / 60
    elif case == 'split':                       # 2:1, EPS already on the new basis
        df = _panel(weightedAverageShsOut={i: 200. for i in range(4)})
        df.loc[:3, 'eps'] = df.loc[:3, 'netIncome'] / 200
    elif case == 'new split':                   # LOOMIS.ST test: EPS still on the old basis
        df = _panel(weightedAverageShsOut={0: 200.})
        df.loc[0, 'marketCap'], df.loc[0, 'marketCap_usd'], df.loc[0, 'price'] = 3000., 3600., 15.
    elif case == 'raise':                       # EPS lags, and the cash of the issue is there
        df = _panel(weightedAverageShsOut={0: 160.}, commonStockIssued={0: 60 * PRICE})
    elif case == 'class':                       # another good period supports the reported count
        df = _panel(weightedAverageShsOut={0: 60., 2: 60.})
        df.loc[2, 'eps'] = df.loc[2, 'netIncome'] / 60
    elif case == 'rounding':                    # EPS of a cent proves nothing
        df = _panel(weightedAverageShsOut={0: 160.})
        df['eps'] = .01
    elif case == 'partial':                     # the same wrong count stands where EPS is too small
        df = _panel(weightedAverageShsOut={0: 60., 1: 61.})
        df.loc[0, ['netIncome', 'eps']] = [1., .01]
        df = _ratios(df)
    out, fixes, _ = _fix(df)
    assert not len(fixes)
    pd.testing.assert_frame_equal(out.drop(columns=_OURS), df)


def test_the_new_count_keeps_the_companys_usual_gap_to_EPS():
    #  TD: EPS is after preferred dividends, so net income / EPS is 4% above every good count
    df = _panel(weightedAverageShsOut={0: 60.})
    df['eps'] /= 1.04
    assert _fix(df)[0].loc[0, 'weightedAverageShsOut'] == pytest.approx(100)
    #  an EPS that is a little off: the good rows on both sides decide
    df = _panel(weightedAverageShsOut={2: 60.})
    df.loc[2, 'eps'] *= 1.1
    assert _fix(df)[0].loc[2, 'weightedAverageShsOut'] == pytest.approx(100)


def test_an_odd_count_left_between_repaired_rows_is_named():
    df = _panel(weightedAverageShsOut={1: 160., 2: 60., 3: 161.})
    df.loc[2, ['netIncome', 'eps']] = [1., .01]
    out, fixes, flags = _fix(_ratios(df))
    assert set(fixes['row']) == {1, 3} and list(flags['row']) == [2]


def test_the_profile_only_flags():
    df = _panel()
    p = {'mktCap': 250 * PRICE, 'price': PRICE, 'currency': 'EUR', 'isAdr': False}
    out, fixes, flags = _fix(df, profile_map={'AAA': p})
    assert not len(fixes) and list(flags['rule']) == [vr.PROFILE]
    for other in ({**p, 'mktCap': 105 * PRICE}, {**p, 'currency': 'GBp'}, {**p, 'isAdr': True},
                  {**p, 'mktCap': None}, None):
        assert not len(_fix(df, profile_map={'AAA': other})[2])


# ---- 3. payments ------------------------------------------------------------- #
def _pay(field, newest_first, **kw):
    """Newest row = Q3 2026; `newest_first` fills the field, 0 after that."""
    df = _panel(**kw)
    df[field] = (list(map(float, newest_first)) + [0.] * len(df))[:len(df)]
    return _ratios(df)


def test_a_mirrored_quarter_becomes_the_middle_of_its_year_and_says_estimate():
    #  rows: Q3 26, Q2 26, Q1 26, then Q4 25 = minus Q1-Q3 25
    df = _pay('dividendsPaid', [-11, -11, -11, 30, -10, -10.5, -9.5, -9, -9, -9, -9])
    out, fixes, _ = _fix(df)
    assert out.loc[3, 'dividendsPaid'] == -10 and 'ESTIMATE' in fixes['proof'].iloc[0]
    assert vr.is_estimate(out.loc[3, vr.COLUMN], 'dividendsPaid')
    assert out.loc[3, 'dividendYield'] == pytest.approx(10 / df.loc[3, 'marketCap'])
    #  two quarters before it: the smaller, so a one-off is not repeated (0KAK.L)
    out, _, _ = _fix(_pay('commonStockIssued', [0, 0, 0, 1, -931, 906, 25]))
    assert out.loc[4, 'commonStockIssued'] == 25
    #  one payment in the year: nothing more was paid
    out, _, _ = _fix(_pay('commonStockRepurchased', [0, 0, 0, 40, 0, 0, -40]))
    assert out.loc[3, 'commonStockRepurchased'] == 0
    #  ... in the second quarter too: the first quarter's payment is NEVER copied (088350.KS)
    out, fixes, _ = _fix(_pay('commonStockIssued', [0, -598, 598]))
    assert out.loc[1, 'commonStockIssued'] == 0 and list(fixes['kind']) == [vr.ESTIMATE]
    #  unless its own past years all pay in that season: the smaller of the two levels
    for older, want in (([0, 0, -8, -10, 0, 0, -9, -10, 0, 0, -10, -10], -9),
                        ([0, 0, 0, -10, 0, 0, -9, -10, 0, 0, -10, -10], 0), ([0, 0, -8, -10], 0)):
        out, _, _ = _fix(_pay('dividendsPaid', [0, 10, -10] + older))
        assert out.loc[1, 'dividendsPaid'] == want
    #  the next quarter may hold the whole year to date (MCK: it does not): an estimate in both rows
    out, fixes, _ = _fix(_pay('dividendsPaid', [0, 0, 0, -45, 20, -10, -10]))
    assert list(out.loc[3:4, 'dividendsPaid']) == [-25, 0]
    assert all(vr.is_estimate(out.loc[i, vr.COLUMN], 'dividendsPaid') for i in (3, 4))
    assert set(fixes['kind']) == {vr.ESTIMATE}
    assert all('Repaired, estimated' in x for x in vr._lines(fixes)['AAA'])


def test_mirrors_that_are_none_are_left_alone():
    for cells in ([0, 0, 0, 29, -10, -10, -10],          # not the exact total
                  [0, 0, 0, -10, -10, -10, -10],         # the same sign and size: a plain payer
                  [0, 10, -10, 0, 0, 0, 0, 0]):          # Q2 26 mirrors Q1 26: repaired below
        df = _pay('dividendsPaid', cells)
        out, fixes, _ = _fix(df)
        assert len(fixes) == (1 if cells[1] == 10 else 0)
    #  across two fiscal years it is chance: Q1 26 = minus Q4 25
    assert not len(_fix(_pay('dividendsPaid', [0, 0, 10, -10]))[1])
    #  the earlier quarters have the wrong sign themselves
    _, fixes, flags = _fix(_pay('dividendsPaid', [0, 0, 0, -10, 0, 0, 10]))
    assert not len(fixes) and list(flags['rule']) == [vr.MIRROR]
    #  half-yearly reports are not touched
    df = _panel(2)
    df['dividendsPaid'] = [0, 10., -10.] + [0.] * (len(df) - 3)
    assert not len(_fix(df)[1])


BOSS = [0, -3, 0, -96.6, 0, -97, 0, -.2, 0, -93.2, 0, 0, 0, -69, 0, -.3, 0, -48, 0, 0, 0, -30, 0]


def test_a_REPEATED_annual_dividend_is_zero_where_no_earlier_year_paid_then():
    out, fixes, _ = _fix(_pay('dividendsPaid', BOSS))
    assert list(fixes['rule']) == [vr.REPEAT] and out.loc[3, 'dividendsPaid'] == 0
    assert out.loc[5, 'dividendsPaid'] == -97


def test_real_instalments_and_unproven_repeats_stay():
    #  ASSA-B.ST: two equal payments every year
    halves = [0, -50, 0, -48, 0, -48, 0, -45, 0, -45, 0, -40, 0, -40, 0, -38, 0, -38, 0, 0, 0, 0]
    assert not len(_fix(_pay('dividendsPaid', halves))[1])
    #  the first year paid in two parts (each about half of last year's): flagged
    split = [x / 2 if i in (3, 5) else x for i, x in enumerate(BOSS)]
    _, fixes, flags = _fix(_pay('dividendsPaid', split))
    assert not len(fixes) and list(flags['rule']) == [vr.REPEAT]
    #  a round -1m can repeat by rounding alone
    round_ = [x and -1. for x in BOSS]
    round_[1] = round_[7] = round_[15] = 0.
    assert not len(_fix(_pay('commonStockRepurchased', round_))[1])


def test_new_filter3_takes_the_repaired_quarter_and_keeps_the_note():
    df = _pay('dividendsPaid', [-11, -11, -11, 30, -10, -10, -10] + [-9] * 17)
    out, _, _ = _fix(df)
    got = nf3.measures(out, ['AAA']).iloc[0]
    assert got[nf3.PAID_STATUS] == nf3.ESTIMATED
    assert got[nf3.PAID] == pytest.approx(43 / out.loc[0, 'marketCap'])
    #  a figure the module did not touch is not mended a second time, by another rule
    df = _pay('dividendsPaid', [0, 0, 10, 0, -10])
    out, _, _ = _fix(df)
    assert nf3.measures(out, ['AAA']).iloc[0][nf3.PAID] == pytest.approx(10 / out.loc[0, 'marketCap'])


# ---- 4. pay in shares -------------------------------------------------------- #
def test_missing_pay_in_shares_is_flagged_never_filled():
    df = _panel(stockBasedCompensation={0: 0., 1: np.nan})
    out, fixes, flags = _fix(df)
    assert not len(fixes) and list(flags['rule']) == [vr.SBC]
    assert out.loc[0, 'stockBasedCompensation'] == 0 and np.isnan(out.loc[1, 'stockBasedCompensation'])
    df['stockBasedCompensation'] = 0.               # never reports it: nothing to say
    assert not len(_fix(df)[2])


# ---- the run ----------------------------------------------------------------- #
def _dic(df=None):
    import calcScore as csf
    import createDicts as cdic
    import getData_fmp as gdf
    df = _panel(weightedAverageShsOut={0: 230.}) if df is None else df
    dd = cdic.getDicts()
    tmp = pd.DataFrame({'date': df['date'], 'source': df['source']})
    bm = gdf.build_bometric_rows(df, tmp, 4, dicts=(dd[2], dd[3], dd[5], dd[4], dd[6]), trim=False)
    return {'cdx_df': df, 'BoMetric_df': bm, **csf.getAves2(bm)}


def test_a_run_swaps_a_repaired_copy_in_and_a_second_run_changes_nothing(tmp_path, capsys):
    d = _dic()
    cdx, bm = d['cdx_df'], d['BoMetric_df']
    keep = cdx.copy(), bm.copy()
    s = vr.run(d, csv_path=str(tmp_path / 'r.csv'), profile_map={})
    pd.testing.assert_frame_equal(cdx, keep[0])                # the vendor's frames are untouched
    pd.testing.assert_frame_equal(bm, keep[1])
    assert s['by_rule'][vr.SHARES] == (1, 1) and d[vr.KEY] is s
    #  Stage-1 is what getData_fmp builds from the repaired panel
    want = _dic(d['cdx_df'].drop(columns=_OURS))['BoMetric_df']
    num = want.select_dtypes('number').columns
    np.testing.assert_allclose(d['BoMetric_df'][num].astype(float), want[num].astype(float), rtol=1e-9)
    assert not d['BoMetric_df'][num].equals(bm[num])
    csv = pd.read_csv(tmp_path / 'r.csv')
    row = csv[csv['field'] == 'weightedAverageShsOut'].iloc[0]
    assert (row['vendor_value'], row['value_used']) == (230, pytest.approx(100)) and 'EPS' in row['proof']
    assert csv['status'].iloc[-1] == 'RUN'
    out = capsys.readouterr().out
    assert out.count('VENDOR REPAIRS: ') == 1
    one, two = d['cdx_df'], d['BoMetric_df']
    assert vr.run(d, csv_path=str(tmp_path / 'again.csv'), profile_map={}) is s
    assert d['cdx_df'] is one and d['BoMetric_df'] is two and not (tmp_path / 'again.csv').exists()


def test_a_second_pass_over_the_repaired_FIGURES_finds_nothing_more():
    for df in (_halved(carry=INCOME[:-1])[1], _panel(weightedAverageShsOut={0: 230., 2: 60.}),
               _pay('dividendsPaid', BOSS), _pay('dividendsPaid', [-11, -11, -11, 30, -10, -10.5, -9.5])):
        out, fixes, _ = _fix(df)
        assert len(fixes)
        assert not len(_fix(out.drop(columns=_OURS))[1])


def test_OFF_changes_nothing_and_a_failure_is_loud_and_leaves_the_panel(tmp_path, monkeypatch, capsys):
    d = _dic()
    before = dict(d)
    monkeypatch.setattr(vr, 'ENABLED', False)
    assert vr.run(d) is None and d.keys() == before.keys() and all(d[k] is before[k] for k in d)
    monkeypatch.setattr(vr, 'ENABLED', True)
    monkeypatch.setattr(vr, '_rebuild_stage1', lambda *a: 1 / 0)
    s = vr.run(d, csv_path=str(tmp_path / 'f.csv'), profile_map={})
    assert 'ZeroDivisionError' in s['failed'] and all(d[k] is before[k] for k in before)
    assert 'VENDOR REPAIRS FAILED' in capsys.readouterr().out
    assert 'FAILED' in pd.read_csv(tmp_path / 'f.csv')['proof'].iloc[0]
    for bad in ({}, {'cdx_df': None}, {'cdx_df': pd.DataFrame()}):
        vr.run(bad, csv_path=str(tmp_path / 'g.csv'), profile_map={})


def test_one_company_that_fails_is_named_and_the_others_are_repaired(monkeypatch):
    two = pd.concat([_panel(weightedAverageShsOut={0: 230.}), _panel(source='BBB')], ignore_index=True)
    real = vr._repeats
    monkeypatch.setattr(vr, '_repeats', lambda c: 1 / 0 if c.source == 'BBB' else real(c))
    out, fixes, flags = _fix(two)
    assert set(fixes['source']) == {'AAA'} and list(flags['source']) == ['BBB']


def test_as_of_means_PUBLISHED_by_then_not_a_period_that_has_begun():
    df = _panel(weightedAverageShsOut={0: 230., 4: 60.})        # row 0: July to September 2026
    assert not len(_fix(df, as_of='2026-08-15')[1].query('row == 0 and date == "2026-07-01"'))
    #  no filing date: period end + 90 days
    assert '2026-07-01' not in set(_fix(df, as_of='2026-12-20')[1]['date'])
    assert '2026-07-01' in set(_fix(df, as_of='2026-12-31')[1]['date'])
    df['fillingDate'] = pd.to_datetime(df['periodEndDate']) + pd.Timedelta(days=30)
    assert '2026-07-01' not in set(_fix(df, as_of='2026-10-15')[1]['date'])
    out, fixes, _ = _fix(df, as_of='2026-11-01')
    assert '2026-07-01' in set(fixes['date'])


def _saved_half_row():
    """A repaired run whose half-row repair rests on the report of a year later."""
    good, df = _halved(carry=INCOME[:-1])
    import calcScore as csf
    import createDicts as cdic
    import getData_fmp as gdf
    dd = cdic.getDicts()
    bm = gdf.build_bometric_rows(df, pd.DataFrame({'date': df['date'], 'source': df['source']}), 2,
                                 dicts=(dd[2], dd[3], dd[5], dd[4], dd[6]), trim=False)
    return good, df, bm, {'cdx_df': df, 'BoMetric_df': bm, **csf.getAves2(bm)}


def _same(a, b):
    num = b.select_dtypes('number').columns
    np.testing.assert_allclose(a[num].astype(float), b[num].astype(float), rtol=1e-9)


def test_a_saved_repaired_run_gives_backtests_only_what_was_provable_then(tmp_path):
    good, df, bm, d = _saved_half_row()
    vr.run(d, csv_path=str(tmp_path / 'a.csv'), profile_map={})
    assert d['cdx_df'].loc[3, 'revenue'] == pytest.approx(good.loc[3, 'revenue'])
    #  the whole vendor panel comes back, and the run itself is not changed
    back = vr.vendor_panel(d)
    pd.testing.assert_frame_equal(back['cdx_df'], df)
    _same(back['BoMetric_df'], bm)
    assert vr.KEY not in back and vr.COLUMN in d['cdx_df']
    #  a repaired panel cut at a date: the proof (the season after) is gone, so is the repair
    cut = {'cdx_df': d['cdx_df'].iloc[2:].copy(), 'BoMetric_df': d['BoMetric_df'].iloc[2:].copy()}
    vr.run(cut, csv_path=str(tmp_path / 'b.csv'), profile_map={})
    assert cut['cdx_df'].loc[3, 'revenue'] == df.loc[3, 'revenue'] and (cut['cdx_df'][vr.COLUMN] == '').all()
    _same(cut['BoMetric_df'], bm.iloc[2:])
    #  still provable at the cut: made again
    cut = {'cdx_df': d['cdx_df'].iloc[1:].copy(), 'BoMetric_df': d['BoMetric_df'].iloc[1:].copy()}
    vr.run(cut, csv_path=str(tmp_path / 'c.csv'), profile_map={})
    _same(cut['cdx_df'], d['cdx_df'].iloc[1:])
    _same(cut['BoMetric_df'], d['BoMetric_df'].iloc[1:])


def test_sbocker_gives_both_backtests_the_vendors_panel():
    src = open(os.path.join(_HERE, 'Sbocker.py'), encoding='utf-8').read()
    assert 'dmdic=_vrp.vendor_panel(resdic)' in src
    assert '_pa.run_analysis_suite(_vrp.vendor_panel(resdic), configdic)' in src


# ---- wiring ------------------------------------------------------------------ #
def test_the_deck_the_workbook_and_the_evidence_lists_know_the_repairs(tmp_path, monkeypatch):
    import openpyxl

    import conftest
    import generate_presentation as gp
    import postBo as pb
    import test_display_basis as tdb
    d = _dic(_panel(source='TNK', weightedAverageShsOut={0: 230.}))
    s = vr.run(d, csv_path=str(tmp_path / 'r.csv'), profile_map={})
    s['lines']['TNK'].append('Not repaired, check: revenue: %s 9k.' % vr.FILED)
    page = gp.vendor_repairs_note(s, 'TNK')
    assert '230 -&gt; 100' in page and 'VendorRepairs' in page
    assert 'Lines that start with &quot;Not repaired&quot; are warnings: those figures were not changed' in page
    assert gp.vendor_repairs_note(s, 'OTHER') == '' == gp.vendor_repairs_note(None, 'TNK')
    assert 'NOT REPAIRED' in gp.vendor_repairs_banner({'failed': 'x'}) and gp.vendor_repairs_banner(s) == ''
    assert 'VendorRepairs_*.csv' in conftest._EVIDENCE_GLOBS
    assert "'VendorRepairs_*.csv'" in open(os.path.join(_HERE, 'Sbocker.py'), encoding='utf-8').read()

    tdb._install_offline_vendor(monkeypatch, None, None)
    name, empty = str(tmp_path / 'x.xlsx'), pd.DataFrame(columns=['source'])
    pb.createPresentation(pd.DataFrame({'source': ['TNK'], 'AggScore': [.9]}), empty, empty, 'http://base/', 'KEY',
                          1, name, 10, flag_df=None, bands=None, repairs=s)
    text = [str(c.value) for r in openpyxl.load_workbook(name)['TNK'].iter_rows() for c in r]
    assert 'Vendor figures repaired' in text and any(t.startswith('Repaired, period to') for t in text)
    assert 'Vendor figure to check' in text and any(vr.FILED in t for t in text)


def test_postbo_repairs_before_it_reads_the_panel():
    src = open(os.path.join(_HERE, 'postBo.py'), encoding='utf-8').read()
    body = src[src.index('def postBoWrapper('):]
    assert body.index('_vendor_cdx = dmdic.get') < body.index('_vrp.run(dmdic') < body.index(
        "bmdf = dmdic['BoMetric_df']") < body.index('_sfg.run(_vendor_cdx)')


# ---- the yearly check ---------------------------------------------------------- #
def _yearly(df, rpy=4, lag=60, **cells):
    """The yearly rows of a `_panel`: sums of its quarters.  `cells`: {field: {year: figure}}, year 0 newest."""
    ends = [i for i in range(len(df) - rpy + 1) if df.loc[i, 'periodEndDate'].endswith('12-31')
            or rpy == 2 and df.loc[i, 'periodEndDate'].endswith('09-30')]
    rows = []
    for i in ends:
        d = pd.Timestamp(df.loc[i, 'periodEndDate'])
        rows.append({'source': df.loc[i, 'source'], 'date': df.loc[i, 'periodEndDate'], 'period': 'FY',
                     'reportedCurrency': 'EUR', 'fillingDate': str((d + pd.Timedelta(days=lag)).date()),
                     **{f: df[f].iloc[i:i + rpy].sum() for f in vr.YEAR_FIELDS + (vr.FCF,) if f in df}})
    out = pd.DataFrame(rows)
    for f, at in cells.items():
        for k, x in at.items():
            out.loc[k, f] = x
    return out


def _with(good, **cells):
    """The company `good` with the vendor's errors in it: {field: {row: value}}."""
    df = good[[c for c in good if c not in _BOOK]].copy()
    for f, at in cells.items():
        for i, x in at.items():
            df.loc[i, f] = x
    return _ratios(df)


#  _panel: row 0 is Q3 2026, so the finished years are rows 3-6 (2025), 7-10, ... oldest quarter last
BUYB = {i: -10. - i for i in range(24)}


def test_quarters_that_add_up_stay_and_no_pattern_rule_may_move_them():
    good = _panel(commonStockRepurchased=BUYB)
    out, fixes, flags = _fix(good, yearly=_yearly(good))
    assert not len(fixes) and not len(flags)
    pd.testing.assert_frame_equal(out.drop(columns=_OURS), good)
    #  a quarter that looks mirrored gets an estimate today; its year says the quarters are right
    odd = _panel(commonStockRepurchased={**BUYB, 4: -BUYB[5] - BUYB[6], 3: -9.})
    assert list(_fix(odd)[1]['kind']) == [vr.ESTIMATE]
    out, fixes, flags = _fix(odd, yearly=_yearly(odd))
    assert not len(fixes) and 'further from its yearly figure' in flags['proof'].iloc[0]


@pytest.mark.parametrize('field,row,value,what', [
    ('commonStockRepurchased', 3, lambda a: -(a[4] + a[5] + a[6]), 'cancels'),
    ('commonStockRepurchased', 4, lambda a: -(a[5] + a[6]), 'cancels'),
    ('commonStockRepurchased', 3, lambda a: a[3] + a[4] + a[5] + a[6], 'whole year'),
    ('stockBasedCompensation', 4, lambda a: a[4] + a[5] + a[6], 'whole year'),
    ('capitalExpenditure', 5, lambda a: -a[5], 'sign'),
])
def test_ONE_quarter_that_explains_the_gap_is_the_year_minus_the_others(field, row, value, what):
    good = _panel(commonStockRepurchased=BUYB)
    df = _with(good, **{field: {row: value(good[field])}})
    if field == 'capitalExpenditure':
        df['freeCashFlow'] = df['netCashProvidedByOperatingActivities'] + df[field]
    out, fixes, _ = _fix(df, yearly=_yearly(good))
    assert out.loc[row, field] == pytest.approx(good.loc[row, field])
    assert out.loc[row, 'freeCashFlow'] == pytest.approx(good.loc[row, 'freeCashFlow'])
    assert set(fixes['kind']) == {vr.BY_YEAR} and set(fixes['rule']) == {vr.YEAR}
    assert set(fixes['row']) == {row} and what in fixes['proof'].iloc[0]
    assert not vr.is_estimate(out.loc[row, vr.COLUMN], field)


def test_a_line_of_either_sign_needs_a_second_line_of_the_same_quarter():
    good = _panel(commonStockRepurchased=BUYB)
    cfo, div = 'netCashProvidedByOperatingActivities', 'dividendsPaid'
    whole = lambda f: good[f].iloc[3:7].sum()
    alone = _fix(_with(good, **{cfo: {3: whole(cfo)}}), yearly=_yearly(good))
    assert not len(alone[1]) and list(alone[2]['rule']) == [vr.YEAR]
    assert 'no other line' in alone[2]['proof'].iloc[0]
    out, fixes, _ = _fix(_with(good, **{cfo: {3: whole(cfo)}, div: {3: whole(div)}}), yearly=_yearly(good))
    for f in (cfo, div):
        assert out.loc[3, f] == pytest.approx(good.loc[3, f]), f


def test_what_no_single_quarter_explains_is_flagged_with_its_size_and_not_touched():
    good = _panel(commonStockRepurchased=BUYB)
    total = good['stockBasedCompensation'].iloc[3:7].sum()
    y = _yearly(good, stockBasedCompensation={0: 100 * total / 5}, dividendsPaid={0: 1.1 * good['dividendsPaid'].iloc[3:7].sum()},
                operatingIncome={0: good['operatingIncome'].iloc[3:7].sum() * 2})
    out, fixes, flags = _fix(good, yearly=y)
    assert not len(fixes)
    pd.testing.assert_frame_equal(out.drop(columns=_OURS), good)
    assert set(flags['field']) == {'stockBasedCompensation', 'operatingIncome', 'dividendsPaid'} and flags['row'].eq(3).all()
    assert flags['proof'].str.contains('a gap of').all()
    #  on the page only a figure that a score reads, by a gap that matters at the company's size
    assert list(flags.loc[flags['rule'] == vr.YEAR, 'field']) == ['operatingIncome']
    lines = vr._lines(flags)['AAA']
    assert len(lines) == 1 and 'operating profit' in lines[0]


def test_the_fields_shown_are_those_a_score_or_filter_reads():
    import suspicious_figures as sf
    by_sf = {f for f in vr.YEAR_FIELDS if any(sf.readers(f)[:2])}
    by_nf3 = set(nf3.CELLS) & set(vr.YEAR_FIELDS)
    #  nonOperatingShare reads profit before tax; net debt / EBITDA reads EBITDA
    assert set(vr.SCORED) == by_sf | by_nf3 | {vr.EBT, vr.EBITDA}


def test_a_yearly_figure_that_cannot_be_right_is_not_used():
    good = _panel(commonStockRepurchased=BUYB)
    f = 'commonStockRepurchased'
    df = _with(good, **{f: {3: -good[f].iloc[4:7].sum()}})
    total = good[f].iloc[3:7].sum()
    for bad in (0., 1000 * total, total / 1000, -total):
        out, fixes, flags = _fix(df, yearly=_yearly(good, **{f: {0: bad}}))
        assert set(fixes['rule']) == {vr.MIRROR} and set(fixes['kind']) == {vr.ESTIMATE}, bad
        assert (flags['rule'] == vr.YEAR_SMALL).any(), bad
    #  the yearly lines contradict each other, the quarters do not
    y = _yearly(good, capitalExpenditure={0: 1.5 * good['capitalExpenditure'].iloc[3:7].sum()})
    _, fixes, flags = _fix(good, yearly=y)
    assert not len(fixes) and flags['proof'].str.contains('do not add up themselves').any()


def test_the_year_is_matched_by_its_end_and_only_when_it_is_the_same_year():
    good = _panel(commonStockRepurchased=BUYB)
    f = 'commonStockRepurchased'
    df = _with(good, **{f: {3: -good[f].iloc[4:7].sum()}})
    year = lambda **kw: _yearly(good).assign(**kw)
    by_year = lambda y: (_fix(df, yearly=y)[1]['kind'] == vr.BY_YEAR).all()
    late = year()
    late['date'] = [str((pd.Timestamp(d) + pd.Timedelta(days=3)).date()) for d in late['date']]
    assert by_year(year()) and by_year(late)                       # a 52/53-week year
    assert not by_year(year(reportedCurrency='USD'))
    moved = year()
    moved.loc[1, 'date'] = '2025-03-31'                            # the fiscal year was changed
    assert not by_year(moved)
    #  a quarter missing from the panel: that year is not compared
    assert vr.repair_panel(df.drop(index=5), yearly=year(), years=(seen := [])) and \
        '2025-12-31' not in {str(e.date()) for _, e, *_ in seen} and seen


def test_a_yearly_figure_counts_only_from_its_publication():
    good = _panel(commonStockRepurchased=BUYB)
    df = _with(good, commonStockRepurchased={3: -good['commonStockRepurchased'].iloc[4:7].sum()})
    df['acceptedDate'] = [str((pd.Timestamp(d) + pd.Timedelta(days=30)).date()) for d in df['periodEndDate']]
    y = _yearly(good, lag=60)                                      # 2025 is out on 2026-03-01
    kind = lambda d, y=y: _fix(df, yearly=y, as_of=d)[1]['kind'].iloc[0]
    assert kind('2026-02-20') == vr.ESTIMATE and kind('2026-03-05') == vr.BY_YEAR
    #  192080.KS: the filing date IS the year end, so it is no publication date
    same = _yearly(good, lag=0)
    assert kind('2026-03-05', same) == vr.ESTIMATE and kind('2026-05-05', same) == vr.BY_YEAR


def test_a_halved_half_year_is_proven_by_its_year_even_when_it_is_the_newest():
    good = _panel(2)
    lines = INCOME + ['eps', 'epsdiluted']
    df = _with(good, **{f: {0: good.loc[0, f] / 2} for f in lines})
    assert not len(_fix(df)[1])                                    # no later season: a flag today
    out, fixes, _ = _fix(df, yearly=_yearly(good, 2))
    for f in lines:
        assert out.loc[0, f] == pytest.approx(good.loc[0, f]), f
    assert set(fixes['kind']) == {vr.BY_YEAR}


def test_a_missing_half_in_the_next_YEAR_is_taken_out_there():
    good = _panel(2)
    #  row 2 closes its year (September); row 1 opens the next one and holds the missing half
    cells = {f: {2: good.loc[2, f] / 2, 1: good.loc[1, f] + good.loc[2, f] / 2} for f in INCOME}
    df = _with(good, **cells)
    out, fixes, _ = _fix(df, yearly=_yearly(good, 2))
    for f in INCOME:
        np.testing.assert_allclose(out[f], good[f], rtol=1e-9, err_msg=f)
    assert set(fixes['kind']) == {vr.BY_YEAR}


def test_a_move_INSIDE_a_year_that_adds_up_is_still_allowed():
    #  The vendor's next quarter holds the whole year to date: the year adds up, its quarters are wrong.
    good = _panel(commonStockRepurchased=BUYB)
    b = good['commonStockRepurchased']
    df = _with(good, commonStockRepurchased={5: -b[6], 4: b[4] + b[5] + b[6]})
    out, fixes, _ = _fix(df, yearly=_yearly(good))
    assert out['commonStockRepurchased'].iloc[3:7].sum() == pytest.approx(b.iloc[3:7].sum())
    assert set(fixes['rule']) == {vr.MIRROR} and set(fixes['row']) == {4, 5}


def test_a_run_without_yearly_statements_is_as_before_and_with_them_counts_by_market(tmp_path, capsys):
    good = _panel(commonStockRepurchased=BUYB, source='AAA.KS')
    df = _with(good, commonStockRepurchased={3: -good['commonStockRepurchased'].iloc[4:7].sum()})
    old, new = _dic(df), _dic(df)
    a = vr.run(old, csv_path=str(tmp_path / 'a.csv'), profile_map={})
    assert 'YEARLY CHECK' not in capsys.readouterr().out and 'yearly' not in a['note'] and a['years'] == {}
    new[vr.YEARLY_KEY] = _yearly(good)
    b = vr.run(new, csv_path=str(tmp_path / 'b.csv'), profile_map={})
    n = len(new[vr.YEARLY_KEY])
    said = capsys.readouterr().out
    assert 'By market: .KS %d/%d/1/0' % (n, n - 1) in said, said
    assert b['by_rule'][vr.YEAR] == (1, 1) and a['by_rule'][vr.MIRROR] == (1, 1)
    assert 'proven by the year' in b['lines']['AAA.KS'][0]
    assert vr.BY_YEAR in open(b['csv']).read() and 'YEARLY CHECK' in open(b['csv']).read()


# ---- the review of 2026-12-24: what the year does NOT prove ---- #
def test_a_yearly_figure_that_leaves_out_the_first_quarter_repairs_nothing():
    #  New books after a buyout: the yearly report covers April to December.  All quarters are right.
    good = _panel(commonStockRepurchased=BUYB)
    flows = [f for f in vr.YEAR_FIELDS + (vr.FCF,) if f in good]
    small = _with(good, **{f: {6: good.loc[6, f] * .4} for f in flows if f != 'commonStockRepurchased'})
    y = _yearly(small, **{f: {0: small[f].iloc[3:6].sum()} for f in flows})
    out, fixes, flags = _fix(small, yearly=y)
    assert not len(fixes)
    pd.testing.assert_frame_equal(out.drop(columns=_OURS), small)
    assert flags['proof'].str.contains('leave out the first quarters').all()
    #  one line alone, with no line that shows the year is whole
    f = 'commonStockRepurchased'
    b = _panel(commonStockRepurchased={**BUYB, 6: -20., 5: -90., 4: -50., 3: -40.})
    one = _yearly(b, **{f: {0: -180.}})[['source', 'date', 'period', 'reportedCurrency', f]]
    out, fixes, flags = _fix(b, yearly=one)
    assert not len(fixes) and flags['proof'].str.contains('cover every quarter').any()


@pytest.mark.parametrize('first', [1., .4])
def test_a_yearly_CASH_FLOW_statement_alone_may_leave_out_the_first_quarter(first):
    #  The income statement is whole and all quarters are right; the second is large, as if it held the first.
    good = _panel(commonStockRepurchased=BUYB)
    cash = [f for f in ('capitalExpenditure', 'dividendsPaid', 'stockBasedCompensation',
                        'depreciationAndAmortization') if f in good]
    assert len(cash) >= 2
    df = _with(good, **{f: {6: good.loc[6, f] * first, 5: good.loc[5, f] * .95 + good.loc[6, f] * first}
                         for f in cash})
    y = _yearly(df, **{f: {0: df[f].iloc[3:6].sum()} for f in cash})
    out, fixes, flags = _fix(df, yearly=y)
    assert not len(fixes[fixes['rule'] == vr.YEAR])
    pd.testing.assert_frame_equal(out[cash], df[cash])
    assert flags['proof'].str.contains('may leave out a quarter').any(), flags['proof'].tolist()


def test_a_short_year_is_seen_without_revenue_as_well():
    #  A drug developer sells nothing: its other income lines show that the first quarter is missing.
    good = _panel(commonStockRepurchased=BUYB)
    good['revenue'], good['grossProfit'] = 0., -good['costOfRevenue']
    flows = [f for f in vr.YEAR_FIELDS + (vr.FCF,) if f in good]
    y = _yearly(good, **{f: {0: good[f].iloc[3:6].sum()} for f in flows})
    out, fixes, flags = _fix(good, yearly=y)
    assert not len(fixes[fixes['rule'] == vr.YEAR])
    assert flags[flags['rule'].isin([vr.YEAR, vr.YEAR_SMALL])]['proof'].str.contains('leave out the first quarters').all()


def test_free_cash_flow_is_an_estimate_while_one_of_its_lines_is_in_doubt():
    #  IBP Q3 2025: one line repaired, the other flagged.
    good = _panel(commonStockRepurchased=BUYB)
    capex, cfo, fcf = 'capitalExpenditure', 'netCashProvidedByOperatingActivities', 'freeCashFlow'
    df = _with(good, **{capex: {4: -good[capex].iloc[5:7].sum()}})
    df[fcf] = df[cfo] + df[capex]
    out, fixes, _ = _fix(df, yearly=_yearly(good))
    assert set(fixes['kind']) == {vr.BY_YEAR} and out.loc[4, fcf] == pytest.approx(good.loc[4, fcf])
    y = _yearly(good)
    y.loc[0, [cfo, fcf]] = y.loc[0, [cfo, fcf]] * 1.2 + [0, 0]
    y.loc[0, fcf] = y.loc[0, cfo] + y.loc[0, capex]
    out, fixes, _ = _fix(df, yearly=y)
    kind = fixes.set_index('field')['kind']
    assert kind[capex] == vr.BY_YEAR and kind[fcf] == vr.ESTIMATE
    assert vr.is_estimate(out.loc[4, vr.COLUMN], fcf)


def test_a_line_that_was_itself_refused_confirms_no_other():
    good = _panel(commonStockRepurchased=BUYB)
    cfo, capex = 'netCashProvidedByOperatingActivities', 'capitalExpenditure'
    cells = {cfo: {4: -good[cfo].iloc[5:7].sum()}, capex: {5: -15.21, 3: -15.21, 4: 0.}}
    base = _with(good, **{capex: {5: -15.21, 3: -15.21}})          # two equal odd amounts: doubtful
    cells[capex][4] = 15.21 - base.loc[6, capex]
    out, fixes, flags = _fix(_with(good, **cells), yearly=_yearly(base))
    assert not set(fixes['field']) & {cfo, capex, 'freeCashFlow'}, fixes[['field', 'proof']]
    assert set(flags['field']) >= {cfo, capex}


def _one_year(field, q, year, **history):
    """`q`: Q1..Q4 of 2025; `history`: {row: value} for other rows; the yearly figure is `year`."""
    cells = {i: 0. for i in range(24)}
    cells.update({6 - k: float(x) for k, x in enumerate(q)})
    cells.update({int(k[1:]): float(x) for k, x in history.items()})
    df = _panel(**{field: cells})
    return df, _yearly(df, **{field: {0: float(year)}})


def test_a_quarter_missing_beside_it_keeps_the_rest_from_being_proven():
    #  TTI pay in shares: 1.86, 0, 5.315, 1.779 with nothing in the years before
    df, y = _one_year('stockBasedCompensation', [1.86, 0, 5.315, 1.779], 7.094, _0=1.8, _1=1.9, _2=1.8)
    _, fixes, flags = _fix(df, yearly=y)
    assert not len(fixes) and flags['proof'].str.contains('two quarters').any()


def test_a_single_wrong_payment_is_not_taken_from_the_right_quarter():
    #  paid once a year, in the last quarter: the -10 is the error, not the -100
    df, y = _one_year('dividendsPaid', [-10, 0, 0, -100], -100, _7=-95, _11=-90, _15=-85)
    _, fixes, flags = _fix(df, yearly=y)
    assert not len(fixes) and flags['proof'].str.contains('may be the wrong ones').any()
    #  a young payer: nothing to compare with
    df, y = _one_year('dividendsPaid', [-50, -100, 0, 0], -100)
    assert not len(_fix(df, yearly=y)[1])


def test_a_cancelled_quarter_does_not_swallow_any_gap():
    many = {'_%d' % i: -10. for i in range(24) if i not in (3, 4, 5, 6)}
    df, y = _one_year('commonStockRepurchased', [-10, -10, 20, -10], -1000, **many)
    out, fixes, flags = _fix(df, yearly=y)
    assert out.loc[4, 'commonStockRepurchased'] == -10 and list(fixes['kind']) == [vr.ESTIMATE]
    assert flags['proof'].str.contains('far above').any()


@pytest.mark.parametrize('next_year', [False, True])
def test_a_half_row_repair_moves_both_rows_or_none(next_year):
    good = _panel(2)
    cells = {f: {4: good.loc[4, f] / 2, 3: good.loc[3, f] + good.loc[4, f] / 2} for f in INCOME}
    df = _with(good, **cells)                                      # row 4 closes its year
    y = _yearly(good, 2)
    y = y if next_year else y[y['date'] <= df.loc[4, 'periodEndDate']]
    out, fixes, flags = _fix(df, yearly=y)
    for f in INCOME:
        np.testing.assert_allclose(out[f], good[f], rtol=1e-9, err_msg=f)
    assert set(fixes['row']) == {3, 4}
    assert {vr.YEAR} == set(fixes['rule']) if next_year else {vr.HALF} == set(fixes['rule'])
    #  the newest rows, where no later season helps: neither row
    cells = {f: {2: good.loc[2, f] / 2, 1: good.loc[1, f] + good.loc[2, f] / 2} for f in INCOME}
    df, y = _with(good, **cells), _yearly(good, 2)
    out, fixes, flags = _fix(df, yearly=y[y['date'] <= df.loc[2, 'periodEndDate']])
    assert set(fixes['row']) in (set(), {1, 2})


# ---- the yearly fetch ---------------------------------------------------------- #
class _Answer:
    def __init__(self, body, status_code=200):
        self.body, self.status_code = body, status_code

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


def _annual(cash, day='2025-12-31', **more):
    base = {'date': day, 'symbol': 'X', 'period': 'FY', 'reportedCurrency': 'USD', 'fillingDate': '2026-02-03',
            'acceptedDate': '2026-02-03 07:53:43', 'link': 'http://x', 'finalLink': 'http://x'}
    return {**base, **({'netCashProvidedByOperatingActivities': 5., 'capitalExpenditure': -2., 'freeCashFlow': 3.,
                        'netIncome': 77.} if cash else {'revenue': 100., 'netIncome': 7.}), **more}


class _Clock:
    """The real pacing and retry code of getData_gen on a clock that only sleeps and answers move."""

    def __init__(self, monkeypatch, answer):
        import getData_gen as gdg
        self.now, self.asked = 1000., []
        monkeypatch.setattr(gdg, '_RL', {'waits': gdg.deque(), 'tripped': False})
        monkeypatch.setattr(gdg, '_PACE', {'interval': 0.24, 'next': 0.0})
        monkeypatch.setattr(gdg.time, 'monotonic', lambda: self.now)
        monkeypatch.setattr(gdg.time, 'sleep', self.wait)

        def get(url, **k):
            statement, ticker = url.split('/v3/')[1].split('?')[0].split('/')
            self.asked.append((ticker, statement))
            x = answer(ticker, 'cash' in statement, len(self.asked))
            if x == 'timeout':
                self.wait(10)
                raise gdg.requests.exceptions.ReadTimeout('apikey=SECRET')
            seconds, x = x if isinstance(x, tuple) else (.6, x)
            self.wait(seconds)
            if x is None:
                return _Answer([_annual('cash' in statement)])
            got = _Answer([], x)
            got.headers = {}
            return got
        monkeypatch.setattr(gdg.requests, 'get', get)

    def wait(self, seconds):
        self.now += max(0, seconds)


#  5,000 companies, grouped by market as the panel has them
MARKETS = ['K%04d.KS' % i for i in range(1000)] + ['L%04d.L' % i for i in range(1000)] + \
          ['P%04d.PA' % i for i in range(1000)] + ['U%04d' % i for i in range(2000)]


def _pass(monkeypatch, answer, symbols=MARKETS, **kw):
    import getData_fmp as gdf
    clock = _Clock(monkeypatch, answer)
    rows, info = gdf.fetch_yearly_statements(symbols, 44, 'http://x/', 'SECRET', **kw)
    return rows, info, clock


@pytest.mark.filterwarnings('ignore:Failed to GET')
def test_one_market_refused_costs_that_market_only(monkeypatch, capsys):
    for market in ('.KS', '.L', '.PA'):
        rows, info, clock = _pass(monkeypatch, lambda t, cash, n: 403 if t.endswith(market) else None)
        assert set(info['skipped']) == {'income-statement, ' + market, 'cash-flow-statement, ' + market}
        assert info['companies'] == 4000 and not info['stopped'] and not info['finished']
        assert info['missing'] == {n: {market: 1000} for n in ('income-statement', 'cash-flow-statement')}
        assert len(clock.asked) == 2 * 4000 + 20
    said = capsys.readouterr().out
    assert 'YEARLY STATEMENTS ARE MISSING' in said and '.PA 1000' in said and 'SECRET' not in said
    #  three markets of time-outs, or all but the US refused: still the US
    _, info, _ = _pass(monkeypatch, lambda t, cash, n: 403 if '.' in t else None)
    assert info['companies'] == 2000


@pytest.mark.filterwarnings('ignore:Failed to GET')
@pytest.mark.parametrize('case,answer,companies,minutes', [
    ('cash flow times out', lambda t, cash, n: 'timeout' if cash else None, 5000, 75),
    ('cash flow answers 500', lambda t, cash, n: 500 if cash else None, 5000, 75),
    ('cash flow is slow', lambda t, cash, n: (9., None) if cash else None, 5000, 90),
    ('all time out', lambda t, cash, n: 'timeout', 0, 10),
    ('all refused', lambda t, cash, n: 403, 0, 5),
    ('all limited', lambda t, cash, n: 429, 0, 15),
    ('40% time out', lambda t, cash, n: 'timeout' if n % 5 < 2 else None, None, 30),
    ('all well', lambda t, cash, n: None, 5000, 110),
])
def test_a_slow_or_dead_vendor_costs_minutes(monkeypatch, case, answer, companies, minutes):
    import getData_gen as gdg
    rows, info, clock = _pass(monkeypatch, answer)
    assert info['seconds'] / 60 <= minutes, (case, info['seconds'] / 60, info['stopped'], info['skipped'])
    assert companies is None or info['companies'] == companies, (case, info['companies'])
    assert info['finished'] == (case == 'all well') and not gdg._RL['tripped']


@pytest.mark.filterwarnings('ignore:Failed to GET')
def test_the_whole_pass_has_a_hard_time_limit(monkeypatch):
    #  just under every other brake: 2.9 s a call, and every tenth call times out
    _, info, _ = _pass(monkeypatch, lambda t, cash, n: 'timeout' if n % 10 == 0 else (2., None))
    assert 'time limit' in info['stopped'] and info['companies'] > 1000
    assert info['seconds'] <= 1.5 * .8 * 10000 + 310


def test_an_ordinary_rate_limit_now_and_then_does_not_end_the_pass_and_empty_answers_do(monkeypatch):
    import getData_fmp as gdf
    rows, info, _ = _pass(monkeypatch, lambda t, cash, n: 429 if n % 700 == 0 else None)
    assert info['finished'] and info['companies'] == 5000
    asked = []
    _, info = gdf.fetch_yearly_statements(MARKETS, 44, 'http://x/', 'SECRET',
                                          http_get=lambda u: asked.append(u) or _Answer([]))
    assert info['stopped'] == 'every answer so far was empty' and len(asked) == 400


def test_Ctrl_C_half_way_leaves_a_panel_and_a_resume_asks_only_for_the_rest(tmp_path, monkeypatch, capsys):
    import getData_fmp as gdf
    path = str(tmp_path / 'Bometric_dic-x.pickle')
    good = pd.concat([_panel(source=s, years=2) for s in MARKETS[::250]], ignore_index=True)
    config = {'nrperiods': 44, 'baseurl': 'http://x/', 'api_key': 'SECRET'}
    pd.to_pickle({'cdx_df': good, 'nrperiods': 80}, path)
    old = open(gdf.yearly_path(path), 'w')                         # of an earlier panel with this name
    old.write('{"source": "K0000.KS", "statement": "inc", "rows": []}\n')
    old.close()

    def stop(t, cash, n):
        if n == 21:
            raise KeyboardInterrupt
    first = _Clock(monkeypatch, stop)
    with pytest.raises(KeyboardInterrupt):
        gdf.add_yearly_statements(pd.read_pickle(path), path, config, fresh=True)
    said = capsys.readouterr().out
    assert '-loadbometric 1 -bometricfilename "%s" -yearly_resume' % path in said and 'SECRET' not in said
    with open(gdf.yearly_path(path), 'a') as f:
        f.write('{"source": "K00')                                 # a line cut off by the crash
    #  an ordinary replay takes what is there and asks for nothing
    replay = pd.read_pickle(path)
    gdf.add_yearly_statements(replay, path, config, fetch=False)
    assert 0 < replay[vr.YEARLY_KEY]['source'].nunique() < 20 and vr.YEARLY_KEY not in pd.read_pickle(path)
    second = _Clock(monkeypatch, lambda t, cash, n: None)
    again = pd.read_pickle(path)
    gdf.add_yearly_statements(again, path, config)
    done = first.asked[:20]
    assert not set(done) & set(second.asked) and len(second.asked) == 40 - 20
    assert again['yearly_fetch']['finished'] and again[vr.YEARLY_KEY]['source'].nunique() == 20
    saved = pd.read_pickle(path)                                   # the panel file now has them
    pd.testing.assert_frame_equal(saved[vr.YEARLY_KEY], again[vr.YEARLY_KEY])
    pd.testing.assert_frame_equal(saved['cdx_df'], good)
    assert 'SECRET' not in open(gdf.yearly_path(path)).read()
    third = _Clock(monkeypatch, lambda t, cash, n: None)
    gdf.add_yearly_statements(saved, path, config)
    assert not third.asked


@pytest.mark.filterwarnings('ignore:Failed to GET')
def test_a_resume_asks_again_for_a_single_company_that_failed_twice(tmp_path, monkeypatch):
    import getData_fmp as gdf
    path, names = str(tmp_path / 'Bometric_dic-y.pickle'), MARKETS[::250]
    config = {'nrperiods': 44, 'baseurl': 'http://x/', 'api_key': 'SECRET'}
    pd.to_pickle({'cdx_df': pd.concat([_panel(source=s, years=2) for s in names], ignore_index=True)}, path)
    _Clock(monkeypatch, lambda t, cash, n: 500 if t == names[3] and cash else None)
    d = pd.read_pickle(path)
    gdf.add_yearly_statements(d, path, config, fresh=True)
    assert not d['yearly_fetch']['stopped'] and not d['yearly_fetch']['skipped']
    assert not d['yearly_fetch']['finished']
    second = _Clock(monkeypatch, lambda t, cash, n: None)
    d = pd.read_pickle(path)
    gdf.add_yearly_statements(d, path, config)
    assert second.asked == [(names[3], 'cash-flow-statement')] and d['yearly_fetch']['finished']


def test_the_yearly_fetch_keeps_the_compared_figures_and_never_the_key(capsys):
    import getData_fmp as gdf
    asked = []

    def get(url):
        asked.append(url)
        return _Answer([_annual('cash-flow' in url), _annual('cash-flow' in url, '2024-12-31')])
    rows, info = gdf.fetch_yearly_statements(['A', 'B', 'A'], 44, 'http://x/', 'SECRET', http_get=get)
    assert len(asked) == info['calls'] == 4 and all('period=annual&limit=12' in u for u in asked)
    assert set(rows['source']) == {'A', 'B'} and len(rows) == 4 and info['failed'] == {} and info['finished']
    assert rows['revenue'].eq(100).all() and rows['netIncome'].eq(7).all()       # from the income statement
    assert rows['capitalExpenditure'].eq(-2).all() and 'link' not in rows and rows['fillingDate'].notna().all()
    assert 'SECRET' not in capsys.readouterr().out + rows.to_csv() + str(info)


def test_a_failed_yearly_call_costs_that_check_only_and_a_dead_vendor_stops_the_pass(capsys):
    import getData_fmp as gdf

    def get(url):
        if '/A?' in url:
            raise RuntimeError('apikey=SECRET')
        if '/B?' in url:
            return _Answer(ValueError('not JSON'))
        if '/C?' in url and 'income' in url:
            return _Answer({'Error Message': 'limit'})
        return _Answer([] if '/D?' in url else [_annual('cash-flow' in url)])
    rows, info = gdf.fetch_yearly_statements(list('ABCDE'), 44, 'http://x/', 'SECRET', http_get=get)
    assert info['missing'] == {'income-statement': {'US': 3}, 'cash-flow-statement': {'US': 2}}
    assert not info['stopped'] and info['companies'] == 2
    assert set(rows['source']) == {'C', 'E'}                       # C keeps its cash flow statement
    out = capsys.readouterr().out
    assert 'No answer for: income-statement US 3' in out and 'SECRET' not in out
    #  a figure that is no number costs that figure, not the company
    rows, _ = gdf.fetch_yearly_statements(['A'], 44, 'http://x/', 'SECRET', http_get=lambda u: _Answer(
        [_annual('cash-flow' in u, revenue={'raw': 1}, netIncome=float('nan')), 'text', None]))
    assert len(rows) == 1 and rows['capitalExpenditure'].iloc[0] == -2 and 'revenue' not in rows


def test_endless_long_rate_limits_never_trip_the_shared_breaker(monkeypatch):
    import getData_gen as gdg
    clock = _Clock(monkeypatch, lambda t, cash, n: 429)
    real = gdg.requests.get

    def get(url, **k):
        got = real(url)
        got.headers = {'Retry-After': '300'}
        return got
    monkeypatch.setattr(gdg.requests, 'get', get)
    import getData_fmp as gdf
    _, info = gdf.fetch_yearly_statements(MARKETS, 44, 'http://x/', 'SECRET')
    assert info['stopped'] == 'the vendor is limiting calls' and not gdg._RL['tripped']
    assert clock.now - 1000 < 1800


def test_sbocker_saves_the_panel_before_the_yearly_pass_and_finishes_it_on_request():
    import configuration
    src = open(os.path.join(_HERE, 'Sbocker.py'), encoding='utf-8').read()
    save, first = src.index("utils.saveWrapper('metric'"), src.index('gdf.add_yearly_statements(')
    load, second = src.index("utils.loadWrapper('metric', loadmetricdic)\n            # The yearly"), \
        src.index('gdf.add_yearly_statements(', src.index('gdf.add_yearly_statements(') + 1)
    assert save < first < load < second < src.index('gdf.sanitize_loaded_panel(')
    assert configuration._build_parser().parse_known_args(['-yearly_resume'])[0].yearly_resume is True
