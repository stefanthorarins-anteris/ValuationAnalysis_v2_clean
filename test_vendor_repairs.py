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
    #  the next quarter holds the whole year to date: arithmetic, not an estimate
    out, _, _ = _fix(_pay('dividendsPaid', [0, 0, 0, -45, 20, -10, -10]))
    assert list(out.loc[3:4, 'dividendsPaid']) == [-25, 0]
    assert not vr.is_estimate(out.loc[4, vr.COLUMN], 'dividendsPaid')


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
    page = gp.vendor_repairs_note(s, 'TNK')
    assert '230 -&gt; 100' in page and 'VendorRepairs' in page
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


def test_postbo_repairs_before_it_reads_the_panel():
    src = open(os.path.join(_HERE, 'postBo.py'), encoding='utf-8').read()
    body = src[src.index('def postBoWrapper('):]
    assert body.index('_vendor_cdx = dmdic.get') < body.index('_vrp.run(dmdic') < body.index(
        "bmdf = dmdic['BoMetric_df']") < body.index('_sfg.run(_vendor_cdx)')
