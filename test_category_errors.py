"""Rule `impossible` of vendor_repairs, the newest-report discount to book of the vehicles, and the
REIT page without an FFO that cannot be made (reports/category-errors-2026-12-23/README.md)."""
import inspect

import numpy as np
import pandas as pd
import pytest

import generate_presentation as gp
import nan_policy as npol
import postBoRank as pbr
import reviewReference as rr
import stage2_metrics as sm
import vendor_repairs as vr
from test_vendor_repairs import _panel, _yearly

COUNT = 5000.                 # shares; far above any profit of the made-up company
CFO, FCF = vr.CFO, vr.FCF


def _co(rpy=4, **cells):
    """`_panel` with 5000 shares and an equity that moves by profit minus dividends."""
    df = _panel(rpy)
    df['weightedAverageShsOut'] = df['weightedAverageShsOutDil'] = COUNT
    df['marketCap'] = 20000.
    df['price'] = df['marketCap'] / COUNT
    df['eps'] = df['epsdiluted'] = df['netIncome'] / COUNT
    kept = (df['netIncome'] + df['dividendsPaid'])[::-1].cumsum()[::-1]
    df['totalStockholdersEquity'] = 2000. + kept
    if rpy == 2:
        df['period'] = ['Q4' if i % 2 else 'Q2' for i in range(len(df))]
    df[npol.SANITY_REFUSED_COLUMN] = ''
    for f, at in cells.items():
        for i, x in at.items():
            df.loc[i, f] = x
    df['earningsYield'] = df['netIncome'] / df['marketCap']
    df['incomeQuality'] = df[CFO] / df['netIncome']
    df['pfcfRatio'] = df['marketCap'] / df[FCF]
    return df


def _run(df, financial=False, **kw):
    out, rec, _ = vr.repair_panel(df, financial={'AAA': financial}, **kw)
    return out, rec[rec['rule'].isin([vr.IMPOSSIBLE, vr.YEAR])]


# ---- net income that is the number of shares ---------------------------------- #
def test_the_made_up_company_is_sound():
    for rpy in (4, 2):
        assert not len(_run(_co(rpy))[1])


def test_the_share_count_as_net_income_is_replaced_when_two_figures_prove_the_right_one():
    good = _co()
    out, rec = _run(_co(netIncome={5: COUNT}))
    assert out.loc[5, 'netIncome'] == pytest.approx(good.loc[5, 'netIncome'])
    assert out.loc[5, 'earningsYield'] == pytest.approx(good.loc[5, 'earningsYield'])
    row = rec[rec['field'] == 'netIncome'].iloc[0]
    assert row['status'] == vr.REPAIR and 'ESTIMATE' not in row['proof']


def test_without_proof_of_the_right_value_the_cell_is_left_out_with_all_built_on_it():
    #  XPS: profit before tax is zero in the same rows, so nothing shows the right figure.
    df = _co(netIncome={5: COUNT}, incomeBeforeTax={5: 0.}, incomeTaxExpense={5: 0.})
    out, rec = _run(df)
    assert np.isnan(out.loc[5, 'netIncome']) and np.isnan(out.loc[5, 'earningsYield'])
    assert np.isnan(out.loc[5, 'incomeQuality'])
    assert 'netIncome' in npol.refused_stamp(out.loc[5, npol.SANITY_REFUSED_COLUMN])
    assert set(rec['status']) == {vr.LEFT_OUT}
    others = [i for i in range(len(df)) if i != 5]
    pd.testing.assert_frame_equal(out.loc[others, list(df)], df.loc[others], check_dtype=False)
    #  a backtest gets the vendor's panel back
    pd.testing.assert_frame_equal(vr.vendor_figures(out)[0][list(df)], df, check_dtype=False)


def test_a_half_year_and_the_one_that_offsets_it_go_together():
    #  Ninety One: the other half of the year is the year minus the share count.
    good = _co(2)
    year = good.loc[3, 'netIncome'] + good.loc[4, 'netIncome']
    out, rec = _run(_co(2, netIncome={3: COUNT, 4: year - COUNT}))
    assert sorted(rec[rec['field'] == 'netIncome']['row']) == [3, 4]
    np.testing.assert_allclose(out.loc[[3, 4], 'netIncome'], good.loc[[3, 4], 'netIncome'])
    out, rec = _run(_co(2, netIncome={3: COUNT, 4: year - COUNT}, incomeBeforeTax={3: 0.}, incomeTaxExpense={3: 0.}))
    assert out.loc[[3, 4], 'netIncome'].isna().all()


@pytest.mark.parametrize('shares, in_equity, status', [
    (COUNT, True, None),           # a real sale: equity rose by it, even if it equals the share count
    (900., True, None),
    (900., False, vr.FLAG),        # a spin-off: not in equity, but not the share count either
])
def test_a_real_one_off_is_never_repaired_or_left_out(shares, in_equity, status):
    df = _co(netIncome={5: 5000.})
    df['weightedAverageShsOut'] = df['weightedAverageShsOutDil'] = shares
    if in_equity:
        df.loc[:5, 'totalStockholdersEquity'] += 5000. - _co().loc[5, 'netIncome']
    out, rec = _run(df)
    assert out.loc[5, 'netIncome'] == 5000.
    assert set(rec[rec['field'] == 'netIncome']['status']) == ({status} if status else set())


def test_the_yearly_figure_comes_first():
    good = _co()
    df = _co(netIncome={5: COUNT}, incomeBeforeTax={5: 0.}, incomeTaxExpense={5: 0.})
    out, rec = _run(df, yearly=_yearly(good))
    assert out.loc[5, 'netIncome'] == pytest.approx(good.loc[5, 'netIncome'])
    row = rec[(rec['field'] == 'netIncome') & (rec['status'] == vr.REPAIR)].iloc[0]
    assert row['rule'] == vr.YEAR


# ---- operating cash flow ------------------------------------------------------- #
def _cash(x=9000., row=5, **more):
    return _co(**{CFO: {row: x}, FCF: {row: x - 50.}}, **more)


def test_an_operating_cash_flow_from_nowhere_is_left_out_with_the_free_cash_flow():
    out, rec = _run(_cash())
    assert np.isnan(out.loc[5, CFO]) and np.isnan(out.loc[5, FCF]) and np.isnan(out.loc[5, 'pfcfRatio'])
    assert set(rec['status']) == {vr.LEFT_OUT} and set(rec['field']) == {CFO, FCF}


@pytest.mark.parametrize('financial, flagged', [(True, False), (None, True)])
def test_a_bank_is_skipped_and_an_unknown_sector_only_flagged(financial, flagged):
    out, rec = _run(_cash(), financial)
    assert out.loc[5, CFO] == 9000. and (vr.FLAG in set(rec['status'])) == flagged
    assert vr.LEFT_OUT not in set(rec['status'])


def test_cash_with_a_source_or_a_season_stays():
    #  receivables collected: other assets fell by as much
    df = _cash()
    df.loc[6:, 'totalAssets'] += 9000.
    assert vr.LEFT_OUT not in set(_run(df)[1]['status'])
    #  a yearly dividend received in the same quarter of every year
    df = _co(**{CFO: {i: 9000. for i in (1, 5, 9, 13)}, FCF: {i: 8950. for i in (1, 5, 9, 13)}})
    assert vr.LEFT_OUT not in set(_run(df)[1]['status'])


def test_the_yearly_cash_flow_gives_the_value_when_the_run_has_it():
    good = _co()
    out, _ = _run(_cash(), yearly=_yearly(good))
    assert out.loc[5, CFO] == pytest.approx(good.loc[5, CFO])


# ---- the user is told ---------------------------------------------------------- #
def test_the_run_and_the_page_name_what_was_left_out(tmp_path):
    from test_vendor_repairs import _dic
    df = _co(netIncome={5: COUNT}, incomeBeforeTax={5: 0.}, incomeTaxExpense={5: 0.})
    s = vr.run(_dic(df), csv_path=str(tmp_path / 'r.csv'), profile_map={})
    assert s['n_left_out'] == 1
    assert 'Left out of the score' in gp.vendor_repairs_note(s, 'AAA')


# ---- vehicles: discount to book ------------------------------------------------- #
def test_only_the_vehicles_read_the_newest_report_and_only_for_book():
    assert [sm.scoring_window(k, 'InvestmentVehicle', 16) for k in ('bVpRatio', 'tbVpRatio')] == [1, 1]
    assert sm.scoring_window('earningsYield', 'InvestmentVehicle', 16) == 16
    for pool in (None, 'General', 'REIT', 'Mining', 'FinManager', 'BalanceSheetFin', 'EnergyShipping'):
        assert sm.scoring_window('bVpRatio', pool, 16) == 16


def test_the_reference_set_and_the_score_use_the_same_window():
    df = _panel()
    df['pbRatio'] = [2.] + [1.] * (len(df) - 1)          # half the price of book now, equal before
    df['tangibleBookValuePerShare'] = df['price'] / df['pbRatio']
    vehicle = rr._pool_raw_fast(['AAA'], df, pool='InvestmentVehicle').iloc[0]
    general = rr._pool_raw_fast(['AAA'], df).iloc[0]
    mixed = rr._pool_raw_fast(['AAA'], df, pool={'AAA': 'InvestmentVehicle'}).iloc[0]
    assert vehicle['bVpRatio'] == mixed['bVpRatio'] == pytest.approx(.5)
    assert general['bVpRatio'] > .9
    assert vehicle['earnYield'] == general['earnYield']
    assert 'sm.scoring_window(' in inspect.getsource(pbr._compute_ticker_metrics)


# ---- REIT page -------------------------------------------------------------------- #
def test_the_REIT_page_has_no_FFO_and_shows_price_to_operating_cash_flow():
    df = _panel()
    cap, cfo = df.loc[0, 'marketCap'], df.loc[:3, CFO].sum()
    assert gp.compute_price_to_ocf(df, 4) == pytest.approx(cap / cfo)
    df.loc[:3, CFO] = -1.
    assert np.isnan(gp.compute_price_to_ocf(df, 4))
    src = inspect.getsource(gp)
    assert 'Price / operating cash flow</strong>' in src and 'includes building revaluations' in src
    for gone in ('P/FFO', 'FFO/Share', 'AFFO', 'p_ffo'):
        assert gone not in src, gone


def test_the_deck_imports_its_own_checkout():
    #  A deck built in a worktree used the main checkout's reviewReference: no cohort figures at all.
    src = inspect.getsource(gp)
    assert 'sys.path.insert(0, str(' not in src
    assert gp.CODE_DIR == __import__('os').path.dirname(__import__('os').path.abspath(gp.__file__))


# ---- a row whose profit columns are shifted ------------------------------------------ #
def _shifted(rows=(5,), **more):
    """Polar Capital: 'net income' holds the share count, 'profit before tax' and 'tax' the EPS, 'operating
    profit' the net income."""
    good = _co()
    eps = {i: good.loc[i, 'netIncome'] / COUNT for i in rows}
    return good, _co(netIncome=dict.fromkeys(rows, COUNT), incomeBeforeTax=eps, incomeTaxExpense=eps,
                     operatingIncome={i: good.loc[i, 'netIncome'] for i in rows}, eps=dict.fromkeys(rows, 1.), **more)


def test_a_shifted_row_gets_its_net_income_from_the_cell_it_is_in():
    good, df = _shifted()
    out, rec = _run(df)
    assert out.loc[5, ['netIncome', 'eps', 'epsdiluted']].tolist() == pytest.approx(
        good.loc[5, ['netIncome', 'eps', 'epsdiluted']].tolist())
    assert out.loc[5, 'earningsYield'] == pytest.approx(good.loc[5, 'earningsYield'])
    row = rec[rec['field'] == 'netIncome'].iloc[0]
    assert row['kind'] == vr.PROVEN and 'columns are shifted' in row['proof'] and 'ESTIMATE' not in row['proof']
    #  what belongs in the three other cells is not in the row: they are left out, never guessed
    gone = ['operatingIncome', 'incomeBeforeTax', 'incomeTaxExpense']
    assert out.loc[5, gone].isna().all() and set(rec[rec['status'] == vr.LEFT_OUT]['field']) == set(gone)
    assert all(f in npol.refused_stamp(out.loc[5, npol.SANITY_REFUSED_COLUMN]) for f in gone)
    pd.testing.assert_frame_equal(vr.vendor_figures(out)[0][list(df)], df, check_dtype=False)


def test_a_shifted_row_is_found_without_a_share_count_and_when_the_count_is_smaller_than_the_profit():
    good, df = _shifted(weightedAverageShsOut={5: 0.})
    assert _run(df)[0].loc[5, 'netIncome'] == pytest.approx(good.loc[5, 'netIncome'])
    df = _co(netIncome={5: 100000.}, incomeBeforeTax={5: 3.}, incomeTaxExpense={5: 3.}, operatingIncome={5: 300000.})
    assert _run(df)[0].loc[5, 'netIncome'] == 300000.


def test_a_shifted_row_that_equity_does_not_confirm_is_an_estimate():
    good, df = _shifted()
    df.loc[:5, 'totalStockholdersEquity'] += 700.             # new shares, say
    out, rec = _run(df)
    row = rec[rec['field'] == 'netIncome'].iloc[0]
    assert row['kind'] == vr.ESTIMATE and 'ESTIMATE' in row['proof']
    assert out.loc[5, 'netIncome'] == pytest.approx(good.loc[5, 'netIncome'])


def test_figures_that_only_look_a_little_like_a_shifted_row_stay():
    #  share count x 'EPS' is 20% off the operating profit
    good, df = _shifted()
    df.loc[5, 'operatingIncome'] *= 1.25
    assert _run(df)[0].loc[5, 'operatingIncome'] == df.loc[5, 'operatingIncome']
    #  a tiny real profit before tax beside a real net income
    df = _co(incomeBeforeTax={5: .1})
    assert not len(_run(df)[1])
