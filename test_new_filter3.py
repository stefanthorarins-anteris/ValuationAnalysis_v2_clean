"""`new_filter3` (Stefán, 2026-12-22): the score that orders the general list by default, and its
way through the real scorer, the backtest mirror, the CSVs and the deck."""
import ast
import contextlib
import inspect
import io

import numpy as np
import pandas as pd
import pytest

import test_list_order as tlo
from test_list_order import _evidence_to_tmp  # noqa: F401  (autouse here too)
import list_order as lo
import new_filter3 as nf3
import postBoRank as pbr

NAMES = tlo.NAMES


def _co(source='X', years=5, rpy=4, opi=10.0, cap=1000.0, debt=0.0, minority=0.0, cash=0.0,
        shares=10.0, div=0.0, buy=0.0, issued=0.0, ni=1e9, rev=100.0, fcf=8.0, assets=200.0,
        interest=0.0):
    """One company, newest first.  `opi`, `shares`, `div`, `rev`, `fcf`, `assets` and `cash` may be
    one value per YEAR."""
    at = lambda v, y: v[y] if isinstance(v, (list, tuple)) else v
    step = 12 // rpy
    return pd.DataFrame([{
        'source': source, 'date': pd.Timestamp('2026-07-01') - pd.DateOffset(months=step * k),
        'period': ('Q%d' % (3 - k % 4 if k % 4 < 3 else 4)) if rpy == 4 else 'Q%d' % (4 - 2 * (k % 2)),
        'operatingIncome': at(opi, k // rpy) / rpy, 'netIncome': ni / rpy,
        'dividendsPaid': at(div, k // rpy) / rpy, 'commonStockRepurchased': buy / rpy,
        'commonStockIssued': issued / rpy, 'marketCap': cap, 'totalDebt': debt,
        'minorityInterest': minority, 'cashAndCashEquivalents': at(cash, k // rpy),
        'revenue': at(rev, k // rpy) / rpy, 'freeCashFlow': at(fcf, k // rpy) / rpy,
        'totalAssets': at(assets, k // rpy), 'interestExpense': interest / rpy,
        'weightedAverageShsOut': at(shares, k // rpy)}
        for k in range(years * rpy)])


def _m(df):
    return nf3.measures(df, [df['source'].iloc[0]]).iloc[0]


# ---- the two measures -------------------------------------------------------- #
def test_only_the_newest_five_FULL_years_count_and_three_are_needed():
    assert _m(_co(years=7, opi=[10] * 5 + [-400, -400]))[nf3.BAD_YIELD] == pytest.approx(.01)
    part = _co(years=4, opi=[10, 10, 10, -400]).iloc[:14]          # 3 full years + 2 quarters
    assert _m(part)[nf3.BAD_YIELD] == pytest.approx(.01)
    assert np.isnan(_m(_co(years=2))[nf3.BAD_YIELD])
    blank = _co(years=4, opi=[10, -400, 20, 30])                   # a blank quarter: year skipped
    blank.loc[5, 'operatingIncome'] = np.nan
    assert _m(blank)[nf3.BAD_YIELD] == pytest.approx(.01)


def test_a_half_yearly_company_uses_two_rows_per_year():
    r = _m(_co(rpy=2, opi=[10, 20, 30, 20, 5], div=8))
    assert r[nf3.BAD_YIELD] == pytest.approx(.005) and r[nf3.PAID] == pytest.approx(.008)


def test_cash_paid_to_owners_uses_the_last_year_absolute_cells_and_counts_a_blank_as_zero():
    df = _co(div=-30, buy=-20, issued=10)
    df.loc[4:, ['dividendsPaid', 'commonStockRepurchased']] = -9999.0        # older years
    df.loc[1:, 'marketCap'] = 7.0                                            # only the newest row
    assert _m(df)[nf3.PAID] == pytest.approx((30 + 20 - 10) / 1000)
    df['commonStockIssued'] = np.nan
    assert _m(df)[nf3.PAID] == pytest.approx(50 / 1000)
    df['marketCap'] = np.nan
    assert np.isnan(_m(df)[nf3.PAID]) and np.isnan(_m(df)[nf3.BAD_YIELD])


def test_a_fourth_quarter_that_only_cancels_the_other_three_is_estimated():
    #  Snap-on 2025: the vendor's 4th quarter is the nine-month total with the sign turned.
    df = _co()
    df['dividendsPaid'] = [-126.1, -126.4, -126.8, 335.5, -111.5, -111.8, -112.2] + [-100.0] * 13
    r = _m(df)
    assert r[nf3.PAID] == pytest.approx((126.1 + 126.4 + 126.8 + 335.5 / 3) / 1000)
    assert r[nf3.PAID_STATUS] == nf3.ESTIMATED
    assert nf3.ESTIMATED in nf3.in_words({**r, nf3.SCORE: .5})['Worst-year yield']
    #  Interest too: 335.5 / 3 in place of -335.5.
    df = _co(debt=1000)
    df['interestExpense'] = [10.0, 10, 10, -30] + [10.0] * 16
    assert _m(df)[nf3.DEBT_LEFT] == pytest.approx((1000 - (10 - 40)) / 200)
    #  One payment and its mirror: counted once, not twice.
    df = _co()
    df['dividendsPaid'] = [10.0, 0, 0, -10] + [0.0] * 16
    assert _m(df)[nf3.PAID] == pytest.approx(.01) and _m(df)[nf3.PAID_STATUS] == nf3.ESTIMATED
    #  Left alone: not the exact total; three quarters that sum to nothing; an older year.
    for cells in ([-10, -10, -10, 29], [0, 0, 0, 0], [-10, -10, -10, -10, 30]):
        df = _co()
        df['dividendsPaid'] = [float(x) for x in cells] + [-10.0] * (20 - len(cells))
        assert _m(df)[nf3.PAID_STATUS] == ''
        assert _m(df)[nf3.PAID] == pytest.approx(sum(abs(x) for x in cells[:4]) / 1000)
    #  Half-year reports are not touched.
    df = _co(rpy=2)
    df['dividendsPaid'] = [-10.0, 10.0] * 5
    assert _m(df)[nf3.PAID] == pytest.approx(.02) and _m(df)[nf3.PAID_STATUS] == ''


def test_the_worst_year_is_picked_after_the_share_adjustment_and_named_by_its_end():
    #  Year 1: profit 12 on 5 shares -> 24 at today's 10.  Year 2: 10 on 20 shares -> 5, the worst.
    df = _co(years=3, opi=[10, 12, 10], shares=[10, 5, 20], cap=900, debt=200, cash=100)
    df['periodEndDate'] = df['date'] + pd.DateOffset(months=3) - pd.DateOffset(days=1)
    r = _m(df)
    assert r[nf3.BAD_YIELD] == pytest.approx(5 / 1000) and r[nf3.BAD_YEAR] == '2024-09'
    assert r[nf3.BAD_PROFIT] == pytest.approx(10) and r[nf3.BAD_PROFIT_ADJ] == pytest.approx(5)


def test_the_price_includes_what_others_own_of_the_subsidiaries():
    """Holding companies (001800.KS): profit is consolidated, so the price must be too."""
    assert _m(_co(cap=100, debt=50, minority=350))[nf3.BAD_YIELD] == pytest.approx(10 / 500)
    assert _m(_co(cap=100, debt=50, minority=np.nan))[nf3.BAD_YIELD] == pytest.approx(10 / 150)
    assert _m(_co(cap=100, minority=52))[nf3.MINORITY_SHARE] == pytest.approx(.52)
    assert _m(_co(cap=100, minority=np.nan))[nf3.MINORITY_SHARE] == 0
    #  The newest non-blank value of the last year, and never an older year's.
    df = _co(cap=100, minority=100)
    df.loc[0, 'minorityInterest'] = np.nan
    assert _m(df)[nf3.BAD_YIELD] == pytest.approx(10 / 200)
    df.loc[:3, 'minorityInterest'] = np.nan
    assert _m(df)[nf3.BAD_YIELD] == pytest.approx(10 / 100)


@pytest.mark.parametrize('then, want', [(2.0, .05), (1.9, .01), (50.0, .002), (51.0, .01)])
def test_a_share_ratio_outside_a_fifth_to_five_is_left_unadjusted(then, want):
    r = _m(_co(years=3, opi=[100, 10, 100], shares=[10, then, 10]))
    assert r[nf3.BAD_YIELD] == pytest.approx(want)


def test_enterprise_value_at_or_below_zero_is_best_with_a_profit_and_worst_without():
    assert _m(_co(cash=2000))[nf3.BAD_YIELD] == np.inf
    assert _m(_co(cash=2000, opi=[10, 10, -1, 10, 10]))[nf3.BAD_YIELD] == -np.inf
    assert _m(_co(cash=1000, opi=0.0))[nf3.BAD_YIELD] == -np.inf
    assert _m(_co(debt=np.nan, cash=np.nan))[nf3.BAD_YIELD] == pytest.approx(.01)


def test_row_order_of_the_panel_does_not_matter_even_when_two_reports_share_a_date():
    df = pd.concat([_co('A', opi=[1, 2, 3, 4, 5], div=3), _co('B', opi=[9, 8, 7, 6, 5])],
                   ignore_index=True)
    df['periodEndDate'] = df['date'] + pd.DateOffset(months=3)
    df.loc[0, 'date'] = df.loc[1, 'date']                 # A's two newest reports now tie
    df.loc[1, 'marketCap'] = 1.0                          # the older of the two must not be used
    before = df.copy()
    a = nf3.measures(df, ['A', 'B'])
    assert a.at['A', nf3.PAID] == pytest.approx(3 / 1000)
    for seed in range(5):
        pd.testing.assert_frame_equal(a, nf3.measures(df.sample(frac=1, random_state=seed), ['A', 'B']))
    pd.testing.assert_frame_equal(df, before)


def test_the_cash_note_fires_on_either_test_and_never_reaches_the_score():
    note = lambda **k: _m(_co(**k))[nf3.CASH_NOTE]
    assert note(div=30, ni=30) == '' and note(div=0, ni=-5) == ''
    assert note(div=30, ni=29) == "more than last year's net income"
    assert note(div=30, ni=-5) == "more than last year's net income"
    #  30 against an average of (30+7+7)/3 = 14.7; then (30+8+8)/3 = 15.3.
    assert note(div=[30, 7, 7, 99, 99]) == 'dividends and buybacks more than twice their own three-year average'
    assert note(div=[30, 8, 8, 0, 0]) == ''
    assert note(div=[30, 7, 7, 9, 9], ni=1).count(', and ') == 1
    #  An old share sale does not make a steady payer look unusual (181710.KS) ...
    steady = _co(div=30)
    steady.loc[4:7, 'commonStockIssued'] = 200.0
    assert _m(steady)[nf3.CASH_NOTE] == ''
    #  ... and the note still needs cash left over after this year's share issues.
    assert note(div=[30, 7, 7, 9, 9], issued=30) == ''
    assert note(div=[30, 7, 7, 9, 9], issued=5).startswith('dividends and buybacks')
    no_ni = _co(div=30, ni=1).drop(columns='netIncome')
    assert _m(no_ni)[nf3.CASH_NOTE] == '' and _m(no_ni)[nf3.PAID] == pytest.approx(.03)


# ---- moat, free cash flow, debt ------------------------------------------------- #
def test_return_held_is_the_lowest_yearly_return_on_assets_without_cash():
    #  Year 2: 10 / (300 - 100) = 5%, below year 1's 10 / 100.  Shares do not matter here.
    r = _m(_co(years=3, opi=10, assets=[100, 300, 100], cash=[0, 100, 0], shares=[10, 5, 20]))
    assert r[nf3.RETURN_HELD] == pytest.approx(.05)
    assert _m(_co(cash=np.nan))[nf3.RETURN_HELD] == pytest.approx(10 / 200)    # blank cash is 0
    #  A year whose cash is all of its assets has no return; under three usable years, no measure.
    gone = lambda k: _m(_co(assets=[50] * k + [200] * (5 - k), cash=[50] * k + [0] * (5 - k)))[nf3.RETURN_HELD]
    assert gone(2) == pytest.approx(.05) and np.isnan(gone(3))


def test_margin_kept_is_the_lowest_margin_against_the_usual_one():
    kept = lambda **k: _m(_co(**k))[nf3.MARGIN_KEPT]
    assert kept(opi=[10, 12, 6, 10, 10]) == pytest.approx(.6)
    assert kept(opi=[10, -5, 10, 10, 10]) == pytest.approx(-.5)
    assert kept(opi=[-1, -1, -1, 10, 10]) == -np.inf and kept(opi=0.0) == -np.inf   # usual <= 0: worst
    #  No revenue, no margin: the year is skipped, and three usable years are needed.
    assert kept(opi=[10, -99, 5, 10, 10], rev=[100, 0, 100, 100, 100]) == pytest.approx(.5)
    assert np.isnan(kept(rev=[100, 0, -5, 0, 100]))
    #  A yearly loss of many times revenue counts as 200% of it.
    assert kept(opi=[10, -9999, 10, 10, 10]) == pytest.approx(-20)
    #  Margin and return use the figures as reported: a changed share count moves neither.
    issued = dict(shares=[10, 10, 10, 20, 20])
    assert kept(**issued) == pytest.approx(1)
    assert _m(_co(**issued))[nf3.RETURN_HELD] == _m(_co())[nf3.RETURN_HELD]


def test_free_cash_flow_yield_is_the_median_year_at_todays_share_count():
    assert _m(_co(fcf=[1, 50, 8, 9, -7]))[nf3.FCF_YIELD] == pytest.approx(.008)
    #  8 a year on twice the shares, for the three oldest years -> 4.
    assert _m(_co(fcf=8, shares=[10, 10, 20, 20, 20]))[nf3.FCF_YIELD] == pytest.approx(.004)
    assert _m(_co(cap=100, debt=50, minority=350))[nf3.FCF_YIELD] == pytest.approx(8 / 500)
    assert _m(_co(cash=2000))[nf3.FCF_YIELD] == np.inf
    assert _m(_co(cash=2000, fcf=-1))[nf3.FCF_YIELD] == -np.inf == _m(_co(cash=2000, fcf=0))[nf3.FCF_YIELD]
    blank = _co()
    blank.loc[[0, 4, 8], 'freeCashFlow'] = np.nan          # three years with a blank quarter
    assert np.isnan(_m(blank)[nf3.FCF_YIELD]) and not np.isnan(_m(blank)[nf3.BAD_YIELD])


def test_debt_left_after_a_bad_year():
    left = lambda **k: _m(_co(**k))[nf3.DEBT_LEFT]
    #  100 debt - 30 cash - (worst year 6 - interest 4) = 68, on 200 of assets.
    assert left(debt=100, cash=30, opi=[10, 6, 10, 10, 10], interest=-4) == pytest.approx(68 / 200)
    assert left(debt=5, cash=30) == pytest.approx(-35 / 200)
    assert left(debt=5, cash=30, assets=[200, 1, 1, 1, 999]) == pytest.approx(-35 / 200)   # newest assets
    assert left(debt=0, opi=[10, -50, 10, 10, 10]) == pytest.approx(50 / 200)
    #  The worst year is at today's share count: 10 on 20 shares -> 5.
    assert left(debt=100, years=3, shares=[10, 10, 20]) == pytest.approx(95 / 200)
    #  Interest: a zero is taken as given, a blank period makes the measure missing.
    df = _co(debt=100)
    df.loc[1, 'interestExpense'] = np.nan
    assert np.isnan(_m(df)[nf3.DEBT_LEFT]) and not np.isnan(_m(df)[nf3.BAD_YIELD])
    assert np.isnan(left(assets=0)) and np.isnan(left(years=2))


# ---- the reference set and the score ------------------------------------------- #
def test_the_reference_is_the_first_800_by_stage1_plus_every_listed_name():
    st = pd.DataFrame({'source': ['S%04d' % i for i in range(1000)], 'score': np.arange(1000.0)})
    ref = nf3.reference_sources(st, ['S0999', 'S0001'])
    assert len(ref) == 801 and ref[0] == 'S0999' and ref[799] == 'S0200' and ref[800] == 'S0001'


def _ref(rows):
    df = pd.DataFrame(rows, columns=['s', nf3.BAD_YIELD, nf3.PAID]).set_index('s')
    return df.assign(**{nf3.BAD_YEAR: '2024-12', nf3.BAD_PROFIT: 12e6, nf3.BAD_PROFIT_ADJ: 12e6,
                        nf3.CASH_NOTE: '', nf3.PAID_STATUS: '', nf3.MINORITY_SHARE: 0.0,
                        nf3.RETURN_HELD: .1, nf3.MARGIN_KEPT: .8, nf3.FCF_YIELD: .05, nf3.DEBT_LEFT: .2,
                        nf3.DATA_WARNING: ''})


def test_the_score_by_hand_is_the_average_of_THREE_places():
    ref = _ref([('A', .10, .05), ('B', .02, .09), ('C', .01, .01), ('u', .05, .02), ('v', .20, .03)])
    ref[nf3.RETURN_HELD] = [.1, .3, .2, .4, .0]
    ref[nf3.MARGIN_KEPT] = [.9, .8, .1, .2, .3]
    ref[nf3.FCF_YIELD] = [.01, .02, .09, .03, .04]
    ref[nf3.DEBT_LEFT] = [-.5, .9, .1, .2, .3]
    out = nf3.score(ref, {'A': 1.0, 'B': 3.0, 'C': 3.0})
    assert out[nf3.STAGE1_PCT].tolist() == pytest.approx([1/3, 2.5/3, 2.5/3])     # average ties
    #  no better on BOTH, itself included: A {A,C,u}=.6; B {B,C}=.4; C {C}=.2
    assert out[nf3.JOINT_PCT].tolist() == pytest.approx([1, 2/3, 1/3])
    #  Moat, on return and margin: A {A,v}, B {B,C,v}, C {C}, u {C,u}, v {v}
    #    -> list places B 1, A 2/3, C 1/3; ranks A 3.5, B 5, C 1.5, u 3.5, v 1.5.
    assert out[nf3.MOAT_PCT].tolist() == pytest.approx([2/3, 1, 1/3])
    #  + free cash flow: A {A}, B {A,B}, C {C,v} -> A 1/3, B and C tie 2.5/3.
    #  + debt (lower is better): A {A}, B {B}, C {C,v} -> C 1, A and B tie 1/2.
    #  + earnings: A, B and C only themselves -> all tie 2/3.
    #  Sums: A 2/3+1/3+1/2+2/3 = 2.17, B 1+2.5/3+1/2+2/3 = 3, C 1/3+2.5/3+1+2/3 = 2.83.
    assert out[nf3.PRIORITY_PCT].tolist() == pytest.approx([1/3, 1, 2/3])
    assert out[nf3.SCORE].tolist() == pytest.approx([5/9, (2.5/3+2/3+1)/3, (2.5/3+1/3+2/3)/3])


def test_moat_needs_BOTH_a_high_return_and_a_margin_that_held():
    ref = _ref([(s, .1, .05) for s in 'ABCuv'])
    ref[nf3.RETURN_HELD] = [.5, .2, .1, .3, .4]        # A: best return, worst margin
    ref[nf3.MARGIN_KEPT] = [.1, .3, .2, .4, .5]        # B: middling on both
    #  Adding the two ranks would put A (5 + 1) above B (2 + 3).
    out = nf3.score(ref, {'A': 1.0, 'B': 1.0, 'C': 1.0})
    assert out[nf3.MOAT_PCT].tolist() == pytest.approx([.5, 1, .5])


@pytest.mark.parametrize('col', [nf3.RETURN_HELD, nf3.MARGIN_KEPT, nf3.FCF_YIELD, nf3.DEBT_LEFT])
def test_each_new_measure_moves_the_priority_place_the_right_way_and_may_be_missing(col):
    ref = _ref([(s, .1, .1) for s in 'ABCu'])
    good, bad = (-1.0, 1.0) if col == nf3.DEBT_LEFT else (1.0, -1.0)
    ref[col] = [good, np.nan, bad, 0.0]
    out = nf3.score(ref, dict.fromkeys('ABC', 1.0))
    assert out[nf3.PRIORITY_PCT].tolist() == pytest.approx([1, 2/3, 1/3])
    assert out[nf3.MISSING].tolist() == ['', nf3.WORDS[col], '']


def test_moat_counts_most_and_earnings_least():
    def first(good_for_a, good_for_b):
        ref = _ref([(s, .1, .1) for s in 'ABxyz'])
        for t, cols in (('A', good_for_a), ('B', good_for_b)):
            for c in cols:
                ref.loc[t, c] = -9.0 if c == nf3.DEBT_LEFT else 9.0
            for c in {*good_for_a, *good_for_b} - {*cols}:
                ref.loc[t, c] = 9.0 if c == nf3.DEBT_LEFT else -9.0
        p = nf3.score(ref, {'A': 1.0, 'B': 1.0})[nf3.PRIORITY_PCT]
        return p['A'] > p['B']
    moat = [nf3.RETURN_HELD, nf3.MARGIN_KEPT]
    assert first(moat, [nf3.FCF_YIELD]) and first(moat, [nf3.DEBT_LEFT]) and first(moat, [nf3.BAD_YIELD])
    assert first([nf3.FCF_YIELD], [nf3.DEBT_LEFT]) and first([nf3.DEBT_LEFT], [nf3.BAD_YIELD])


def test_the_joint_term_counts_companies_outside_the_list():
    """Within the list P and Q are symmetric; the outsider makes Q's pair the rarer one."""
    base = [('P', .1, .02), ('Q', .05, .03)]
    out = nf3.score(_ref(base + [('u', .2, .5)]), {'P': 1.0, 'Q': 1.0})
    assert out.at['P', nf3.JOINT_PCT] == out.at['Q', nf3.JOINT_PCT]
    out = nf3.score(_ref(base + [('u', .04, .025)]), {'P': 1.0, 'Q': 1.0})
    assert out.at['Q', nf3.JOINT_PCT] > out.at['P', nf3.JOINT_PCT]


def test_a_missing_measure_takes_the_middle_rank_and_is_named():
    ref = _ref([('A', .10, .05), ('B', np.nan, .05), ('C', .02, .05), ('u', .05, .05)])
    out = nf3.score(ref, {'A': 1.0, 'B': 1.0, 'C': 1.0})
    assert out[nf3.JOINT_PCT].tolist() == pytest.approx([1, 2/3, 1/3])
    assert out[nf3.MISSING].tolist() == ['', 'worst-year yield', '']


def test_broken_inputs_raise():
    with pytest.raises(nf3.NewFilter3Error, match='no column totalDebt'):
        nf3.measures(_co().drop(columns='totalDebt'), ['X'])
    st = pd.DataFrame({'source': ['X'], 'score': [1.0]})
    with pytest.raises(nf3.NewFilter3Error, match='no company .* worst-year yield'):
        nf3.reference(st, ['X'], _co(years=2))
    with pytest.raises(nf3.NewFilter3Error, match='not in the reference set: Z'):
        nf3.score(_ref([('A', .1, .1)]), {'Z': 1.0})


def _set(n=100, **kw):
    """`n` companies and their stage-1 pool."""
    names = ['S%03d' % i for i in range(n)]
    return (pd.DataFrame({'source': names, 'score': np.arange(float(n))}), names,
            pd.concat([_co(s, div=5, **kw) for s in names], ignore_index=True))


@pytest.mark.parametrize('col', [c for c in nf3.CELLS if c not in nf3.OPTIONAL])
def test_a_needed_column_blank_for_a_fifth_of_the_set_in_the_last_year_falls_back(col):
    st, names, cdx = _set(10)
    for bad in (cdx.drop(columns=col),
                cdx.assign(**{col: cdx[col].mask(cdx['date'] > '2025-07-01')})):
        ref, why = lo.build_reference(st, names, bad)
        assert ref is None and 'NewFilter3Error' in why
        assert (col if col not in bad else nf3.CELL_WORDS[col]) in why
    #  Two of ten is the limit; one of ten, or only older years, is a warning.
    recent = cdx['date'] > '2025-07-01'
    blank = lambda k, rows: lo.build_reference(st, names, cdx.assign(**{col: cdx[col].mask(
        cdx['source'].isin(names[:k]) & rows)}))
    ref, why = blank(2, recent)
    assert ref is None and '%s (20%%)' % nf3.CELL_WORDS[col] in why
    for ref, why in (blank(1, recent), blank(2, ~recent)):
        assert why == '' and '%s missing for' % nf3.CELL_WORDS[col] in ref[nf3.DATA_WARNING].iloc[0]


def test_one_blank_period_loses_the_last_year_of_a_yearly_sum_and_counts_as_blank():
    st, names, cdx = _set(20)
    newest = cdx['date'] == cdx['date'].max()
    blank = lambda col, k: lo.build_reference(st, names, cdx.assign(**{col: cdx[col].mask(
        cdx['source'].isin(names[:k]) & newest)}))
    for col in ('operatingIncome', 'revenue', 'freeCashFlow', 'interestExpense'):
        ref, why = blank(col, 4)
        assert ref is None and '%s (20%%)' % nf3.CELL_WORDS[col] in why
        ref, why = blank(col, 3)                                       # 15%: a warning, no fallback
        assert why == '' and ('%s missing for 15%% of companies in the last year' % nf3.CELL_WORDS[col]
                              in ref[nf3.DATA_WARNING].iloc[0])
    #  The other columns use the newest value of the year, so one blank period loses nothing.
    ref, why = blank('totalDebt', 20)
    assert why == '' and ref[nf3.DEBT_LEFT].notna().all()


def test_minority_interest_missing_everywhere_is_a_warning_and_counts_as_zero():
    st, names, cdx = _set(5)
    want = nf3.reference(st, names, cdx)
    assert (want[nf3.DATA_WARNING] == '').all()
    for bad in (cdx.drop(columns='minorityInterest'), cdx.assign(minorityInterest=np.nan)):
        got = nf3.reference(st, names, bad)
        assert (got[nf3.DATA_WARNING] == 'minority interest missing for 100% of companies in the last '
                                         'year and in 100% of five-year figures').all()
        pd.testing.assert_series_equal(got[nf3.BAD_YIELD], want[nf3.BAD_YIELD])


def test_the_blank_warning_starts_at_two_percent_of_companies_or_of_five_year_figures():
    st, names, cdx = _set()
    blank = lambda k, rows: nf3.reference(st, names, cdx.assign(totalDebt=cdx['totalDebt'].mask(
        cdx['source'].isin(names[:k]) & rows)))[nf3.DATA_WARNING].iloc[0]
    recent = cdx['date'] > '2025-07-01'
    assert blank(1, recent) == ''
    assert blank(2, recent) == 'debt missing for 2% of companies in the last year and in 0% of five-year figures'
    assert blank(2, ~recent) == '' and 'in 2% of five-year' in blank(3, ~recent)
    #  A company with no rows at all has no value either.
    st2 = pd.DataFrame({'source': names + ['NOPE'] * 1, 'score': 1.0})
    assert nf3.reference(st2, names, cdx)[nf3.DATA_WARNING].iloc[0] == ''


def test_a_company_that_reports_no_payout_at_all_is_marked_and_scores_as_zero():
    df = _co(div=5)
    df.loc[:3, nf3.PAYOUT] = np.nan
    r = _m(df)
    assert r[nf3.PAID_STATUS] == nf3.NOT_REPORTED and r[nf3.PAID] == 0
    df.loc[2, 'commonStockIssued'] = 0.0                  # one reported zero is a report
    assert _m(df)[nf3.PAID_STATUS] == '' and _m(df)[nf3.PAID] == 0


def test_the_worst_year_without_a_period_end_is_named_by_its_quarters_last_month():
    #  `date` is the start of the calendar quarter the period ended in, half-yearly filers too.
    for rpy in (4, 2):
        assert _m(_co(rpy=rpy, opi=[1, 2, 3, 4, 5]))[nf3.BAD_YEAR] == '2026-09'


# ---- through the real scorer --------------------------------------------------- #
#  Reference figures giving D the best page and A the worst; stage-1 and AggScore say otherwise.
GOOD = dict(A=0, B=3, C=1, D=7, E=6, F=2, G=2, H=5)


def _reference(good=GOOD):
    return _ref([(s, g / 50, g / 100) for s, g in good.items()])


def _rank(monkeypatch, ref='default', pool='general', **kw):
    monkeypatch.setattr(lo, 'GENERAL_ORDER', lo.NEW_FILTER3)
    tlo._plant(monkeypatch)
    out = io.StringIO()
    if isinstance(ref, str):
        ref = (_reference(), '')
    with contextlib.redirect_stdout(out):
        rd = pbr.postBoScoreRanking(pd.DataFrame({'source': NAMES}), kw.pop('bstop', tlo._bstop()),
                                    kw.pop('cdx', tlo._cdx()), 'X', '', names={}, pool_label=pool,
                                    as_of='2026-12-15', order_reference=ref, **kw)
    return rd, out.getvalue()


def _want(names=NAMES):
    s = nf3.score(_reference(), {n: tlo.STAGE1[n] for n in names})[nf3.SCORE].round(9)
    return sorted(names, key=lambda n: (-s[n], -round(tlo.STAGE1[n], 9), n))


def test_the_real_scorer_publishes_in_new_filter3_order(monkeypatch):
    rd, log = _rank(monkeypatch)
    got = rd['postRank']
    assert list(got['source']) == _want() and list(got['source'])[0] == 'D'
    assert _want() not in (list('ACBDEGFH'), list('HGFEDCBA')), 'the fixture must tell orders apart'
    assert lo.order_of(got) == lo.NEW_FILTER3 and got[nf3.SCORE].is_monotonic_decreasing
    assert rd['list_order']['rule'] == lo.NEW_ORDER_BASIS and lo.NEW_ORDER_BASIS in log
    #  Everything filter 3 computed is untouched, and so is its own frame.
    old, _ = tlo._rank(monkeypatch, False)
    tlo._same(old['psmdf_normalized'], rd['psmdf_normalized'])
    a = old['postRank'].set_index('source').sort_index()
    b = got.drop(columns=[c for c in lo.ADDED_COLUMNS if c in got]).set_index('source').sort_index()
    tlo._same(a, b)


def test_a_score_tie_goes_to_the_stage1_score_then_the_ticker():
    df = pd.DataFrame({'source': ['Z', 'Y', 'X'], 'AggScore': [9.0, 1.0, 5.0]})
    #  Z leads on stage-1 and X on the joint part by as much: all three tie on the total.
    ref = _ref([('Z', .1, .1), ('Y', .1, .2), ('X', .1, .3)])
    out = lo.order_by_new_filter3(df, {'Z': 3.0, 'Y': 2.0, 'X': 1.0}, ref)
    assert out[nf3.SCORE].round(9).nunique() == 1 and list(out['source']) == ['Z', 'Y', 'X']
    same = _ref([(s, .1, .1) for s in 'ZYX'])
    assert list(lo.order_by_new_filter3(df, dict.fromkeys('ZYX', 1.0), same)['source']) == list('XYZ')


def test_float_noise_decides_neither_the_stage1_place_nor_the_order():
    a, b = 0.1 + 0.2, 0.3
    assert a > b
    ref = _ref([(s, .1, .1) for s in 'NB'])
    out = nf3.score(ref, {'N': a, 'B': b})
    assert out.at['N', nf3.STAGE1_PCT] == out.at['B', nf3.STAGE1_PCT]
    df = pd.DataFrame({'source': ['N', 'B'], nf3.SCORE: [a, b], lo.STAGE1_COLUMN: [1.0, 2.0]})
    keys = [(nf3.SCORE, lo.SCORE_DECIMALS), (lo.STAGE1_COLUMN, lo.SCORE_DECIMALS)]
    assert list(lo._sorted(df, keys)['source']) == ['B', 'N']
    assert '_sorted(out, [(nf3.SCORE, SCORE_DECIMALS)' in inspect.getsource(lo.order_by_new_filter3)


def test_side_lists_are_identical_under_every_setting(monkeypatch):
    old, _ = tlo._rank(monkeypatch, False, pool='REIT')
    new, _ = _rank(monkeypatch, pool='REIT')
    tlo._same(old['postRank'], new['postRank'])
    assert set(old) == set(new)


def test_the_issuer_takes_its_best_new_filter3_place(monkeypatch):
    rd, _ = _rank(monkeypatch, cdx=tlo._cdx(clones=('D', 'A')))
    surv = rd['issuer_dupes_dropped'][0][1]
    assert surv in 'AD' and list(rd['postRank']['source']) == [surv] + [s for s in _want() if s not in 'AD']


# ---- a failure falls back, loudly; a missing stage-1 score still stops the run -------- #
@pytest.mark.parametrize('ref, why', [(None, 'was not supplied'),
                                      ((None, 'KeyError: planted'), 'KeyError: planted'),
                                      ((_reference({'A': 1}), ''), 'not in the reference set')])
def test_a_failure_falls_back_to_stage1_order_and_says_so_everywhere(monkeypatch, ref, why):
    rd, log = _rank(monkeypatch, ref)
    pr = rd['postRank']
    assert list(pr['source']) == list('ACBDEGFH') and lo.order_of(pr) == lo.FILTER1
    assert why in lo.fallback_reason(pr) and why in lo.basis_text(pr) and 'FALLBACK' in lo.basis_text(pr)
    assert why in rd['list_order']['new_filter3_failed']
    assert '!' * 78 in log and 'COULD NOT BE COMPUTED' in log and why in log
    gp, b = tlo._deck(pr)
    card = gp.list_order_banner(pr)
    assert 'FALLBACK' in card and why in card and 'stage-1 score</strong> order' in card
    assert 'sets the order' in b._stage1_score_html(b.get_rank_row('A')) and b._new_filter3_html(b.get_rank_row('A')) == ''


def test_build_reference_returns_the_reason_instead_of_raising():
    ref, why = lo.build_reference(pd.DataFrame({'source': ['X'], 'score': [1.0]}), ['X'],
                                  _co().drop(columns='marketCap'))
    assert ref is None and 'NewFilter3Error' in why and 'marketCap' in why
    ref, why = lo.build_reference(pd.DataFrame({'source': ['X'], 'score': [1.0]}), ['X'], _co())
    assert list(ref.index) == ['X'] and why == ''


def test_a_missing_stage1_score_STOPS_the_run_it_never_falls_back(monkeypatch):
    top = tlo._bstop()
    top.loc[3, 'score'] = np.nan
    with pytest.raises(lo.ListOrderError):
        _rank(monkeypatch, bstop=top)
    with pytest.raises(lo.ListOrderError):
        lo.publish(pd.DataFrame({'source': ['A'], 'AggScore': [1.0]}), {}, lo.NEW_FILTER3, _reference())


def test_postBo_builds_the_reference_from_the_post_veto_pool_and_hands_it_over():
    import postBo as pb
    tree = ast.parse(inspect.getsource(pb.postBoWrapper))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    built = [c for c in calls if getattr(c.func, 'attr', '') == 'build_reference']
    assert len(built) == 1 and [ast.unparse(a) for a in built[0].args] == [
        'general_scores', "list(BoS_dftop100['source'])", 'cdx_df']
    ranks = [c for c in calls if getattr(c.func, 'attr', '') == 'postBoScoreRanking']
    given = [{k.arg: ast.unparse(k.value) for k in c.keywords} for c in ranks]
    assert [g.get('order_reference') for g in given if g['pool_label'] == "'general'"] == ['_order_reference']
    assert not any('order_reference' in g for g in given if g['pool_label'] != "'general'")


# ---- what a reader sees -------------------------------------------------------- #
def _published():
    df = pd.DataFrame({'source': ['A', 'B', 'C'], 'AggScore': [-.5, .7, .1], 'adhocPenalty': [-.02, 0.0, 0.0],
                       pbr.ROR_COLUMN: [2.0, 1.0, 3.0]})
    ref = _ref([('A', .089, .074), ('B', -np.inf, -.02), ('C', np.nan, .01)])
    ref.loc['A', [nf3.BAD_PROFIT_ADJ, nf3.CASH_NOTE]] = [15e6, "more than last year's net income"]
    return lo.order_by_new_filter3(df, {'A': 9.0, 'B': 8.0, 'C': 7.0}, ref)


def test_the_page_shows_the_score_its_parts_and_the_raw_figures_in_words():
    gp, b = tlo._deck(_published())
    card = gp.list_order_banner(b.data['postrank_df'])
    assert 'new filter 3' in card and '1 name(s) lack data' in card and ': C. ' in card
    a, bad, none = (b._new_filter3_html(b.get_rank_row(t), 'KRW') for t in 'ABC')
    for text in ('1.000', 'sets the order', 'Place on stage-1 score:</strong> 1.00', 'raw 9.000',
                 'Place on worst year and cash to owners:</strong> 1.00', '7.4% of market value', '8.9%',
                 "to 2024-12, operating profit 12.00M KRW (15.00M KRW at today's share count)",
                 'more than last year&#x27;s net income; information only, no effect on the score'):
        assert text in a, text
    assert '$' not in a and 'information only' not in bad
    assert 'more shares sold than cash returned' in bad and 'ranked worst' in bad
    assert 'inf%' not in bad and 'share count)' not in bad.replace('share count"', '')
    assert none.count('no data, middle rank used') == 2 and 'nan' not in none
    assert 'other shareholders' not in a and 'do not move any general name' in card
    assert 'WARNING' not in card
    shown = lambda **k: b._new_filter3_html({**b.get_rank_row('A'), **k}, 'KRW')
    assert 'not reported (counted as 0 in the score)' in shown(
        **{nf3.PAID: 0.0, nf3.PAID_STATUS: nf3.NOT_REPORTED})
    assert 'other shareholders' not in shown(**{nf3.MINORITY_SHARE: 0.10})
    assert ('can include cash paid to other shareholders of subsidiaries: minority interest is 52% '
            'of market cap"') in shown(**{nf3.MINORITY_SHARE: 0.52})
    assert 'average of the three places' in a and 'average of three places' in card.replace('the plain ', '')
    assert 'moat, free cash flow, little debt left after a bad year, earnings' in card
    for text in ('Place on moat, free cash flow, debt and earnings:</strong> %.2f' % b.get_rank_row('A')[nf3.PRIORITY_PCT],
                 'Moat:</strong> place', 'lowest yearly return on assets without cash: 10.0%',
                 'lowest yearly margin: 80% of its usual margin', 'Free cash flow yield:</strong> 5.0%',
                 'Debt left after a bad year:</strong> 20% of total assets'):
        assert text in a, text
    odd = shown(**{nf3.RETURN_HELD: np.nan, nf3.MARGIN_KEPT: -np.inf, nf3.FCF_YIELD: np.inf, nf3.DEBT_LEFT: -.25})
    for text in ('cash: no data, middle rank used', 'its usual margin is zero or a loss, ranked worst',
                 'more cash than its whole price; ranked best', 'none (25% of total assets to spare)'):
        assert text in odd, text
    assert 'nan' not in odd.replace('nance', '') and 'inf%' not in odd
    assert '(reporting currency)' in b._new_filter3_html(b.get_rank_row('B'))
    assert b._stage1_score_html(b.get_rank_row('A')) == ''
    assert '{nf3_html}' in inspect.getsource(gp.PresentationBuilder.section_a_identity)
    assert 'information only, does not set the order' in b.section_b_flags('A')
    assert b._new_filter3_html({'AggScore': 1.0}) == ''


def test_the_csv_columns_and_their_legend():
    import postBo as pb
    import reviewReference as rr
    pub = _published()
    assert lo.score_columns(pub) == [nf3.SCORE] + nf3.PARTS + [lo.STAGE1_COLUMN] + nf3.RAW
    raw = pd.DataFrame({'source': ['A', 'B', 'C'], 'RoA': [.1, .2, .3]})
    out = rr.raw_top_table(pub, None, {'general': raw}, with_percentiles=False)
    assert list(out['source']) == list(pub['source']) and set(nf3.COLUMNS) <= set(out.columns)
    legend = rr._stamp_basis(out).iloc[3]
    assert 'SETS the order' in legend[nf3.SCORE] and 'SETS' not in legend[lo.STAGE1_COLUMN]
    assert all(legend[c] == nf3.LEGEND[c] for c in nf3.COLUMNS)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        pb.regressMetricsOnROR({'postRank': pub.assign(m=[1.0, 2.0, 4.0])})
    assert 'nf3_' not in log.getvalue()


# ---- the backtest mirror --------------------------------------------------------- #
def _pit(monkeypatch, **kw):
    seen = {}

    def reference(stage1, listed, cdx):
        seen.update(stage1=list(stage1['source']), listed=listed)
        return _reference()
    monkeypatch.setattr(nf3, 'reference', reference)
    real = tlo.lo.GENERAL_ORDER

    class _Keep:                       # tlo._pit sets FILTER1/OLD_FILTER3; keep the new one
        def setattr(self, obj, name, *v):
            monkeypatch.setattr(obj, name, real if name == 'GENERAL_ORDER' else v[0])
    return tlo._pit(_Keep(), **kw), seen


def test_the_backtest_follows_the_setting_on_the_vetoed_path_only(monkeypatch):
    r, seen = _pit(monkeypatch, apply_stage1_veto=True)
    assert r['pool_after_norm'] == r['top20'] == _want() and r['basis'].endswith('; NEW FILTER-3 ORDER')
    assert r['aggscore_order'] == list('HGFEDCBA') and sorted(seen['listed']) == NAMES
    r, seen = _pit(monkeypatch)
    assert r['top20'] == list('HGFEDCBA') and r['basis'] == 'un-vetoed' and not seen
    r, _ = _pit(monkeypatch, apply_stage1_veto=True, general_order=lo.FILTER1)
    assert r['top20'] == list('ACBDEGFH')


def test_the_backtest_basis_says_when_it_fell_back(monkeypatch):
    r, _ = _pit(monkeypatch, apply_stage1_veto=True)
    monkeypatch.setattr(lo, 'build_reference', lambda *a: (None, 'planted'))
    monkeypatch.setattr(lo, 'GENERAL_ORDER', lo.NEW_FILTER3)
    r, _ = _pit(monkeypatch, apply_stage1_veto=True)
    assert r['basis'].endswith('STAGE-1 ORDER (FALLBACK: new filter 3 failed)')
    assert r['top20'] == list('ACBDEGFH')


# ---- tools that need the old order ------------------------------------------------- #
def test_the_weight_influence_tool_says_it_needs_the_old_filter3_order(capsys):
    import loo_weight_influence as loo
    with pytest.raises(SystemExit, match='NEEDS A RUN SAVED IN THE OLD FILTER 3'):
        loo.verify_baseline({'postRank': _published()}, None, None, None, None)
    import verify_weight_single_source as v
    assert v.main() == 0 and 'OLD FILTER 3 (AggScore) order' in capsys.readouterr().out
