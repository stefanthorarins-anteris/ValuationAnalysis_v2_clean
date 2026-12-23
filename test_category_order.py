"""category_order: the rules of DESIGN.md (reports/category-scoring-2026-12-23) and where they are used."""
import inspect
import os

import numpy as np
import pandas as pd
import pytest

import category_order as cato
import generate_presentation as gp
import list_order as lo
import new_filter3 as nf3
import postBo as pb
import price_room
import vendor_repairs as vr
from test_vendor_repairs import _panel

LABELS = list(cato.PARTS)


def _pool(label, n=30, years=11, seed=3):
    """(panel, stage-1 pool): `n` made-up companies that differ in profit, debt, price and growth."""
    rng, frames = np.random.default_rng(seed), []
    for i in range(n):
        df = _panel(2, years, source='C%02d' % i)
        k = len(df)
        wave = 1 + .3 * rng.normal(size=k)
        for f in ('operatingIncome', 'netIncome', 'freeCashFlow', 'netCashProvidedByOperatingActivities'):
            df[f] = df[f] * wave * rng.uniform(.5, 2)
        df['totalDebt'] = rng.uniform(100, 2000)
        df['totalStockholdersEquity'] = np.linspace(rng.uniform(1500, 3000), 1200, k)
        df['marketCap'] = rng.uniform(1500, 9000)
        frames.append(df)
    pool = pd.DataFrame({'source': ['C%02d' % i for i in range(n)], 'score': rng.uniform(5, 15, n).round(2)})
    return pd.concat(frames, ignore_index=True), pool


IND = {'C%02d' % i: ('Banks - Regional', 'Insurance - Life', None)[i % 3] for i in range(60)}


def _set(cdx, source, col, values):
    at = cdx.index[cdx['source'] == source][:len(values)]
    cdx.loc[at, col] = values
    return cdx


# ---- years and estimates --------------------------------------------------------- #
def test_missing_years_take_the_usual_shape_and_never_lift_a_company():
    full = [[10., 9, 8, 12, 5, 6, 7, 8, 9, 4]] * 10
    young = [20., 18, 16] + [np.nan] * 7
    loser = [-1., -2, -6] + [np.nan] * 7
    short = [1., 2] + [np.nan] * 8
    out = cato._fill(full + [young, loser, short])
    base = 18.
    np.testing.assert_allclose(out[10][3:], [min(x / 9., 1) * base for x in full[0][3:]])
    assert out[10].min() < 16 and (out[11][3:] == -6).all() and np.isnan(out[12][2:]).all()
    #  under 10 full companies: the company's own worst year
    assert (cato._fill(full[:9] + [young])[9][3:] == 16).all()


def test_a_company_that_loses_money_does_not_set_the_usual_shape_of_the_years():
    full = [[10., 9, 8, 12, 5, 6, 7, 8, 9, 4]] * 10
    losers = [[-1., -1, -1] + [5.] * 7] * 11          # more than half, so they would set the median
    young = [20., 18, 16] + [np.nan] * 7
    alone, among = cato._fill(full + [young])[-1], cato._fill(full + losers + [young])[-1]
    np.testing.assert_allclose(among, alone)


def test_one_blank_period_loses_the_year_and_a_short_history_is_not_ranked():
    cdx, pool = _pool(cato.BANK)
    _set(cdx, 'C00', 'netIncome', [np.nan])
    cdx = cdx[(cdx['source'] != 'C01') | (cdx.groupby('source').cumcount() < 5)].reset_index(drop=True)
    table, unranked = cato.ranking(cdx, pool, cato.BANK, IND)
    t = table.set_index('source')
    assert t.at['C00', cato.ESTIMATED] == 1 and t.at['C02', cato.ESTIMATED] == 0
    assert set(unranked) == {'C01'} and 'usable year' in unranked['C01']


def test_the_years_before_production_are_not_bad_years():
    gone = cato._before_production(np.array([100., 90, 5, 80, 4, 0, np.nan]))
    assert gone.tolist() == [False] * 4 + [True, True, False]      # the later stop at 5 stays in


# ---- a figure left out as impossible ------------------------------------------------ #
@pytest.mark.parametrize('label, col', [(cato.MANAGER, 'netIncome'), (cato.BANK, 'netIncome'),
                                        (cato.ES, 'operatingIncome'), (cato.MINING, 'operatingIncome'),
                                        (cato.REIT, 'netCashProvidedByOperatingActivities')])
def test_a_blank_newest_figure_neither_lifts_nor_removes_a_company_and_is_named(label, col):
    cdx, pool = _pool(label)
    cdx[vr.COLUMN] = ''
    before = cato.ranking(cdx, pool, label, IND)[0].set_index('source')
    s = before.index[len(before) // 2]
    _set(cdx, s, col, [np.nan])
    _set(cdx, s, vr.COLUMN, ['%s:%s:left out' % (col, vr.IMPOSSIBLE)])
    table, unranked = cato.ranking(cdx, pool, label, IND)
    t = table.set_index('source')
    assert not unranked and t.at[s, cato.ESTIMATED] >= 1
    assert t.at[s, cato.WORST] <= before.at[s, cato.WORST] + 1e-12 or before.at[s, cato.WORST_END].startswith('2026')
    assert t.at[s, cato.PLACE] > 3
    assert 'left out' in cato.in_words(t.loc[s])['Note']


def test_a_mine_whose_last_year_is_lost_gets_the_middle_cycle_mark():
    cdx, pool = _pool(cato.MINING)
    _set(cdx, 'C05', 'operatingIncome', [np.nan])
    t = cato.ranking(cdx, pool, cato.MINING)[0].set_index('source')
    assert t.at['C05', cato.CYCLE] == t[cato.CYCLE].drop('C05').median()
    assert 'cycle mark' in t.at['C05', cato.MISSING]


def test_no_price_is_not_ranked():
    cdx, pool = _pool(cato.VEHICLE)
    _set(cdx, 'C03', 'marketCap', [np.nan])
    assert 'market cap' in cato.ranking(cdx, pool, cato.VEHICLE)[1]['C03']


def test_a_column_blank_for_many_falls_back_loudly_and_today_s_order_is_kept(capsys):
    cdx, pool = _pool(cato.REIT)
    for i in range(6):                                # 20%: exactly 0 counts as blank for this list
        _set(cdx, 'C%02d' % i, 'netCashProvidedByOperatingActivities', [0.])
    head, order = cato.choose(cdx, pool, cato.REIT)
    assert 'operating cash flow' in order['failed'] and 'COULD NOT BE WORKED OUT' in capsys.readouterr().out
    pd.testing.assert_frame_equal(head, pool.head(25))
    out = cato.publish(pd.DataFrame({'source': ['b', 'a'], 'AggScore': [2., 1.]}), order)
    assert list(out['source']) == ['b', 'a'] and 'FALLBACK' in cato.basis_text(out)
    assert 'FALLBACK' in gp.category_order_banner(out)


# ---- the measures --------------------------------------------------------------------- #
def test_energy_is_new_filter_3_with_more_years():
    """On five-year histories the raw figures are `nf3`'s own, but for the estimated years."""
    cdx, pool = _pool(cato.ES, years=10)
    p, _u, _w = cato.prepare(cdx, list(pool['source']), cato.ES)
    five = cdx[cdx.groupby('source').cumcount() < 10]
    want = nf3.measures(five, list(pool['source']))
    for s, c in p.items():
        c = {**c, 'series': {k: r[:5] for k, r in c['series'].items()}}
        got = cato.measure(c)
        for a, b in ((cato.WORST, nf3.BAD_YIELD), (cato.PAID, nf3.PAID), (cato.RETURN, nf3.RETURN_HELD),
                     (cato.KEPT, nf3.MARGIN_KEPT), (cato.CASH, nf3.FCF_YIELD), (cato.DEBT, nf3.DEBT_LEFT)):
            assert got[a] == pytest.approx(want.at[s, b]), a


def test_bank_capital_is_placed_within_its_own_kind():
    kinds = pd.Series(['bank', 'bank', 'insurer', 'insurer'], index=list('abcd'))
    assert [cato._kind(x) for x in ('Banks - Regional', 'Insurance - Life', 'Insurance Brokers', None)] == [
        'bank', 'insurer', 'other', 'other']
    m = pd.DataFrame({c: [.1, .1, .1, .1] for c in (cato.WORST, cato.PAID, cato.RETURN, cato.KEPT,
                                                    cato.TANGIBLE, cato.EARNINGS)}, index=list('abcd'))
    m[cato.CAPITAL] = [.05, .10, .30, .40]
    out = cato.rank(m, dict.fromkeys('abcd', 1.), cato.BANK, kinds)
    assert set(out.index[:2]) == {'b', 'd'}


def test_a_split_is_no_share_issue_and_a_real_one_is():
    row = lambda now, old, eq_now, eq_old: cato.measure({**cato._vehicle(
        {'label': cato.VEHICLE, 'cap': 100., 'debt': 0., 'cash': 0., 'assets': 10.},
        {cato._EQ: np.linspace(eq_now, eq_old, 7), cato._SH: np.array([now] * 6 + [old]),
         'dividendsPaid': np.zeros(7)}, 2)})
    assert row(1000., 100., 105., 100.)[cato.ISSUED] == 0
    assert row(1000., 100., 105., 100.)[cato.GROWTH] == pytest.approx(.05)
    assert row(1000., 100., 900., 100.)[cato.ISSUED] == pytest.approx(9)


def test_a_reit_without_dividend_and_a_company_with_no_equity():
    assert cato._on(5., 0.) == np.inf and cato._on(-5., 0.) == -np.inf
    assert cato._ratio(np.array([1.]), np.array([-1.]), at_zero=-np.inf)[0] == -np.inf


# ---- the order -------------------------------------------------------------------------- #
@pytest.mark.parametrize('label', LABELS)
def test_score_is_the_average_of_the_parts_and_the_words_are_complete(label):
    cdx, pool = _pool(label)
    t, _un = cato.ranking(cdx, pool, label, IND)
    parts = [c for c, _h, _n in cato.PARTS[label]]
    np.testing.assert_allclose(t[cato.SCORE], t[parts].mean(axis=1))
    assert t[cato.SCORE].round(9).is_monotonic_decreasing and ((t[parts] >= 0) & (t[parts] <= 1)).all().all()
    words = cato.in_words(t.iloc[0])
    assert 'nan' not in ' '.join(words.values()).replace('financial', '') and set(cato.part_words(label)) == set(parts)
    assert cato.UNTESTED in cato.basis_text(t)
    assert cato.UNTESTED in gp.category_order_html(t.iloc[0]) and cato.UNTESTED in gp.category_order_banner(t)


def test_the_switch_off_gives_the_first_25_and_no_order(monkeypatch):
    cdx, pool = _pool(cato.REIT)
    monkeypatch.setattr(cato, 'CATEGORY_ORDER', cato.AGGSCORE)
    head, order = cato.choose(cdx, pool, cato.REIT)
    assert order is None
    pd.testing.assert_frame_equal(head, pool.head(25))
    monkeypatch.setattr(cato, 'CATEGORY_ORDER', 'typo')
    with pytest.raises(cato.CategoryOrderError):
        cato.choose(cdx, pool, cato.REIT)


def test_the_whole_pool_is_ranked_not_the_first_25_of_stage_1():
    cdx, pool = _pool(cato.BANK, n=40)
    head, order = cato.choose(cdx, pool, cato.BANK, IND)
    assert len(order['table']) == 40 and len(head) == 25
    assert set(head['source']) == set(order['table']['source'][:25]) != set(pool['source'][:25])
    out = cato.publish(head.assign(AggScore=1.), order)
    assert list(out['source']) == list(order['table']['source'][:25])


def test_the_general_list_never_sees_it():
    assert 'general' not in cato.PARTS and lo.order_for('general') == lo.NEW_FILTER3
    assert not [c for c in nf3.COLUMNS if c.startswith('cat_')]
    head, order = cato.choose(None, pd.DataFrame({'source': ['a'], 'score': [1.]}), 'general')
    assert order is None and list(head['source']) == ['a']


# ---- where it is used ---------------------------------------------------------------------- #
def test_the_csv_has_every_company_and_why_some_are_not_ranked(tmp_path):
    cdx, pool = _pool(cato.VEHICLE)
    _set(cdx, 'C03', 'marketCap', [np.nan])
    _head, order = cato.choose(cdx, pool, cato.VEHICLE)
    got = pd.read_csv(cato.write_csv({cato.VEHICLE: order, cato.REIT: None}, '2026-12-23', str(tmp_path)))
    assert len(got) == 30 and got['published'].sum() == 25
    assert 'market cap' in got.set_index('source').at['C03', 'not_ranked_because']
    assert cato.write_csv({cato.REIT: None}, '2026-12-23', str(tmp_path)) is None


def test_price_room_ranks_the_pool_again_at_the_higher_price():
    label = cato.BANK
    cdx, pool = _pool(label)
    head, order = cato.choose(cdx, pool, label, IND)
    rows = cato.publish(head.assign(AggScore=1.), order)

    class Panel:
        def stage1(self, s, pct):
            return float(pool.set_index('source').at[s, 'score'])
    res = {'BoScore_df': pool, 'carve_full_membership': {label: list(pool['source'])}, 'cdx_df': cdx}
    sd = {'postRank': rows, 'postRank_predupe': rows, 'category_order': order}
    one = price_room._CategoryList(label, res, sd, Panel(), list(rows['source']))
    s = rows['source'][0]
    assert one.list_place(s, 0) == 1 and one.on_list(s, 0)
    dear = cdx.copy()
    dear.loc[dear['source'] == s, 'marketCap'] *= 3
    want = list(cato.ranking(dear, pool, label, IND)[0]['source'])
    assert one.order(s, 200) == want and one.list_place(s, 200) == (
        want.index(s) + 1 if want.index(s) < 25 else None)


def test_postBo_and_the_evidence_lists_know_it():
    here = os.path.dirname(os.path.abspath(__file__))
    import conftest
    assert 'CategoryRanking_*.csv' in conftest._EVIDENCE_GLOBS
    assert "'CategoryRanking_*.csv'" in open(os.path.join(here, 'Sbocker.py'), encoding='utf-8').read()
    src = inspect.getsource(pb)
    assert 'cato.choose(cdx_df, cohort_scores, label, _industry)' in src and 'category_order=_cat)' in src
