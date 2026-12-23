"""The order of the category lists against figures worked out BY HAND from DESIGN.md
(reports/category-scoring-2026-12-23), and the places where a run, the price room and the deck use it.
Every number below is a literal: nothing here calls the module to learn what it should say."""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest

import calcScore as cs
import carveOut as co
import category_order as cato
import new_filter3 as nf3
import postBoRank as pbr
import price_room as pr
import stage1_veto as sv
import test_price_room as tpr
from test_price_room import _apart  # noqa: F401  (autouse here too: offline, in a temporary folder)

CFO = 'netCashProvidedByOperatingActivities'
FLOWS = ['operatingIncome', 'revenue', 'freeCashFlow', 'interestExpense', 'netIncome', CFO,
         'depreciationAndAmortization', 'dividendsPaid', 'commonStockRepurchased', 'commonStockIssued']
#  One made-up company, ten years of half-years.  {column: (usual figure, {year, 0 = newest: another})}
#  Last year is good (25), the fourth is bad (12), and the share count was 100 up to it and is 110 now.
WORK = (20, {0: 25, 3: 12})
BASE = {'operatingIncome': WORK, 'netIncome': WORK, CFO: WORK, 'revenue': 100, 'freeCashFlow': 15,
        'interestExpense': 4, 'depreciationAndAmortization': 5, 'dividendsPaid': -6,
        'commonStockRepurchased': -3, 'commonStockIssued': 1, 'marketCap': (200, {1: 999}),
        'totalDebt': 60, 'cashAndCashEquivalents': 20, 'minorityInterest': 10, 'totalAssets': 120,
        'totalStockholdersEquity': 40, 'goodwillAndIntangibleAssets': 5, 'totalLiabilities': 70,
        'weightedAverageShsOut': (100, {0: 110, 1: 110, 2: 110})}


def _made(source='A', years=10, **change):
    ends = [pd.Timestamp('2026-06-30') - pd.DateOffset(months=6 * i) + pd.offsets.MonthEnd(0) for i in range(2 * years)]
    df = pd.DataFrame({'source': source, 'periodEndDate': [e.strftime('%Y-%m-%d') for e in ends],
                       'date': [(e - pd.DateOffset(months=2)).strftime('%Y-%m-01') for e in ends],
                       'period': ['Q%d' % e.quarter for e in ends], 'reportingFrequency': 'semiannual',
                       'reportedCurrency': 'EUR'})
    for c, x in {**BASE, **change}.items():
        usual, other = x if isinstance(x, tuple) else (x, {})
        year = np.array([other.get(i, usual) for i in range(years)], dtype=float)
        df[c] = np.repeat(year, 2) / (2 if c in FLOWS else 1)
    return df


def _measured(label, cdx, industry=None):
    got, unranked, _w = cato.prepare(cdx, ['A'], label, industry)
    assert not unranked
    return cato.measure(got['A'])


# ---- every measure ---------------------------------------------------------------- #
#  Per share the years are 25, 20, 20, 12 x 1.1 = 13.2 and six times 22: worst 13.2, usual 22.
#  Margin and return: worst 12, usual 20.  Free cash flow: usual 15 x 1.1 = 16.5.
#  Full price = 200 + 60 debt + 10 minority - 20 cash = 250.  Paid: (6 + 3 - 1) / 200.
MOAT = {cato.RETURN: .12, cato.KEPT: .6}                  # 12 / (120 - 20); 12% margin of a usual 20%
OPERATING = {**MOAT, cato.WORST: 13.2 / 250, cato.PAID: .04, cato.CASH: 16.5 / 250,
             cato.DEBT: (60 - 20 - (13.2 - 4)) / 120}     # the worst year before its interest
CYCLICAL = {**OPERATING, cato.NORMAL: .20 * 100 / 250,    # the usual 20% on 100 of assets without cash
            cato.CYCLE: .8}                               # usual 20% / last year's 25%
BY_HAND = {
    cato.ES: OPERATING, cato.MINING: CYCLICAL, cato.MATERIALS: CYCLICAL,
    #  net income 13.2 on the market cap; 12 / (60 debt + 40 equity); cash = income + 5 depreciation
    #  - 3 spent (operating minus free cash flow, 18 - 15): usual (20 + 2) x 1.1
    cato.MANAGER: {**MOAT, cato.WORST: .066, cato.PAID: .04, cato.CASH: 24.2 / 200, cato.DEBT: (60 - 13.2) / 100},
    #  operating cash flow; the price holds the minority interest; cover of 6 in dividends
    cato.REIT: {**MOAT, cato.WORST: 13.2 / 210, cato.PAID: .04, cato.CASH: 22 / 210,
                cato.DEBT: (60 - 20 - 13.2) / 120, cato.COVER: 2.2},
    cato.BANK: {cato.RETURN: 12 / 40, cato.KEPT: .6, cato.WORST: .066, cato.PAID: .04, cato.CAPITAL: 40 / 120,
                cato.TANGIBLE: 35 / 200, cato.EARNINGS: 22 / 200},
    #  book per share 40 / 110 against 32 / 100 three years before, and 6 x 3 / 110 of dividends
    cato.VEHICLE: {cato.DISCOUNT: .2, cato.GROWTH: (40 / 110 + 18 / 110) / .32 - 1, cato.ISSUED: .1,
                   cato.DEBT: 40 / 120}}


def _panel_for(label, source='A', **change):
    if label == cato.MANAGER:
        change = {CFO: 18, **change}
    if label == cato.VEHICLE:
        change = {'totalStockholdersEquity': (32, {0: 40, 1: 40, 2: 40}), **change}
    return _made(source, **change)


@pytest.mark.parametrize('label', list(cato.PARTS))
def test_every_measure_is_the_one_worked_out_by_hand(label):
    got = _measured(label, _panel_for(label))
    assert {k: x for k, x in got.items() if not (label == cato.VEHICLE and k == cato.PAID)} == pytest.approx(BY_HAND[label])


@pytest.mark.parametrize('label', list(cato.PARTS))
def test_a_price_twice_as_high_halves_what_is_set_against_the_market_cap(label):
    got = cato.measure(cato.prepare(_panel_for(label), ['A'], label)[0]['A'], 2.0)
    full, want = {cato.REIT: (210, 410)}.get(label, (250, 450)), dict(BY_HAND[label])
    by_cap = [cato.PAID] + {cato.MANAGER: [cato.WORST, cato.CASH], cato.BANK: [cato.WORST, cato.TANGIBLE, cato.EARNINGS],
                            cato.VEHICLE: [cato.DISCOUNT]}.get(label, [])
    by_full = [] if len(by_cap) > 1 else [cato.WORST, cato.CASH, cato.NORMAL]
    for k in want:
        want[k] *= .5 if k in by_cap else full[0] / full[1] if k in by_full else 1
    assert {k: got[k] for k in want} == pytest.approx(want)


@pytest.mark.parametrize('label', [cato.MINING, cato.MATERIALS])
def test_the_losses_before_a_mine_produced_do_not_count_in_either_list(label):
    young = {6: -50, 7: -50, 8: -50, 9: -50}
    cdx = _made(operatingIncome=(20, {0: 25, 3: 12, **young}), revenue=(100, dict.fromkeys(young, 1)),
                freeCashFlow=(15, young))
    assert _measured(label, cdx)[cato.WORST] == pytest.approx(13.2 / 250)
    assert _measured(cato.ES, cdx)[cato.WORST] == pytest.approx(-55 / 250)


@pytest.mark.parametrize('label', [cato.MINING, cato.MATERIALS])
def test_a_loss_last_year_is_the_low_of_the_cycle(label):
    #  the usual return is still 20%; last year lost, so profits are not above their usual level
    m = _measured(label, _made(operatingIncome=(20, {0: -5, 3: 12})))
    assert m[cato.NORMAL] == pytest.approx(.20 * 100 / 250) and m[cato.CYCLE] == 1


# ---- the score ----------------------------------------------------------------------- #
#  Four companies, 4 = best on the measure.  DEBT and ISSUED are turned over: low is good.
TABLE = {'stage1': '4321', cato.WORST: '3421', cato.PAID: '2413', cato.RETURN: '4132', cato.KEPT: '3241',
         cato.CASH: '1432', cato.DEBT: '4231', cato.NORMAL: '1234', cato.COVER: '1423', cato.TANGIBLE: '4132',
         cato.EARNINGS: '2314', cato.DISCOUNT: '3142', cato.GROWTH: '1243', cato.ISSUED: '2413'}
CYCLES, CAPITALS, KINDS = [.5, 1, .2, .8], [.1, .2, .5, .4], ['bank', 'bank', 'other', 'other']
#  Worst year and cash paid together: a beats only itself and d... -> places .75, 1, .375, .375.
#  Moat: return and margin together -> 1, .375, .75, .375 and so on, each part worked out on paper.
OWN, PRIORITY = [.75, 1, .375, .375], [.5, .75, 1, .25]
MINES = [(1 + .75 + .5 + .25 + .5) / 5, (.75 + 1 + .75 + .5 + 1) / 5, (.5 + .375 + 1 + .75 + .2) / 5,
         (.25 + .375 + .25 + 1 + .8) / 5]
SCORES = {cato.ES: [2.25 / 3, 2.5 / 3, 1.875 / 3, .875 / 3], cato.MINING: MINES, cato.MATERIALS: MINES,
          cato.MANAGER: [.625, .875, .6875, .3125], cato.REIT: [.625, .875, .6875, .3125],
          cato.BANK: [.75, .75, .6875, .3125],
          cato.VEHICLE: [1.875 / 3, 1.875 / 3, 2 / 3, 1.75 / 3]}
ORDER = {cato.ES: 'bacd', cato.MINING: 'bacd', cato.MATERIALS: 'bacd', cato.MANAGER: 'bcad', cato.REIT: 'bcad',
         cato.BANK: 'bacd', cato.VEHICLE: 'cbad'}         # b before a: the same score, a better stage 1


@pytest.mark.parametrize('label', list(cato.PARTS))
def test_the_score_and_the_order_of_four_companies_are_those_worked_out_by_hand(label):
    m = pd.DataFrame(index=list('abcd'))
    for k in BY_HAND[label]:
        if k in (cato.CYCLE, cato.CAPITAL):
            m[k] = CYCLES if k == cato.CYCLE else CAPITALS
        else:
            m[k] = [float(x) * (-1 if k in (cato.DEBT, cato.ISSUED) else 1) for x in TABLE[k]]
    stage1 = (3., 4., 2., 1.) if label in (cato.BANK, cato.VEHICLE) else (4., 3., 2., 1.)     # there it breaks ties only
    out = cato.rank(m, dict(zip('abcd', stage1)), label, pd.Series(KINDS, index=m.index))
    assert out[cato.SCORE].reindex(list('abcd')).tolist() == pytest.approx(SCORES[label])
    assert ''.join(out.index) == ORDER[label]
    if label not in (cato.BANK, cato.VEHICLE):
        assert out[cato.OWNERS].reindex(list('abcd')).tolist() == OWN
        assert out[cato.PRIORITY].reindex(list('abcd')).tolist() == PRIORITY


@pytest.mark.parametrize('label, measure', [(k, m) for k in cato.PARTS for m in BY_HAND[k]])
def test_each_measure_by_itself_puts_the_better_company_first(label, measure):
    m = pd.DataFrame({k: [.5, .5] for k in BY_HAND[label]}, index=['worse', 'z_better'])
    m[measure] = [.6, .4] if measure in (cato.DEBT, cato.ISSUED) else [.4, .6]
    out = cato.rank(m, {'worse': 5., 'z_better': 5.}, label, pd.Series('bank', index=m.index))
    assert out.index[0] == 'z_better' and out[cato.SCORE].iloc[0] > out[cato.SCORE].iloc[1]


@pytest.mark.parametrize('label', list(cato.PARTS))
def test_from_statements_to_the_order_of_four_companies(label):
    """B costs half as much as A; C is A with a bad year half as good and more debt; D is C at twice the price.
    On every list that is B, A, C, D.  For the vehicles C has less book and more new shares."""
    worse = {'totalDebt': 90, 'totalStockholdersEquity': (30, {})}
    for c in ('operatingIncome', 'netIncome', CFO):
        worse[c] = (18, {0: 25, 3: 4})
    if label == cato.VEHICLE:
        worse['totalStockholdersEquity'] = (32, {0: 34, 1: 34, 2: 34})
        worse['weightedAverageShsOut'] = (100, {0: 120, 1: 120, 2: 120})
    cdx = pd.concat([_panel_for(label, 'A'), _panel_for(label, 'B', marketCap=100), _panel_for(label, 'C', **worse),
                     _panel_for(label, 'D', **{**worse, 'marketCap': 400})], ignore_index=True)
    pool = pd.DataFrame({'source': list('ABCD'), 'score': 5.})
    table, unranked = cato.ranking(cdx, pool, label, {s: 'Banks - Regional' for s in 'ABCD'})
    assert not unranked and list(table['source']) == list('BACD')


# ---- years are counted by date, in one currency ------------------------------------------ #
def test_a_period_the_vendor_does_not_have_loses_its_own_year_and_moves_no_other():
    whole = _made()
    gone = whole.drop(index=9).reset_index(drop=True)      # the first half of the fifth year
    got = cato.prepare(gone, ['A'], cato.ES)[0]['A']
    full = cato.prepare(whole, ['A'], cato.ES)[0]['A']
    assert got['estimated'] == 1 and list(got['known']) == [True] * 4 + [False] + [True] * 5
    assert got['ends'] == full['ends']
    keep = [i for i in range(10) if i != 4]
    np.testing.assert_allclose(got['series']['base'][keep], full['series']['base'][keep])
    #  two missing years in a row: the year after them is still the seventh, not the fifth
    late = whole.drop(index=range(8, 12)).reset_index(drop=True)
    assert list(cato.prepare(late, ['A'], cato.ES)[0]['A']['known']) == [True] * 4 + [False] * 2 + [True] * 4


def test_a_vehicle_is_compared_with_the_report_of_three_years_before():
    cdx = _panel_for(cato.VEHICLE)
    assert _measured(cato.VEHICLE, cdx.drop(index=3).reset_index(drop=True))[cato.ISSUED] == pytest.approx(.1)
    cdx = cdx.drop(index=6).reset_index(drop=True)        # that report itself is missing
    assert np.isnan(_measured(cato.VEHICLE, cdx)[cato.GROWTH])


def test_two_reports_in_one_place_both_stay_when_the_next_place_is_empty():
    #  Ternium: the first quarter of 2019 has 6 May as its end date.
    cdx = _made()
    cdx.loc[5, 'periodEndDate'] = '2024-06-30'            # really 2023-12-31, one place later
    p = cato.prepare(cdx, ['A'], cato.ES)[0]['A']
    assert p['estimated'] == 0


def test_years_in_another_currency_are_missing_years_and_the_page_says_so():
    cdx = _made()
    cdx.loc[12:, 'reportedCurrency'] = 'USD'
    cdx.loc[3, 'reportedCurrency'] = None                  # a blank currency is not another one
    p = cato.prepare(cdx, ['A'], cato.ES)[0]['A']
    assert list(p['known']) == [True] * 6 + [False] * 4 and 'another currency' in p['currency']
    cdx.loc[4:, 'reportedCurrency'] = 'USD'
    other = pd.concat([cdx, _made('B')], ignore_index=True)
    _got, unranked, _w = cato.prepare(other, ['A', 'B'], cato.ES)
    assert '2 usable year(s)' in unranked['A'] and 'another currency' in unranked['A']


# ---- the fall-back text ------------------------------------------------------------------- #
def test_the_reason_for_a_fall_back_is_plain_english(capsys, monkeypatch):
    cdx, pool = _made().drop(columns='totalDebt'), pd.DataFrame({'source': ['A'], 'score': [1.]})
    why = cato.choose(cdx, pool, cato.ES)[1]['failed']
    assert 'Error' not in why and 'reference set' not in why and 'totalDebt' in why
    monkeypatch.setattr(cato, 'ranking', lambda *a: {}['planted'])
    why = cato.choose(cdx, pool, cato.ES)[1]['failed']
    assert why == 'an error in the calculation, see the log'
    assert "KeyError: 'planted'" in capsys.readouterr().out


def test_banks_are_never_ranked_without_the_vendors_industries():
    pool = pd.DataFrame({'source': ['A'], 'score': [1.]})
    with pytest.raises(cato.CategoryOrderError, match='industr'):
        cato.ranking(_made(), pool, cato.BANK)
    t, _u = cato.ranking(_made(), pool, cato.BANK, {'A': 'Insurance - Life'})
    assert t[cato.KIND].iloc[0] == 'insurer' and 'insurers' in cato.in_words(t.iloc[0])['Capital']


# ---- miners and materials ----------------------------------------------------------------- #
def test_the_basic_materials_sector_is_two_lists_and_one_when_switched_off(monkeypatch):
    industry = {'GOLD': 'Gold', 'RIO': 'Industrial Materials', 'ALU': 'Aluminum', 'LIF.TO': 'Steel', 'MILL': 'Steel',
                'CHEM': 'Chemicals - Specialty', 'WALL': 'Construction Materials', 'BAG': 'Packaging & Containers'}
    syms = list(industry) + ['BLANK']
    fund = pd.DataFrame({'eq_assets': 0.5, 'rev_assets': 0.5}, index=syms)
    lab, why = co.classify(syms, dict.fromkeys(syms, 'Basic Materials'), fund, dict.fromkeys(syms, 'X Inc'), industry)
    assert [s for s in syms if lab[s] == 'Mining'] == ['GOLD', 'RIO', 'ALU', 'LIF.TO']
    assert set(lab) == {'Mining', 'Materials'} and 'by hand' in why['LIF.TO'] and why['BLANK'] == 'no industry'
    monkeypatch.setattr(cato, 'CATEGORY_ORDER', cato.AGGSCORE)
    assert set(co.classify(syms, dict.fromkeys(syms, 'Basic Materials'), fund, dict.fromkeys(syms, 'X Inc'),
                           industry)[0]) == {'Mining'}


def test_materials_runs_on_every_rule_of_mining():
    assert co.cohort_weight_override('Materials') is co.COHORT_WEIGHTS['Mining']
    assert sv.pool_flags('Materials') is sv.pool_flags('Mining') and 'Materials' in sv.VETO_POOLS
    assert co.cohort_forensic_validity('Materials') is co.cohort_forensic_validity('Mining') is True
    for rules in (cato.PARTS, cato.RULE, cato.CELLS):
        assert rules['Materials'] is rules['Mining']


# ---- a run ------------------------------------------------------------------------------------ #
NAMES = ['K%02d' % i for i in range(32)]


@pytest.fixture(scope='module')
def run():
    """The miners of a made-up market through the real scorers: the saved result, as `postBoWrapper` leaves it."""
    mp = pytest.MonkeyPatch()
    mp.setenv('VA_OFFLINE_NO_DCF', '1')
    mp.setattr(pr, 'TOP_N', 6)
    mp.setattr(pr, 'GRID', (0, 20, 60, 200))
    mp.setattr(pr, 'GRID_SIDE', (0, 20, 60, 200))
    import metric_share_cap as msc
    mp.setattr(msc, 'write_evidence_csv', lambda *a, **k: None)
    mp.setattr(pbr, '_write_missing_csv', lambda *a, **k: None)
    rng, label = np.random.default_rng(11), cato.MINING
    cdx = pd.concat([tpr._company(s, rng) for s in NAMES], ignore_index=True)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        bm = pd.concat([tpr._stage1_rows(g) for _, g in cdx.groupby('source', sort=False)], ignore_index=True)
        ave = cs.getAves2(bm.copy())['BoMetric_ave']
        pool = cs.simpleScore_fromDict(bm, ave, None, 8).reset_index(drop=True)
        head, order = cato.choose(cdx, pool, label)
        at = head['source']
        rd = pbr.postBoScoreRanking(bm[bm['source'].isin(at)], head, cdx[cdx['source'].isin(at)].reset_index(drop=True),
                                    'X', '', 'quarter', 16, as_of='2026-12-31', dedup_issuers=False, pool_label=label,
                                    weight_override=co.cohort_weight_override(label), category_order=order)
        #  the price room wants a general list; what it says of that one is not looked at
        res = {'postRank': rd['postRank'], 'postRank_predupe': rd['postRank_predupe'], 'cdx_df': cdx, 'BoMetric_df': bm, 'BoMetric_ave': ave, 'BoScore_df': pool,
               'carve_full_membership': {'general': list(pool['source']), label: list(pool['source'])}, 'carveout_sidelists': {label: rd}}
        table = pr.build(res, tpr.DAY)
    yield cdx, pool, ave, order, rd, table
    mp.undo()


def test_the_ranking_step_publishes_the_order_it_is_given(run):
    _cdx, _pool, _ave, order, rd, _t = run
    want = list(order['table']['source'][:25])
    assert list(rd['postRank']['source']) == want and rd['category_order'] is order
    assert list(rd['postRank'][cato.PLACE]) == list(range(1, 26))
    by_agg = list(rd['postRank'].sort_values('AggScore', ascending=False)['source'])
    assert by_agg != want                                 # else this proves nothing


def test_the_price_room_answers_by_the_lists_own_order(run):
    cdx, pool, ave, order, _rd, t = run
    t = t[t['list'] == cato.MINING]
    assert list(t['source']) == list(order['table']['source'][:25])
    assert not t['price_room'].str.contains('Room to rise not known').any()
    checked = 0
    for r in t.itertuples():
        if r.leaves_list_at_pct in ('', pr.OFF_GRID):
            continue
        for pct, inside in ((float(r.leaves_list_at_pct) - .3, True), (float(r.leaves_list_at_pct) + .1, False)):
            dear = tpr._up(cdx, r.source, pct)
            with contextlib.redirect_stdout(io.StringIO()):
                bm = tpr._stage1_rows(dear[dear['source'] == r.source])
                one = cs.simpleScore_fromDict(bm, ave, None, 8)
            scores = pool.set_index('source')['score'].copy()
            scores[r.source] = one['score'].iloc[0]
            again = cato.ranking(dear, scores.rename_axis('source').reset_index(), cato.MINING)[0]
            assert (r.source in list(again['source'][:25])) == inside, (r.source, pct)
        checked += 1
        if checked == 6:
            break
    assert checked


# ---- the page ------------------------------------------------------------------------------------ #
def _built(monkeypatch, lists):
    """`build_html` with the real identity section on every page."""
    import test_list_order as tlo
    from test_list_order_outputs import _general
    gp, b = tlo._deck(_general(list('ABC'), 'new'))
    names = list('ABC') + [s for f in lists.values() for s in f['source']]
    b.data.update(run_date='2026-12-15', cdx_df=tlo._cdx(names).assign(reportedCurrency='USD'), marketcap_bands=None,
                  carveout_sidelists={k: {'postRank': f} for k, f in lists.items()})
    b._page_plan, b._pages_built, b.yahoo = [], 0, {}
    monkeypatch.setattr(type(b), 'get_ticker_info', lambda self, t: (t, 'X', 'Y'))
    monkeypatch.setattr(type(b), 'build_name_page', lambda self, t, r, c='general': self.section_a_identity(t, r))
    with contextlib.redirect_stdout(io.StringIO()):
        return b.build_html()


def _published(label, names):
    cdx = pd.concat([_panel_for(label, s, marketCap=100. * (i + 1)) for i, s in enumerate(names)], ignore_index=True)
    pool = pd.DataFrame({'source': names, 'score': 5.})
    with contextlib.redirect_stdout(io.StringIO()):
        head, order = cato.choose(cdx, pool, label)
    return cato.publish(head.assign(AggScore=1.), order)


def test_the_built_deck_says_what_orders_each_list_and_each_company(monkeypatch):
    lists = {'Mining': _published('Mining', ['M1', 'M2']), 'Materials': _published('Materials', ['Q1', 'Q2', 'Q3'])}
    html = _built(monkeypatch, lists)
    for title, n in (('Miners', 2), ('Materials', 3)):
        assert '<h1>Cohort: %s</h1>' % title in html and '<h4>%s</h4>' % title in html
        assert '%d companies ranked; all are on the list' % n in html
    assert '>Mining</h' not in html
    assert html.count('<strong>Score and places:</strong>') == 5 and html.count('<strong>Normal year:</strong>') == 5
    assert html.count('place 1 of 2 ranked') == 1 and html.count('place 3 of 3 ranked') == 1
    assert html.count(cato.UNTESTED) == 2 + 5
    alone = _built(monkeypatch, {'Mining': lists['Mining']})      # an older run, or the switch off
    assert '<h1>Cohort: Mining</h1>' in alone and 'Miners' not in alone
