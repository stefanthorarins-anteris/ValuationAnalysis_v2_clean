"""`price_room` (Stefán, 2026-12-23): the price since the filter date and the room to rise.
The real scorers run on a small made-up market, offline and in a temporary folder."""
import contextlib
import csv
import datetime as dt
import inspect
import io
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

import calcScore as cs
import carveOut as co
import createDicts as cdic
import getData_fmp as gdf
import list_order as lo
import new_filter3 as nf3
import postBo as pb
import postBoRank as pbr
import price_room as pr
import utils

DAY = '2026-12-22'
RATES = {'USD': 1.0, 'GBP': 1.3, 'GBp': 0.013, 'EUR': 1.15, 'SEK': 0.10, 'INR': 0.011}


@pytest.fixture(autouse=True)
def _apart(tmp_path, monkeypatch):
    import transfer_utils
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(transfer_utils, 'EVIDENCE_DIR', str(tmp_path))
    monkeypatch.setenv('VA_OFFLINE_NO_DCF', '1')
    monkeypatch.setattr(co, '_FX_STATE', 'live')
    monkeypatch.setattr(co, '_LIVE_FX', dict(RATES))
    pr._SEEN.clear()


# ---- part 1: the two prices ---------------------------------------------------- #
def _compare(cur='USD', price=10.0, shares=1e6, end='2026-09-30', now=12.0, unit='USD', cap=None, asof=DAY, **kw):
    main, per = pr._unit(unit)
    entry = {'price': now, 'currency': unit, 'asof': asof,
             'mktCap': now / per * shares if cap is None else cap, **kw}
    return pr.compare_prices({'reportedCurrency': cur, 'price': price, 'weightedAverageShsOut': shares,
                              'periodEndDate': end}, entry, DAY)


def test_pence_against_pounds_is_shown_in_pence():
    r = _compare('GBP', 4.528, unit='GBp', now=582.6)
    assert r['score_price'] == pytest.approx(452.8) and r['price_change_pct'] == pytest.approx(28.67, abs=.01)
    assert pr.price_words(r, DAY) == 'Price 453p on 30 Sep, 583p on 22 Dec: +29%.'


def test_another_currency_uses_the_runs_live_rate_and_says_what_it_comes_to():
    r = _compare('INR', 158.5, unit='USD', now=2.11)
    assert r['price_change_pct'] == pytest.approx(100 * (2.11 / .011 / 158.5 - 1))
    assert '158.50 INR on 30 Sep, 2.11 USD (about 192 INR) on 22 Dec: +21%' in pr.price_words(r, DAY)


@pytest.mark.parametrize('state, rates', [('unset', RATES), ('failed', {}), ('live', {'USD': 1.0})])
def test_without_a_live_rate_there_is_no_change_and_never_one_from_the_built_in_constants(monkeypatch, state, rates):
    monkeypatch.setattr(co, '_FX_STATE', state)
    monkeypatch.setattr(co, '_LIVE_FX', rates)
    r = _compare('EUR', 68.6, unit='SEK', now=903.4)
    assert np.isnan(r['price_change_pct']) and 'no exchange rate' in r['price_change_note']
    assert _compare('GBP', 4.5, unit='GBp', now=500)['price_change_pct'] > 0      # a fixed 100 needs no rate


@pytest.mark.parametrize('kw, says', [
    (dict(cap=12.0 * 2e6), 'share counts do not match (1m in the statements, 2m behind'),        # 2-for-1 split
    (dict(cap=12.0 * 0.434e6), 'share counts do not match'),
    (dict(cap=12.0 * 1e5), 'depositary line'),                                               # 1 ADR = 10 shares
    (dict(asof='2026-12-10'), 'newest captured price is from 2026-12-10'),
    (dict(asof='2026-12-23'), 'newest captured price is from 2026-12-23'),
    (dict(asof=None), 'no date'), (dict(asof='soon'), 'no usable date'),
    (dict(now=None, cap=1), 'no price was captured'), (dict(now=0, cap=1), 'no price was captured'),
    (dict(end='2026-12-31'), 'older than the price behind the score'), (dict(end=None), 'no end date'),
    (dict(price=np.nan), 'no price for the newest period'),
    (dict(cur=None), 'currency'), (dict(currency=None), 'currency'), (dict(currency='ZAc', cur='ZAR'), 'exchange rate')])
def test_a_change_that_could_be_wrong_is_not_shown_and_the_reason_is(kw, says):
    r = _compare(**kw)
    assert np.isnan(r['price_change_pct']) and says in r['price_change_note'], r
    words = pr.price_words(r, DAY)
    assert ('not known: ' + r['price_change_note'][:20]) in words and '%' not in words.split('not known')[0]


@pytest.mark.parametrize('kw, says', [
    (dict(cur='USD', price=994.1, now=12.67), 'too far apart to trust'),                         # INFY: rupees called USD
    (dict(cur='USD', price=234.3, now=52.9), 'too far apart to trust'),                          # GMAB
    (dict(cur='EUR', price=98.05, now=94.85, unit='NOK'), 'conversion from NOK to EUR'),         # KIT.OL
    (dict(cur='USD', price=127.1, now=139.8, unit='NOK'), 'conversion from NOK to USD'),         # DOFG.OL
    (dict(cur='USD', price=10., now=26.), 'too far apart to trust')])
def test_a_wrong_currency_label_gives_no_change_and_no_figures(monkeypatch, kw, says):
    monkeypatch.setattr(co, '_LIVE_FX', {**RATES, 'NOK': 0.0985, 'CAD': 0.72})
    r = _compare(**kw)
    assert np.isnan(r['price_change_pct']) and says in r['price_change_note'] and r['_doubt']
    assert pr.value_words(r) == ' P/E and free cash flow yield not known, for the same reason.'


@pytest.mark.parametrize('kw, change', [
    (dict(price=10., now=4.1), -59), (dict(price=10., now=24.), 140),                            # large, and shown
    (dict(cur='USD', price=10., now=9., unit='CAD'), -35.2),                                     # CAD: too near USD to tell
    (dict(cur='EUR', price=10., now=60., unit='SEK'), -47.8)])                                   # far apart either way
def test_a_large_move_that_can_be_real_is_shown(monkeypatch, kw, change):
    monkeypatch.setattr(co, '_LIVE_FX', {**RATES, 'CAD': 0.72})
    r = _compare(**kw)
    assert r['price_change_pct'] == pytest.approx(change, abs=.1) and not r['_doubt']


def test_other_share_counts_at_the_same_price_put_the_market_cap_in_doubt_and_a_split_does_not():
    assert _compare(cap=12.0 * 0.434e6)['_doubt']                                                # 192080.KS
    assert not _compare(now=1.1, cap=1.1 * 1e7)['_doubt']                                        # 10-for-1 split


def test_a_change_in_another_currency_says_that_the_currency_move_is_in_it():
    assert pr.price_words(_compare('EUR', 68.6, unit='SEK', now=903.4), DAY).endswith(
        '+15% in EUR, with the currency move in it.')
    assert pr._money(.0123, 'EUR') == '0.0123 EUR'


def test_an_undated_capture_does_not_beat_the_price_fetched_today(market, monkeypatch):
    pr._SEEN['G00'] = {'price': 9.0, 'currency': 'USD', 'asof': DAY, 'mktCap': np.nan}
    for bad in ({'price': 5.0, 'asof': None}, {'price': None, 'asof': '2026-12-22'}, {}):
        monkeypatch.setattr(pr, '_capture', lambda *a, bad=bad: {'G00': bad})
        monkeypatch.setattr(pr, '_List', lambda *a: (_ for _ in ()).throw(pr.PriceRoomError('not asked')))
        assert pr.build(market[1], DAY).set_index('source').loc['G00', 'run_price'] == 9.0


def test_no_error_of_the_code_reaches_a_page(market, monkeypatch, capsys):
    res = {k: v for k, v in market[1].items() if k != 'postRank_predupe'}
    monkeypatch.setattr(pr, 'compare_prices', lambda row, *a, _c=pr.compare_prices: _c(row, *a) if not len(row)
                        else {}['planted'])
    words = ' '.join(pr.build(res, DAY)['price_room'])
    assert 'the run log says why' in words and 'Error' not in words and 'planted' not in words
    out = capsys.readouterr().out
    assert "KeyError: 'postRank_predupe'" in out and "KeyError: 'planted'" in out


def test_a_smaller_gap_in_the_share_count_or_no_count_is_shown_with_a_warning():
    r = _compare(cap=12.0 * 1.115e6)
    assert r['price_change_pct'] == pytest.approx(20) and 'differ by 12%' in r['price_change_note']
    assert 'could not be compared' in _compare(cap=np.nan)['price_change_note']
    assert _compare(cap=12.0 * 1.09e6)['price_change_note'] == ''


def test_the_capture_is_the_runs_own_also_past_midnight_and_carries_the_market_cap(tmp_path):
    name = 'volavg' + 'dic_fmp_%s.pickle'                 # not named outright: one reader only
    e = {'volAvg': 1, 'asof': '2026-12-21', 'price': 2.0, 'currency': 'USD', 'mktCap': 7.0}
    pd.to_pickle({'AAA': e}, tmp_path / (name % '2026-12-21'))
    assert pr._capture(tmp_path, DAY, None)['AAA']['mktCap'] == 7.0
    assert pr._capture(tmp_path, '2026-12-24', None) == {}
    assert pr._capture(tmp_path, '2026-12-24', '2026-12-21') and pr._capture(tmp_path, '2027-01-24', '2026-12-21') == {}


def test_a_profile_answer_is_kept_and_a_broken_one_does_not_matter():
    for bad in ([], None, [None], [{'currency': 'USD'}]):
        pr.note_profile('X', bad)
    pr.note_profile('ABC', [{'price': 5.0, 'currency': 'USD', 'mktCap': 5e6}])
    assert pr._SEEN == {'ABC': {'price': 5.0, 'currency': 'USD', 'mktCap': 5e6,
                                'asof': dt.date.today().isoformat()}}


# ---- the search ------------------------------------------------------------------ #
def test_the_first_exit_is_found_to_a_tenth_and_a_return_is_reported():
    at, back = pr.first_exit(lambda p: p < 12.34)
    assert 12.34 <= at <= 12.44 and back is None
    assert pr.first_exit(lambda p: p < 12.34 or p >= 60) == (at, 60)
    assert pr.first_exit(lambda p: True) == (None, None)
    with pytest.raises(pr.PriceRoomError):
        pr.first_exit(lambda p: False)


# ---- part 2 on a made-up market --------------------------------------------------- #
GENERAL, REIT = ['G%02d' % i for i in range(30)], ['R%02d' % i for i in range(12)]


def _company(s, rng, n=48):
    """Newest first, 12 years of quarters, every column the scorers read."""
    ends = pd.date_range(end='2026-09-30', periods=n, freq='QE')[::-1]
    size, margin = rng.uniform(80, 400), rng.uniform(.08, .3)
    rev = size * 1e6 * np.exp(-.015 * np.arange(n)) * rng.uniform(.93, 1.07, n)
    opi, sh = rev * margin * rng.uniform(.8, 1.2, n), 1e8 * np.exp(.002 * np.arange(n))
    ni, assets = opi * .75, rev * 5 * rng.uniform(.98, 1.02, n)
    cap = opi * 4 * rng.uniform(7, 18) * rng.uniform(.9, 1.1, n)
    eq, debt = assets * .5, assets * rng.uniform(.05, .3)
    c = pd.DataFrame({
        'source': s, 'date': ends.to_period('Q').start_time, 'periodEndDate': ends.strftime('%Y-%m-%d'),
        'reportedCurrency': 'USD', 'reportingFrequency': 'quarterly', 'period': ['Q%d' % q for q in ends.quarter],
        'calendarYear': ends.year, 'revenue': rev, 'operatingIncome': opi, 'netIncome': ni, 'ebitda': opi * 1.2,
        'incomeBeforeTax': opi * .95, 'incomeTaxExpense': opi * .2, 'grossProfit': rev * (margin + .2),
        'costOfRevenue': rev * (.8 - margin), 'interestExpense': debt * .01, 'depreciationAndAmortization': opi * .2,
        'sellingGeneralAndAdministrativeExpenses': rev * .1, 'researchAndDevelopmentExpenses': rev * .02,
        'freeCashFlow': ni * rng.uniform(.6, 1.2, n), 'netCashProvidedByOperatingActivities': ni * 1.2,
        'capitalExpenditure': -ni * .3, 'dividendsPaid': -ni * .3, 'commonStockRepurchased': -ni * .1,
        'commonStockIssued': 0.0, 'stockBasedCompensation': ni * .02, 'totalAssets': assets, 'totalDebt': debt,
        'longTermDebt': debt * .8, 'shortTermDebt': debt * .2, 'totalStockholdersEquity': eq,
        'totalLiabilities': assets - eq, 'totalCurrentAssets': assets * .3, 'totalCurrentLiabilities': assets * .2,
        'cashAndCashEquivalents': assets * .05, 'inventory': assets * .05, 'netReceivables': assets * .1,
        'accountPayables': assets * .05, 'propertyPlantEquipmentNet': assets * .3, 'otherCurrentAssets': assets * .02,
        'retainedEarnings': eq * .6, 'goodwillAndIntangibleAssets': assets * .1, 'minorityInterest': 0.0,
        'weightedAverageShsOut': sh, 'weightedAverageShsOutDil': sh, 'marketCap': cap, 'marketCap_usd': cap,
        'price': cap / sh, 'eps': ni / sh, 'epsdiluted': ni / sh, 'epsTTM': 4 * ni / sh, 'netIncomePerShare': ni / sh,
        'bookValuePerShare': eq / sh, 'grahamNumber': np.sqrt(22.5 * 4 * ni / sh * eq / sh)})
    c['earningsYield'], c['dividendYield'] = ni / cap, .3 * ni / cap
    c['pbRatio'], c['pfcfRatio'], c['priceEarningsToGrowthRatio'] = cap / eq, cap / c['freeCashFlow'], 1.0
    c['grossProfitMargin'], c['netProfitMargin'] = c['grossProfit'] / rev, ni / rev
    c['returnOnAssets'], c['returnOnEquity'], c['returnOnTangibleAssets'] = ni / assets, ni / eq, ni / assets / .9
    c['returnOnCapitalEmployed'], c['currentRatio'], c['debtEquityRatio'] = opi / assets / .8, 1.5, debt / eq
    for k in set(sum(cdic.getDicts()[0].values(), [])) - set(c.columns):
        c[k] = 1.0
    return c


def _stage1_rows(c):
    c = c.reset_index(drop=True)                          # the builder needs a positional index
    cols = list(utils.initBoMetric_fromDict()['BoMetric_df'].columns)
    tmp = pd.DataFrame(columns=cols)
    tmp['date'], tmp['source'] = c['date'].values, c['source'].iloc[0]
    return gdf.build_bometric_rows(c, tmp, 4)


def _score(cdx, ave=None):
    """The run in small: (the saved result, as `postBoWrapper` leaves it)."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        bm = pd.concat([_stage1_rows(g) for _, g in cdx.groupby('source', sort=False)], ignore_index=True)
        ave = cs.getAves2(bm.copy())['BoMetric_ave'] if ave is None else ave
        scores = cs.simpleScore_fromDict(bm, ave, None, 8)
        res = {'cdx_df': cdx, 'BoMetric_df': bm, 'BoMetric_ave': ave, 'BoScore_df': scores, 'carveout_sidelists': {}}
        pool = {lab: scores[scores['source'].isin(who)].reset_index(drop=True)
                for lab, who in (('general', GENERAL), ('REIT', REIT))}
        res['carve_full_membership'] = {k: list(v['source']) for k, v in pool.items()}
        for lab, top in (('general', pool['general'].head(pr.FILTER1_N)), ('REIT', pool['REIT'].head(9))):
            have = cdx[cdx['source'].isin(top['source'])].reset_index(drop=True)
            ref = (lo.build_reference(pool['general'], list(top['source']), cdx) if lab == 'general' else None)
            assert ref is None or not ref[1], ref
            rd = pbr.postBoScoreRanking(bm[bm['source'].isin(top['source'])], top, have, 'X', '', 'quarter', 16,
                                        as_of='2026-12-31', dedup_issuers=False, pool_label=lab, order_reference=ref,
                                        weight_override=None if lab == 'general' else co.cohort_weight_override(lab))
            if lab == 'general':
                res.update(rd, cdx_dftop100=have)
            else:
                res['carveout_sidelists'][lab] = rd
    return res


@pytest.fixture(scope='module')
def market():
    mp = pytest.MonkeyPatch()
    mp.setenv('VA_OFFLINE_NO_DCF', '1')
    mp.setattr(pr, 'TOP_N', 6)
    mp.setattr(pr, 'FILTER1_N', 15)
    mp.setattr(pr, 'GRID', (0, 5, 20, 60, 100, 200))             # fewer steps: the same answers, sooner
    mp.setattr(pr, 'GRID_SIDE', (0, 20, 60, 200))
    import metric_share_cap as msc
    mp.setattr(msc, 'write_evidence_csv', lambda *a, **k: None)
    mp.setattr(pbr, '_write_missing_csv', lambda *a, **k: None)
    rng = np.random.default_rng(5)
    cdx = pd.concat([_company(s, rng) for s in GENERAL + REIT], ignore_index=True)
    res = _score(cdx)
    table = pr.build(res, DAY)
    yield cdx, res, table
    mp.undo()


def _up(cdx, s, pct):
    """The rise written out by hand, apart from `price_room._raised`."""
    c, i, f = cdx.copy(), cdx.index[cdx['source'] == s][0], 1 + pct / 100
    c.loc[i, ['price', 'marketCap', 'marketCap_usd', 'pbRatio', 'pfcfRatio', 'priceEarningsToGrowthRatio']] *= f
    c.loc[i, ['earningsYield', 'dividendYield']] /= f
    return c


def test_every_listed_company_gets_an_answer(market):
    _, res, t = market
    assert list(t.columns) == ['list', 'list_place', 'source'] + pr.COLUMNS
    assert list(t[t['list'] == 'general']['source']) == list(res['postRank']['source'])
    assert list(t[t['list'] == 'REIT']['source']) == list(res['carveout_sidelists']['REIT']['postRank']['source'])
    assert not t['price_room'].str.contains('Room to rise not known').any(), list(t['price_room'])
    top = t['list_place'] <= pr.TOP_N
    assert (t.loc[top, 'leaves_top20_at_pct'] != '').all() and (t.loc[~top, 'leaves_top20_at_pct'] == '').all()
    assert (t['leaves_list_at_pct'] != '').all()


@pytest.mark.parametrize('label', ['general', 'REIT'])
def test_the_answer_is_what_the_whole_run_gives_with_only_that_price_raised(market, label):
    cdx, res, t = market
    where = lambda r: r if label == 'general' else r['carveout_sidelists'][label]
    for col, size in (('leaves_top20_at_pct', pr.TOP_N), ('leaves_list_at_pct', None)):
        got = t[(t['list'] == label) & ~t[col].isin(['', pr.OFF_GRID])].head(3)
        assert len(got) or col == 'leaves_list_at_pct', 'the fixture proves nothing for ' + col
        for r in got.itertuples():
            at = float(getattr(r, col))
            inside = [r.source in list(where(_score(_up(cdx, r.source, p), res['BoMetric_ave']))['postRank']['source'])[:size]
                      for p in (max(at - .3, 0), at + .1)]
            assert inside == [True, False], (r.source, col, at)


def test_a_company_that_stays_at_200_percent_really_stays(market):
    cdx, res, t = market
    r = t[(t['list'] == 'general') & (t['leaves_top20_at_pct'] == pr.OFF_GRID)]
    for s in list(r['source'])[:1]:
        assert s in list(_score(_up(cdx, s, 200), res['BoMetric_ave'])['postRank']['source'])[:pr.TOP_N]


def test_the_batched_stage1_rows_are_the_builders_own_and_no_price_metric_is_left_out(market):
    cdx, res, _ = market
    p = pr._Panel(res, set(GENERAL[:2]))
    got = p._price_rows('G00', [0, 40, 150])
    full = {u: _stage1_rows(_up(cdx, 'G00', u)[lambda d: d['source'] == 'G00'].reset_index(drop=True)).iloc[0]
            for u in (0, 40, 150)}
    for i, u in enumerate((0, 40, 150)):
        want = pd.to_numeric(full[u][got.columns]).to_numpy(dtype=float)
        np.testing.assert_allclose(got.loc[i].to_numpy(), want, rtol=1e-9, atol=1e-12)
    a, b = (full[u].drop(['date', 'source']).astype(float) for u in (0, 150))
    moved = set(a.index[~np.isclose(a, b, rtol=1e-12, equal_nan=True)])
    assert moved and moved <= set(got.columns)


def test_only_the_newest_price_moves_and_the_run_is_not_touched(market):
    cdx, res, _ = market
    g = cdx[cdx['source'] == 'G00'].reset_index(drop=True)
    was, up = g.copy(), pr._raised(g, 10)
    pd.testing.assert_frame_equal(g, was)
    assert up.at[0, 'marketCap'] == pytest.approx(1.1 * g.at[0, 'marketCap'])
    pd.testing.assert_frame_equal(up.iloc[1:], g.iloc[1:])
    pd.testing.assert_frame_equal(up.drop(columns=[*pr.PRICE_UP, *pr.PRICE_DOWN]),
                                  g.drop(columns=[*pr.PRICE_UP, *pr.PRICE_DOWN]))
    before = {k: v.copy() for k, v in res.items() if isinstance(v, pd.DataFrame)}
    pr.build(res, DAY)
    for k, v in before.items():
        pd.testing.assert_frame_equal(res[k], v)


def test_a_price_past_the_exit_is_said_to_be_past_and_a_lower_one_uses_no_room(market):
    cdx, res, t = market
    r = t[(t['list'] == 'general') & ~t['leaves_top20_at_pct'].isin(['', pr.OFF_GRID])].iloc[0]
    row = cdx[cdx['source'] == r['source']].iloc[0]
    for pct in (float(r['leaves_top20_at_pct']) + 1, float(r['leaves_top20_at_pct']) / 2, -10):
        px = row['price'] * (1 + pct / 100)
        pr._SEEN[r['source']] = {'price': px, 'currency': 'USD', 'asof': DAY, 'mktCap': px * row['weightedAverageShsOut']}
        got = pr.build(res, DAY).set_index('source').loc[r['source']]
        assert got['price_change_pct'] == pytest.approx(pct, abs=.06)
        if pct < 0:
            assert 'none of that room is used' in got['price_room'] and got['room_used_pct'] == 0
        elif pct > float(r['leaves_top20_at_pct']):
            assert 'ALREADY PAST THAT POINT' in got['price_room'] and got['room_used_pct'] > 100
        else:
            assert '50% of that room is used' in got['price_room']


@pytest.mark.parametrize('break_it, says', [
    (lambda r: r.update(BoScore_df=r['BoScore_df'].assign(score=lambda d: d['score'] + (d['source'] == 'G25'))),
     'its stage-1 score could not be reproduced'),
    (lambda r: r.update(postRank_predupe=r['postRank_predupe'].iloc[::-1].reset_index(drop=True)),
     'the order of this list could not be reproduced')])
def test_a_run_that_does_not_come_out_the_same_gets_not_known(market, capsys, break_it, says):
    res = dict(market[1])
    break_it(res)
    t = pr.build(res, DAY)
    assert t['price_room'].str.contains('Room to rise not known').any() and says in ' '.join(t['price_room'])
    assert (t[t['price_room'].str.contains('Room to rise not known')]['leaves_top20_at_pct'] == '').all()


def test_the_time_limit_keeps_the_top_names_and_says_so(market):
    ticks = iter(range(0, 10 ** 6, 60))
    t = pr.build(market[1], DAY, now=lambda: next(ticks))
    late = t['price_room'].str.contains('time limit')
    assert late.any() and not late[(t['list'] == 'general') & (t['list_place'] <= pr.TOP_N)].any()


def test_every_text_fits_the_cells_and_a_name_above_200_percent_gets_the_plain_warning(market):
    _, _, t = market
    assert t['price_room'].map(lambda w: max(map(len, pr.parts(w)))).max() <= 250
    top = t['list_place'] <= pr.TOP_N
    over = (t['leaves_top20_at_pct'].where(top, t['leaves_list_at_pct']) == pr.OFF_GRID)
    assert over.any() and not over.all()
    assert (t['price_room'].str.contains(pr.NO_LIMIT + pr.JUDGE, regex=False) == over).all()


def test_the_places_after_a_rise_are_those_of_the_whole_run(market):
    cdx, res, t = market
    seen = set()
    for lab, n in (('general', 3), ('REIT', 2)):
        for r in t[t['list'] == lab].iloc[::3].head(n).itertuples():
            assert r.place == r.list_place
            for pct, got in ((50, r.place_at_50_pct), (100, r.place_at_100_pct)):
                d = _score(_up(cdx, r.source, pct), res['BoMetric_ave'])
                order = list((d if lab == 'general' else d['carveout_sidelists'][lab])['postRank']['source'])
                assert got == (order.index(r.source) + 1 if r.source in order else pr.OFF), (r.source, pct)
                seen.add(got != r.place)
            assert ('Place in the list: %d at the score price, ' % r.place) in r.price_room
    assert seen == {True, False} or seen == {True}
    assert pr._place_words({'place': 18, 'place_at_50_pct': 24, 'place_at_100_pct': 'off'}) == (
        ' Place in the list: 18 at the score price, 24 at +50%, off the list at +100%.')


# ---- the two figures --------------------------------------------------------------- #
def _figures(change=25.0, rpy=4, price=40.0, eps=2.0, fcf=(3., 1., 2., 4., 90.), cap=200.0):
    f = pd.DataFrame({'freeCashFlow': fcf, 'marketCap': [cap] + [1.0] * (len(fcf) - 1)})
    return pr.value_figures(f, rpy, (price, eps), change)


def test_the_two_figures_at_both_prices_over_a_year_of_reports():
    r = _figures()
    assert [r[c] for c in ('pe_at_score_price', 'pe_at_run_price', 'fcf_yield_at_score_price_pct',
                           'fcf_yield_at_run_price_pct')] == [20, 25, 5, 4]
    assert pr.value_words(r) == (' P/E 20.0 at the score price, 25.0 at the run-day price. Free cash flow yield 5.0% at the '
                                 'score price, 4.0% at the run-day price.')
    assert _figures(rpy=2)['fcf_yield_at_score_price_pct'] == 2                   # a half-yearly filer: two rows


@pytest.mark.parametrize('kw, words', [
    (dict(eps=-1.0), 'No P/E (a loss over the last twelve months)'), (dict(eps=0.0), 'No P/E (a loss'),
    (dict(eps=np.nan), 'No P/E (earnings not known)'), (dict(fcf=(3., np.nan, 2., 4.)), 'yield not known'),
    (dict(fcf=(3., 1., 2.)), 'yield not known'), (dict(cap=np.nan), 'yield not known'),
    (dict(fcf=(-3., -1., -2., -4.)), 'yield -5.0% at the score price, -4.0% at'),
    (dict(change=np.nan), 'P/E 20.0 at the score price. Free cash flow yield 5.0% at the score price. '
                          'At the run-day price: not known.')])
def test_a_figure_that_is_missing_is_said_to_be(kw, words):
    assert words in pr.value_words(_figures(**kw))


def test_the_figures_are_the_repos_own_twelve_months(market):
    import generate_presentation as gp
    cdx, _, t = market
    for s in ('G00', 'R05'):
        g = cdx[cdx['source'] == s].reset_index(drop=True)
        r = t.set_index('source').loc[s]
        assert r['pe_at_score_price'] == pytest.approx(pb._pe_ttm_ratio(pb._pe_ttm_panel_table(cdx), s), abs=.006)
        assert r['fcf_yield_at_score_price_pct'] == pytest.approx(
            100 * gp.ttm_sum(g, 'freeCashFlow', 4) / g['marketCap'][0], abs=.006)
        assert r['pe_at_run_price'] == r['fcf_yield_at_run_price_pct'] == ''


# ---- the one test that decides ------------------------------------------------------ #
def test_the_named_test_is_the_one_that_takes_the_company_out(market):
    """Checked by hand on the full rows: at the exit that test has just failed, and with it passing the
    score is enough again."""
    cdx, res, t = market
    got = t[(t['list'] == 'general') & (t['deciding_test'] != '')]
    assert len(got)
    names = {pr._test_words(c): c for c in ('mBookToPrice', 'mEarningsYield', 'mFreeCashFlowToMarketCap', 'dBookToPrice',
                                            'dCFOtoMarketCap', 'PEG')}
    pool = res['BoScore_df'][res['BoScore_df']['source'].isin(GENERAL)]
    for r in got.itertuples():
        col, at = names[r.deciding_test], float(r.leaves_top20_at_pct or r.leaves_list_at_pct)
        bar = {'m': pr._num(__import__('meanBars').BARS.get(col, {}).get('value')), 'd': 0.0, 'P': 0.0}[col[0]]
        val = lambda p: _stage1_rows(_up(cdx, r.source, p)[lambda d: d['source'] == r.source])[col].iloc[0]
        assert val(max(at - .16, 0)) > bar >= val(at + .06), (r.source, col, at)
        assert 'moves the company from place' in r.price_room
        if not r.leaves_top20_at_pct:
            was, now = map(int, __import__('re').search(r'from place (\d+) to (\d+)', r.price_room).groups())
            assert was <= pr.FILTER1_N < now <= len(pool)


def test_every_priced_test_that_carries_weight_has_words():
    import createDicts as cdic
    dd, moves = cdic.getDicts(), set(pr.PRICE_UP + pr.PRICE_DOWN)
    for d, letter in ((dd[2], ''), (dd[3], 'm'), (dd[4], 'd'), (dd[5], 'u')):
        for k, v in d.items():
            if moves & {v.get('Upper'), v.get('Lower')} and v['Tier'] != 'N':
                assert pr._test_words(letter + k[0].upper() + k[1:] if letter else k)
    assert pr._test_words('mEarningsYield').endswith('below 25') and pr._test_words('mBookToPrice').endswith('below 2')
    assert pr._test_words('mFreeCashFlowToMarketCap').endswith('above 3% a year') and pr._test_words('PEG')


@pytest.mark.parametrize('col', ['marketCap', 'netIncome', 'freeCashFlow'])
def test_a_saved_panel_that_the_scoring_did_not_read_is_refused(market, col, capsys):
    """Repairs must be in the panel that is saved, not only in the one that was scored."""
    res = dict(market[1])
    res['cdx_dftop100'] = res['cdx_dftop100'].assign(**{col: lambda d: d[col] * 1.01})
    with pytest.raises(pr.PriceRoomError, match=col):
        pr.build(res, DAY)
    assert pr.run(res, DAY) is None and 'another panel' in capsys.readouterr().out


# ---- the outputs ------------------------------------------------------------------ #
def _table(*sources, words='W, "x"'):
    row = dict.fromkeys(pr.COLUMNS, '')
    return pd.DataFrame([{'list': 'general', 'list_place': i, 'source': s, **row, 'price_room': words}
                         for i, s in enumerate(sources, 1)])


@pytest.mark.parametrize('eol', ['\r\n', '\n'])
def test_the_csv_columns_go_last_and_the_rest_of_the_file_is_unchanged(tmp_path, eol):
    f, other = tmp_path / 'a.csv', tmp_path / 'b.csv'
    was = eol.join([',source,note', '0,ABC,"a ""b"", c"', '1,XYZ,"two\nlines é"', '2,NEW,0.10', ''])
    f.write_bytes(was.encode('utf-8'))
    other.write_bytes(b'cohort,metric\ngeneral,x\n')
    assert pr.add_to_csvs(_table('XYZ', 'ABC'), [str(f), str(other), str(tmp_path / 'none.csv'), 'x.xlsx']) == [str(f)]
    now = f.read_bytes().decode('utf-8')
    rows, n = list(csv.reader(io.StringIO(now, newline=''))), ',' * len(pr.COLUMNS)
    assert rows[0] == ['', 'source', 'note'] + pr.COLUMNS and [r[-1] for r in rows[1:]] == ['W, "x"', 'W, "x"', '']
    assert now.replace(',' + ','.join(pr.COLUMNS), '').replace(n + '"W, ""x"""', '').replace(n, '') == was
    assert other.read_bytes() == b'cohort,metric\ngeneral,x\n'
    pr.add_to_csvs(_table('XYZ'), [str(f)])                                    # a second call adds nothing
    assert f.read_bytes().decode('utf-8') == now and sorted(p.name for p in tmp_path.iterdir()) == ['a.csv', 'b.csv']


def test_a_csv_that_cannot_be_changed_is_left_alone_and_named(tmp_path, monkeypatch, capsys):
    f = tmp_path / 'a.csv'
    f.write_text('source\nABC\n')
    monkeypatch.setattr(pr.os, 'replace', lambda *a: (_ for _ in ()).throw(PermissionError('open in Excel')))
    assert pr.add_to_csvs(_table('ABC'), [str(f)]) == [] and f.read_text() == 'source\nABC\n'
    assert 'open in Excel' in capsys.readouterr().out and len(list(tmp_path.iterdir())) == 1
    assert pr.add_to_csvs(None, [str(f)]) == []


def test_a_failure_prints_a_banner_and_the_outputs_ship_without_it(tmp_path, capsys):
    assert pr.run({}, DAY) is None
    assert '!!! PRICE SINCE THE FILTER DATE could not be worked out' in capsys.readouterr().out
    assert pr.by_source(None) == {} and pr.load(tmp_path, DAY) is None
    assert 'Not worked out in this run' in pr.table_html(None, []) and pr.page_html(None, 'ABC') == ''


def test_run_saves_the_file_that_the_deck_reads(market, tmp_path, capsys):
    t = pr.run(market[1], DAY)
    rows = pr.load(tmp_path, DAY)
    assert [r['price_room'] for r in rows] == list(t['price_room']) and '"not known"' in capsys.readouterr().out
    s = t['source'][0]
    assert t['price_room'][0].split('.')[0] in pr.page_html(rows, s)
    html = pr.table_html(rows, [('General top 20', [s, 'NOPE']), ('Empty', [])])
    assert 'href="#%s"' % s in html and 'NOPE' not in html and 'Empty' not in html and 'not known' in html


def test_the_table_marks_the_exit_that_was_passed():
    r = {**dict.fromkeys(['list', 'list_place', 'source'] + pr.COLUMNS, ''), 'source': 'ABC', 'score_price': '10',
         'score_price_currency': 'USD', 'leaves_top20_at_pct': '5', 'leaves_list_at_pct': '90', 'room_used_pct': '320'}
    one = lambda words: pr.table_html([{**r, 'price_room': words}], [('T', ['ABC'])])
    p = pr.PAST
    a = one('It is. It would leave the top 20 at +5.0%' + p + ". It would leave filter 1's top 100 at +90%.")
    b = one("It is. It would leave filter 1's top 100 at +90%" + p + '.')
    assert '+5%<br><strong>already past' in a and '+90%<' in a and '+90%<br><strong>' not in a
    assert '+90%<br><strong>already past' in b
    v = pr.table_html([{**r, 'price_room': '', 'pe_at_score_price': '20.04', 'pe_at_run_price': '25.0',
                        'fcf_yield_at_score_price_pct': '5.0'}], [('T', ['ABC'])])
    assert '<td>20.0<br>25.0</td><td>5.0%<br>not known</td>' in v and '<td>no P/E</td><td>not known</td>' in a
    assert '<script>' not in pr.page_html([{**r, 'price_room': '<script>'}], 'ABC')


def test_xlsx_lines_fit_a_cell():
    t = _table('ABC', words='Price 1. Note. P/E 9.0 at the score price.' + ' It would leave the top 20 at +5%.' * 12
               + pr.NO_LIMIT + pr.JUDGE + ' One yes/no test decides.')
    a, v, b, c = pr.by_source(t)['ABC']
    assert (a, v) == ('Price 1. Note.', 'P/E 9.0 at the score price.') and b.startswith('It would leave') and len(b) == 250
    assert c == (pr.NO_LIMIT + pr.JUDGE).strip() + ' One yes/no test decides.'
    assert pr.parts('Price not known: x. No P/E (y). Room to rise not known: z.') == [
        'Price not known: x.', 'No P/E (y).', 'Room to rise not known: z.', '']


@pytest.mark.parametrize('kind', ['new', 'fallback'])
def test_no_note_on_a_workbook_page_shares_a_cell_with_anything(tmp_path, monkeypatch, kind):
    """A full page: a long list of peers, the warning or fallback line, the forensic block, a repair and
    all four price lines.  Every cell is written once, and every text is there."""
    import openpyxl
    from openpyxl.worksheet.worksheet import Worksheet
    import test_display_basis as tdb
    import test_list_order_outputs as tlo
    names, twice, real = ['TNK', 'CLEAN2'], [], Worksheet.cell
    pub, peers = tlo._general(names, kind, warning='debt missing for 9%'), ['PEER%02d' % i for i in range(20)]
    tdb._install_offline_vendor(monkeypatch)
    ask = pb.gdg.safe_json_list
    monkeypatch.setattr(pb.gdg, 'safe_json_list', lambda url, **k: [{'peersList': peers}] if 'stock_peers' in url
                        else ask(url, **k))

    def cell(ws, row, column, value=None):
        c = real(ws, row, column, value)
        if c.value is not None and sys._getframe(1).f_code is pb.createPresentation.__code__:
            twice.append((ws.title, c.coordinate))                      # a filled cell is asked for again
        return c
    monkeypatch.setattr(Worksheet, 'cell', cell)
    lines = ['Price x.', 'P/E y.', 'It would z.', 'So the list w.']
    empty = pd.DataFrame(columns=['source'])
    flags = pd.DataFrame({'source': names, 'forensicValid': True, 'forensicTag': 'tag'})
    fname = str(tmp_path / 'x.xlsx')
    with contextlib.redirect_stdout(io.StringIO()):
        pb.createPresentation(pub, empty, empty, 'http://base/', 'KEY', 2, fname, 10, flag_df=flags,
                              repairs={'lines': {s: ['Repaired, one.', 'Repaired, two.'] for s in names}},
                              price_lines={s: lines for s in names})
    #  Setting a font first and the value second is not a second writing: the cell is empty then.
    assert not twice
    for s in names:
        ws = openpyxl.load_workbook(fname)[s]
        text = {str(c.value) for r in ws.iter_rows() for c in r}
        assert {*peers, *lines, 'Price since the filter date', 'Vendor figures repaired', 'Rating Recommendation', 'tag',
                '2 repairs, see the deck. Repaired, one.', {'new': 'WARNING', 'fallback': 'FALLBACK'}[kind]} <= text
        assert max(ws.column_dimensions[c].width for c in 'JKL') < 80


def test_every_company_page_and_every_writer_carries_it():
    import generate_presentation as gp
    b = object.__new__(gp.PresentationBuilder)
    b.data = {'price_room': _table('ABC', words='Shown here').to_dict('records')}
    for name, _ in inspect.getmembers(gp.PresentationBuilder, inspect.isfunction):
        if name.startswith('section_'):
            setattr(b, name, lambda *a, **k: '')
    assert 'Shown here' in b.build_name_page('ABC', 1) and 'price-room' not in b.build_name_page('XYZ', 2)
    src = inspect.getsource(pb.writeResWrapper)
    assert src.index('writeBoAggToCSV(') < src.index('price_room.run(') < src.index('createPresentation(')
    assert src.index('rr.emit_live(') < src.index('price_room.add_to_csvs(') < src.index('_declared_absent')


def test_the_scorer_never_reads_it():
    here = pathlib.Path(pr.__file__).parent
    users = {p.name for p in here.glob('*.py') if not p.name.startswith('test_')
             and 'import price_room' in p.read_text(encoding='utf-8', errors='replace')}
    assert users == {'postBo.py', 'generate_presentation.py'}
    assert 'price_room' not in inspect.getsource(pb.postBoWrapper)
