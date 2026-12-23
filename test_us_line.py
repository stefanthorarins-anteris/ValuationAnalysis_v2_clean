"""`us_line`: Toronto listings of US companies with Canadian dollars labelled USD."""
import numpy as np
import pandas as pd
import pytest

import us_line as ul
import vendor_repairs as vr
from test_vendor_repairs import _dic, _panel

FX = 1.4 + .01 * np.arange(24)          # one rate a quarter, newest first
CAD = ['revenue', 'costOfRevenue', 'grossProfit', 'netIncome']


def _pair(name, size, quarters=6, fx=FX, us=True, figures=CAD, more=None):
    """A US company and its Toronto listing: the newest `quarters` partly in Canadian dollars, ratios right."""
    a = _panel(source=name).assign(reportedCurrency='USD')
    a[[f for f in ul.AMOUNTS if f in a] + ['marketCap', 'marketCap_usd']] *= size
    b = a.assign(source=name + '.TO')
    for i in range(quarters):
        b.loc[i, figures] = b.loc[i, figures].astype(float) * fx[i]
        for f, x in (more or {}).items():
            b.loc[i, f] = b.loc[i, f] * x
    return pd.concat([a, b] if us else [b])


def _all(*pairs):
    return pd.concat(pairs, ignore_index=True)


BBB = _pair('BBB', 1.7)


def _two(out, *names):
    return (out[out['source'] == s].reset_index(drop=True).drop(columns='source') for s in names)


def test_the_listing_becomes_its_US_line_and_nothing_else_moves():
    #  1.03: an error of another size; 1/40 of a share: the market cap of the company beside the receipt's count
    odd = {'operatingIncome': 1.03, 'eps': .03, 'weightedAverageShsOut': 40., 'weightedAverageShsOutDil': 41.}
    d = _all(_pair('AAA', 1., quarters=9, more=odd), BBB)
    toronto, late = d['source'] == 'AAA.TO', d['periodEndDate'] == d['periodEndDate'][7]
    d.loc[toronto & late, 'revenue'] *= 1.9             # a quarter without one common rate
    d.loc[toronto & late, 'costOfRevenue'] *= .7
    d['price'] = d['marketCap'] / d['weightedAverageShsOut']            # as the fetch does
    out, records, touched = vr.repair_panel(d)
    a, b = _two(out, 'AAA', 'AAA.TO')
    own = [f for f in d if f not in ('source', 'epsTTM', 'grahamNumber')]
    pd.testing.assert_frame_equal(a[own], b[own], check_dtype=False)
    assert np.allclose(b['price'], b['marketCap'] / b['weightedAverageShsOut'])
    year = a['netIncome'][::-1].rolling(4).sum()[::-1] / a['weightedAverageShsOut']
    assert np.allclose(b['epsTTM'][:9], year[:9])
    assert np.allclose(b['grahamNumber'][:9], np.sqrt(22.5 * year[:9] * a['bookValuePerShare'][:9]))
    for s in ('AAA', 'BBB'):
        pd.testing.assert_frame_equal(out.loc[out['source'] == s, d.columns], d[d['source'] == s])
    r = records[records['source'] == 'AAA.TO']
    assert len(r) == 9 and set(r['kind']) == {vr.PROVEN} and set(r['rule']) == {vr.CURRENCY}
    assert 'US line AAA' in r['proof'].iloc[0] and 'netIncome' in r['also_moved'].iloc[0]
    marks = b[vr.COLUMN]
    assert all('%s:us_line' % f in marks[0] for f in CAD + list(odd)) and (marks[9:] == '').all() and (a[vr.COLUMN] == '').all()
    assert {'AAA.TO', 'BBB.TO'} == set(touched)
    pd.testing.assert_frame_equal(vr.vendor_figures(out)[0][d.columns], d, check_dtype=False)


@pytest.mark.parametrize('what', ['one company only', 'too few quarters', 'too few figures', 'marketCap', 'returnOnEquity', 'currentRatio', 'no USD label',
                                  'no rate', 'other market'])
def test_nothing_moves_without_the_whole_proof(what):
    a, other = _pair('AAA', 1.), BBB
    here = a['source'] == 'AAA.TO'
    if what == 'one company only':
        other = _pair('BBB', 1.7, fx=FX + .1)
    elif what == 'too few quarters':
        a = _pair('AAA', 1., quarters=2)
    elif what == 'too few figures':
        a = _pair('AAA', 1., figures=CAD[:2])
    elif what in ul.KEYS:
        a.loc[here, what] = a.loc[here, what].astype(float) * 1.0001
    elif what == 'no USD label':
        a.loc[here, 'reportedCurrency'] = 'CAD'
    elif what == 'no rate':
        a = _pair('AAA', 1., fx=np.full(24, 1.02))
    elif what == 'other market':
        a.loc[here, 'source'] = 'AAA.DE'
    d = _all(a, other)
    out, us, changes, flags = ul.correct(d)
    assert not [p for p, _ in changes if d['source'][p].startswith('AAA')] and 'AAA.TO' not in us and not flags


def test_the_US_line_is_the_one_with_most_quarters_and_never_another_market():
    a = _pair('AAA', 1.)
    few = a[a['source'] == 'AAA'].head(4).assign(source='AA', revenue=7.)       # as Weibo's row with Airbnb's ratios
    paris = a[a['source'] == 'AAA.TO'].assign(source='AA.PA')
    d = _all(few, paris, a, BBB)
    out, us, _, _ = ul.correct(d)
    assert us == {'AAA.TO': 'AAA', 'BBB.TO': 'BBB'}
    x, y = _two(out, 'AAA', 'AAA.TO')
    assert x['revenue'].equals(y['revenue'])


def test_a_missing_figure_is_not_filled_and_none_is_blanked():
    a = _pair('AAA', 1.)
    us = (a['source'] == 'AAA').to_numpy()
    a.loc[us, 'inventory'], a.loc[us, 'totalDebt'], a.loc[~us, 'longTermDebt'] = np.nan, 0., np.nan
    d, kept = _all(a, BBB), ['inventory', 'totalDebt', 'longTermDebt']
    assert ul.correct(d)[0][kept].equals(d[kept])


def test_without_a_US_line_it_is_flagged_once_and_not_changed():
    lone = _pair('AAA', 1., us=False, figures=CAD + ['totalStockholdersEquity'])
    d = _all(lone, BBB, _pair('CCC', 2.3))
    out, records, _ = vr.repair_panel(d)
    f = records[(records['source'] == 'AAA.TO') & (records['rule'] == vr.CURRENCY)]
    assert list(f['status']) == [vr.FLAG] and 'no US line' in f['proof'].iloc[0] and '1.400 times' in f['proof'].iloc[0]
    pd.testing.assert_frame_equal(out.loc[out['source'] == 'AAA.TO', d.columns], d[d['source'] == 'AAA.TO'])


@pytest.mark.parametrize('what', ['two quarters', 'net income only', 'a rate nobody else shows', 'no rate'])
def test_without_a_US_line_there_is_no_flag_on_half_a_proof(what):
    both = ['netIncome', 'totalStockholdersEquity']
    lone = _pair('AAA', 1., us=False, figures=both[:1] if what == 'net income only' else both,
                 quarters=2 if what == 'two quarters' else 6,
                 fx=FX + .1 if what == 'a rate nobody else shows' else FX * 0 + 1. if what == 'no rate' else FX)
    assert not ul.correct(_all(lone, BBB, _pair('CCC', 2.3)))[3]


def test_a_backtest_uses_only_rows_public_then():
    d = _all(_pair('AAA', 1.), BBB)
    pub = lambda day: vr.repair_panel(d, as_of=day)[1]
    assert not (pub('2025-12-31')['rule'] == vr.CURRENCY).any()             # two such quarters public
    later = vr.repair_panel(d, as_of='2026-09-01')
    r = later[1][later[1]['rule'] == vr.CURRENCY]
    assert len(r) and r['period_end'].max() < '2026-09'
    new = (d['periodEndDate'] >= '2026-09-01')
    pd.testing.assert_frame_equal(later[0].loc[new, d.columns], d[new])


def test_the_yearly_check_compares_with_the_US_lines_yearly_rows(monkeypatch):
    d, seen = _all(_pair('AAA', 1.), BBB), {}
    monkeypatch.setattr(vr, '_years', lambda c, y: seen.update({c.source: None if y is None else set(y['source'])}))
    y = pd.DataFrame({'source': ['AAA', 'AAA.TO', 'BBB'], 'date': '2025-12-31', 'revenue': [1., 2., 3.]})
    vr.repair_panel(d, yearly=y)
    assert seen['AAA.TO'] == {'AAA'} == seen['AAA'] and seen['BBB.TO'] == {'BBB'}


def test_a_repair_that_fails_takes_the_copied_figures_back(monkeypatch):
    d = _all(_pair('AAA', 1.), BBB)
    real = vr._half_rows
    monkeypatch.setattr(vr, '_half_rows', lambda c: 1 / 0 if c.source == 'AAA.TO' else real(c))
    out, records, _ = vr.repair_panel(d)
    pd.testing.assert_frame_equal(out.loc[out['source'] == 'AAA.TO', d.columns], d[d['source'] == 'AAA.TO'], check_dtype=False)
    assert list(records.loc[records['source'] == 'AAA.TO', 'rule']) == ['repair_failed']


def test_a_failure_of_us_line_is_loud_and_the_other_repairs_go_on(monkeypatch, capsys, tmp_path):
    d = _all(_pair('AAA', 1.), BBB, _panel(source='CCC', weightedAverageShsOut={0: 230.}, weightedAverageShsOutDil={0: 230.}))
    monkeypatch.setattr(ul, 'correct', lambda *a: 1 / 0)
    s = vr.run(_dic(d), csv_path=str(tmp_path / 'r.csv'), profile_map={})
    assert 'failed' not in s and s['by_rule'][vr.CURRENCY] == (0, 0) and s['by_rule'][vr.SHARES] == (1, 1)
    assert 'TORONTO LISTINGS' in capsys.readouterr().out and s['flags']['repair_failed'] == (1, 1)
    assert 'ZeroDivisionError' in s['records'].query("rule == 'repair_failed'")['proof'].iloc[0]


def test_a_run_scores_the_listing_like_its_US_line(tmp_path):
    d = _dic(_all(_pair('AAA', 1.), BBB))
    s = vr.run(d, csv_path=str(tmp_path / 'r.csv'), profile_map={})
    assert s['by_rule'][vr.CURRENCY] == (12, 2) and s['stage1_cells'] and 'Canadian dollars labelled USD' in s['note']
    assert any('US line AAA' in x for x in vr.lines_for(s, 'AAA.TO')) and not vr.lines_for(s, 'AAA')
