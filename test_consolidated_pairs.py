"""Tests for consolidated_pairs.py -- parent / consolidated-subsidiary candidates and the
keep-the-higher-ranked rule for confirmed pairs.

WHOLLY OFFLINE and synthetic: every panel here is built in the test, every file goes to
`tmp_path`.  The real-data check (the 2026-12-15 run) is an offline script, not a test,
because that panel is not in the repo.
"""
import numpy as np
import pandas as pd
import pytest

import consolidated_pairs as cp
import fx_rates as fx
import findAllSectors as fas


# --------------------------------------------------------------------------- #
#  synthetic panel helpers                                                     #
# --------------------------------------------------------------------------- #
QUARTERS = pd.period_range('2019Q1', '2025Q4', freq='Q')          # 28 quarters


def _rows(source, revenue, currency, nci=0.0, equity=1e9, quarters=QUARTERS):
    out = []
    for q, r in zip(quarters, revenue):
        out.append({'source': source, 'date': q.start_time.strftime('%Y-%m-%d'),
                    'periodEndDate': q.end_time.strftime('%Y-%m-%d'),
                    'revenue': float(r), 'reportedCurrency': currency,
                    'minorityInterest': nci, 'totalStockholdersEquity': equity})
    return out


def _krw_fx(rate_path):
    """A dated KRW table: one rate per quarter end, from `rate_path` (USD per KRW)."""
    df = pd.DataFrame({'date': [q.end_time.normalize() for q in QUARTERS],
                       'currency': 'KRW', 'rate': rate_path})
    return cp.DatedFx(fx.PitFxTable(df))


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def _business(rng, n=len(QUARTERS), level=100.0, drift=0.01, vol=0.04, season=0.0):
    t = np.arange(n)
    g = np.cumsum(rng.normal(drift, vol, n))
    return level * np.exp(g) * (1 + season * np.sin(2 * np.pi * t / 4))


# --------------------------------------------------------------------------- #
#  revenue signal                                                              #
# --------------------------------------------------------------------------- #
def test_consolidated_subsidiary_in_another_currency_is_flagged(rng):
    """Parent (KRW) = its own business + the subsidiary's USD revenue converted at the dated
    rate; the parent carries NCI for the subsidiary's 1/3 float."""
    sub_usd = _business(rng, level=90e6)
    own_usd = 0.5 * sub_usd * np.exp(rng.normal(0, 0.03, len(QUARTERS)))
    krw = np.linspace(1 / 1150, 1 / 1400, len(QUARTERS))           # USD per KRW, drifting
    parent_krw = (sub_usd + own_usd) / krw
    sub_equity = 1.0e9                                              # USD
    parent_nci = (sub_equity / 3) / krw[-1]                          # KRW, 1/3 minority
    cdx = pd.DataFrame(_rows('PARENT.KS', parent_krw, 'KRW', nci=parent_nci, equity=2e12)
                       + _rows('SUB', sub_usd, 'USD', nci=0.0, equity=sub_equity))
    s = cp.revenue_overlap(cdx, 'PARENT.KS', 'SUB', _krw_fx(krw))
    assert s['presumed_parent'] == 'PARENT.KS' and s['presumed_subsidiary'] == 'SUB'
    assert s['n_overlap'] == len(QUARTERS)
    assert 0.6 < s['share_median'] < 0.7
    assert s['share_cv'] < 0.05
    assert s['corr_yoy'] > 0.8
    assert s['nci_consistent'] == 'yes'
    assert s['nci_implied_ownership'] == pytest.approx(2 / 3, abs=0.01)
    assert s['revenue_flag'] is True, s['revenue_reason']
    assert 'KRW' in s['fx_basis']


def test_independent_peers_with_shared_seasonality_are_not_flagged(rng):
    """Two unrelated companies sharing a strong seasonal pattern: QoQ growth correlates
    almost perfectly, YoY growth and the share do not -- which is why the rule uses YoY."""
    a = _business(rng, level=100, season=0.3)
    b = _business(rng, level=40, season=0.3)
    cdx = pd.DataFrame(_rows('A', a, 'USD', nci=50, equity=1000)
                       + _rows('B', b, 'USD', nci=0, equity=100))
    s = cp.revenue_overlap(cdx, 'A', 'B', cp.DatedFx())
    assert s['revenue_flag'] is False


def test_a_listed_subsidiary_needs_parent_NCI_to_hold_its_float(rng):
    """Identical revenue shape, but the parent reports NO minority interest: a listed
    subsidiary's float would have to appear there, so the pair is not a consolidation."""
    sub = _business(rng, level=50)
    parent = sub + 0.5 * sub * np.exp(rng.normal(0, 0.03, len(QUARTERS)))
    cdx = pd.DataFrame(_rows('P', parent, 'USD', nci=0.0, equity=5e9)
                       + _rows('S', sub, 'USD', nci=0.0, equity=1e9))
    s = cp.revenue_overlap(cdx, 'P', 'S', cp.DatedFx())
    assert s['share_cv'] < 0.05 and s['corr_yoy'] > 0.8
    assert s['nci_consistent'] == 'no'
    assert s['revenue_flag'] is False
    assert 'NCI' in s['revenue_reason']


def test_missing_NCI_abstains_rather_than_vetoes(rng):
    sub = _business(rng, level=50)
    parent = sub + 0.5 * sub * np.exp(rng.normal(0, 0.03, len(QUARTERS)))
    cdx = pd.DataFrame(_rows('P', parent, 'USD', nci=np.nan, equity=5e9)
                       + _rows('S', sub, 'USD', nci=0.0, equity=1e9))
    s = cp.revenue_overlap(cdx, 'P', 'S', cp.DatedFx())
    assert s['nci_consistent'] == 'unknown'
    assert s['revenue_flag'] is True


def test_a_drifting_share_is_not_steady(rng):
    sub = _business(rng, level=50)
    parent = sub * np.linspace(1.3, 4.0, len(QUARTERS))              # share falls 0.77 -> 0.25
    cdx = pd.DataFrame(_rows('P', parent, 'USD', nci=1e9, equity=5e9)
                       + _rows('S', sub, 'USD', equity=1e9))
    s = cp.revenue_overlap(cdx, 'P', 'S', cp.DatedFx())
    assert s['share_cv'] > cp.SHARE_CV_MAX
    assert s['revenue_flag'] is False


def test_too_few_overlapping_quarters_is_not_scored(rng):
    q = QUARTERS[-6:]
    cdx = pd.DataFrame(_rows('P', _business(rng, n=6), 'USD', quarters=q)
                       + _rows('S', _business(rng, n=6, level=40), 'USD', quarters=q))
    s = cp.revenue_overlap(cdx, 'P', 'S', cp.DatedFx())
    assert s['n_overlap'] == 6 and s['revenue_flag'] is False


def test_a_quarter_with_no_dated_FX_is_dropped_not_converted_at_another_years_rate(rng):
    """Cross-currency with a dated table that stops halfway and NO spot: the later quarters
    must be dropped, so the overlap shrinks rather than being filled with a wrong rate."""
    half = QUARTERS[:14]
    df = pd.DataFrame({'date': [q.end_time.normalize() for q in half],
                       'currency': 'KRW', 'rate': 1 / 1200})
    f = cp.DatedFx(fx.PitFxTable(df))
    sub = _business(rng, level=90e6)
    cdx = pd.DataFrame(_rows('P.KS', 1.5 * sub * 1200, 'KRW', nci=1e12, equity=2e12)
                       + _rows('S', sub, 'USD', equity=1e9))
    s = cp.revenue_overlap(cdx, 'P.KS', 'S', f)
    assert s['n_overlap'] == 14


def test_spot_fills_only_quarters_just_before_the_spot_quote():
    f = cp.DatedFx(None, {'KRW': 0.0007}, '2026-12-15')
    assert f.rate('KRW', '2026-09-30') == 0.0007          # 76 days
    assert f.rate('KRW', '2025-12-31') is None            # a year earlier: never
    assert f.rate('USD', '2001-01-01') == 1.0


def test_year_on_year_uses_the_period_index_not_row_position(rng):
    """Drop one quarter: YoY points must pair q with q-4 by PERIOD, so the count falls by
    the two pairs that lose a partner, not by a positional shift."""
    sub = _business(rng, level=50)
    parent = 1.5 * sub
    keep = [i for i in range(len(QUARTERS)) if i != 10]
    q = QUARTERS[keep]
    cdx = pd.DataFrame(_rows('P', parent[keep], 'USD', nci=1e9, equity=5e9, quarters=q)
                       + _rows('S', sub[keep], 'USD', equity=1e9, quarters=q))
    s = cp.revenue_overlap(cdx, 'P', 'S', cp.DatedFx())
    assert s['n_yoy'] == (len(QUARTERS) - 4) - 2
    assert s['corr_yoy'] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
#  description signal                                                          #
# --------------------------------------------------------------------------- #
DDI_DESC = ('DoubleDown Interactive Co., Ltd. develops and publishes digital games on mobile '
            'and web-based platforms. The company was founded in 2008 and is headquartered in '
            'Seoul, South Korea. DoubleDown Interactive Co., Ltd. operates as a subsidiary of '
            'DoubleU Games Co., Ltd.')


def test_name_core_strips_legal_forms():
    assert cp.name_core('DoubleU Games Co., Ltd.') == 'doubleu games'
    assert cp.name_core('Heineken Holding N.V.') == 'heineken'
    assert cp.name_core('Hafnia Limited') == 'hafnia'


def test_description_names_the_parent_with_relationship_language():
    st, snip = cp.description_mention(DDI_DESC, 'DoubleU Games Co., Ltd.', 'DoubleDown Interactive Co., Ltd.')
    assert st == 'mention+relationship'
    assert 'subsidiary' in snip


def test_mention_without_ownership_language_is_weaker():
    desc = 'Acme Widgets Inc. sells widgets to Northwind Traders and other retailers.'
    st, _ = cp.description_mention(desc, 'Northwind Traders Corp', 'Acme Widgets Inc.')
    assert st == 'mention'


def test_no_mention():
    st, _ = cp.description_mention(DDI_DESC, 'Scorpio Tankers Inc.')
    assert st == 'no mention'


def test_generic_or_short_names_are_not_searched():
    """A one-word generic name would match half the descriptions in the universe."""
    desc = 'The company provides global energy services and is a subsidiary of a holding.'
    assert cp.description_mention(desc, 'Global Inc.')[0] == 'unavailable'
    assert cp.description_mention(desc, 'Energy Corp')[0] == 'unavailable'
    assert cp.description_mention(desc, 'ABC Ltd')[0] == 'unavailable'


def test_match_is_on_whole_words():
    desc = 'Subsidiary of Petrofacility Holdings.'
    assert cp.description_mention(desc, 'Petro Ltd')[0] == 'no mention'       # not a prefix hit
    assert cp.description_mention(desc, 'Petr Ltd')[0] == 'unavailable'       # too short to search
    assert cp.description_mention(desc, 'Petrofac Ltd')[0] == 'no mention'     # not a substring hit


def test_missing_descriptions_read_unavailable_never_no_mention():
    assert cp.description_signal('A', 'B', {}, {'A': 'Alpha Co', 'B': 'Bravo Co'})[0] == 'unavailable'
    assert cp.description_signal('A', 'B', {'C': 'x'}, {'A': 'Alphabeta Co', 'B': 'Bravissimo Co'})[0] \
        == 'unavailable'


def test_description_signal_checks_both_directions():
    names = {'192080.KS': 'DoubleU Games Co., Ltd.', 'DDI': 'DoubleDown Interactive Co., Ltd.'}
    st, direction, _ = cp.description_signal('192080.KS', 'DDI', {'DDI': DDI_DESC}, names)
    assert st == 'mention+relationship'
    assert direction == 'DDI names 192080.KS'


# --------------------------------------------------------------------------- #
#  detector + report                                                           #
# --------------------------------------------------------------------------- #
def test_detector_reports_only_flagged_pairs_with_both_signals(rng):
    sub = _business(rng, level=50)
    parent = sub + 0.5 * sub * np.exp(rng.normal(0, 0.03, len(QUARTERS)))
    other = _business(rng, level=70, season=0.2)
    cdx = pd.DataFrame(_rows('P', parent, 'USD', nci=4e8, equity=5e9)
                       + _rows('S', sub, 'USD', equity=1e9)
                       + _rows('X', other, 'USD', equity=1e9))
    names = {'P': 'Parentco Holdings', 'S': 'Subsidco Inc', 'X': 'Unrelated Widgets'}
    descs = {'S': 'Subsidco Inc makes things. It is a majority-owned subsidiary of Parentco Holdings.'}
    df = cp.detect_candidates(['P', 'X', 'S'], cdx, names, descs, cp.DatedFx(), pool='general')
    assert list(df.columns) == cp.REPORT_COLUMNS
    assert len(df) == 1
    r = df.iloc[0]
    assert (r['source_hi'], r['rank_hi'], r['source_lo'], r['rank_lo']) == ('P', 1, 'S', 3)
    assert bool(r['revenue_flag']) and r['description_signal'] == 'mention+relationship'
    assert r['evidence_strength'] == 'strong'
    assert not r['confirmed'] and 'needs human confirmation' in r['action']


def test_a_bare_mention_does_not_open_a_row_but_a_relationship_mention_does(rng):
    cdx = pd.DataFrame(_rows('A', _business(rng, level=100, season=0.3), 'USD', equity=1e9)
                       + _rows('B', _business(rng, level=40, season=0.3), 'USD', equity=1e9))
    names = {'A': 'Alphacorp Industries', 'B': 'Bravotech Systems'}
    bare = {'A': 'Alphacorp Industries competes with Bravotech Systems in widgets.'}
    rel = {'A': 'Alphacorp Industries is a majority-owned subsidiary of Bravotech Systems.'}
    assert cp.detect_candidates(['A', 'B'], cdx, names, bare, cp.DatedFx()).empty
    df = cp.detect_candidates(['A', 'B'], cdx, names, rel, cp.DatedFx())
    assert len(df) == 1 and not bool(df.iloc[0]['revenue_flag'])
    assert df.iloc[0]['description_direction'] == 'A names B'


def test_strength_is_weak_when_the_level_change_slope_says_percent_comovement(rng):
    """A small 'subsidiary' that co-moves in PERCENT with a big company (slope ~1/share) is
    still listed if the rule passes, but marked weak; a real slice (slope ~1) is strong."""
    base = _business(rng, level=100)
    big = base * np.exp(rng.normal(0, 0.005, len(QUARTERS)))
    small = 0.15 * base * np.exp(rng.normal(0, 0.005, len(QUARTERS)))
    cdx = pd.DataFrame(_rows('BIG', big, 'USD', nci=5e8, equity=5e9)
                       + _rows('SMALL', small, 'USD', equity=1e9))
    df = cp.detect_candidates(['BIG', 'SMALL'], cdx, {}, {}, cp.DatedFx())
    assert len(df) == 1 and df.iloc[0]['delta_slope'] > 4
    assert df.iloc[0]['evidence_strength'] == 'weak'


def test_report_writer_replaces_this_pools_rows_and_keeps_the_others(tmp_path):
    path = str(tmp_path / 'ConsolidatedPairCandidates_2026-12-15.csv')
    row = lambda pool, a: pd.DataFrame([{c: None for c in cp.REPORT_COLUMNS}]).assign(
        pool=pool, source_hi=a)
    cp.write_candidates_csv(row('general', 'A'), 'general', path)
    cp.write_candidates_csv(row('Mining', 'M'), 'Mining', path)
    cp.write_candidates_csv(row('general', 'B'), 'general', path)       # re-run of general
    out = pd.read_csv(path)
    assert sorted(zip(out['pool'], out['source_hi'])) == [('Mining', 'M'), ('general', 'B')]
    cp.write_candidates_csv(pd.DataFrame(columns=cp.REPORT_COLUMNS), 'Mining', path)
    assert list(pd.read_csv(path)['pool']) == ['general']


# --------------------------------------------------------------------------- #
#  confirmed pairs -- keep the higher-ranked member                            #
# --------------------------------------------------------------------------- #
def test_keep_higher_ranked_drops_the_lower_member_wherever_it_sits():
    groups = cp._components([('DDI', '192080.KS')])
    kept, dropped = cp.keep_higher_ranked(['TNK', '192080.KS', 'HAFN', 'DDI', 'X'], groups)
    assert kept == ['TNK', '192080.KS', 'HAFN', 'X']
    assert dropped == [('DDI', '192080.KS')]
    # order of the pair in the file does not matter; the RANKING decides who stays
    kept, dropped = cp.keep_higher_ranked(['DDI', 'A', '192080.KS'], groups)
    assert kept == ['DDI', 'A'] and dropped == [('192080.KS', 'DDI')]


def test_subsidiary_stays_when_the_parent_is_not_in_the_ranking():
    groups = cp._components([('P', 'S')])
    assert cp.keep_higher_ranked(['A', 'S', 'B'], groups) == (['A', 'S', 'B'], [])


def test_chains_and_multi_subsidiary_parents_are_one_business():
    groups = cp._components([('P', 'S1'), ('P', 'S2'), ('S2', 'SS')])
    assert len(groups) == 1
    kept, dropped = cp.keep_higher_ranked(['S2', 'X', 'SS', 'P', 'S1'], groups)
    assert kept == ['S2', 'X']
    assert sorted(dropped) == [('P', 'S2'), ('S1', 'S2'), ('SS', 'S2')]


def test_apply_confirmed_filters_the_frame_and_preserves_order():
    pr = pd.DataFrame({'source': ['A', 'P', 'B', 'S', 'C'], 'AggScore': [5, 4, 3, 2, 1]})
    out, dropped = cp.apply_confirmed(pr, cp._components([('S', 'P')]))
    assert out['source'].tolist() == ['A', 'P', 'B', 'C']
    assert out.index.tolist() == [0, 1, 2, 3]
    assert dropped == [('S', 'P')]
    same, none = cp.apply_confirmed(pr, [])
    assert same is pr and none == []


def test_load_confirmed_reads_the_pinned_file(tmp_path):
    p = tmp_path / 'ConsolidatedPairsConfirmed.csv'
    p.write_text('# comment line\nsource_a,source_b,relation,confirmed_by,confirmed_on,note\n'
                 '192080.KS,DDI,parent/subsidiary,Stefan,2026-12-15,~67% owned\n'
                 ',,,,,blank row ignored\n', encoding='utf-8')
    assert cp.load_confirmed(str(p)) == [{'192080.KS', 'DDI'}]
    assert cp.load_confirmed(str(tmp_path / 'absent.csv')) == []


def test_run_in_ranking_reports_the_confirmed_pair_and_then_removes_it(tmp_path, rng):
    sub = _business(rng, level=50)
    parent = sub + 0.5 * sub * np.exp(rng.normal(0, 0.03, len(QUARTERS)))
    cdx = pd.DataFrame(_rows('P', parent, 'USD', nci=4e8, equity=5e9)
                       + _rows('S', sub, 'USD', equity=1e9)
                       + _rows('X', _business(rng, level=70, season=0.2), 'USD', equity=1e9))
    conf = tmp_path / 'conf.csv'
    conf.write_text('source_a,source_b\nS,P\n', encoding='utf-8')
    rep = tmp_path / 'ConsolidatedPairCandidates_test.csv'
    pr = pd.DataFrame({'source': ['P', 'X', 'S'], 'AggScore': [3.0, 2.0, 1.0]})
    out, dropped, cands = cp.run_in_ranking(pr, cdx, {}, 'general', confirmed_path=str(conf),
                                            report_path=str(rep), descriptions={},
                                            fx=cp.DatedFx())
    assert len(cands) == 1
    assert out['source'].tolist() == ['P', 'X']
    assert dropped == [('S', 'P')]
    written = pd.read_csv(rep)
    members = written[written['action'] == cp.PRESENT_ACTION]
    assert sorted(members['source_hi']) == ['P', 'S']          # membership lines for spans
    written = written[written['action'] != cp.PRESENT_ACTION]
    assert len(written) == 1 and bool(written.iloc[0]['confirmed'])
    assert written.iloc[0]['description_signal'] == 'unavailable'


def test_a_point_in_time_pass_applies_confirmed_pairs_without_detecting_or_writing(tmp_path):
    conf = tmp_path / 'conf.csv'
    conf.write_text('source_a,source_b\nS,P\n', encoding='utf-8')
    rep = tmp_path / 'never.csv'
    pr = pd.DataFrame({'source': ['P', 'X', 'S'], 'AggScore': [3.0, 2.0, 1.0]})
    out, dropped, cands = cp.run_in_ranking(pr, None, {}, 'general', confirmed_path=str(conf),
                                            report_path=str(rep), detect=False)
    assert out['source'].tolist() == ['P', 'X'] and cands is None
    assert not rep.exists()


def test_absent_confirmed_file_is_said_out_loud(tmp_path, capsys):
    pr = pd.DataFrame({'source': ['P', 'S']})
    out, dropped, _ = cp.run_in_ranking(pr, None, {}, 'Mining',
                                        confirmed_path=str(tmp_path / 'absent.csv'),
                                        detect=False)
    assert dropped == [] and 'FILE ABSENT' in capsys.readouterr().out


def test_parent_NCI_larger_than_the_whole_subsidiary_is_uninformative_not_a_pass(rng):
    sub = _business(rng, level=50)
    parent = sub + 0.5 * sub * np.exp(rng.normal(0, 0.03, len(QUARTERS)))
    cdx = pd.DataFrame(_rows('P', parent, 'USD', nci=4e9, equity=5e10)
                       + _rows('S', sub, 'USD', equity=1e9))
    s = cp.revenue_overlap(cdx, 'P', 'S', cp.DatedFx())
    assert s['nci_consistent'] == 'uninformative' and s['revenue_flag'] is True


def test_the_real_listing_name_matches_however_the_description_spaces_it():
    """The Tickers name is 'DoubleUGames Co., Ltd.' (one word); a description writes
    'DoubleU Games'.  Both directions of spacing must match."""
    assert cp.description_mention(DDI_DESC, 'DoubleUGames Co., Ltd.')[0] == 'mention+relationship'
    desc = 'Acme is a majority-owned subsidiary of DoubleUGames.'
    assert cp.description_mention(desc, 'DoubleU Games Co., Ltd.')[0] == 'mention+relationship'
    names = {'192080.KS': 'DoubleUGames Co., Ltd.', 'DDI': 'DoubleDown Interactive Co., Ltd.'}
    alt = {'192080.KS': 'DoubleU Games Co., Ltd.'}
    assert cp.description_signal('192080.KS', 'DDI', {'DDI': DDI_DESC}, names, alt)[0] \
        == 'mention+relationship'


class _RaisingFx(object):
    def rate(self, currency, when):
        raise ValueError('malformed FxRatesHistorical')


def test_REVIEW_F1_a_raising_FX_still_removes_the_confirmed_pair(tmp_path, capsys):
    """The reviewer's reproduction: detection raised inside run_in_ranking before the
    confirmed pairs were applied, so both members stayed.  Removal must not depend on it."""
    conf = tmp_path / 'conf.csv'
    conf.write_text('source_a,source_b\n192080.KS,DDI\n', encoding='utf-8')
    q = QUARTERS
    cdx = pd.DataFrame(_rows('192080.KS', np.linspace(1e11, 2e11, len(q)), 'KRW', nci=1e11)
                       + _rows('DDI', np.linspace(7e7, 9e7, len(q)), 'USD'))
    pr = pd.DataFrame({'source': ['TNK', '192080.KS', 'HAFN', 'DDI']})
    out, dropped, cands = cp.run_in_ranking(pr, cdx, {}, 'general', confirmed_path=str(conf),
                                            report_path=str(tmp_path / 'r.csv'),
                                            descriptions={}, fx=_RaisingFx())
    assert out['source'].tolist() == ['TNK', '192080.KS', 'HAFN']
    assert dropped == [('DDI', '192080.KS')] and cands is None
    assert 'DETECTION FAILED' in capsys.readouterr().err


def test_dated_confirmed_rows_apply_only_inside_their_window(tmp_path):
    p = tmp_path / 'conf.csv'
    p.write_text('source_a,source_b,valid_from,valid_to\n'
                 'P,S,2021-07-01,\n'
                 'A,B,,2020-12-31\n'
                 'X,Y,,\n', encoding='utf-8')
    as_sets = lambda d: sorted(sorted(g) for g in cp.load_confirmed(str(p), as_of=d))
    assert as_sets('2020-06-30') == [['A', 'B'], ['X', 'Y']]
    assert as_sets('2021-07-01') == [['P', 'S'], ['X', 'Y']]
    assert as_sets('2026-12-15') == [['P', 'S'], ['X', 'Y']]
    pr = pd.DataFrame({'source': ['P', 'S']})
    out, dropped, _ = cp.run_in_ranking(pr, None, {}, 'g', confirmed_path=str(p),
                                        detect=False, as_of='2020-01-01')
    assert dropped == [] and out['source'].tolist() == ['P', 'S']


def test_the_seed_row_is_confirmed_and_applied():
    groups = cp.load_confirmed()
    assert {'192080.KS', 'DDI'} in groups
    raw = open(cp.os.path.join(cp._MODULE_DIR, cp.CONFIRMED_FILE), encoding='utf-8').read()
    assert "Stefán (approved collapsing this pair 2026-12-15)" in raw


def test_a_confirmed_pair_split_across_pools_gets_a_line_in_the_report(tmp_path):
    conf = tmp_path / 'conf.csv'
    conf.write_text('source_a,source_b\nP,S\n', encoding='utf-8')
    rep = str(tmp_path / 'rep.csv')
    kw = dict(confirmed_path=str(conf), report_path=rep, descriptions={}, fx=cp.DatedFx())
    cdx = pd.DataFrame(columns=['source', 'date', 'revenue'])
    cp.run_in_ranking(pd.DataFrame({'source': ['P', 'A']}), cdx, {}, 'general', **kw)
    cp.run_in_ranking(pd.DataFrame({'source': ['S', 'B']}), cdx, {}, 'Mining', **kw)
    cp.run_in_ranking(pd.DataFrame({'source': ['S', 'B']}), cdx, {}, 'Mining', **kw)   # re-run
    df = pd.read_csv(rep)
    span = df[df['action'] == cp.SPAN_ACTION]
    assert len(span) == 1
    r = span.iloc[0]
    assert (r['pool'], r['source_hi'], r['source_lo']) == ('Mining|general', 'P', 'S')


# --------------------------------------------------------------------------- #
#  description capture (findAllSectors)                                        #
# --------------------------------------------------------------------------- #
def test_description_is_a_declared_capture_field_so_the_maps_rebuild():
    assert 'description' in fas.PROFILE_CAPTURE_FIELDS


def test_profile_build_writes_descriptions_to_their_own_merged_artifact(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pd.to_pickle({'OLD': {'description': 'kept from an earlier build', 'companyName': 'Old Co'},
                  'AAA': {'description': 'stale text', 'companyName': 'AAA Corp'}},
                 'descriptiondic_fmp_2026-01-01.pickle')
    rows = [{'symbol': 'AAA', 'sector': 'Technology', 'industry': 'Software',
             'companyName': 'AAA Corp',
             'description': 'AAA Corp is a subsidiary of BBB Holdings.'},
            {'symbol': 'BBB', 'sector': 'Technology', 'industry': 'Software',
             'description': ''}]
    monkeypatch.setattr(fas, '_fetch_profiles_batched', lambda *a, **k: (rows, 1, True, set()))
    fas.buildSectorIndustryMaps(['AAA', 'BBB'], 'https://x/', 'KEY')
    newest = sorted(tmp_path.glob('descriptiondic_fmp_*.pickle'))[-1]
    d = cp.load_descriptions(str(newest))
    assert d['AAA'] == 'AAA Corp is a subsidiary of BBB Holdings.'
    assert d['OLD'] == 'kept from an earlier build'
    assert 'BBB' not in d                                   # empty text is not captured
    assert cp.load_profile_names(str(newest)) == {'AAA': 'AAA Corp', 'OLD': 'Old Co'}
    # the volavg entry did not grow a free-text field
    va = pd.read_pickle(sorted(tmp_path.glob('volavgdic_fmp_*.pickle'))[-1])
    assert 'description' not in va['AAA']
