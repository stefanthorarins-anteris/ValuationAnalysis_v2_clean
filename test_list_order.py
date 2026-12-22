"""`list_order` (Stefán, 2026-12-22): one setting orders the general list -- old filter 3
(AggScore), filter 1 (stage-1 score) or the new filter 3.  This file covers the first two and what
all three share; `test_new_filter3.py` covers the new score.  In the helpers `on=True` is FILTER1
and `on=False` is OLD_FILTER3.  The scorer tests run the REAL `postBoRank.postBoScoreRanking` and the REAL
`stage2_pit.reproduce_pit_top`; only the per-name metric values are planted."""
import ast
import contextlib
import inspect
import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, 'baseline_tools')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import adhoc_penalty as ap
import list_order as lo
import postBoRank as pbr

#  Stage-1 order A..H (F and G tie; so do B and C, up to float noise).  Quality `q` drives every
#  planted metric, so AggScore runs the other way: H is its best name and A its worst.
NAMES = list('ABCDEFGH')
STAGE1 = dict(A=14.0, B=13.5, C=13.5 + 1.8e-15, D=13.0, E=12.5, F=12.0, G=12.0, H=11.0)
QUALITY = {s: float(i) for i, s in enumerate(NAMES)}


def _bstop(scores=STAGE1, names=NAMES):
    return pd.DataFrame({'score': [scores[s] for s in names], 'source': names}, dtype=object)


def _cdx(names=NAMES, n=8, clones=()):
    """Eight quarters per name.  `clones` is a pair of lines carrying ONE issuer's figures."""
    rows = []
    for i, s in enumerate(names):
        k = names.index(clones[0]) if s in clones else i
        for q in range(n):
            rows.append({'source': s, 'date': pd.Timestamp('2026-09-30') - pd.DateOffset(months=3 * q),
                         'period': 'Q%d' % (4 - q % 4), 'reportedCurrency': 'USD',
                         'marketCap': 1e9 * (k + 1) + 1e6 * q, 'marketCap_usd': 1e9 * (k + 1) + 1e6 * q,
                         'price': 10.0 + k, 'weightedAverageShsOut': 1e8 + 7919 * k,
                         'revenue': 1e8 * (k + 1) + 1e5 * q, 'netIncome': 1e7 * (k + 1) + 1e4 * q,
                         'totalAssets': 1e9 * (k + 1) + 3e5 * q})
    return pd.DataFrame(rows)


def _plant(monkeypatch, quality=QUALITY):
    """Every Stage-2 metric of a name := its quality (sign-corrected by weight), no DCF call."""
    weights = pbr._weight_vector()

    def _fake(ticker, tempcdx, dcf, bstop, nq, cntr, bm, new, frame, **kw):
        row = frame['source'] == ticker
        for c in frame.columns:
            if c != 'source':
                frame.loc[row, c] = quality[ticker] * (-1.0 if weights.get(c, 0) < 0 else 1.0)

    monkeypatch.setattr(pbr, '_compute_ticker_metrics', _fake)
    monkeypatch.setattr(pbr, '_fetch_ticker_dcf', lambda *a: (pd.DataFrame(), False, None, None))
    import consolidated_pairs as cp
    monkeypatch.setattr(cp, 'load_confirmed', lambda *a, **k: [])


@pytest.fixture(autouse=True)
def _evidence_to_tmp(tmp_path, monkeypatch):
    import transfer_utils as tu
    monkeypatch.setattr(tu, 'EVIDENCE_DIR', str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _rank(monkeypatch, on, pool='general', bstop=None, cdx=None, book=None, quality=QUALITY, **kw):
    monkeypatch.setattr(lo, 'GENERAL_ORDER', lo.FILTER1 if on else lo.OLD_FILTER3)
    _plant(monkeypatch, quality)
    bstop = _bstop() if bstop is None else bstop
    cdx = _cdx() if cdx is None else cdx
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rd = pbr.postBoScoreRanking(pd.DataFrame({'source': bstop['source']}), bstop, cdx, 'X', '',
                                    names={}, pool_label=pool, penalty_book=book,
                                    as_of='2026-12-15', **kw)
    return rd, out.getvalue()


def _same(a, b):
    pd.testing.assert_frame_equal(a, b, check_exact=True)


# ---- the switch ------------------------------------------------------------ #
def test_the_setting_ships_as_the_new_filter_3_and_covers_only_the_general_pool(monkeypatch):
    import carveOut as co
    assert lo.GENERAL_ORDER == lo.NEW_FILTER3
    assert lo.order_for('general') == lo.order_for(None) == lo.NEW_FILTER3
    assert {lo.order_for(c) for c in co.SIDE_COHORTS} == {lo.OLD_FILTER3}
    monkeypatch.setattr(lo, 'GENERAL_ORDER', 'filter 1')
    with pytest.raises(lo.ListOrderError, match='unknown list order'):
        lo.order_for('general')


def test_ON_the_real_scorer_publishes_the_general_list_in_stage1_order(monkeypatch):
    rd, log = _rank(monkeypatch, True)
    #  B/C and F/G tie on stage-1; the higher AggScore (C, G) goes first.
    assert list(rd['postRank']['source']) == list('ACBDEGFH')
    assert list(rd['postRank_predupe']['source']) == list('ACBDEGFH')
    assert rd['postRank'][lo.STAGE1_COLUMN].tolist() == [STAGE1[s] for s in 'ACBDEGFH']
    assert rd['list_order']['rule'] == lo.ORDER_BASIS
    assert 'LIST ORDER [general]' in log and 'only within a tie on the stage-1 score' in log


def test_OFF_is_the_AggScore_order_with_no_new_column_key_or_line(monkeypatch):
    rd, log = _rank(monkeypatch, False)
    assert list(rd['postRank']['source']) == list('HGFEDCBA')
    assert lo.STAGE1_COLUMN not in rd['postRank'].columns
    assert 'list_order' not in rd and 'LIST ORDER' not in log


def test_ON_changes_the_order_and_NOTHING_that_filter_3_computed(monkeypatch):
    off, _ = _rank(monkeypatch, False)
    on, _ = _rank(monkeypatch, True)
    assert set(on) - set(off) == {'list_order'}
    a = off['postRank'].set_index('source').sort_index()
    b = on['postRank'].drop(columns=[lo.STAGE1_COLUMN]).set_index('source').sort_index()
    _same(a, b)
    #  Stage-2's own frame stays as it was: AggScore-descending, no stage-1 column.
    _same(off['psmdf_normalized'], on['psmdf_normalized'])
    assert on['psmdf_normalized']['AggScore'].is_monotonic_decreasing
    assert pbr.metric_basis_of(on['postRank']) == pbr.BASIS_Z_TIMES_W


def test_a_side_list_is_identical_with_the_switch_on_and_off(monkeypatch):
    off, log_off = _rank(monkeypatch, False, pool='REIT')
    on, log_on = _rank(monkeypatch, True, pool='REIT')
    _same(off['postRank'], on['postRank'])
    assert set(on) == set(off) and log_on == log_off
    assert list(on['postRank']['source']) == list('HGFEDCBA')


def test_a_soft_penalty_lowers_AggScore_and_moves_a_name_only_within_a_stage1_tie_when_ON(monkeypatch):
    def book():
        b = ap.PenaltyBook()
        b.add('G', 'test:check', 'planted', 500.0, pool='general')
        return b
    plain, _ = _rank(monkeypatch, True)
    pen, log = _rank(monkeypatch, True, book=book())
    agg = lambda r: r['postRank'].set_index('source')['AggScore']
    assert agg(pen)['G'] < agg(plain)['G'] - 1.0
    #  G loses the AggScore TIE-BREAK against F, as the log says it can; nobody else moves.
    assert 'only within a tie' in log
    assert list(pen['postRank']['source']) == list('ACBDEFGH')
    assert '1 of 8 name(s)' in log and pen['list_order']['n_with_soft_penalty'] == 1
    off, _ = _rank(monkeypatch, False, book=book())
    assert list(off['postRank']['source'])[-1] == 'G'


# ---- ties ------------------------------------------------------------------ #
def _ranked(rows):
    return pd.DataFrame(rows, columns=['source', 'AggScore'])


def test_ties_break_by_AggScore_then_ticker_whatever_the_input_order():
    s1 = {'ZZ': 5.0, 'AA': 5.0, 'MM': 5.0, 'TOP': 6.0}
    rows = [('ZZ', 0.2), ('AA', 0.2), ('MM', 0.9), ('TOP', -1.0)]
    for perm in (rows, rows[::-1], rows[2:] + rows[:2]):
        assert list(lo.order_by_stage1(_ranked(perm), s1)['source']) == ['TOP', 'MM', 'AA', 'ZZ']


def test_float_noise_in_equal_scores_does_not_decide_the_order():
    a, b = 0.1 + 0.2, 0.3
    assert a > b
    out = lo.order_by_stage1(_ranked([('NOISE', 0.1), ('BETTER', 0.5)]), {'NOISE': a, 'BETTER': b})
    assert list(out['source']) == ['BETTER', 'NOISE']


def test_order_by_stage1_does_not_mutate_its_input():
    df = _ranked([('A', 1.0), ('B', 2.0)])
    before = df.copy()
    lo.order_by_stage1(df, {'A': 1.0, 'B': 2.0})
    _same(df, before)


# ---- issuer de-duplication and confirmed pairs ------------------------------- #
def test_dedup_follows_the_published_order(monkeypatch):
    """D and H are one issuer.  ON it takes D's place (4th by stage-1), OFF it takes H's (1st by
    AggScore).  The surviving ticker is `dedup_ranked`'s canonical line either way."""
    cdx = _cdx(clones=('D', 'H'))
    on, _ = _rank(monkeypatch, True, cdx=cdx)
    off, _ = _rank(monkeypatch, False, cdx=cdx)
    assert len(on['issuer_dupes_dropped']) == len(off['issuer_dupes_dropped']) == 1
    surv = on['issuer_dupes_dropped'][0][1]
    assert surv == off['issuer_dupes_dropped'][0][1] and surv in ('D', 'H')
    assert list(on['postRank']['source']) == ['A', 'C', 'B', surv, 'E', 'G', 'F']
    assert list(off['postRank']['source']) == [surv, 'G', 'F', 'E', 'C', 'B', 'A']


def test_a_confirmed_pair_keeps_the_member_that_is_higher_in_the_PUBLISHED_order(monkeypatch):
    import consolidated_pairs as cp
    kept = {}
    for on in (True, False):
        _plant(monkeypatch)
        monkeypatch.setattr(lo, 'GENERAL_ORDER', lo.FILTER1 if on else lo.OLD_FILTER3)
        monkeypatch.setattr(cp, 'load_confirmed', lambda *a, **k: [frozenset({'A', 'H'})])
        with contextlib.redirect_stdout(io.StringIO()):
            rd = pbr.postBoScoreRanking(pd.DataFrame({'source': NAMES}), _bstop(), _cdx(), 'X', '',
                                        names={}, pool_label='general', as_of='2026-12-15')
        kept[on] = rd['consolidated_dropped']
    assert kept == {True: [('H', 'A')], False: [('A', 'H')]}


# ---- a missing stage-1 score ------------------------------------------------- #
@pytest.mark.parametrize('bad', [np.nan, None, np.inf, 'n/a'])
def test_a_missing_stage1_score_STOPS_the_run_before_any_scoring(monkeypatch, bad):
    top = _bstop()
    top.loc[3, 'score'] = bad
    with pytest.raises(lo.ListOrderError, match='1 name.*D'):
        _rank(monkeypatch, True, bstop=top)
    monkeypatch.setattr(pbr, '_compute_ticker_metrics',
                        lambda *a, **k: pytest.fail('scored before the check'))
    with pytest.raises(lo.ListOrderError):
        pbr.postBoScoreRanking(pd.DataFrame({'source': NAMES}), top, _cdx(), 'X', '',
                               pool_label='general')
    #  OFF does not need the score to order the list.
    rd, _ = _rank(monkeypatch, False, bstop=top)
    assert len(rd['postRank']) == 8


def test_missing_column_repeated_name_and_unknown_ranked_name_all_raise():
    with pytest.raises(lo.ListOrderError, match='no source/score column'):
        lo.stage1_scores(pd.DataFrame({'source': ['A']}))
    with pytest.raises(lo.ListOrderError, match='twice: A'):
        lo.stage1_scores(pd.DataFrame({'source': ['A', 'A'], 'score': [1, 2]}))
    with pytest.raises(lo.ListOrderError, match='1 ranked name.*B'):
        lo.order_by_stage1(_ranked([('A', 1.0), ('B', 1.0)]), {'A': 1.0})


def test_postBo_does_not_catch_the_failure():
    """The general `postBoScoreRanking` call sits outside every try block in `postBoWrapper`."""
    import postBo as pb
    tree = ast.parse(inspect.getsource(pb.postBoWrapper))
    def general(n):
        return (isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'postBoScoreRanking'
                and any(k.arg == 'pool_label' and getattr(k.value, 'value', None) == 'general'
                        for k in n.keywords))
    assert sum(general(n) for n in ast.walk(tree)) == 1
    assert not any(general(n) for t in ast.walk(tree) if isinstance(t, ast.Try) for n in ast.walk(t))


# ---- consumers --------------------------------------------------------------- #
def _published(on):
    df = _ranked([('A', -0.5), ('B', 0.7)])
    df['adhocPenalty'] = [-0.02, 0.0]
    df[pbr.ROR_COLUMN] = [2.0, 1.0]
    return lo.order_by_stage1(df, {'A': 9.0, 'B': 8.0}) if on else df.iloc[::-1].reset_index(drop=True)


def test_the_market_cap_bands_and_the_general_top_n_keep_the_published_order():
    import carveOut as co
    import postBo as pb
    pub = _published(True)
    r = co.partition_by_marketcap(pub, _cdx(['A', 'B']), {})
    assert list(r['bands']['General']['source']) == ['A', 'B']
    assert lo.order_of(r['bands']['General']) == lo.FILTER1
    assert list(pb.generalTopN(pub, None, 20)['source']) == ['A', 'B']


def test_the_reach_check_does_not_claim_the_shipped_shortlist_when_AggScore_is_information(capsys):
    df = pd.DataFrame({'source': list('abcdefghij'), 'AggScore': np.linspace(0.1, 0.0, 10)})
    diag = [{'pool': 'general', 'reach_w_x_max_zeta': 9.0, 'column': 'c', 'weight': 1.0, 'max_abs_zeta': 9.0}]
    pbr.single_column_reach_check(df, pool_label='general', top_n=2, diag=diag)
    assert 'SHIPPED shortlist' in capsys.readouterr().out
    pbr.single_column_reach_check(df, pool_label='general', top_n=2, diag=diag, agg_sets_order=False)
    out = capsys.readouterr().out
    assert 'SHIPPED shortlist' not in out and 'information only' in out


def test_the_rank_regression_leaves_the_stage1_score_out(capsys):
    import postBo as pb
    pub = _published(True).assign(m=[1.0, 2.0])
    pb.regressMetricsOnROR({'postRank': pub})
    assert lo.STAGE1_COLUMN not in capsys.readouterr().out


def test_the_raw_metrics_csv_carries_and_labels_both_scores_only_when_ON():
    import reviewReference as rr
    raw = pd.DataFrame({'source': ['A', 'B'], 'RoA': [0.1, 0.2]})
    on = rr.raw_top_table(_published(True), None, {'general': raw}, with_percentiles=False)
    assert list(on['source']) == ['A', 'B'] and on[lo.STAGE1_COLUMN].tolist() == [9.0, 8.0]
    legend = rr._stamp_basis(on).iloc[2]
    assert 'SETS the order' in legend[lo.STAGE1_COLUMN]
    assert 'INFORMATION ONLY, it only breaks ties' in legend['AggScore']
    off = rr.raw_top_table(_published(False), None, {'general': raw}, with_percentiles=False)
    assert lo.STAGE1_COLUMN not in off.columns
    assert 'INFORMATION' not in rr._stamp_basis(off).iloc[2]['AggScore']


def test_the_pick_log_ranks_by_the_published_order():
    import pick_log as pl
    rows = pl._rows_from_frame(_published(True), 'GENERAL', 20, {})
    assert [(r['rank'], r['ticker'], r['aggscore']) for r in rows] == [(1, 'A', -0.5), (2, 'B', 0.7)]


def _deck(postrank):
    import generate_presentation as gp
    b = object.__new__(gp.PresentationBuilder)
    b.data = {'postrank_df': postrank, 'aggscore_df': None, 'forensic_df': None,
              'carveout_labels': None, 'profile_map': {}, 'fx_table': None, 'fill_by_name': {},
              'clone_map': {}, 'fx_label': None}
    b._offline_cache, b._validity_cache = {}, {}
    return gp, b


def test_the_deck_says_which_score_orders_the_general_list():
    gp, b = _deck(_published(True))
    card = gp.list_order_banner(b.data['postrank_df'])
    assert 'stage-1 score' in card and 'AggScore is information only' in card
    assert '1 of 2 general names carry one' in card
    html = b.section_b_flags('A')
    assert 'information only, except that it breaks ties in the order' in html
    assert 'only against names with the same stage-1 score' in card and 'do not move' not in card
    row = b.get_rank_row('A')
    assert '9.000' in b._stage1_score_html(row) and 'sets the order' in b._stage1_score_html(row)
    assert 'much of AggScore' in b._icon_legend()


def test_the_deck_is_unchanged_on_an_AggScore_ordered_run():
    gp, b = _deck(_published(False))
    assert gp.list_order_banner(b.data['postrank_df']) == '' == gp.list_order_banner(None)
    row = b.get_rank_row('A')
    assert b._stage1_score_html(row) == '' == b._agg_info_note(row)
    assert 'information only' not in b.section_b_flags('A')
    assert 'much of the rank rests on MEASURED' in b._icon_legend()


def test_the_coverage_tooltip_names_what_the_fills_actually_move():
    import generate_presentation as gp
    assert 'so the rank rests on it' in gp.data_coverage_cell(0.5)
    off = gp.data_coverage_cell(0.5, agg_sets_order=False)
    assert 'so AggScore (information only) rests on it' in off and 'the rank' not in off


# ---- the backtest mirror ------------------------------------------------------- #
def _pit(monkeypatch, on=True, cdx=None, public=lambda bm, cdx, D: (bm, cdx), **kw):
    import flag_filter as ffl
    import stage1_veto as sv
    import stage2_pit as s2
    monkeypatch.setattr(lo, 'GENERAL_ORDER', lo.FILTER1 if on else lo.OLD_FILTER3)
    monkeypatch.setattr(ffl, 'ENABLED', False)
    monkeypatch.setattr(s2, 'slice_available', public)
    monkeypatch.setattr(s2.csf, 'getAves2', lambda bm: {'BoMetric_ave': None, 'BoMetric_dateAve': None})
    monkeypatch.setattr(s2.csf, 'simpleScore_fromDict', lambda *a, **k: _bstop())
    monkeypatch.setattr(sv, 'apply_veto', lambda bo, *a, **k: (bo, {'enabled': True, 'applies': True,
                                                                    'n_ejected': 0}))
    weights = pbr._weight_vector()
    monkeypatch.setattr(s2, '_stage2_metric_loop_offline', lambda top, cdx, nq: pd.DataFrame(
        {'source': list(top['source']),
         **{c: [QUALITY[s] * (-1.0 if w < 0 else 1.0) for s in top['source']]
            for c, w in weights.items()}}))
    cdx = _cdx() if cdx is None else cdx
    with contextlib.redirect_stdout(io.StringIO()):
        return s2.reproduce_pit_top({'BoMetric_df': cdx[['source', 'date']], 'cdx_df': cdx},
                                    '2026-12-15', na1_only=False, **kw)


def test_backtest_vetoed_path_follows_the_switch(monkeypatch):
    r = _pit(monkeypatch, apply_stage1_veto=True)
    for k in ('top20', 'top20_predupe', 'pool_after_norm'):
        assert r[k] == list('ACBDEGFH'), k
    assert r['aggscore_order'] == list('HGFEDCBA')
    assert r['basis'].endswith('; STAGE-1 ORDER')
    off = _pit(monkeypatch, on=False, apply_stage1_veto=True)
    assert off['top20'] == list('HGFEDCBA')
    assert 'aggscore_order' not in off and 'STAGE-1 ORDER' not in off['basis']


def test_backtest_UNVETOED_path_is_unchanged_whatever_the_switch(monkeypatch):
    a, b = _pit(monkeypatch, on=True), _pit(monkeypatch, on=False)
    assert set(a) == set(b) and a['basis'] == b['basis'] == 'un-vetoed'
    assert a['top20'] == b['top20'] == list('HGFEDCBA')
    _same(a['postRank'], b['postRank'])


def test_backtest_override_wins_in_both_directions(monkeypatch):
    r = _pit(monkeypatch, on=True, apply_stage1_veto=True, general_order=lo.OLD_FILTER3)
    assert r['top20'] == list('HGFEDCBA')
    r = _pit(monkeypatch, on=False, general_order=lo.FILTER1)
    assert r['top20'] == list('ACBDEGFH')


def test_a_repeated_row_index_neither_duplicates_nor_loses_a_row():
    df = pd.DataFrame({'source': ['A', 'B', 'C'], 'AggScore': [3.0, 2.0, 1.0]}, index=[0, 0, 1])
    out = lo.order_by_stage1(df, {'A': 1.0, 'B': 2.0, 'C': 3.0})
    assert out['source'].tolist() == ['C', 'B', 'A']
    assert df.index.tolist() == [0, 0, 1] and 'stage1Score' not in df.columns
