"""WHAT IS PUBLISHED ABOUT THE LIST'S ORDER (`list_order`, `new_filter3`; Stefán, 2026-12-22):
every file and page carries the right score for the right company and says what ordered it, a
fallback included; the backtest reads only public rows; weight comparisons run in AggScore order.
The real writers run, offline and in a temporary folder."""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest

import test_deliverable_gate as tdg
import test_display_basis as tdb
import test_list_order as tlo
import test_new_filter3 as tn3
from test_list_order import _evidence_to_tmp  # noqa: F401  (autouse here too)
from test_display_basis import panel  # noqa: F401  (fixture)
import list_order as lo
import new_filter3 as nf3
import postBo as pb

WHY = 'KeyError: planted'


def _general(names, kind, warning=''):
    """`names` published in `kind` order: 'new', 'fallback', 'filter1' or 'old'.  The first name has
    the lowest AggScore, so the published order is never AggScore's."""
    df = pd.DataFrame({'source': names, 'AggScore': np.linspace(0.1, 0.9, len(names)),
                       'rankOfRanks_diag': range(len(names)), 'adhocPenalty': 0.0})
    if kind == 'old':
        return df.iloc[::-1].reset_index(drop=True)
    n = len(names)
    s1 = {s: float(n - i) for i, s in enumerate(names)}
    if kind == 'filter1':
        return lo.publish(df, s1, lo.FILTER1)
    ref = tn3._ref([(s, .01 * (n - i), .01 * (n - i)) for i, s in enumerate(names)])
    with contextlib.redirect_stdout(io.StringIO()):
        return lo.publish(df, s1, lo.NEW_FILTER3, *(
            (ref.assign(**{nf3.DATA_WARNING: warning}), '') if kind == 'new' else (None, WHY)))


# ---- the CSVs ------------------------------------------------------------------- #
@pytest.mark.parametrize('kind', ['new', 'fallback', 'filter1', 'old'])
def test_the_AggScore_csv_gives_each_company_its_own_scores_and_the_order(
        tmp_path, monkeypatch, panel, kind):  # noqa: F811
    names = ['TNK', 'LOSSY', 'REFUSD', 'CLEAN2']
    pub = _general(names, kind)
    real = pb.writeBoAggToCSV
    monkeypatch.setattr(pb, 'writeBoAggToCSV', lambda _fb, *a, **k: real(pub, *a, **k))
    out = tdb._write_csv(tmp_path, panel, monkeypatch=monkeypatch, symbs=names)
    if kind == 'old':
        assert not set(out.columns) & {*lo.ADDED_COLUMNS, 'AggScore', 'order_basis'}
        return
    want = pub.set_index('source')
    for c in lo.score_columns(pub) + ['AggScore']:
        if pd.api.types.is_numeric_dtype(want[c]):
            assert out[c].astype(float).to_dict() == pytest.approx(want[c].to_dict()), c
    assert set(out['order_basis']) == {lo.basis_text(pub)}
    assert (WHY in out['order_basis'].iloc[0]) == (kind == 'fallback')


def _wrapper(tmp_path, monkeypatch, kind):
    """The real `writeResWrapper` on a list published in `kind` order -> (that list, the frame
    handed to the forensic CSV's writer)."""
    import carveOut as co
    pub = _general(list('ABCDE'), kind)
    seen = {}

    def bands(*a, **k):
        return {'bands': {'General': pub.head(2), 'Micro_lt_50M': pub.head(1)},
                'band_counts': {'General': 2, 'Micro_lt_50M': 1}, 'unknown_mcap': 0,
                'currency_pending': False, 'band_selective': {'General': True, 'Micro_lt_50M': False},
                'band_note': {'General': '', 'Micro_lt_50M': 'x'}}

    #  `_drive_writeResWrapper` plants its own list and stubs; ours go in at the call.
    real = pb.writeResWrapper

    def wrapped(resdic):
        resdic['postRank'] = pub
        if lo.agg_is_information(pub):
            resdic['list_order'] = lo.summary(pub)
        monkeypatch.setattr(co, 'partition_by_marketcap', bands)
        monkeypatch.setattr(pb.ff, 'writeForensicFlagsCSV',
                            lambda df, fname: seen.update(forensic=df.copy()))
        return real(resdic)
    monkeypatch.setattr(pb, 'writeResWrapper', wrapped)
    tdg._drive_writeResWrapper(tmp_path, monkeypatch)
    return pub, seen['forensic']


@pytest.mark.parametrize('kind', ['new', 'fallback', 'old'])
def test_the_band_and_forensic_csvs_and_the_run_record_say_what_ordered_the_list(
        tmp_path, monkeypatch, kind):
    import json
    pub, forensic = _wrapper(tmp_path, monkeypatch, kind)
    band = pd.read_csv(next(tmp_path.glob('MarketCapBand_General*.csv')))
    assert list(band['source']) == list(pub['source'].head(2))
    side = pd.read_csv(next(tmp_path.glob('SideList_REIT*.csv')))
    assert 'order_basis' not in side and not set(side.columns) & set(lo.ADDED_COLUMNS)
    prov = json.loads(next(tmp_path.glob('RunProvenance*.json')).read_text(encoding='utf-8'))
    if kind == 'old':
        assert 'order_basis' not in band and 'order_basis' not in forensic and 'list_order' not in prov
        return
    assert set(band['order_basis']) == {lo.basis_text(pub)} == set(forensic['order_basis'])
    want = pub.set_index('source')[lo.STAGE1_COLUMN]
    assert dict(zip(band['source'], band[lo.STAGE1_COLUMN])) == want.head(2).to_dict()
    assert prov['list_order']['rule'] == lo.basis_text(pub)
    assert (WHY in json.dumps(prov['list_order'])) == (kind == 'fallback')


def test_the_raw_metrics_csv_carries_the_order_and_a_fallback():
    import reviewReference as rr
    raw = pd.DataFrame({'source': list('ABC'), 'RoA': [.1, .2, .3]})
    table = lambda kind: rr.raw_top_table(_general(list('ABC'), kind), None, {'general': raw},
                                          with_percentiles=False)
    for kind in ('new', 'filter1', 'fallback'):
        out = table(kind)
        assert set(out['order_basis']) == {lo.basis_text(_general(list('ABC'), kind))}
        assert rr._stamp_basis(out)['order_basis'].iloc[3] == 'what sets the order of the rows'
    assert WHY in out['order_basis'].iloc[0]
    assert 'order_basis' not in table('old')


# ---- the workbook ----------------------------------------------------------------- #
@pytest.mark.parametrize('kind', ['new', 'fallback', 'old'])
def test_every_workbook_page_says_what_orders_the_pages(tmp_path, monkeypatch, kind):
    import openpyxl
    names = ['TNK', 'CLEAN2']
    pub = _general(names, kind, warning='debt missing for 9%')
    tdb._install_offline_vendor(monkeypatch)
    fname = str(tmp_path / 'x.xlsx')
    empty = pd.DataFrame(columns=['source'])
    with contextlib.redirect_stdout(io.StringIO()):
        rep = pb.createPresentation(pub, empty, empty, 'http://base/', 'KEY', 2, fname, 10)
    assert rep['written'] == 2
    wb = openpyxl.load_workbook(fname)
    for s in names:
        cells = {}
        for row in wb[s].iter_rows():
            for c, nxt in zip(row, row[1:]):
                if c.value in ('List order', 'FALLBACK', 'WARNING', 'Rating Recommendation', 'Moat',
                               'Score and places', 'Worst-year yield', 'Free cash flow yield',
                               'Debt left after a bad year'):
                    cells[c.value] = nxt.value
        assert 'Rating Recommendation' in cells
        assert ('List order' in cells) == (kind != 'old') and ('FALLBACK' in cells) == (kind == 'fallback')
        assert ('WARNING' in cells) == (kind == 'new')
        if kind == 'new':
            assert 'debt missing for 9%' in cells['WARNING']
        if kind != 'old':
            assert cells['List order'] == lo.basis_text(_general(names, 'filter1' if kind == 'fallback' else kind))
        if kind == 'fallback':
            assert WHY in cells['FALLBACK']
        own = nf3.in_words(pub[pub['source'] == s].iloc[0])
        assert (kind == 'new') == bool(own) and own.items() <= cells.items()
        assert kind == 'new' or 'Moat' not in cells
        assert len(own) <= 5 and all(len(t) <= 250 for t in own.values())
    wb.close()


# ---- the deck ---------------------------------------------------------------------- #
def _html(monkeypatch, pub, currency='KRW'):
    """`build_html` with the real identity section on every page and the other sections left out."""
    gp, b = tlo._deck(pub)
    cdx = tlo._cdx(list(pub['source'])).assign(reportedCurrency=currency)
    b.data.update(run_date='2026-12-15', cdx_df=cdx, carveout_sidelists={}, marketcap_bands=None)
    b._page_plan, b._pages_built, b.yahoo = [], 0, {}
    monkeypatch.setattr(type(b), 'get_ticker_info', lambda self, t: (t, 'X', 'Y'))
    monkeypatch.setattr(type(b), 'build_name_page',
                        lambda self, t, r, c='general': self.section_a_identity(t, r))
    with contextlib.redirect_stdout(io.StringIO()):
        return b.build_html()


def test_the_built_deck_carries_the_card_and_the_reporting_currency(monkeypatch):
    html = _html(monkeypatch, _general(list('ABC'), 'new', warning='debt missing for 9% of it'))
    assert html.count('>List order</span>') == 1 and 'new filter 3</strong> order' in html
    assert 'unusually many blanks' in html and 'debt missing for 9% of it' in html
    assert html.count('New filter 3 score:') == 3
    assert html.count('M KRW') >= 3 and 'M USD' not in html
    assert '>List order</span>' not in _html(monkeypatch, _general(list('ABC'), 'old'))


def test_after_a_fallback_every_general_page_says_so(monkeypatch):
    html = _html(monkeypatch, _general(list('ABC'), 'fallback'))
    assert html.count('sets the order; FALLBACK, the new filter 3 score could not be computed: ' + WHY) == 3
    assert 'FALLBACK' not in _html(monkeypatch, _general(list('ABC'), 'filter1'))


# ---- the pick log -------------------------------------------------------------------- #
def test_the_pick_log_warns_on_a_fallback_and_gets_no_new_column(monkeypatch, capsys):
    import pick_log as pl
    assert not [c for c in pl.PICK_LOG_COLUMNS if 'order' in c or 'fallback' in c]
    monkeypatch.setattr(pl, 'write_pick_log', lambda *a, **k: 3)
    said = {}
    for kind in ('new', 'filter1', 'old', 'fallback'):
        assert pl.run_pick_log_stage({'postRank': _general(list('AB'), kind)}, as_of='2026-12-15') == 3
        said[kind] = 'FALLBACK' in (out := capsys.readouterr().out)
    assert said == {'new': False, 'filter1': False, 'old': False, 'fallback': True} and WHY in out


# ---- a warning about blanks ------------------------------------------------------------ #
def test_the_blank_warning_reaches_the_log_and_every_statement_of_the_order(capsys):
    df = pd.DataFrame({'source': ['A', 'B'], 'AggScore': [1.0, 2.0]})
    ref = tn3._ref([('A', .1, .1), ('B', .2, .2)]).assign(**{nf3.DATA_WARNING: 'cash missing for 30%'})
    out = lo.publish(df, {'A': 1.0, 'B': 2.0}, lo.NEW_FILTER3, ref)
    assert '!!! LIST ORDER WARNING' in (log := capsys.readouterr().out) and 'cash missing for 30%' in log
    for text in (lo.basis_text(out), lo.summary(out)['rule'], lo.log_line(lo.summary(out))):
        assert 'cash missing for 30%' in text
    lo.publish(df, {'A': 1.0, 'B': 2.0}, lo.NEW_FILTER3, ref.assign(**{nf3.DATA_WARNING: ''}))
    assert capsys.readouterr().out == ''


def test_the_record_counts_the_names_that_ship(monkeypatch):
    """The penalty counts are taken after the removals, so they agree with the deck's."""
    rd, log = tn3._rank(monkeypatch, cdx=tlo._cdx(clones=('D', 'A')))
    assert rd['list_order'] == lo.summary(rd['postRank']) and rd['list_order']['n_names'] == 7
    assert log.count('LIST ORDER [general]') == 1 and 'of 7 name(s)' in log


# ---- the backtest ------------------------------------------------------------------------ #
def test_the_backtest_scores_only_rows_that_were_public_at_the_date(monkeypatch):
    seen = {}

    def build(stage1, listed, cdx):
        seen['dates'] = pd.to_datetime(cdx['date'])
        return tn3._reference(), ''
    monkeypatch.setattr(lo, 'build_reference', build)
    day = pd.Timestamp('2026-01-31')
    public = lambda bm, cdx, D: tuple(f[pd.to_datetime(f['date']) <= day] for f in (bm, cdx))
    assert (pd.to_datetime(tlo._cdx()['date']) > day).any()
    r = tlo._pit(monkeypatch, public=public, apply_stage1_veto=True, general_order=lo.NEW_FILTER3)
    assert r['basis'].endswith('NEW FILTER-3 ORDER') and seen['dates'].max() <= day


def _ranker(monkeypatch, setting):
    """`rank_all_anchors` with the scorer replaced -> (the orders it was asked for, its basis)."""
    import depth_horizon_grid as dhg
    asked = []
    monkeypatch.setattr(lo, 'GENERAL_ORDER', setting)
    monkeypatch.setattr(dhg.dm, 'pit_universe', lambda *a, **k: ['A'])
    monkeypatch.setattr(dhg.s2, 'slice_available', lambda bm, cdx, D: (bm, cdx))
    monkeypatch.setattr(dhg.s2, 'reproduce_pit_top', lambda *a, **k: asked.append(k['general_order']) or {
        'pool_after_norm': ['A'], 'top20': ['A'], 'basis': 'VETOED (x)'})
    cdx = pd.DataFrame({'source': ['A'], 'date': ['2020-01-01']})
    inputs = {'dmdic': {}, 'registry': None, 'merged': {'cdx_df': cdx}, 'live_sources': {'A'}, 'bm_all': cdx}

    def rank(**k):
        del asked[:]
        got = dhg.rank_all_anchors(inputs, lambda *a: None, anchors=['buy2023'], **k)
        return asked[0], got['buy2023']['basis']
    return dhg, rank


def test_a_weight_comparison_always_runs_in_the_old_filter3_order_and_is_labelled(monkeypatch):
    dhg, rank = _ranker(monkeypatch, lo.NEW_FILTER3)
    label = 'VETOED (x); ' + dhg.OLD_ORDER_LABEL
    assert rank() == (None, 'VETOED (x)')                  # the live grid follows the setting
    assert rank(weights='equal') == (lo.OLD_FILTER3, label)
    assert rank(general_order=lo.OLD_FILTER3) == (lo.OLD_FILTER3, label)
    assert rank(weights='equal', general_order=lo.FILTER1)[0] == lo.FILTER1


def test_the_comparison_tool_the_estimation_sweep_and_the_gate_pass_ask_for_the_right_order(
        tmp_path, monkeypatch, capsys):
    import types
    import depth_horizon_grid as dhg
    import gate_attribution as ga
    import pipeline_analysis as pa
    import scoring_compare as sc
    asked = []
    monkeypatch.setattr(dhg, 'rank_all_anchors', lambda *a, **k: asked.append(k) or {
        'buy2023': {'basis': 'VETOED (x)', 'ranking': []}})
    monkeypatch.setattr(dhg, 'compute_grid', lambda *a: ([{'a': 1}], [], []))
    monkeypatch.setattr(dhg, 'build_report', lambda *a: 'report')
    monkeypatch.setattr(dhg, 'load_inputs', lambda *a: {})
    monkeypatch.setattr(dhg, 'inputs_from_memory', lambda *a: {})
    monkeypatch.setattr(pa, 'real_price_source', lambda *a, **k: None)
    monkeypatch.setitem(__import__('sys').modules, 'tune_run', types.SimpleNamespace(main=lambda: None))

    said = []
    args = types.SimpleNamespace(prices='', takeover=1, pickle='', dead='', registry='')
    sc.run_configs(['BASELINE', 'EQUAL'], str(tmp_path), args, said.append)
    assert [k['general_order'] for k in asked] == [lo.OLD_FILTER3] * 2
    assert sum(dhg.OLD_ORDER_LABEL in s for s in said) == 2

    del asked[:]
    assert pa.run_estimation_block({}, {}, None, None, {'run_estimation': 1}, lambda *a: None)
    assert [k['general_order'] for k in asked] == [lo.OLD_FILTER3] * 2
    out = capsys.readouterr().out
    assert out.count(dhg.OLD_ORDER_LABEL) == 2 and 'do not set this beside the main grid' in out

    monkeypatch.setattr(ga, 'attribute', lambda *a, **k: {})
    monkeypatch.setattr(ga, 'format_report', lambda r: '')
    for weights, want in (('default', lo.NEW_FILTER3), ('equal', None)):
        del asked[:]
        ga.run_in_pipeline({}, {}, None, None, dict.fromkeys(dhg.CLEAN_BUY_IDS), weights=weights)
        assert asked[0]['stage1_veto'] is False and asked[0]['general_order'] == want


def test_the_weight_tuner_says_what_it_tunes(tmp_path, monkeypatch):
    import tune_run as tr
    said = []
    monkeypatch.setattr(tr, 'log', said.append)
    monkeypatch.setattr(tr, 'PICKLE', str(tmp_path / 'none'))
    monkeypatch.setattr('sys.argv', ['tune_run.py'])
    with pytest.raises(SystemExit):
        tr.main()
    assert said[0] == tr.WEIGHTS_NOTE and 'old_filter3' in tr.WEIGHTS_NOTE


# ---- the other tools ------------------------------------------------------------------------ #
def test_the_corrected_run_lists_carry_the_scores_that_set_the_order(tmp_path, monkeypatch):
    import run_corrected_current as rcc
    pub = _general(list('ABC'), 'new')
    monkeypatch.setattr(rcc, 'code_provenance', lambda: 'x')
    with contextlib.redirect_stdout(io.StringIO()):
        rcc.emit_lists({'postRank': pub}, {'cdx_df': tlo._cdx(list('ABC'))}, str(tmp_path), 't')
    for f in ('CORRECTED_general_top100-t.csv', 'CORRECTED_bands-t.csv'):
        out = pd.read_csv(tmp_path / f)
        assert list(out['source']) == list('ABC')
        for c in (nf3.SCORE, lo.STAGE1_COLUMN, 'AggScore'):
            assert out[c].tolist() == pytest.approx(pub[c].tolist()), (f, c)


def test_the_return_regression_never_sees_the_scores_that_set_the_order(monkeypatch):
    import backtest_ols_analysis as ols
    pub = _general(list('ABC'), 'new').assign(RoA=[1.0, 2.0, 3.0])
    frame = pd.DataFrame({'source': list('ABC'), 'date': '2019-01-01'})
    seen = {}
    monkeypatch.setattr(ols.cf, 'getDataFetchConfiguration', lambda a: {'api_key': ''})
    monkeypatch.setattr(ols.utils, 'loadWrapper', lambda *a: {'BoMetric_df': frame, 'cdx_df': frame})
    monkeypatch.setattr(ols, '_slice_available', lambda bm, cdx, D: (bm, cdx))
    monkeypatch.setattr(ols.pb, 'postBoWrapper', lambda *a, **k: {'postRank': pub})
    monkeypatch.setattr(ols.pbr, 'unweight_postrank_metrics',
                        lambda pr, cols, **k: seen.update(cols=list(cols)) or (pr, cols, []))
    monkeypatch.setattr(ols.gains, 'getHistPrices', lambda *a: pd.DataFrame())
    with contextlib.redirect_stdout(io.StringIO()):
        assert ols.run_ols_analysis(loadfname='x', topn=3, verbose=False) is None
    assert 'RoA' in seen['cols'] and not set(seen['cols']) & set(lo.ADDED_COLUMNS)
