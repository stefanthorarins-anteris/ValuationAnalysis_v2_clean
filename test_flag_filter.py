"""Tests for the FLAG FILTER (flag_filter, CEO 2026-12-21; revised after the cold review).

Pinned: the switch and the two thresholds; each drop reason alone, both, neither; the cover
boundary; the LAST-YEAR MEDIAN cover (the half-computable boundary, both sign cases, one absurd
quarter in either direction, NEXN- and NAVER-shaped fixtures); thin
history with the name's real numbers and an UNCAPPED row count; financials and a MISSING sector
map; NO refill; the data-gap warning is a warning only; the dated CSV; the loud FAILURE path
(missing column, veto evaluator error); switch OFF hands back the same frame and writes nothing;
the ONE interest-cover function shared with the deck; the deck card, the failure card and the
per-name warning; and, on the AST, that production and the backtest apply the filter to the
GENERAL top-N only, AFTER the cut.
"""
import ast
import inspect
import os
import sys

import numpy as np
import pandas as pd
import pytest

import flag_filter as ffl
import stage1_veto as sv

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.join(_HERE, 'baseline_tools') not in sys.path:
    sys.path.insert(0, os.path.join(_HERE, 'baseline_tools'))

_D0 = pd.Timestamp('2026-09-30')
_HEALTHY = (100.0, 10.0, 50.0)           # operatingIncome, interestExpense, totalDebt per row
_SECTORS = {'__nobody__': 'Technology'}  # a non-empty map: the cover rule is ON


def _dates(n, months=3):
    return [_D0 - pd.DateOffset(months=months * i) for i in range(n)]


def _bm(spec, months=3):
    """spec = {source: n_rows or (n_rows, [uInterestCoverage values newest-first])}."""
    rows = []
    for s, v in spec.items():
        n, cov = (v if isinstance(v, tuple) else (v, None))
        for i, d in enumerate(_dates(n, months)):
            r = {'source': s, 'date': d}
            for c in sv.FLAGS:
                r[c] = 5.0 if c != 'netDebtToEBITDA' else 0.75
            if cov is not None:
                r['uInterestCoverage'] = cov[i]
            rows.append(r)
    return pd.DataFrame(rows)


def _cdx(spec, months=3):
    """spec = {source: list of (operatingIncome, interestExpense[, totalDebt]) newest-first,
    or one tuple repeated over 12 rows}."""
    rows = []
    for s, v in spec.items():
        seq = v if isinstance(v, list) else [v] * 12
        for d, t in zip(_dates(len(seq), months), seq):
            rows.append({'source': s, 'date': d, 'operatingIncome': t[0],
                         'interestExpense': t[1], 'totalDebt': t[2] if len(t) > 2 else 50.0})
    return pd.DataFrame(rows)


def _top(sources):
    return pd.DataFrame({'source': list(sources),
                         'score': np.arange(len(sources), 0, -1, dtype=float)},
                        index=np.arange(10, 10 + len(sources)))


def _run(bm_spec, cdx_spec, order=None, sector_map=_SECTORS, months=3):
    top = _top(order or list(bm_spec))
    return ffl.apply(top, _bm(bm_spec, months), _cdx(cdx_spec, months), sector_map=sector_map,
                     verbose=False)


def _row(rep, s):
    return rep['table'].set_index('source').loc[s]


# --------------------------------------------------------------------------- #
#  Switch and thresholds                                                      #
# --------------------------------------------------------------------------- #
def test_switch_ships_ON_and_thresholds_are_the_decided_ones():
    assert ffl.ENABLED is True
    assert ffl.INTEREST_COVER_MIN == 2.7
    assert ffl.min_rows() == sv.WINDOW_ROWS == 8
    #  8 Stage-1 rows + the loader's one-year trim: 3 years quarterly, 5 years half-yearly.
    assert ffl.years_needed(4) == 3.0 and ffl.years_needed(2) == 5.0


# --------------------------------------------------------------------------- #
#  Each reason, both, neither                                                 #
# --------------------------------------------------------------------------- #
def test_thin_history_alone_drops_and_states_the_real_numbers():
    kept, rep = _run({'THIN': 5, 'OK': 8}, {'THIN': [_HEALTHY] * 9, 'OK': _HEALTHY})
    assert list(kept['source']) == ['OK']
    r = _row(rep, 'THIN')
    assert r['reasons'] == [ffl.REASON_THIN] and r['stage1_rows'] == 5
    assert r['reasons_plain'] == ('thin history: 9 quarterly reports, 2.2 years (the filter '
                                  'needs 3 years of quarterly reports)')
    assert 'quarters of statements' not in r['reasons_plain']
    assert rep['by_reason'] == {'thin_history_only': 1, 'low_interest_cover_only': 0, 'both': 0}


def test_thin_history_for_a_HALF_YEARLY_filer_says_half_yearly_and_5_years():
    kept, rep = _run({'SEMI': 7}, {'SEMI': [_HEALTHY] * 9}, months=6)
    r = _row(rep, 'SEMI')
    assert r['rows_per_year'] == 2 and r['reporting_frequency'] == 'half-yearly'
    assert r['reasons_plain'] == ('thin history: 9 half-yearly reports, 4.5 years (the filter '
                                  'needs 5 years of half-yearly reports)')
    assert list(kept['source']) == []


def test_the_published_stage1_row_count_is_NOT_capped_at_8():
    _k, rep = _run({'LONG': 13}, {'LONG': _HEALTHY})
    assert _row(rep, 'LONG')['stage1_rows'] == 13


def test_low_cover_alone_drops_on_the_LAST_YEAR_MEDIAN():
    #  Quarterly covers 1.0, 2.0, 2.5, 4.0 (newest first): median 2.25.
    seq = [(10, 10), (20, 10), (25, 10), (40, 10)] + [_HEALTHY] * 8
    kept, rep = _run({'LOW': 8, 'OK': 8}, {'LOW': seq, 'OK': _HEALTHY})
    assert list(kept['source']) == ['OK']
    r = _row(rep, 'LOW')
    assert r['reasons'] == [ffl.REASON_LOW_COVER] and r['interest_cover'] == 2.25
    assert r['reasons_plain'] == ("operating income covers interest a median 2.2x over the last "
                                  "year's quarters (1.0x, 2.0x, 2.5x, 4.0x), below 2.7x")
    assert ffl.COVER_BASIS == 'last-year median'


def test_ONE_absurd_quarter_does_not_flip_the_result_in_either_direction():
    healthy_with_absurd_low = [(100, 10000), (30, 10), (30, 10), (30, 10)]   # covers .01,3,3,3
    weak_with_absurd_high = [(10000, 1), (10, 10), (10, 10), (10, 10)]      # covers 1e4,1,1,1
    assert ffl.interest_coverage(_cdx({'X': healthy_with_absurd_low}), 4) == 3.0
    assert ffl.interest_coverage(_cdx({'X': weak_with_absurd_high}), 4) == 1.0
    kept, _ = _run({'H': 8, 'W': 8}, {'H': healthy_with_absurd_low, 'W': weak_with_absurd_high})
    assert list(kept['source']) == ['H']


def test_NEXN_shaped_fixture_is_kept():
    """12-15 NEXN, in thousands: one quarter carries 308,000 of interest against ~0.4-1.1 in the
    others (a vendor defect).  Covers 21.8, 0.01, -4.5, 35.8 -> median ~10.9: kept."""
    seq = [(12713, 584), (4159, 308000000 / 1000.0), (-4864, 1075), (13023, 364)]
    kept, rep = _run({'NEXN': 8}, {'NEXN': seq})
    assert list(kept['source']) == ['NEXN']
    assert _row(rep, 'NEXN')['interest_cover'] == pytest.approx(10.9, abs=0.05)


def test_NAVER_shaped_fixture_is_kept():
    """12-15 NAVER, in bn KRW: covers 1.50, 3.52, 5.55, 2.81 -> median 3.17: kept."""
    seq = [(451.3, 301.38), (520.3, 147.89), (541.8, 97.59), (610.6, 217.05)]
    kept, rep = _run({'NAVER': 8}, {'NAVER': seq})
    assert list(kept['source']) == ['NAVER']
    assert _row(rep, 'NAVER')['interest_cover'] == pytest.approx(3.17, abs=0.01)


def test_both_reasons_drop_once_and_are_both_named():
    kept, rep = _run({'BOTH': 3, 'OK': 8}, {'BOTH': [(10, 10)] * 7, 'OK': _HEALTHY})
    assert list(kept['source']) == ['OK'] and rep['dropped'] == ['BOTH']
    assert _row(rep, 'BOTH')['reasons'] == [ffl.REASON_THIN, ffl.REASON_LOW_COVER]
    assert rep['by_reason'] == {'thin_history_only': 0, 'low_interest_cover_only': 0, 'both': 1}


def test_neither_reason_keeps_everything_unchanged():
    top = _top(['A', 'B'])
    kept, rep = ffl.apply(top, _bm({'A': 8, 'B': 9}), _cdx({'A': _HEALTHY, 'B': (27, 10)}),
                          sector_map=_SECTORS, verbose=False)
    pd.testing.assert_frame_equal(kept, top)
    assert rep['n_dropped'] == 0 and rep['status_notes'] == []


def test_cover_boundary_exactly_2_7_is_kept_just_below_is_dropped():
    kept, _ = _run({'AT': 8, 'BELOW': 8}, {'AT': (27, 10), 'BELOW': (26.9, 10)})
    assert list(kept['source']) == ['AT']


# --------------------------------------------------------------------------- #
#  The sign cases and the computable-period rule                            #
# --------------------------------------------------------------------------- #
def test_NEGATIVE_summed_interest_expense_is_NOT_ASSESSED_and_never_fires():
    """Review H1: positive operating income over a negative interest expense used to give a
    negative cover and DROP the name.  It is the `interest_expense_positive` ruling: not
    assessed."""
    kept, rep = _run({'NEGIE': 8}, {'NEGIE': (100, -10)})
    assert list(kept['source']) == ['NEGIE']
    assert np.isnan(_row(rep, 'NEGIE')['interest_cover'])


def test_a_LOSS_MAKER_with_negative_interest_expense_does_NOT_pass_as_covered():
    """Review H1, other half: -100 / -10 used to read as a healthy +10x.  Now not assessed --
    no false comfort, and (being missing data) no drop either."""
    assert np.isnan(ffl.interest_coverage(_cdx({'X': (-100, -10)}), 4))
    kept, rep = _run({'BOTHNEG': 8}, {'BOTHNEG': (-100, -10)})
    assert np.isnan(_row(rep, 'BOTHNEG')['interest_cover']) and not _row(rep, 'BOTHNEG')['drop']


def test_negative_operating_income_over_POSITIVE_interest_expense_FIRES():
    kept, rep = _run({'LOSS': 8}, {'LOSS': (-50, 10)})
    assert list(kept['source']) == []
    assert _row(rep, 'LOSS')['interest_cover'] == -5.0


def test_zero_and_negative_interest_periods_are_not_computable_never_adverse():
    #  Only 1 of 4 periods computable (the others have interest expense <= 0): not assessed.
    seq = [(1, 10), (100, -10), (100, 0), (100, 0)] + [_HEALTHY] * 8
    assert np.isnan(ffl.interest_coverage(_cdx({'Z': seq}), 4))
    kept, _ = _run({'Z': 8}, {'Z': seq})
    assert list(kept['source']) == ['Z']


def test_the_HALF_COMPUTABLE_boundary_quarterly_needs_2_of_4():
    two = [(10, 10), (np.nan, 10), (10, 10), (10, np.nan)] + [(10, 10)] * 8   # 2 of 4
    one = [(10, 10), (np.nan, 10), (10, 0), (10, np.nan)] + [(10, 10)] * 8    # 1 of 4
    assert ffl.min_computable(4) == 2 and ffl.min_computable(2) == 1
    assert ffl.interest_coverage(_cdx({'X': two}), 4) == 1.0
    assert np.isnan(ffl.interest_coverage(_cdx({'X': one}), 4))
    kept, rep = _run({'TWO': 8, 'ONE': 8}, {'TWO': two, 'ONE': one})
    assert list(kept['source']) == ['ONE']
    assert _row(rep, 'TWO')['periods_computable'] == 2


def test_the_HALF_COMPUTABLE_boundary_half_yearly_needs_1_of_2():
    one = [(10, 10), (np.nan, 10)] + [(10, 10)] * 6
    none = [(10, 0), (np.nan, 10)] + [(10, 10)] * 6
    assert ffl.interest_coverage(_cdx({'X': one}, months=6), 2) == 1.0
    assert np.isnan(ffl.interest_coverage(_cdx({'X': none}, months=6), 2))


def test_a_SHORT_frame_counts_its_missing_periods_as_not_computable():
    assert ffl.interest_coverage(_cdx({'X': [(10, 10)] * 2}), 4) == 1.0
    assert np.isnan(ffl.interest_coverage(_cdx({'X': [(10, 10)]}), 4))


def test_a_hole_OUTSIDE_the_last_year_does_not_matter():
    seq = [(10, 10)] * 4 + [(np.nan, np.nan)] * 8
    assert ffl.interest_coverage(_cdx({'X': seq}), 4) == 1.0


def test_no_statements_and_no_stage1_rows_do_NOT_drop():
    top = _top(['GHOST', 'NOCDX', 'OK'])
    kept, rep = ffl.apply(top, _bm({'NOCDX': 8, 'OK': 8}),
                          _cdx({'GHOST': _HEALTHY, 'OK': _HEALTHY}),
                          sector_map=_SECTORS, verbose=False)
    assert list(kept['source']) == ['GHOST', 'NOCDX', 'OK']
    assert rep['n_not_in_stage1_panel'] == 1 and rep['status_notes']


# --------------------------------------------------------------------------- #
#  Financials and the sector map                                              #
# --------------------------------------------------------------------------- #
def test_financials_are_not_fired_on_cover():
    kept, rep = _run({'BANK': 8, 'IND': 8}, {'BANK': (10, 10), 'IND': (10, 10)},
                     sector_map={'BANK': 'Financial Services', 'IND': 'Industrials'})
    assert list(kept['source']) == ['BANK'] and bool(_row(rep, 'BANK')['financial'])


def test_a_MISSING_sector_map_drops_NOBODY_on_cover_and_says_so(tmp_path):
    kept, rep = _run({'LOW': 8, 'THIN': 4}, {'LOW': (10, 10), 'THIN': _HEALTHY}, sector_map={})
    assert list(kept['source']) == ['LOW']                 # thin still applies; cover does not
    assert rep['cover_rule_applied'] is False
    assert any('INTEREST-COVER RULE NOT APPLIED' in n for n in rep['status_notes'])
    df = pd.read_csv(ffl.write_drop_csv(rep, path=str(tmp_path / 'f.csv')))
    run = df[df['status'].str.startswith('APPLIED')].iloc[0]
    assert run['status'] == 'APPLIED_PARTLY' and 'NOT APPLIED' in run['note']
    import generate_presentation as gp
    assert 'INTEREST-COVER RULE NOT APPLIED' in gp.flag_filter_banner(ffl.summary_for_resdic(rep))


def test_the_default_map_is_the_CARVE_map(monkeypatch):
    import carveOut as co
    monkeypatch.setattr(co, '_load_sector_map', lambda *a, **k: {'BANK': 'Banking'})
    _k, rep = ffl.apply(_top(['BANK']), _bm({'BANK': 8}), _cdx({'BANK': (10, 10)}),
                        verbose=False)
    assert bool(_row(rep, 'BANK')['financial']) and rep['cover_rule_applied']


# --------------------------------------------------------------------------- #
#  No refill                                                                  #
# --------------------------------------------------------------------------- #
def test_NO_refill_survivors_keep_their_order_and_index_and_nothing_is_added():
    spec = {'A': 8, 'B': 4, 'C': 8, 'D': 8, 'E': 8}
    cdx = {s: _HEALTHY for s in spec}
    cdx['D'] = (10, 10)
    kept, rep = ffl.apply(_top(['A', 'B', 'C', 'D', 'E']), _bm({**spec, 'NEXT': 8}),
                          _cdx({**cdx, 'NEXT': _HEALTHY}), sector_map=_SECTORS, verbose=False)
    assert list(kept['source']) == ['A', 'C', 'E'] and list(kept.index) == [10, 12, 14]
    assert rep['n_in'] == 5 and rep['n_out'] == 3 and 'NEXT' not in set(kept['source'])


# --------------------------------------------------------------------------- #
#  The data-gap warning                                                       #
# --------------------------------------------------------------------------- #
def test_data_gap_is_a_warning_never_a_drop():
    cov = [np.nan, np.nan, np.nan, 5.0, 5.0, 5.0, 5.0, 5.0]
    kept, rep = _run({'GAP': (8, cov), 'NODEBT': (8, cov)},
                     {'GAP': (100, 10, 50.0), 'NODEBT': (100, 10, 0.0)})
    assert list(kept['source']) == ['GAP', 'NODEBT']
    assert rep['warnings'] == {
        'GAP': 'interest expense missing, zero or negative while the company carries debt, in '
               '3 of the 8 most recent reporting periods checked'}
    assert _row(rep, 'GAP')['data_gap_rows'] == 3 and _row(rep, 'NODEBT')['data_gap_rows'] == 0


def test_data_gap_count_is_the_veto_count():
    cov = [np.nan, 5.0, np.nan, 5.0, 5.0, 5.0, 5.0, np.nan]
    bm, cdx = _bm({'G': (8, cov)}), _cdx({'G': (100, 10, 50.0)})
    _f, _a, gaps = sv._evaluate(bm, sv.POOL_FLAGS['general'], cdx_df=cdx)
    veto_n = sum(p for c, r, p in gaps['G']
                 if c == sv.CHECK_REFUSED_ROWS and r.startswith('uInterestCoverage'))
    _k, rep = ffl.apply(_top(['G']), bm, cdx, sector_map=_SECTORS, verbose=False)
    assert rep['table'].iloc[0]['data_gap_rows'] == veto_n == 3


def test_thin_count_matches_the_veto_short_panel():
    bm = _bm({'S': 5, 'L': 8})
    _f, _a, gaps = sv._evaluate(bm, sv.POOL_FLAGS['general'], cdx_df=_cdx({'S': _HEALTHY,
                                                                           'L': _HEALTHY}))
    short = {s for s, g in gaps.items() if any(c == sv.CHECK_SHORT_PANEL for c, _r, _p in g)}
    _k, rep = ffl.apply(_top(['S', 'L']), bm, _cdx({'S': _HEALTHY, 'L': _HEALTHY}),
                        sector_map=_SECTORS, verbose=False)
    assert set(rep['table'].loc[rep['table']['thin'], 'source']) == short == {'S'}


# --------------------------------------------------------------------------- #
#  The CSV                                                                    #
# --------------------------------------------------------------------------- #
def test_flagged_out_csv_names_drops_warnings_and_the_run(tmp_path):
    cov = [np.nan, np.nan, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]
    _k, rep = _run({'OK': 8, 'THIN': 4, 'GAP': (8, cov)},
                   {'OK': _HEALTHY, 'THIN': [_HEALTHY] * 8, 'GAP': (100, 10, 50.0)})
    df = pd.read_csv(ffl.write_drop_csv(rep, path=str(tmp_path / 'FlagFilterDrops_x.csv')))
    assert list(df.columns) == list(ffl.CSV_COLUMNS)
    d = df[df['source'].notna()].set_index('source')
    assert d.loc['THIN', 'status'] == 'DROPPED' and d.loc['THIN', 'stage1_rank'] == 2
    assert d.loc['THIN', 'stage1_rows'] == 4 and d.loc['THIN', 'reports_available'] == 8
    assert d.loc['THIN', 'reporting_frequency'] == 'quarterly'
    assert d.loc['THIN', 'years_of_history'] == 2.0
    assert d.loc['GAP', 'status'] == 'KEPT_WARNING' and d.loc['GAP', 'data_gap_rows'] == 2
    assert 'OK' not in d.index
    run = df[df['source'].isna()]
    assert list(run['status']) == ['APPLIED'] and 'dropped 1 of 3' in run['note'].iloc[0]


def test_csv_glob_is_in_the_transfer_manifest():
    src = open(os.path.join(_HERE, 'Sbocker.py'), encoding='utf-8').read()
    assert "'FlagFilterDrops_*.csv'" in src
    assert (ffl.DROP_CSV % 'x').startswith('FlagFilterDrops_')


# --------------------------------------------------------------------------- #
#  run_general: OFF, ON, and the loud failure path                            #
# --------------------------------------------------------------------------- #
@pytest.fixture
def evidence_dir(tmp_path, monkeypatch):
    import transfer_utils as tu
    monkeypatch.setattr(tu, 'EVIDENCE_DIR', str(tmp_path))
    return tmp_path


def test_switch_OFF_hands_back_the_SAME_frame_and_writes_NOTHING(evidence_dir, monkeypatch):
    monkeypatch.setattr(ffl, 'ENABLED', False)

    def _boom(*a, **k):
        raise AssertionError('the filter ran with the switch OFF')
    monkeypatch.setattr(ffl, 'apply', _boom)
    monkeypatch.setattr(ffl, 'evaluate', _boom)
    top = _top(['THIN', 'OK'])
    snapshot = top.copy()
    pool, summary = ffl.run_general(top, _bm({'THIN': 3, 'OK': 8}),
                                    _cdx({'THIN': _HEALTHY, 'OK': _HEALTHY}), verbose=False)
    assert pool is top and summary is None
    pd.testing.assert_frame_equal(top, snapshot)
    assert list(evidence_dir.iterdir()) == []


def test_switch_ON_filters_writes_the_CSV_and_reports(evidence_dir):
    pool, summary = ffl.run_general(_top(['THIN', 'OK']), _bm({'THIN': 3, 'OK': 8}),
                                    _cdx({'THIN': _HEALTHY, 'OK': _HEALTHY}),
                                    run_date='2026-12-21', verbose=False)
    assert list(pool['source']) == ['OK'] and summary['dropped'] == ['THIN']
    assert os.path.basename(summary['csv']) == 'FlagFilterDrops_2026-12-21.csv'
    assert os.path.exists(summary['csv'])


def _assert_failed(evidence_dir, pool, top, summary, needle):
    assert pool is top, 'a failed filter must hand back the UNFILTERED frame'
    assert summary['failed'] and needle in summary['failed']
    df = pd.read_csv(summary['csv'])
    assert list(df['status']) == ['FILTER_FAILED'] and 'did NOT run' in df['note'].iloc[0]
    assert 'dropped nobody' not in df['note'].iloc[0]
    import generate_presentation as gp
    html = gp.flag_filter_banner(summary)
    assert 'DID NOT RUN' in html and 'UNFILTERED' in html and 'removed 0' not in html


def test_an_OLD_panel_without_the_veto_column_FAILS_LOUDLY(evidence_dir):
    top = _top(['A', 'B'])
    bm = _bm({'A': 3, 'B': 8}).drop(columns=['uInterestCoverage'])
    pool, summary = ffl.run_general(top, bm, _cdx({'A': _HEALTHY, 'B': _HEALTHY}),
                                    verbose=False)
    _assert_failed(evidence_dir, pool, top, summary, 'built before that metric existed')


def test_a_veto_evaluator_error_FAILS_LOUDLY(evidence_dir, monkeypatch):
    def _broken(*a, **k):
        raise KeyError('renamed')
    monkeypatch.setattr(sv, '_evaluate', _broken)
    top = _top(['A'])
    pool, summary = ffl.run_general(top, _bm({'A': 3}), _cdx({'A': _HEALTHY}), verbose=False)
    _assert_failed(evidence_dir, pool, top, summary, 'veto evaluator failed')


def test_a_missing_statement_column_FAILS_LOUDLY(evidence_dir):
    top = _top(['A'])
    pool, summary = ffl.run_general(top, _bm({'A': 8}),
                                    _cdx({'A': _HEALTHY}).drop(columns=['interestExpense']),
                                    verbose=False)
    _assert_failed(evidence_dir, pool, top, summary, 'interestExpense')


def test_a_LATE_failure_cannot_leave_a_filtered_pool_reported_as_unfiltered(evidence_dir,
                                                                            monkeypatch):
    """Review L1: if building the summary raises AFTER the drop, the pool handed back must be
    the unfiltered one, matching the FAILED report."""
    def _late(*a, **k):
        raise RuntimeError('late')
    monkeypatch.setattr(ffl, 'summary_for_resdic', _late)
    top = _top(['THIN', 'OK'])
    pool, summary = ffl.run_general(top, _bm({'THIN': 3, 'OK': 8}),
                                    _cdx({'THIN': _HEALTHY, 'OK': _HEALTHY}), verbose=False)
    assert pool is top and summary['failed']


# --------------------------------------------------------------------------- #
#  The deck                                                                   #
# --------------------------------------------------------------------------- #
def test_the_deck_and_the_filter_use_ONE_interest_cover_function():
    import generate_presentation as gp
    for spec in ({'X': (100, 10)}, {'X': (5, 0)}, {'X': (np.nan, 10)}, {'X': (100, -4)},
                 {'X': [(10, 10), (30, 10), (30, 10), (30, 10)] + [_HEALTHY] * 8}):
        df = _cdx(spec)
        a, b = gp.compute_interest_coverage(df), ffl.interest_coverage(df, 4)
        assert (a == b) or (np.isnan(a) and np.isnan(b)), (spec, a, b)
    assert 'flag_filter.interest_coverage' in inspect.getsource(gp.compute_interest_coverage)
    #  A half-yearly frame takes its median over TWO rows, from its own 'source' frequency.
    semi = _cdx({'S': [(10, 10), (30, 10)] + [(0, 10)] * 6}, months=6)
    saved = (gp._RPY_BY_SOURCE, gp._RPY_MAP_STATUS)
    try:
        gp.build_rpy_map(semi)
        assert gp.compute_interest_coverage(semi) == 2.0
    finally:
        gp._RPY_BY_SOURCE, gp._RPY_MAP_STATUS = saved


def test_every_deck_cover_call_passes_the_filing_frequency():
    import generate_presentation as gp
    src = inspect.getsource(gp)
    calls = [l.strip() for l in src.split('\n') if 'compute_interest_coverage(' in l
             and not l.strip().startswith(('def ', '#', '"', 'a, b'))]
    assert calls and all(', ' in c.split('compute_interest_coverage(')[1].split(')')[0]
                         for c in calls), calls
    assert "'Low Interest Coverage (<2, last-year median)'" in src
    assert 'Interest Coverage (last-year median)' in src
    assert 'trailing year' not in src.split('def compute_interest_coverage')[1][:1500]


def test_deck_card_lists_dropped_names_in_plain_words_and_is_absent_without_a_report():
    import generate_presentation as gp
    assert gp.flag_filter_banner(None) == '' and gp.flag_filter_banner({}) == ''
    assert gp.flag_filter_warning(None, 'X') == ''
    _k, rep = _run({'OK': 8, 'THIN': 4}, {'OK': _HEALTHY, 'THIN': [_HEALTHY] * 8})
    html = gp.flag_filter_banner(ffl.summary_for_resdic(rep))
    assert 'Flagged out' in html and 'THIN' in html and 'stage-1 #2' in html
    assert 'made the stage-1 cut' in html and 'reached final scoring' not in html
    assert '8 quarterly reports, 2.0 years' in html and 'OK</strong>' not in html


def test_deck_per_name_data_gap_warning():
    import generate_presentation as gp
    cov = [np.nan] * 2 + [5.0] * 6
    _k, rep = _run({'GAP': (8, cov)}, {'GAP': (100, 10, 50.0)})
    s = ffl.summary_for_resdic(rep)
    assert 'carries debt, in 2 of the 8 most recent' in gp.flag_filter_warning(s, 'GAP')
    assert gp.flag_filter_warning(s, 'OTHER') == ''


# --------------------------------------------------------------------------- #
#  Wiring (AST): general only, after the cut                                  #
# --------------------------------------------------------------------------- #
def _calls(fn, attr, owner):
    tree = ast.parse(inspect.getsource(fn))
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == attr
            and isinstance(n.func.value, ast.Name) and n.func.value.id == owner]


def test_postBo_filters_the_GENERAL_top100_once_after_the_cut():
    import postBo as pb
    src = inspect.getsource(pb.postBoWrapper)
    calls = _calls(pb.postBoWrapper, 'run_general', '_ffl')
    assert len(calls) == 1, 'the filter must be applied exactly once (general only)'
    c = calls[0]
    assert isinstance(c.args[0], ast.Name) and c.args[0].id == 'BoS_dftop100'
    assert any(k.arg == 'pool_label' and k.value.value == 'general' for k in c.keywords)
    assert not _calls(pb.postBoWrapper, 'apply', '_ffl')
    i_cut = src.index("BoS_dftop100 = general_scores.head(100)")
    i_ff = src.index('_ffl.run_general(')
    i_bm = src.index("BoM_dftop100 = bmdf[bmdf['source'].isin(list(BoS_dftop100.source))]")
    assert i_cut < i_ff < i_bm
    assert "if _flag_filter_summary is not None:\n" in src.replace('\r\n', '\n')
    i_side = src.index('# --- Side-lists')
    assert 'flag_filter' not in src[i_side:].replace("resdic['flag_filter']", '')


def test_backtest_mirrors_the_filter_after_the_cut_on_the_PIT_frames():
    import stage2_pit as s2
    src = inspect.getsource(s2.reproduce_pit_top)
    calls = _calls(s2.reproduce_pit_top, 'apply', 'ffl')
    assert len(calls) == 1
    assert [a.id for a in calls[0].args[:3]] == ['BoS_top', 'bm_pit', 'cdx_pit']
    assert src.index('BoS_top = BoScore_df.head(topn_stage1)') < src.index('ffl.apply(')
    assert 'apply_flag_filter = bool(apply_stage1_veto and ffl.ENABLED)' in src
    assert inspect.signature(s2.reproduce_pit_top).parameters['apply_flag_filter'].default is None


# ---- 2026-12-22: re-review R3 wording, and the owner's "Show both numbers" ----

def _thin_row(freq_label, rpy, reports):
    import flag_filter as F
    return {'reasons': [F.REASON_THIN], 'reports_available': reports, 'reporting_frequency': freq_label,
            'years_of_history': reports / float(rpy), 'rows_per_year': rpy}


def test_thin_history_reason_reads_cleanly_for_known_and_unknown_frequency():
    import flag_filter as F
    known = F.reasons_plain(_thin_row('quarterly', 4, 9))
    assert 'thin history: 9 quarterly reports, 2.2 years (the filter needs 3 years of quarterly reports)' in known
    unknown = F.reasons_plain(_thin_row('unknown (treated as quarterly)', 4, 3))
    assert '3 reports of unknown frequency (treated as quarterly), 0.8 years' in unknown
    assert 'needs 3 years of quarterly reports' in unknown
    assert unknown.count('unknown') == 1          # the label is said once, not spliced in twice


def test_newest_period_cover_is_display_only_and_follows_the_positive_interest_rule():
    import numpy as np, pandas as pd
    import generate_presentation as gp
    def frame(op, ie):
        return pd.DataFrame({'source': 'XX', 'date': pd.date_range('2024-03-31', periods=len(op), freq='3ME')[::-1],
                             'operatingIncome': op, 'interestExpense': ie})
    assert gp.compute_interest_coverage_newest(frame([60.0, 10.0, 10.0, 10.0], [10.0, 10.0, 10.0, 10.0])) == 6.0
    assert np.isnan(gp.compute_interest_coverage_newest(frame([60.0, 10.0], [0.0, 10.0])))     # zero interest
    assert np.isnan(gp.compute_interest_coverage_newest(frame([60.0, 10.0], [-5.0, 10.0])))    # negative interest
    assert np.isnan(gp.compute_interest_coverage_newest(pd.DataFrame()))
    # the median, not the newest period, is what the flags and the filter read
    f = frame([60.0, 10.0, 10.0, 10.0], [10.0, 10.0, 10.0, 10.0])
    assert gp.compute_interest_coverage(f, 4) == 1.0


def test_section_c_prints_both_cover_numbers_and_says_periods_not_quarters():
    import inspect
    import generate_presentation as gp
    src = inspect.getsource(gp.PresentationBuilder)
    assert "median of the last year's reporting periods" in src
    assert "median of the last year's quarters" not in src
    assert 'newest period alone: {ratio_format(compute_interest_coverage_newest(cdx_df))}' in src
