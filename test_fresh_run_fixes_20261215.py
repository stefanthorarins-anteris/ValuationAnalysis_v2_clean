"""The 2026-12-15 fresh-run fix batch, one focused test (or a small group) per item.

  1  replay reads the FETCH's share-count witness, not the pruned panel's
  2  refusal stamps on untouched rows stay bit-identical; Stage-1 index labels survive a splice
  3  forensic-gap charges carry their pool, so per-(pool, source) totals reconcile with the score
  4  `calc_simpleRatio`: object dtype / zero denominator -> NaN, never a raise or +/-inf
  5  exclusions: deterministic HTTP-200 gaps get their own longer-lived category
  6  the PIT universe's dead side refuses preferred / non-common registry lines
  7  RunProvenance carries the git commit and a tracked-file dirty flag
  8  negative book equity in the moat window is a scored ad-hoc penalty

No network, no pickles, no API key; anything written goes to `tmp_path`.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

import adhoc_penalty as ap
import calcMetrics as cm
import detectManipulation as dm
import exclusions as x
import getData_fmp as gdf
import nan_policy as npol
import postBo as pb
import universe_pit as up


# --------------------------------------------------------------------------- #
#  1.  replay witness                                                          #
# --------------------------------------------------------------------------- #
def _witness_panel():
    """One source, 6 quarters.  Equity 100M throughout; shares 6M on five rows, 1M on the
    newest.  The newest row has marketCap 5M -> price/book 0.05, inside the WITNESSED band
    (floor 0.02 < 0.05 < 0.10) and NOT under the floor.  On this pruned panel the share-count
    median is 6M, so the newest row's witness ratio is 6 (>= 5) and the band fires.  At fetch
    the full history (not in this frame) had a median of 1.1M -> ratio 1.1, so it did NOT."""
    dates = pd.to_datetime(['2024-01-01', '2024-04-01', '2024-07-01', '2024-10-01',
                            '2025-01-01', '2025-04-01'])
    return pd.DataFrame({
        'source': 'AAA', 'date': dates,
        'marketCap': [600e6, 600e6, 600e6, 600e6, 600e6, 5e6],
        'totalStockholdersEquity': [100e6] * 6,
        'weightedAverageShsOut': [6e6, 6e6, 6e6, 6e6, 6e6, 1e6],
        'price': [100.0, 100.0, 100.0, 100.0, 100.0, 5.0],
    })


def _refused_dates(rep):
    return set(pd.to_datetime(rep.loc[rep['relation'].str.startswith('price_scale'), 'date']))


def test_replay_witness_uses_fetch_stats_or_skips_the_band_never_the_pruned_median():
    df = _witness_panel()
    newest = pd.Timestamp('2025-04-01')
    #  The pruned-panel median (the old replay): the band fires.
    _, rep_old = npol.refuse_impossible_cells(df.copy())
    assert newest in _refused_dates(rep_old)
    #  The fetch's stats: ratio 1.1, no refusal.
    _, rep_fetch = npol.refuse_impossible_cells(df.copy(), witness_stats={'AAA': (1.1e6, 20)})
    assert newest not in _refused_dates(rep_fetch)
    #  A panel that proves the witness already ran at fetch: the band is skipped.
    _, rep_skip = npol.refuse_impossible_cells(df.copy(), witness_available=False)
    assert newest not in _refused_dates(rep_skip)


def test_the_floor_still_fires_when_the_band_is_skipped():
    df = _witness_panel()
    df.loc[5, 'marketCap'] = 1e6          # p/b 0.01: under the 0.02 floor, row-local
    _, rep = npol.refuse_impossible_cells(df, witness_available=False)
    lv = rep.loc[rep['relation'].str.startswith('price_scale'), 'level']
    assert len(lv) and set(lv) == {npol.PRICE_SCALE_LEVEL_FLOOR_WITNESS_UNKNOWN}


def _replay_dmdic(refusal_cols, stats=None):
    d = {'cdx_df': _witness_panel(), 'BoMetric_df': None,
         'inputSanityRefusals': pd.DataFrame([], columns=refusal_cols)}
    if stats is not None:
        d[npol.SHARE_COUNT_WITNESS_STATS_KEY] = stats
    return d


def test_sanitize_loaded_panel_reproduces_the_fetch_on_a_witnessed_panel():
    #  Fetched 2026-09-07..2026-12-15: the report has the `level` column, no stats -> no change.
    out, touched = gdf.sanitize_loaded_panel(
        _replay_dmdic(npol._SANITY_REPORT_COLS), verbose=False)
    assert touched == set() and len(out['inputSanityRefusals']) == 0
    #  Fetched after this fix: the stats are used -> no change.
    out, touched = gdf.sanitize_loaded_panel(
        _replay_dmdic(npol._SANITY_REPORT_COLS, {'AAA': (1.1e6, 20)}), verbose=False)
    assert touched == set()


@pytest.mark.parametrize('report', ['old-columns', 'missing', 'none'])
def test_sanitize_loaded_panel_stays_strict_on_a_panel_older_than_the_witness(monkeypatch, report):
    #  Pre-2026-09-07 report (7 columns, no `level`): the rule postdates the fetch, so the
    #  replay must run the witness IN FULL.  Captured at the call rather than run end to end,
    #  because a real refusal here triggers a Stage-1 rebuild this toy frame cannot feed.
    seen = {}
    real = npol.refuse_impossible_cells

    def spy(df, **kw):
        seen.update(kw)
        _, rep = real(df.copy(), **kw)
        seen['refused'] = _refused_dates(rep)
        return df, pd.DataFrame([], columns=npol._SANITY_REPORT_COLS)
    monkeypatch.setattr(npol, 'refuse_impossible_cells', spy)
    old_cols = [c for c in npol._SANITY_REPORT_COLS if c != 'level']
    d = _replay_dmdic(old_cols)
    if report == 'missing':
        del d['inputSanityRefusals']
    elif report == 'none':
        d['inputSanityRefusals'] = None     # what a rate-limit stop leaves behind
    gdf.sanitize_loaded_panel(d, verbose=False)
    assert seen.get('witness_available', True) is True and not seen.get('witness_stats')
    assert pd.Timestamp('2025-04-01') in seen['refused']


def test_fetch_stats_match_what_the_ratio_computes():
    df = _witness_panel()
    med, cnt = npol.share_count_witness_stats(df)
    assert med == pytest.approx(6e6) and cnt == 6


# --------------------------------------------------------------------------- #
#  2.  untouched rows identical                                                #
# --------------------------------------------------------------------------- #
def test_refusal_stamps_are_written_on_refused_rows_only():
    a = _witness_panel()
    a.loc[5, 'marketCap'] = 1e6                       # AAA newest refused by the floor
    b = _witness_panel().assign(source='BBB', marketCap=600e6)  # BBB clean
    df = pd.concat([a, b], ignore_index=True)
    df.index = df.index + 100                         # a non-Range index must survive too
    df[npol.SANITY_REFUSED_COLUMN] = pd.Series(np.nan, index=df.index, dtype=object)
    df[npol.SANITY_REFUSAL_LEVEL_COLUMN] = pd.Series(np.nan, index=df.index, dtype=object)
    df.loc[101, npol.SANITY_REFUSED_COLUMN] = ''      # the '' spelling must survive as ''
    out, rep = npol.refuse_impossible_cells(df.copy())
    refused_idx = 105
    assert len(rep) and set(out.index) == set(df.index) and list(out.index) == list(df.index)
    assert 'marketCap' in out.at[refused_idx, npol.SANITY_REFUSED_COLUMN]
    untouched = out.drop(index=refused_idx)
    pd.testing.assert_frame_equal(untouched, df.drop(index=refused_idx))
    assert out.at[101, npol.SANITY_REFUSED_COLUMN] == ''
    assert pd.isna(out.at[110, npol.SANITY_REFUSED_COLUMN])


def test_refused_stamp_reads_nan_and_empty_as_the_same_nothing():
    assert npol.refused_stamp(np.nan) == '' and npol.refused_stamp(None) == ''
    assert npol.refused_stamp('') == '' and npol.refused_stamp('price') == 'price'


def test_stage1_splice_keeps_untouched_labels_and_positions():
    bm = pd.DataFrame({'source': ['A', 'B', 'A', 'B', 'C'],
                       'date': pd.to_datetime(['2025-01-01'] * 5),
                       'v': [1.0, 2.0, 3.0, 4.0, 5.0]}, index=[10, 11, 12, 13, 14])
    rebuilt = [pd.DataFrame({'source': ['B', 'B'], 'date': pd.to_datetime(['2025-01-01'] * 2),
                             'v': [20.0, 40.0]})]
    out = gdf._splice_rebuilt_stage1(bm, rebuilt, {'B'})
    assert list(out.index) == [10, 11, 12, 13, 14]
    assert list(out['v']) == [1.0, 20.0, 3.0, 40.0, 5.0]
    pd.testing.assert_frame_equal(out.loc[[10, 12, 14]], bm.loc[[10, 12, 14]])


def test_stage1_splice_with_a_changed_row_count_still_keeps_untouched_labels():
    bm = pd.DataFrame({'source': ['A', 'B', 'B', 'C'], 'v': [1.0, 2.0, 3.0, 4.0]},
                      index=[10, 11, 12, 13])
    out = gdf._splice_rebuilt_stage1(bm, [pd.DataFrame({'source': ['B'], 'v': [9.0]})], {'B'})
    assert list(out['source']) == ['A', 'B', 'C']
    assert list(out.index) == [10, 11, 13] and list(out['v']) == [1.0, 9.0, 4.0]


# --------------------------------------------------------------------------- #
#  3.  forensic-gap pool                                                       #
# --------------------------------------------------------------------------- #
def test_forensic_gap_charges_carry_their_pool_and_totals_reconcile(monkeypatch, tmp_path):
    #  No Beneish rows at all -> every component absent and no verdict for both names.
    monkeypatch.setattr(dm, 'calcBeneishM', lambda *a, **k: (
        pd.DataFrame(columns=['symbol', 'M_Score']),
        pd.DataFrame({'source': [], 'M_Score_mean': []}), []))
    cdx = pd.DataFrame({'source': ['GEN', 'MIN'], 'date': pd.to_datetime(['2025-01-01'] * 2)})
    book = ap.PenaltyBook()
    book.add('GEN', 'other', 'another charge', 2.0, pool='general')
    pool_of = {'GEN': 'general', 'MIN': 'Mining'}
    dm.contribute_forensic_gap_points(cdx, ['GEN', 'MIN'], book, freq_map={},
                                      verbose=False, sector_map={}, pool_of=pool_of)
    items = book.itemised()
    gap = items[items['check'].str.startswith('forensic_gap')]
    assert len(gap) and gap['pool'].notna().all()
    assert dict(zip(gap['source'], gap['pool'])) == pool_of
    path = ap.write_evidence_csv(book, path=str(tmp_path / 'b.csv'))
    per = pd.read_csv(path).query("section == 'per_source'")
    #  ONE per-source row per name, and its total is what the score receives.
    assert per['source'].is_unique
    pen = book.penalty_by_source()
    for s, p in zip(per['source'], per['penalty']):
        assert p == pytest.approx(pen[s])


def test_pool_of_sources_puts_each_name_in_one_pool():
    gen = pd.DataFrame({'source': ['A', 'B']})
    carve = {'cohorts': {'REIT': pd.DataFrame({'source': ['C', 'A']})}}
    assert pb._pool_of_sources(gen, carve) == {'A': 'general', 'B': 'general', 'C': 'REIT'}


# --------------------------------------------------------------------------- #
#  4.  calc_simpleRatio                                                        #
# --------------------------------------------------------------------------- #
def test_simple_ratio_object_dtype_zero_denominator_is_nan_not_a_raise():
    df = pd.DataFrame({'up': pd.Series([5, 6, 7], dtype=object),
                       'dn': pd.Series([0, 2, None], dtype=object)})
    out = cm.calc_simpleRatio(df, 'up', 'dn')          # raised ZeroDivisionError before
    assert np.isnan(out[0]) and out[1] == 3.0 and np.isnan(out[2])


def test_simple_ratio_float_zero_denominator_is_nan_not_inf():
    df = pd.DataFrame({'up': [5.0, -5.0, 0.0], 'dn': [0.0, 0.0, 0.0]})
    out = cm.calc_simpleRatio(df, 'up', 'dn')
    assert all(np.isnan(v) for v in out)
    assert cm.calc_simpleRatio(df, 'up', 'Identity') == [5.0, -5.0, 0.0]


# --------------------------------------------------------------------------- #
#  5.  exclusion categories                                                    #
# --------------------------------------------------------------------------- #
def test_deterministic_content_gaps_are_not_transient():
    added = date(2026, 12, 15)
    e = {z.ticker: z for z in x.propose_from_run(
        ['P', 'E', 'D', 'X', 'L', 'H'], ['L'], added=added,
        pricefail=['P'], emptyfail=['E'], datefail=['D'], parsefail=['X'])}
    assert {t: e[t].category for t in e} == {
        'P': 'vendor_data_gap', 'E': 'vendor_data_gap', 'D': 'vendor_data_gap',
        'X': 'parse_error', 'L': 'short_history', 'H': 'transient_fetch'}
    assert e['P'].expires == '2027-03-15'          # 90 days
    assert e['H'].expires == '2026-12-29'          # 14 days: a true HTTP failure
    assert x.CATEGORIES['vendor_data_gap'][0] <= x.BLANKET_RETEST_DAYS
    assert 'vendor_data_gap' not in x.SCHEDULED_CATEGORIES     # still rotated


class _Resp:
    def __init__(self, status, payload=None, text=''):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        if self._payload is None:
            raise ValueError('not JSON')
        return self._payload


def test_a_malformed_200_body_stays_transient_but_an_empty_one_is_a_vendor_gap():
    """A throttled night can answer HTTP 200 with an HTML page: still `emptyfail` (pinned),
    but flagged, so it is NOT banked for 90 days.  An empty `[]` is a real coverage gap."""
    tf, lf, dfl, ef, mf = [], [], [], [], []
    gdf.getFsData_fmp('HTML', 'quarter', 24, 'http://b/', 'k', 2025, tf, lf, dfl, ef,
                      http_get=lambda *a, **k: _Resp(200, None, '<html>busy</html>'),
                      malformedfail=mf)
    gdf.getFsData_fmp('EMPTY', 'quarter', 24, 'http://b/', 'k', 2025, tf, lf, dfl, ef,
                      http_get=lambda *a, **k: _Resp(200, []), malformedfail=mf)
    assert ef == ['HTML', 'EMPTY'] and mf == ['HTML']
    cats = {z.ticker: z.category for z in x.propose_from_run(
        tf, lf, emptyfail=ef, malformedfail=mf)}
    assert cats == {'HTML': 'transient_fetch', 'EMPTY': 'vendor_data_gap'}


def test_without_buckets_the_old_two_way_split_holds():
    cats = {z.ticker: z.category for z in x.propose_from_run(['A', 'B'], ['B'])}
    assert cats == {'A': 'transient_fetch', 'B': 'short_history'}


def test_a_fresh_category_supersedes_the_machines_older_one_but_never_a_humans():
    old = x.Entry('AAA', 'transient_fetch', 'fetch failed on this run', '2026-12-10',
                  '2026-12-24', 'run-observed', 'live', '')
    human = x.Entry('BBB', 'transient_fetch', 'Stefan looked at this', '2026-12-01',
                    '2026-12-31', 'hand-edited', 'live', '')
    new = x.propose_from_run(['AAA', 'BBB'], [], added=date(2026, 12, 15),
                             pricefail=['AAA', 'BBB'])
    merged = x.merge_entries([old, human], new)
    live = [(e.ticker, e.category) for e in merged if e.status == 'live']
    assert ('AAA', 'transient_fetch') not in live and ('AAA', 'vendor_data_gap') in live
    assert ('BBB', 'transient_fetch') in live and ('BBB', 'vendor_data_gap') in live


# --------------------------------------------------------------------------- #
#  6.  preferreds in the PIT universe                                          #
# --------------------------------------------------------------------------- #
def test_pit_universe_dead_side_refuses_preferreds_and_notes():
    reg = pd.DataFrame({
        'symbol': ['CMRE', 'CMRE-PE', 'BPOPN', 'DEADCO'],
        'companyName': ['Costamare Inc.', 'Costamare Inc.',
                        'Popular Capital Trust I PFD 6.70% GTD', 'Dead Co'],
        'exchange': ['NYSE'] * 4,
        'ipoDate': ['2010-01-01'] * 4, 'delistedDate': ['2024-07-15'] * 4})
    reg['entity_id'] = reg['symbol']
    uni = set(up.build_universe([], registry=reg, as_of='2022-12-30'))
    assert uni == {'CMRE', 'DEADCO'}
    nc = up.non_common_registry_symbols(reg)
    assert set(nc) == {'CMRE-PE', 'BPOPN'} and nc['CMRE-PE'] == 'preferred-suffix'


def test_pit_universe_live_path_is_unchanged():
    assert up.build_universe(['AAA', 'BBB-PA']) == ['AAA', 'BBB-PA']


# --------------------------------------------------------------------------- #
#  7.  code version                                                            #
# --------------------------------------------------------------------------- #
class _R:
    def __init__(self, rc, out='', err=''):
        self.returncode, self.stdout, self.stderr = rc, out, err


def test_code_version_reports_sha_and_tracked_only_dirty_flag():
    calls = []

    def fake(cmd, **kw):
        calls.append(cmd)
        return _R(0, 'abc123\n') if cmd[1] == 'rev-parse' else _R(0, ' M postBo.py\n')
    v = pb._code_version(repo_dir='.', run=fake)
    assert v == {'git_commit': 'abc123', 'git_dirty': True, 'git_error': None}
    assert '--untracked-files=no' in calls[1]
    clean = pb._code_version(repo_dir='.', run=lambda c, **k: _R(0, 'abc123\n' if
                                                                   c[1] == 'rev-parse' else ''))
    assert clean['git_dirty'] is False


def test_code_version_never_raises_and_never_claims_clean_when_unknown():
    def boom(cmd, **kw):
        raise FileNotFoundError('git')
    v = pb._code_version(repo_dir='.', run=boom)
    assert v['git_commit'] is None and v['git_dirty'] is None and 'FileNotFoundError' in v['git_error']
    v = pb._code_version(repo_dir='.', run=lambda c, **k: _R(128, '', 'not a git repository'))
    assert v['git_commit'] is None and v['git_dirty'] is None and v['git_error']


# --------------------------------------------------------------------------- #
#  8.  negative equity                                                         #
# --------------------------------------------------------------------------- #
def test_negative_equity_points_are_monotone_and_harder_when_newest():
    pts = [pb.negative_equity_points(k, 20, False) for k in range(0, 21)]
    assert pts[0] == 0.0 and all(b > a for a, b in zip(pts[1:], pts[2:]))
    for k in range(1, 21):
        assert pb.negative_equity_points(k, 20, True) > pb.negative_equity_points(k, 20, False)
    assert pb.negative_equity_points(1, 20, False) == pytest.approx(5.5)
    assert pb.negative_equity_points(20, 20, True) == pytest.approx(25.0)
    #  Stricter than the growth charge it is calibrated against (DDI: 4 points).
    assert pb.negative_equity_points(1, 20, False) > 4.0


def _cdx(source, equity):
    n = len(equity)
    dates = pd.date_range(end='2025-10-01', periods=n, freq='QS')
    return pd.DataFrame({'source': source, 'date': dates,
                         'totalStockholdersEquity': equity,
                         'reportingFrequency': 'quarterly'})


def test_negative_equity_charge_is_scored_once_with_its_pool():
    cdx = pd.concat([
        _cdx('OLD', [-1.0, -1.0] + [5.0] * 22),          # 2 of 20 in-window, oldest end
        _cdx('NOW', [5.0] * 23 + [-3.0]),                # newest <= 0
        _cdx('OK', [5.0] * 24),
        _cdx('GAP', [5.0] * 23 + [np.nan]),              # NaN newest is not insolvency
        _cdx('OUT', [-5.0] * 24)], ignore_index=True)    # not in any pool: not charged
    book = ap.PenaltyBook()
    pool_of = {'OLD': 'general', 'NOW': 'REIT', 'OK': 'general', 'GAP': 'general'}
    df = pb.contribute_negative_equity_points(cdx, pool_of, book, verbose=False)
    pts = book.points_by_source()
    #  OLD: its two negative rows are the OLDEST 2 of 24, outside the newest-20 window.
    assert 'OLD' not in pts and 'OK' not in pts and 'GAP' not in pts and 'OUT' not in pts
    assert pts['NOW'] == pytest.approx(5.0 + 10.0 * 1 / 20 + 10.0)
    items = book.itemised()
    assert list(items['pool']) == ['REIT'] and list(items['check']) == [pb.CHECK_NEGATIVE_EQUITY]
    assert len(df) == 1


def test_negative_equity_window_matches_the_moat_flags():
    g = _cdx('X', [5.0] * 18 + [-1.0, 5.0, -2.0, 5.0, 5.0, 5.0]).iloc[::-1].reset_index(drop=True)
    k, m, newest, dates = pb.negative_equity_window(g, 20)
    assert (k, m, newest) == (2, 20, False) and len(dates) == 2


# --------------------------------------------------------------------------- #
#  Review 2026-12-15 follow-ups: F2, F3, F4                                    #
# --------------------------------------------------------------------------- #
def test_F2_a_touched_source_with_an_EMPTY_rebuild_loses_its_stale_rows():
    bm = pd.DataFrame({'source': ['A', 'B', 'A', 'B', 'C'], 'v': [1.0, 2.0, 3.0, 4.0, 5.0]},
                      index=[10, 11, 12, 13, 14])
    rebuilt = [pd.DataFrame({'source': pd.Series([], dtype=object), 'v': []}),   # A: empty
               pd.DataFrame({'source': ['B', 'B'], 'v': [20.0, 40.0]})]          # B: same count
    out = gdf._splice_rebuilt_stage1(bm, rebuilt, {'A', 'B'})
    assert 'A' not in set(out['source'])
    assert list(out['v']) == [20.0, 40.0, 5.0]
    pd.testing.assert_frame_equal(out.loc[[14]], bm.loc[[14]])     # untouched C identical


def _live(ticker, cat, exp):
    return x.Entry(ticker, cat, 'r', '2026-12-01', exp, 'run-observed', 'live', '')


@pytest.mark.parametrize('cat, exp', [('short_history', '2029-09-01'),
                                      ('vendor_data_gap', '2027-03-01')])
def test_F3_a_transient_night_never_shortens_a_longer_exclusion(cat, exp):
    new = x.propose_from_run(['AAA'], [], added=date(2026, 12, 15))   # transient, 14 days
    assert new[0].category == 'transient_fetch'
    merged = x.merge_entries([_live('AAA', cat, exp)], new)
    live = [(e.category, e.expires) for e in merged if e.status == 'live']
    assert live == [(cat, exp)]


def test_F3_a_longer_observation_still_supersedes_a_shorter_one():
    new = x.propose_from_run(['AAA'], [], added=date(2026, 12, 15), pricefail=['AAA'])
    merged = x.merge_entries([_live('AAA', 'transient_fetch', '2026-12-24')], new)
    assert [e.category for e in merged if e.status == 'live'] == ['vendor_data_gap']


def test_F4_an_untracked_py_file_makes_the_tree_dirty_but_run_artifacts_do_not():
    def fake(untracked):
        def run(cmd, **kw):
            if cmd[1] == 'rev-parse':
                return _R(0, 'abc\n')
            if cmd[1] == 'status':
                return _R(0, '')
            assert cmd[1] == 'ls-files' and cmd[-1] == '*.py'
            return _R(0, untracked)
        return run
    assert pb._code_version(repo_dir='.', run=fake('consolidated_pairs.py\n'))['git_dirty'] is True
    assert pb._code_version(repo_dir='.', run=fake(''))['git_dirty'] is False
