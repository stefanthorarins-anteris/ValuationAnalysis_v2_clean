"""Five fixes from the offline review of the 2026-10-05 run.  Each test fails on 0cc9ed6.

  1/4  `getData_fmp.sanitize_loaded_panel` -- the replay (`-loadbometric`) path now runs the
       fetch's quarter-collision repair, input-sanity refusal and derived re-stamp, rebuilds
       Stage-1 for what it touches, and is idempotent.  `resolve_quarter_collisions` is the
       shared rule (ENS / SNA: two fiscal quarters on one snapped date).
  2    `postBo.moatIdentifier` -- RoE and TL/Equity FAIL when equity <= 0 in the window.
  3    `postBo.postBoWrapper` -- the AdHocPenaltyBucket CSV is rewritten after Stage-2.
  5    `generate_presentation.page_current_ratio` -- the deck's verdict reads our quotient.
Wholly offline; nothing is written to the repo.
"""
import ast
import inspect
import os

import numpy as np
import pandas as pd
import pytest

import createDicts as cdic
import getData_fmp as gdf
import nan_policy as npol
import reporting_period as rp
import utils

_HERE = os.path.dirname(os.path.abspath(__file__))
_PREREQ = sorted({f for v in cdic.getDicts()[0].values() for f in v})


# --------------------------------------------------------------------------- #
#  helpers                                                                    #
# --------------------------------------------------------------------------- #
def _source(src, period_ends, filed=None):
    """One source's cdx rows, NEWEST-FIRST, snapped the way the ingest snaps them."""
    n = len(period_ends)
    df = pd.DataFrame({f: [np.nan] * n for f in _PREREQ})
    df['source'] = src
    df['periodEndDate'] = pd.to_datetime(period_ends)
    df['date'] = df['periodEndDate']
    df['fillingDate'] = pd.to_datetime(filed) if filed is not None else (
        df['periodEndDate'] + pd.Timedelta(days=40))
    for f, v in {'weightedAverageShsOut': 1e8, 'weightedAverageShsOutDil': 1e8,
                 'totalStockholdersEquity': 5e8, 'totalAssets': 1e9, 'totalLiabilities': 5e8,
                 'totalCurrentAssets': 4e8, 'totalCurrentLiabilities': 2e8, 'revenue': 3e8,
                 'netIncome': 3e7, 'netCashProvidedByOperatingActivities': 4e7,
                 'freeCashFlow': 3.5e7, 'grossProfit': 1.2e8, 'operatingIncome': 4e7,
                 'interestExpense': 5e6, 'depreciationAndAmortization': 1e7,
                 'bookValuePerShare': 5.0, 'marketCap': 8e8, 'earningsYield': 0.0375,
                 'netIncomePerShare': 0.3, 'eps': 0.3}.items():
        df[f] = v
    df = utils.setDatesToQuarterly(df)
    df[rp.FREQ_COLUMN] = 'quarterly'
    df = gdf.stamp_price(df)
    return gdf.stamp_graham_and_epsTTM(df, 4)


def _bometric(tf):
    """That source's Stage-1 rows through the production builder (newest-first)."""
    tf = tf.reset_index(drop=True)
    dd = cdic.getDicts()
    tmp = pd.DataFrame(columns=list(utils.initBoMetric_fromDict()['BoMetric_df'].columns))
    tmp['date'] = tf['date'].values
    tmp['source'] = tf['source'].iloc[0]
    return gdf.build_bometric_rows(tf, tmp, 4, dicts=(dd[2], dd[3], dd[5], dd[4], dd[6]))


def _quarters(n, newest='2025-12-31'):
    return list(pd.date_range(end=newest, periods=n, freq='QE')[::-1])


def _saved_panel():
    """A saved-panel-shaped dict: cdx ASCENDING per source, BoMetric DESCENDING.

    BAD carries an ATRI-shape price-scale contradiction on one row (marketCap / equity 0.0016)
    that the fetch never refused -- a rule added after the panel was saved.  DUP is a 52/53-week
    filer whose quarter ending 2025-10-04 floor-snaps onto the real Oct-Dec quarter.  OK is clean.
    """
    bad = _source('BAD', _quarters(12))
    bad.loc[5, ['marketCap', 'price']] = [8e5, 0.008]
    dup = _source('DUP', ['2025-12-27', '2025-10-04', '2025-06-28', '2025-03-29', '2024-12-28',
                          '2024-09-28', '2024-06-29', '2024-03-30', '2023-12-30', '2023-09-30',
                          '2023-06-24', '2023-03-25'])
    ok = _source('OK', _quarters(12))
    frames = [bad, dup, ok]
    bm = pd.concat([_bometric(f) for f in frames], ignore_index=True)
    #  ascending by a STABLE sort, so duplicate-date twins keep ingest order (as data_quality's)
    cdx = pd.concat([f.sort_values('date', kind='stable') for f in frames], ignore_index=True)
    rep = pd.DataFrame([{'source': 'DUP', 'date': pd.Timestamp('2025-10-01'), 'occ': 1,
                         'relation': 'old', 'ratio': 1.0, 'field': 'totalAssets',
                         'value': 1.0, 'level': ''}], columns=npol._SANITY_REPORT_COLS)
    return {'cdx_df': cdx, 'BoMetric_df': bm, 'inputSanityRefusals': rep}


# --------------------------------------------------------------------------- #
#  FIX 4 -- quarter collisions                                                #
# --------------------------------------------------------------------------- #
def test_a_floor_snap_collision_is_RESNAPPED_not_dropped():
    """ENS shape: 2023-10-01 twice and 2023-04-01 missing.  Both rows are real quarters, so
    the fix re-dates the one that ends early in a calendar quarter instead of dropping it."""
    tf = _source('ENS', ['2024-03-31', '2023-12-31', '2023-10-01', '2023-07-02', '2023-04-02'])
    assert tf['date'].duplicated().any()
    out, rs, dr = gdf.resolve_quarter_collisions(tf)
    assert (rs, dr) == (3, 0)
    assert list(out['date'].dt.strftime('%Y-%m-%d')) == [
        '2024-01-01', '2023-10-01', '2023-07-01', '2023-04-01', '2023-01-01']
    #  idempotent
    again, rs2, dr2 = gdf.resolve_quarter_collisions(out)
    assert (rs2, dr2) == (0, 0) and again.equals(out)


def test_a_collision_that_survives_the_resnap_keeps_the_latest_filing():
    tf = _source('AZO', ['2025-12-31', '2025-11-20', '2025-08-30'],
                 filed=['2026-02-10', '2025-12-15', '2025-10-20'])
    out, rs, dr = gdf.resolve_quarter_collisions(tf)
    assert dr == 1 and not out['date'].duplicated().any()
    assert pd.Timestamp('2025-12-31') in set(out['periodEndDate'])
    assert pd.Timestamp('2025-11-20') not in set(out['periodEndDate'])


def test_the_fetch_loop_repairs_collisions_before_the_sanity_hook():
    src = inspect.getsource(gdf.get_fundamentals_fmp)
    assert 'resolve_quarter_collisions(tempfund)' in src
    assert src.index('resolve_quarter_collisions(') < src.index('refuse_impossible_cells(')


# --------------------------------------------------------------------------- #
#  FIX 1 -- the replay path                                                   #
# --------------------------------------------------------------------------- #
def test_the_replay_path_refuses_rebuilds_stage1_and_leaves_clean_sources_alone():
    d0 = _saved_panel()
    d1, touched = gdf.sanitize_loaded_panel(d0, verbose=False)
    assert touched == {'BAD', 'DUP'}
    cdx, bm = d1['cdx_df'], d1['BoMetric_df']
    #  the contradicted cells are refused and the derived price follows them
    bad_row = cdx[(cdx['source'] == 'BAD') & cdx['marketCap'].isna()]
    assert len(bad_row) == 1 and np.isnan(bad_row['price'].iloc[0])
    #  ... and Stage-1 is rebuilt from the refused frame, not left on the raw value
    when = bad_row['date'].iloc[0]
    old = d0['BoMetric_df']
    before = old[(old['source'] == 'BAD') & (old['date'] == when)].iloc[0]
    after = bm[(bm['source'] == 'BAD') & (bm['date'] == when)].iloc[0]
    moved = [c for c in bm.columns if c not in ('date', 'source')
             and pd.notna(pd.to_numeric(before[c], errors='coerce'))
             and pd.isna(pd.to_numeric(after[c], errors='coerce'))]
    assert moved, 'no Stage-1 criterion went absent on the refused row'
    #  DUP: unique, ascending, the early-ending quarter moved back a quarter; Stage-1 agrees
    dup = cdx[cdx['source'] == 'DUP']
    assert not dup['date'].duplicated().any() and dup['date'].is_monotonic_increasing
    assert dup.loc[dup['periodEndDate'] == '2025-10-04', 'date'].iloc[0] == pd.Timestamp('2025-07-01')
    assert not bm[bm['source'] == 'DUP']['date'].duplicated().any()
    #  the fetch-time refusal of the re-dated row is re-keyed, and new refusals are APPENDED
    rep = d1['inputSanityRefusals']
    old_entry = rep[rep['relation'] == 'old']
    assert len(old_entry) == 1
    assert pd.Timestamp(old_entry['date'].iloc[0]) == pd.Timestamp('2025-07-01')
    assert int(old_entry['occ'].iloc[0]) == 0
    assert (rep['source'] == 'BAD').any()
    #  OK is untouched: same Stage-1 rows, same values
    o0 = old[old['source'] == 'OK'].reset_index(drop=True)
    o1 = bm[bm['source'] == 'OK'].reset_index(drop=True)
    pd.testing.assert_frame_equal(o0, o1)
    c0 = d0['cdx_df'][d0['cdx_df']['source'] == 'OK'].drop(columns=[npol.SANITY_REFUSED_COLUMN],
                                                            errors='ignore')
    c1 = cdx.loc[cdx['source'] == 'OK', c0.columns]      # the pass may ADD its stamp columns
    pd.testing.assert_frame_equal(c0, c1)


def test_the_replay_hook_is_idempotent():
    d1, _ = gdf.sanitize_loaded_panel(_saved_panel(), verbose=False)
    d2, touched = gdf.sanitize_loaded_panel(d1, verbose=False)
    assert touched == set()
    pd.testing.assert_frame_equal(d1['cdx_df'], d2['cdx_df'])
    pd.testing.assert_frame_equal(d1['BoMetric_df'], d2['BoMetric_df'])
    assert len(d2['inputSanityRefusals']) == len(d1['inputSanityRefusals'])


def test_the_load_path_calls_the_hook_and_provenance_names_the_panel():
    sb = open(os.path.join(_HERE, 'Sbocker.py'), encoding='utf-8').read()
    load_branch = sb[sb.rindex("datandmetricdic = utils.loadWrapper('metric', loadmetricdic)"):]
    assert 'gdf.sanitize_loaded_panel(datandmetricdic)' in load_branch[:3000]
    assert 'csf.getAves2' in load_branch[:3000]
    import postBo as pb
    src = inspect.getsource(pb.writeResWrapper)
    assert "'panel_fetch_date': resdic.get('panel_fetch_date')" in src
    assert "'panel_fetch_date'" in inspect.getsource(gdf.get_fundamentals_fmp)


# --------------------------------------------------------------------------- #
#  FIX 2 -- moatScore on negative equity                                      #
# --------------------------------------------------------------------------- #
def _moat_cdx(src, equity, ni=-1.0e7, roe=None):
    n = len(equity)
    eq = np.asarray(equity, dtype=float)
    return pd.DataFrame({
        'source': src, 'date': pd.date_range(end='2025-10-01', periods=n, freq='QS'),
        'pfcfRatio': 20.0, 'grossProfitMargin': 0.5, 'revenue': 1e8, 'totalAssets': 1e8,
        'returnOnEquity': (ni / eq) if roe is None else roe, 'returnOnAssets': 0.05,
        'returnOnCapitalEmployed': 0.05, 'grossProfit': 5e7,
        'sellingGeneralAndAdministrativeExpenses': 1e7, 'depreciationAndAmortization': 1e6,
        'netProfitMargin': 0.1, 'netIncomePerShare': 0.1, 'capexPerShare': 0.01,
        'totalLiabilities': 2e7, 'totalStockholdersEquity': eq,
        rp.FREQ_COLUMN: 'quarterly'})


def test_moat_fails_RoE_and_TLtoEquity_when_equity_is_not_positive():
    """PBYI shape: two negative-equity quarters, mean TL/E negative, loss over negative equity
    reads as a high RoE.  Both used to tick; both must fail."""
    import postBo as pb
    neg = _moat_cdx('NEG', [-2e7] * 20)                 # loss over negative equity: RoE +0.5
    two = _moat_cdx('TWO', [5e6] * 18 + [-2e7, -3e7], roe=0.01)   # the two NEWEST < 0
    pos = _moat_cdx('POS', [5e7] * 20, ni=1e7)
    m = pb.moatIdentifier(['NEG', 'TWO', 'POS'],
                          pd.concat([neg, two, pos], ignore_index=True)).set_index('source')
    #  0cc9ed6: RoE +1.85 and TLtoEquity +1.80 for NEG -- both ticked
    assert np.isnan(m.loc['NEG', 'RoE']) and np.isnan(m.loc['NEG', 'TLtoEquity'])
    assert np.isnan(m.loc['TWO', 'TLtoEquity'])
    #  a solvent name still scores both
    assert m.loc['POS', 'RoE'] > 0 and m.loc['POS', 'TLtoEquity'] > 0
    #  strict: ONE non-positive row in the window is enough, it is not averaged away
    one = _moat_cdx('ONE', ([5e7] * 19 + [0.0])[::-1], ni=1e7)
    m1 = pb.moatIdentifier(['ONE'], one).set_index('source')
    assert np.isnan(m1.loc['ONE', 'TLtoEquity']) and np.isnan(m1.loc['ONE', 'RoE'])


# --------------------------------------------------------------------------- #
#  FIX 3 -- the penalty bucket CSV carries the Stage-2 ladder                 #
# --------------------------------------------------------------------------- #
def test_the_penalty_bucket_is_written_after_the_last_stage2_pool():
    import postBo as pb
    tree = ast.parse(inspect.getsource(pb.postBoWrapper))
    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            calls.setdefault(node.func.attr, []).append(node.lineno)
    assert max(calls['write_evidence_csv']) > max(calls['postBoScoreRanking'])
    #  and the resdic copy is refreshed after the cohort pools too
    src = inspect.getsource(pb.postBoWrapper)
    assert src.rindex("resdic['adhoc_penalty'] = penalty_book.itemised()") > \
        src.rindex('pbr.postBoScoreRanking(')


# --------------------------------------------------------------------------- #
#  FIX 5 -- Q-110: the deck's current-ratio verdict                           #
# --------------------------------------------------------------------------- #
def _cr_cdx(tca, tcl, vendor):
    return pd.DataFrame({'source': 'X', 'date': pd.to_datetime(['2025-10-01', '2025-07-01']),
                         'totalCurrentAssets': tca, 'totalCurrentLiabilities': tcl,
                         'currentRatio': vendor})


def test_the_deck_reads_our_current_ratio_not_the_vendor_zero():
    import generate_presentation as gp
    #  the rank-7 case: vendor 0.0 against a balance sheet that says 5.75
    assert gp.page_current_ratio(_cr_cdx([5.75e9, 5e9], [1e9, 1e9], [0.0, 5.0]), 'X') == \
        pytest.approx(5.75)
    #  no quotient -> the vendor value, value-checked
    assert gp.page_current_ratio(_cr_cdx([np.nan] * 2, [np.nan] * 2, [1.3, 1.2]), 'X') == \
        pytest.approx(1.3)
    assert np.isnan(gp.page_current_ratio(_cr_cdx([np.nan] * 2, [np.nan] * 2, [0.0, 0.0]), 'X'))
    assert "L('currentRatio')" not in inspect.getsource(gp.PresentationBuilder.evaluate_page)


def test_a_panel_already_sanitised_at_fetch_passes_the_replay_hook_untouched():
    """The fetch refuses per ticker, newest-first; a replay of THAT panel must change nothing."""
    frames = []
    for f in (_source('BAD', _quarters(12)), _source('OK', _quarters(12))):
        if f['source'].iloc[0] == 'BAD':
            f.loc[5, ['marketCap', 'price']] = [8e5, 0.008]
        f, _ = npol.refuse_impossible_cells(f, verbose=False)
        f, _ = gdf.restamp_derived_after_refusal(f)
        frames.append(f)
    d0 = {'cdx_df': pd.concat([f.iloc[::-1] for f in frames], ignore_index=True),
          'BoMetric_df': pd.concat([_bometric(f) for f in frames], ignore_index=True)}
    d1, touched = gdf.sanitize_loaded_panel(d0, verbose=False)
    assert touched == set()
    pd.testing.assert_frame_equal(d0['BoMetric_df'], d1['BoMetric_df'])


def test_without_periodEndDate_a_collision_is_left_alone_not_dropped():
    """Dropping a twin is the treatment measured as harmful; with nothing to re-snap from, the
    frame is returned unchanged rather than losing a real quarter."""
    tf = _source('OLD', ['2024-03-31', '2023-12-31', '2023-10-01']).drop(columns='periodEndDate')
    out, rs, dr = gdf.resolve_quarter_collisions(tf)
    assert (rs, dr) == (0, 0) and out.equals(tf)


def test_the_fetch_loop_RUNS_a_colliding_ticker_end_to_end(monkeypatch, tmp_path):
    """Drive get_fundamentals_fmp offline on ENS-shaped statements: the ticker must not
    PARSE-FAIL, and cdx_df and BoMetric_df must carry the same unique, re-snapped dates."""
    pre = cdic.getDicts()[0]
    ends = [d.strftime('%Y-%m-%d') for d in pd.to_datetime([
        '2025-12-27', '2025-10-04', '2025-06-28', '2025-03-29', '2024-12-28', '2024-09-28',
        '2024-06-29', '2024-03-30', '2023-12-30', '2023-09-30', '2023-06-24', '2023-03-25',
        '2022-12-24', '2022-09-24', '2022-06-25', '2022-03-26', '2021-12-25', '2021-09-25',
        '2021-06-26', '2021-03-27'])]
    n = len(ends)
    vals = {'totalStockholdersEquity': 5e8, 'totalAssets': 1e9, 'totalLiabilities': 5e8,
            'totalCurrentAssets': 4e8, 'totalCurrentLiabilities': 2e8, 'marketCap': 8e8,
            'weightedAverageShsOut': 1e8, 'weightedAverageShsOutDil': 1e8,
            'bookValuePerShare': 5.0, 'earningsYield': 0.0375, 'revenue': 3e8,
            'netIncome': 3e7, 'netIncomePerShare': 0.3}

    def stmt(key):
        df = pd.DataFrame({'date': ends})
        for f in pre[key]:
            df[f] = vals.get(f, 1.0)
        if key == 'inc':
            df['period'] = ['Q4', 'Q3', 'Q2', 'Q1'] * (n // 4)
            df['reportedCurrency'] = 'USD'
            df['fillingDate'] = [(pd.Timestamp(e) + pd.Timedelta(days=40)).strftime('%Y-%m-%d')
                                 for e in ends]
            df['acceptedDate'] = df['fillingDate']
        return df

    def fake(ticker, period, limit, baseurl, api_key, compyear, tf, lf, dfl, ef, *a, **k):
        return (stmt('km'), stmt('fr'), stmt('inc'), stmt('bs'), stmt('cf'), tf, lf, dfl, ef)

    monkeypatch.setattr(gdf, 'getFsData_fmp', fake)
    import transfer_utils as tu
    monkeypatch.setattr(tu, 'EVIDENCE_DIR', str(tmp_path))      # the fetch writes evidence CSVs
    monkeypatch.chdir(tmp_path)
    init = utils.initBoMetric_fromDict()
    res = gdf.get_fundamentals_fmp(pd.DataFrame({'symbol': ['ENS'], 'exchangeShortName': ['NYSE']}),
                                   init['cdx_df'], init['BoMetric_df'], 'https://offline/', 'X',
                                   2026, period='quarter', limit=n)
    assert 'ENS' not in res['parsefail'] and 'ENS' not in res['tickersfailed']
    assert res['quarterCollisions'] and res['quarterCollisions'][0][0] == 'ENS'
    c = res['cdx_df'][res['cdx_df']['source'] == 'ENS']
    b = res['BoMetric_df'][res['BoMetric_df']['source'] == 'ENS']
    assert not c['date'].duplicated().any() and not b['date'].duplicated().any()
    assert set(pd.to_datetime(b['date'])) <= set(pd.to_datetime(c['date']))
    assert pd.Timestamp('2025-07-01') in set(pd.to_datetime(c['date']))


def _r4_page(neg_eq, roe=0.05, newest=False):
    """evaluate_page on a stubbed builder: only the inputs R4 reads carry values."""
    import generate_presentation as gp
    b = object.__new__(gp.PresentationBuilder)
    cdx = _cr_cdx([4e8, 4e8], [2e8, 2e8], [2.0, 2.0])
    b.get_cdx_for_ticker = lambda t: cdx
    b.raw_metric = lambda t, k: roe if k == 'returnOnEquity' else np.nan
    b.ext_val = lambda t, k: np.nan
    b.markers = {}
    b.get_moat_components = lambda t: {
        'TLtoEquity': np.nan, 'negativeEquity': neg_eq, 'negativeEquityNewest': newest,
        'negativeEquityNote': 'equity <= 0 in 2 of 20 periods in the moat window (latest: 2025-07-01)'}
    b.forensic_scores = lambda t: {'M-Score': np.nan, 'C-Score': np.nan, 'M_flag': False,
                                   'M_drivers': '', 'reason': '', 'note': '', 'tag': None,
                                   'source': 'stub'}
    b.forensic_validity = lambda t: (True, None)
    ev = b.evaluate_page('X', 'general')
    return ev.get('returnOnEquity'), ev


def test_negative_equity_FIRES_the_R4_red_flag_instead_of_going_silent_on_NaN():
    e, _ = _r4_page(np.bool_(True))
    assert e and e[2] and 'equity <= 0 in 2 of 20 periods' in e[4], e
    assert 'insolvent' not in e[4], 'positive equity on the newest row is not insolvency'
    e1, _ = _r4_page(True, newest=True)
    assert 'insolvent on its newest filing' in e1[4]
    e2, _ = _r4_page(False)
    assert not (e2 and e2[2]), e2
    #  and moatIdentifier publishes the field R4 reads
    import postBo as pb
    m = pb.moatIdentifier(['N', 'T'], pd.concat([
        _moat_cdx('N', [-2e7] * 20),
        _moat_cdx('T', [5e6] * 17 + [-2e7, 5e6, 5e6], roe=0.01)], ignore_index=True)
    ).set_index('source')
    assert bool(m.loc['N', 'negativeEquity']) and bool(m.loc['N', 'negativeEquityNewest'])
    assert m.loc['T', 'negativeEquityNote'] ==         'equity <= 0 in 1 of 20 periods in the moat window (latest: 2025-04-01)'
    assert not bool(m.loc['T', 'negativeEquityNewest'])


def test_ladder_charges_of_the_general_AND_a_cohort_pool_are_in_the_written_csv(tmp_path):
    """With the write moved after Stage-2 (asserted above), the file carries every pool's
    `imputed_weight_share` charge per name -- exercised through the real ladder and writer."""
    import adhoc_penalty as ap
    import postBoRank as pbr
    book = ap.PenaltyBook()
    for pool, src in (('general', 'GEN1'), ('REIT', 'REIT1')):
        pbr.imputation_ladder(pd.DataFrame({'source': [src], 'imputed_weight_share': [0.07],
                                            'n_imputed_cols': [1], 'n_weighted_cols': [19],
                                            'imputed_cols': ['RoA']}),
                              penalty_book=book, pool_label=pool, verbose=False)
    out = pd.read_csv(ap.write_evidence_csv(book, path=str(tmp_path / 'b.csv')))
    items = out[(out['section'] == 'per_item') & (out['check'] == pbr.CHECK_IMPUTED_WEIGHT)]
    assert set(zip(items['pool'], items['source'])) == {('general', 'GEN1'), ('REIT', 'REIT1')}


# --------------------------------------------------------------------------- #
#  review 2026-11-30                                                          #
# --------------------------------------------------------------------------- #
def _pruned(d, src, n_oldest):
    """The saved panel after data_quality removed `src`'s `n_oldest` oldest company rows."""
    c = d['cdx_df']
    drop = c[c['source'] == src].index[:n_oldest]          # cdx is ascending
    return dict(d, cdx_df=c.drop(index=drop))


def test_the_rebuild_keeps_exactly_the_saved_stage1_rows_of_a_pruned_source():
    """A pruned source: the fetch's Stage-1 rows survive pruning, so a fresh rpy-trim would cut
    another year (08-11: 001230.KS 9 -> 5).  The rebuild keeps the saved row count, with the
    saved values on the rows whose windows reached into the pruned history."""
    d0 = _pruned(_saved_panel(), 'BAD', 4)
    before = d0['BoMetric_df'][d0['BoMetric_df']['source'] == 'BAD'].reset_index(drop=True)
    d1, touched = gdf.sanitize_loaded_panel(d0, verbose=False)
    assert 'BAD' in touched
    after = d1['BoMetric_df'][d1['BoMetric_df']['source'] == 'BAD'].reset_index(drop=True)
    n_cdx = 12 - 4
    assert len(after) == min(len(before), n_cdx)
    assert list(after['date']) == list(before['date'].head(len(after)))
    n_old = len(after) - (n_cdx - 4)
    cols = [c for c in before.columns if c not in ('date', 'source')]
    got = after[cols].tail(n_old).reset_index(drop=True).apply(pd.to_numeric, errors='coerce')
    want = (before[cols].iloc[len(after) - n_old:len(after)].reset_index(drop=True)
            .apply(pd.to_numeric, errors='coerce'))
    #  the newly refused date's kept row is BLANKED (strict); the other kept rows are the saved
    when = d1['cdx_df'].loc[(d1['cdx_df']['source'] == 'BAD')
                            & d1['cdx_df']['marketCap'].isna(), 'date'].iloc[0]
    blank = after['date'].tail(n_old).reset_index(drop=True) == when
    assert blank.sum() == 1 and got[blank].isna().all(axis=None)
    pd.testing.assert_frame_equal(got[~blank], want[~blank], check_dtype=False)


def test_the_replay_restamp_blanks_graham_but_not_the_ttm_of_a_pruned_frame():
    """Behavioural: a refused `bookValuePerShare` blanks `grahamNumber` and is RECORDED as a
    derived refusal; the oldest rows of a pruned frame keep the epsTTM the fetch computed."""
    d0 = _pruned(_saved_panel(), 'BAD', 4)
    c0 = d0['cdx_df']
    d1, _ = gdf.sanitize_loaded_panel(d0, verbose=False)
    c1 = d1['cdx_df']
    bad = c1[c1['source'] == 'BAD']
    hit = bad['bookValuePerShare'].isna()
    assert hit.sum() == 1 and bad.loc[hit, 'grahamNumber'].isna().all()
    rep = d1['inputSanityRefusals']
    assert (rep['relation'] == npol.derived_refusal_relation('grahamNumber')).any()
    pd.testing.assert_series_equal(c0.loc[bad.index, 'epsTTM'], c1.loc[bad.index, 'epsTTM'])


def test_redating_that_would_INVENT_a_collision_is_not_adopted():
    """The reviewer's repro: a mid-quarter filer with one RESTATED duplicate of its 2023-11-14
    quarter.  Re-dating the whole source put 2023-11-14 and 2023-08-15 on one date and dropped
    a real quarter (dr=2).  Now the restated twin goes first and nothing else moves."""
    tf = _source('MID', ['2024-02-14', '2023-11-14', '2023-11-14', '2023-08-15', '2023-05-15',
                         '2023-02-14'],
                 filed=['2024-03-20', '2024-01-10', '2023-12-20', '2023-09-20', '2023-06-20',
                        '2023-03-20'])
    out, rs, dr = gdf.resolve_quarter_collisions(tf)
    assert (rs, dr) == (0, 1)
    assert set(out['periodEndDate'].dt.strftime('%Y-%m-%d')) == {
        '2024-02-14', '2023-11-14', '2023-08-15', '2023-05-15', '2023-02-14'}
    assert out.loc[out['periodEndDate'] == '2023-11-14', 'fillingDate'].iloc[0] == \
        pd.Timestamp('2024-01-10')


def test_the_penalty_csv_totals_per_POOL_not_across_pools(tmp_path):
    import adhoc_penalty as ap
    book = ap.PenaltyBook()
    book.add('X', 'imputed_weight_share', 'a', 2.0, pool='general')
    book.add('X', 'imputed_weight_share', 'b', 3.0, pool='Mining')
    out = pd.read_csv(ap.write_evidence_csv(book, path=str(tmp_path / 'b.csv')))
    tot = out[out['section'] == 'per_source'].set_index('pool')
    assert tot.loc['general', 'points'] == 2.0 and tot.loc['Mining', 'points'] == 3.0


def test_fcf_growth_years_come_from_the_legs_dates_not_the_row_count():
    """One missing quarter inside the window: 16 rows span 3.25 years between the legs, and
    the rate must use 3.25, not the 3.0 the row count implies."""
    import stage2_metrics as sm
    v = [4.0] * 4 + [3.0] * 8 + [2.0] * 8
    dates = list(pd.date_range(end='2026-04-01', periods=21, freq=pd.DateOffset(months=3))[::-1])
    del dates[6]                                          # the gap: 20 rows over 21 quarters
    f = pd.DataFrame({'date': dates, 'freeCashFlow': v, 'weightedAverageShsOut': 1.0})
    out = sm.free_cash_flow_per_share_growth(f.freeCashFlow, f.weightedAverageShsOut, 16,
                                             rpy=4, tempcdx=f)
    assert out == pytest.approx((16.0 / 8.0) ** (1 / 3.25) - 1.0)
