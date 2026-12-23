"""
EnergyShipping carve cohort (owner ruling, 2026-12-20).

Stefán: "we have categories. Seems to me that we should not include shipping and oil and gas in
the top 20."  Marine Shipping and every '* Oil & Gas *' FMP industry leave the GENERAL pool before
head(100) (so the general list backfills, as for Mining) and get their own side list, scored on the
GENERAL weight vector and vetoed with the general flag set.
"""
import numpy as np
import pandas as pd
import pytest

import carveOut as co
import scoringWeights as sw


def _fund(symbols):
    return pd.DataFrame({'eq_assets': 0.5, 'rev_assets': 0.5}, index=list(symbols))


# --------------------------------------------------------------------------- #
#  membership                                                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('industry', [
    'Marine Shipping', 'Oil & Gas Exploration & Production', 'Oil & Gas Integrated',
    'Oil & Gas Equipment & Services', 'Oil & Gas Midstream', 'Oil & Gas Refining & Marketing',
    'Oil & Gas Drilling', 'Oil & Gas Energy'])
def test_the_ruled_industries_are_members(industry):
    assert co.is_energy_shipping_industry(industry)


@pytest.mark.parametrize('industry', [
    'Coal', 'Uranium', 'Regulated Gas', 'Solar', 'Airlines, Airports & Air Services',
    'Trucking', 'Integrated Freight & Logistics', 'Chemicals', '', None, float('nan')])
def test_nothing_else_is_a_member(industry):
    #  coal and uranium stay where they are (ruling: "nothing else"); a utility's 'Regulated Gas'
    #  does not contain 'Oil & Gas'; an absent industry is never a member
    assert not co.is_energy_shipping_industry(industry)


def test_classify_routes_only_names_every_other_rule_left_general():
    syms = ['SHIP', 'OILP', 'COAL', 'TECH', 'NOIND', 'MINE_OG', 'REIT_OG', 'BANK_OG']
    sector = {'SHIP': 'Industrials', 'OILP': 'Energy', 'COAL': 'Energy', 'TECH': 'Technology',
              'NOIND': 'Energy', 'MINE_OG': 'Basic Materials', 'REIT_OG': 'Real Estate',
              'BANK_OG': 'Financial Services'}
    industry = {'SHIP': 'Marine Shipping', 'OILP': 'Oil & Gas Exploration & Production',
                'COAL': 'Coal', 'TECH': 'Software', 'MINE_OG': 'Oil & Gas Integrated',
                'REIT_OG': 'Oil & Gas Midstream', 'BANK_OG': 'Oil & Gas Drilling'}
    names = {s: s + ' Holdings' for s in syms}
    lab, why = co.classify(syms, sector, _fund(syms), names, industry)
    assert lab['SHIP'] == lab['OILP'] == co.ENERGY_SHIPPING
    assert why['OILP'] == 'industry:Oil & Gas Exploration & Production'
    assert lab['COAL'] == 'general' and lab['TECH'] == 'general'
    #  UNMAPPED -> general, the module's convention for a name with no sector
    assert lab['NOIND'] == 'general'
    #  the five existing cohorts are decided FIRST and cannot move
    assert lab['MINE_OG'] == co.MATERIALS         # Basic Materials; its industry is no miner's
    assert lab['REIT_OG'] == 'REIT'
    assert lab['BANK_OG'] in (co.FIN2_MANAGER, co.FIN3_BALSHEET)


def test_classify_is_bit_identical_for_every_non_member():
    """Switching the rule off changes nothing but the members' labels."""
    syms = ['A', 'B', 'C', 'D']
    sector = {'A': 'Energy', 'B': 'Basic Materials', 'C': 'Financial Services', 'D': 'Technology'}
    industry = {'A': 'Oil & Gas Integrated', 'B': 'Gold', 'C': 'Banks - Regional',
                'D': 'Semiconductors'}
    names = {s: s for s in syms}
    on, _ = co.classify(syms, sector, _fund(syms), names, industry)
    off, _ = co.classify(syms, sector, _fund(syms), names, {k: v for k, v in industry.items()
                                                             if k != 'A'})
    assert on['A'] == co.ENERGY_SHIPPING and off['A'] == 'general'
    assert (on.drop('A') == off.drop('A')).all()


# --------------------------------------------------------------------------- #
#  scoring: the GENERAL vector, by name, never by a dict miss                  #
# --------------------------------------------------------------------------- #
def test_the_side_list_scores_on_the_GENERAL_vector_by_ruling():
    assert co.ENERGY_SHIPPING in co.SIDE_COHORTS
    assert co.ENERGY_SHIPPING in co.GENERAL_VECTOR_COHORTS
    assert co.ENERGY_SHIPPING not in sw.COHORT_WEIGHTS          # no cohort vector
    assert co.ENERGY_SHIPPING not in sw.COHORT_LABELS           # Rule PROP does not derive one
    assert co.cohort_weight_override(co.ENERGY_SHIPPING) is None
    for lab in sw.COHORT_LABELS:
        assert co.cohort_weight_override(lab) is co.COHORT_WEIGHTS[lab]


def test_a_label_with_NO_weight_decision_RAISES_instead_of_inheriting_the_general_vector():
    with pytest.raises(KeyError, match='no weight decision'):
        co.cohort_weight_override('SomeNewCohort')


def test_postBo_reads_the_override_through_the_deciding_function():
    import inspect
    import postBo
    src = inspect.getsource(postBo.postBoWrapper)
    assert 'co.cohort_weight_override(label)' in src
    assert 'co.COHORT_WEIGHTS.get(label)' not in src


def test_veto_and_share_cap_treat_it_as_the_general_pool():
    import metric_share_cap as msc
    import stage1_veto as sv
    assert co.ENERGY_SHIPPING in sv.VETO_POOLS
    assert sv.pool_flags(co.ENERGY_SHIPPING) is sv.FLAGS
    assert co.ENERGY_SHIPPING in msc.CAPPED_POOLS


def test_forensic_models_apply_as_they_did_in_the_general_pool():
    assert co.cohort_forensic_validity(co.ENERGY_SHIPPING) is True
    assert co.cohort_forensic_reason(co.ENERGY_SHIPPING) == ''
    co.check_forensic_tables()


def test_every_consumer_lists_the_cohort():
    import generate_presentation as gp
    import pick_log as pl
    import reviewReference as rr
    assert list(gp.COHORTS) == list(co.SIDE_COHORTS)
    assert set(rr._ALL_COHORTS) == {'general'} | set(co.SIDE_COHORTS)
    assert [lab for lab, _t in pl._COHORT_LABEL_MAP] == list(co.SIDE_COHORTS)


def test_the_deck_chip_quotes_the_POOLS_weight_not_the_general_one():
    """CycleHeat is 0 in the deployed general vector but Mining's largest weight: a Mining page
    must not say 'context only'."""
    import generate_presentation as gp
    assert gp.pool_weight('CycleHeat') == 0.0
    assert gp.pool_weight('CycleHeat', 'Mining') < 0
    assert gp.pool_weight('earningsVsHistory', co.ENERGY_SHIPPING) == -0.05
    assert gp.pool_weight('earningsVsHistory', 'REIT') == 0.0
    assert 'context only' in gp.orient_chip('CycleHeat')
    assert 'context only' not in gp.orient_chip('CycleHeat', 'Mining')


# --------------------------------------------------------------------------- #
#  partition_universe: leaves BEFORE head(100), so the general pool backfills  #
# --------------------------------------------------------------------------- #
def test_partition_moves_members_out_of_general_and_names_the_unresolved(monkeypatch,
                                                                            tmp_path, capsys):
    pool = ['OIL1', 'SHIP1', 'NOIND', 'COAL'] + ['T%02d' % i for i in range(8)]
    bo = pd.DataFrame({'source': pool, 'BoScore': np.linspace(1.0, 0.0, len(pool))})
    tickers = pd.DataFrame({'symbol': pool, 'name': ['N' + s for s in pool]})
    cdx = pd.DataFrame({'source': pool, 'date': pd.Timestamp('2026-01-01'),
                        'marketCap': 1e9, 'reportedCurrency': 'USD',
                        'totalStockholdersEquity': 5e8, 'totalAssets': 1e9,
                        'revenue': 5e8, 'weightedAverageShsOut': 1e7, 'netIncome': 1e7})
    sector = {s: 'Technology' for s in pool}
    sector.update({'OIL1': 'Energy', 'SHIP1': 'Industrials', 'NOIND': 'Energy', 'COAL': 'Energy'})
    industry = {s: 'Software' for s in pool}
    industry.update({'OIL1': 'Oil & Gas Integrated', 'SHIP1': 'Marine Shipping', 'COAL': 'Coal'})
    del industry['NOIND']
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(co._tu, 'EVIDENCE_DIR', str(tmp_path))
    monkeypatch.setattr(co, '_load_sector_map', lambda *a, **k: dict(sector))
    monkeypatch.setattr(co, '_load_industry_map', lambda *a, **k: dict(industry))
    part = co.partition_universe(bo, cdx, tickers, dedup=False, replay_label='test')
    gen = list(part['general']['source'])
    assert list(part['cohorts'][co.ENERGY_SHIPPING]['source']) == ['OIL1', 'SHIP1']
    assert 'OIL1' not in gen and 'SHIP1' not in gen
    #  the general pool keeps its BoScore order, so head(N) reaches deeper -- it backfills
    assert gen == [s for s in pool if s not in ('OIL1', 'SHIP1')]
    d = part['diagnostics']
    assert d['n_EnergyShipping'] == 2
    assert d['energyshipping_unresolved'] == ['NOIND']       # named, not silent
    assert 'NOIND' in capsys.readouterr().out
    assert set(part['cohorts']) == set(co.SIDE_COHORTS)


# --------------------------------------------------------------------------- #
#  Review F1/F2 (2026-12-20): the industry map is a CARVE INPUT now             #
# --------------------------------------------------------------------------- #
def _es_inputs(pool, sector, industry, monkeypatch, tmp_path, mcap=None):
    bo = pd.DataFrame({'source': pool, 'BoScore': np.linspace(1.0, 0.0, len(pool))})
    tickers = pd.DataFrame({'symbol': pool, 'name': ['N' + s for s in pool]})
    cdx = pd.DataFrame({'source': pool, 'date': pd.Timestamp('2026-01-01'),
                        'marketCap': mcap if mcap is not None
                        else [1e9 + 1e6 * i for i in range(len(pool))],
                        'reportedCurrency': 'USD',
                        'totalStockholdersEquity': 5e8, 'totalAssets': 1e9,
                        'revenue': 5e8, 'weightedAverageShsOut': 1e7, 'netIncome': 1e7})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(co._tu, 'EVIDENCE_DIR', str(tmp_path))
    monkeypatch.setattr(co, '_load_sector_map', lambda *a, **k: dict(sector))
    monkeypatch.setattr(co, '_load_industry_map', lambda *a, **k: dict(industry))
    return bo, cdx, tickers


def test_an_EMPTY_industry_map_ABORTS_loudly_instead_of_returning_oil_and_shipping_to_general(
        monkeypatch, tmp_path, capsys):
    """F1.  The old banner said the general pool was UNAFFECTED and the run proceeded -- with
    every oil/gas and shipping name back in the general top 20.  Now it refuses, on BOTH
    streams, the way an empty sector map does."""
    pool = ['OIL1', 'SHIP1'] + ['T%02d' % i for i in range(8)]
    sector = {s: 'Technology' for s in pool}
    bo, cdx, tickers = _es_inputs(pool, sector, {}, monkeypatch, tmp_path)
    with pytest.raises(RuntimeError) as e:
        co.partition_universe(bo, cdx, tickers, dedup=False, replay_label='test')
    assert 'industry map empty' in str(e.value)
    cap = capsys.readouterr()
    for stream in (cap.out, cap.err):
        assert 'INDUSTRY MAP MISSING/EMPTY' in stream
        assert 'UNAFFECTED' not in stream


def test_industry_coverage_of_the_general_eligible_names_ABORTS_WARNS_or_PRINTS(
        monkeypatch, tmp_path, capsys):
    """F2.  Coverage is measured over the names the industry map DECIDES (general or
    EnergyShipping), not over REIT/Mining/FIN names it cannot move."""
    assert (co.INDUSTRY_COVERAGE_ABORT_BELOW < co.INDUSTRY_COVERAGE_WARN_BELOW
            < co.INDUSTRY_COVERAGE_HEALTHY_REF)
    pool = ['G%02d' % i for i in range(20)] + ['R%02d' % i for i in range(20)]
    sector = {s: ('Real Estate' if s.startswith('R') else 'Technology') for s in pool}
    #  the REITs are fully covered and must NOT dilute the measurement
    reit_ind = {s: 'REIT - Office' for s in pool if s.startswith('R')}

    def run(n_gen_covered):
        ind = dict(reit_ind)
        ind.update({'G%02d' % i: 'Software' for i in range(n_gen_covered)})
        bo, cdx, tickers = _es_inputs(pool, sector, ind, monkeypatch, tmp_path)
        return co.partition_universe(bo, cdx, tickers, dedup=False, replay_label='test')

    with pytest.raises(RuntimeError) as e:                 # 9 of 20 = 45%
        run(9)
    assert 'industry map covers only 9 of 20' in str(e.value)
    capsys.readouterr()
    part = run(13)                                         # 65% -> warn, proceed
    assert 'THIN INDUSTRY-MAP COVERAGE' in capsys.readouterr().out
    assert part['diagnostics']['industry_coverage_general'] == (13, 20)
    part = run(20)                                         # healthy: one line, no banner
    out = capsys.readouterr().out
    assert 'THIN INDUSTRY-MAP COVERAGE' not in out
    assert 'industry-map coverage: 20 of 20 general-eligible' in out
    assert part['diagnostics']['industry_coverage_general'] == (20, 20)


def test_the_unresolved_list_covers_shipping_sectors_and_skips_resolved_coal(
        monkeypatch, tmp_path):
    """F2.  A shipper sits in 'Industrials', so an Industrials name with no industry is named;
    coal and uranium names WITH an industry were resolved (general by ruling) and are not."""
    pool = ['NOIND_E', 'NOIND_I', 'COAL', 'URAN', 'NOIND_T'] + ['T%02d' % i for i in range(40)]
    sector = {s: 'Technology' for s in pool}
    sector.update({'NOIND_E': 'Energy', 'NOIND_I': 'Industrials', 'COAL': 'Energy',
                   'URAN': 'Energy'})
    industry = {s: 'Software' for s in pool if s.startswith('T')}
    industry.update({'COAL': 'Coal', 'URAN': 'Uranium'})
    bo, cdx, tickers = _es_inputs(pool, sector, industry, monkeypatch, tmp_path)
    part = co.partition_universe(bo, cdx, tickers, dedup=False, replay_label='test')
    assert part['diagnostics']['energyshipping_unresolved'] == ['NOIND_E', 'NOIND_I']


def test_propagate_industry_fills_only_a_MISSING_survivor_industry():
    m2s = {'A': 'A', 'A.OL': 'A',            # survivor has none; sibling ships -> filled
           'B': 'B', 'B.L': 'B',             # survivor has its own; never overruled
           'C': 'C', 'C1': 'C', 'C2': 'C',   # siblings disagree, none ES -> left missing
           'D': 'D', 'D1': 'D', 'D2': 'D',   # ONE oil line of two (a tie) -> left missing
           'E': 'E', 'E1': 'E',              # unanimous NON-ES -> not copied (FIN split safety)
           'F': 'F', 'F1': 'F', 'F2': 'F', 'F3': 'F'}   # 2 of 3 oil -> majority -> filled
    ind = {'A.OL': 'Marine Shipping', 'B': 'Software', 'B.L': 'Marine Shipping',
           'C1': 'Software', 'C2': 'Banks', 'D1': 'Software', 'D2': 'Oil & Gas Midstream',
           'E1': 'Software', 'F1': 'Oil & Gas Midstream', 'F2': 'Oil & Gas Midstream',
           'F3': 'Software'}
    out, filled = co.propagate_industry_to_survivors(ind, m2s)
    assert filled == {'A': 'Marine Shipping', 'F': 'Oil & Gas Midstream'}
    assert out['B'] == 'Software' and not ({'C', 'D', 'E'} & set(out))
    assert 'A' not in ind                    # input not mutated


def test_propagate_industry_lets_only_EQUITY_lines_vote(monkeypatch):
    """Fixes check N2.  A bond/preferred line must not decide the issuer's category: the vote
    uses the same `_non_canonical_tag` filter as the sector vote."""
    monkeypatch.setattr(co, '_non_canonical_tag',
                        lambda sym, name='', group=(): 'bond' if sym.endswith('_B') else '')
    m2s = {'G': 'G', 'G1': 'G', 'G_B': 'G', 'G2_B': 'G',   # equity says Software; 2 bonds say oil
           'H': 'H', 'H_B': 'H'}                           # ONLY a bond line has an industry
    ind = {'G1': 'Software', 'G_B': 'Oil & Gas Midstream', 'G2_B': 'Oil & Gas Midstream',
           'H_B': 'Marine Shipping'}
    out, filled = co.propagate_industry_to_survivors(ind, m2s, {})
    assert 'G' not in filled                 # the equity line outvotes the two bond lines
    assert filled == {'H': 'Marine Shipping'}   # no equity voter exists: old behaviour kept


def test_propagate_industry_never_touches_a_REIT_Mining_or_Financial_survivor():
    """N1-N3 check R1.  `classify` reads the industry of every Financial Services name for the
    FIN-2/FIN-3 split, and an oil/shipping industry reads as FIN-3, so a fill there moved a
    manager-keyword name from FinManager to BalanceSheetFin."""
    m2s = {}
    for k in 'FRMT':
        m2s.update({k: k, k + '1': k})
    ind = {k + '1': 'Marine Shipping' for k in 'FRMT'}
    sector = {'F': co.FINANCIAL_SECTOR, 'R': co.REIT_SECTOR, 'M': co.MINING_SECTOR,
              'T': 'Industrials'}
    out, filled = co.propagate_industry_to_survivors(ind, m2s, {}, sector)
    assert filled == {'T': 'Marine Shipping'}
    assert not ({'F', 'R', 'M'} & set(out))


def test_a_manager_keyword_financial_survivor_stays_FinManager_through_the_full_carve(
        monkeypatch, tmp_path):
    """R1 end to end: two lines of one Financial issuer, the shipping industry only on the line
    that does NOT survive.  The survivor must keep the label it has with no sibling industry."""
    pool = ['MGRX', 'MGRX.OL'] + ['T%02d' % i for i in range(10)]
    mcap = [5e9, 5e9] + [1e9 + 1e6 * i for i in range(10)]
    sector = {s: 'Technology' for s in pool}
    sector.update({'MGRX': co.FINANCIAL_SECTOR, 'MGRX.OL': co.FINANCIAL_SECTOR})
    bo, cdx, tickers = _es_inputs(pool, sector, {}, monkeypatch, tmp_path, mcap=mcap)
    tickers['name'] = tickers['symbol'].map(
        lambda s: 'X Asset Management Ltd' if s.startswith('MGRX') else 'N' + s)
    ded = co.dedup_to_issuers(bo, cdx, sector, dict(zip(tickers['symbol'], tickers['name'])))
    surv = ded['member_to_survivor']['MGRX']
    assert ded['member_to_survivor']['MGRX.OL'] == surv, 'fixture must form ONE issuer'
    other = ({'MGRX', 'MGRX.OL'} - {surv}).pop()
    base = {s: 'Software' for s in pool if not s.startswith('MGRX')}

    def label_with(industry):
        monkeypatch.setattr(co, '_load_industry_map', lambda *a, **k: dict(industry))
        part = co.partition_universe(bo, cdx, tickers, dedup=True, replay_label='test')
        assert part['diagnostics']['dedup']['industry_filled'] == {}
        return [k for k, v in part['cohorts'].items() if surv in set(v['source'])]

    without = label_with(base)
    assert without and without == label_with({**base, other: 'Marine Shipping'})


def test_map_abort_banners_say_the_run_continues_and_how_to_replay(monkeypatch, tmp_path, capsys):
    """Fixes check N1.  The abort fires after the fetch and does not stop the run; the banner
    must say so and say the saved panel can be replayed."""
    pool = ['T%02d' % i for i in range(12)]
    bo, cdx, tickers = _es_inputs(pool, {s: 'Technology' for s in pool}, {},
                                  monkeypatch, tmp_path)
    with pytest.raises(RuntimeError):
        co.partition_universe(bo, cdx, tickers, dedup=False, replay_label='test')
    out = capsys.readouterr().out
    assert 'INDUSTRY MAP MISSING/EMPTY' in out
    assert 'THE RUN CONTINUES' in out and '-loadbometric' in out


def test_prefetch_map_problem_names_the_missing_map(monkeypatch):
    monkeypatch.setattr(co, '_load_sector_map', lambda *a, **k: {'A': 'Technology'})
    monkeypatch.setattr(co, '_load_industry_map', lambda *a, **k: {'A': 'Software'})
    assert co.prefetch_map_problem() is None
    monkeypatch.setattr(co, '_load_industry_map', lambda *a, **k: {})
    msg = co.prefetch_map_problem()
    assert 'industry map' in msg and 'sector map' not in msg
    monkeypatch.setattr(co, '_load_sector_map', lambda *a, **k: {})
    assert 'sector map' in co.prefetch_map_problem()


def test_sbocker_refuses_the_fetch_on_a_full_universe_and_only_warns_on_a_subset(
        monkeypatch, capsys):
    import Sbocker as sb
    import universes as un
    monkeypatch.setattr(co, 'prefetch_map_problem', lambda *a, **k: None)
    assert sb._prefetch_map_gate('stock_NA1') is None
    monkeypatch.setattr(co, 'prefetch_map_problem', lambda *a, **k: 'carve map(s) empty')
    monkeypatch.setattr(un, 'symbols', lambda t: None)            # exchange-defined universe
    assert sb._prefetch_map_gate('stock_NA1') == 4
    assert 'RUN STOPPED BEFORE THE FETCH' in capsys.readouterr().out
    monkeypatch.setattr(un, 'symbols', lambda t: ['A', 'B'])      # curated subset
    assert sb._prefetch_map_gate('stock_TEST1') is None
    assert 'WARNING BEFORE THE FETCH' in capsys.readouterr().out


def test_a_two_line_shipping_issuer_keeps_its_category_whichever_line_survives(
        monkeypatch, tmp_path, capsys):
    """F2.  The sector propagation closed the cross-listing leak for sector cohorts; the
    industry did not travel, so a survivor line without an industry entry stayed general even
    when its collapsed sibling was 'Marine Shipping'.  Two lines of one issuer (identical
    fundamentals and shares, so the dedup groups them); the industry is put ONLY on the line
    that does NOT survive."""
    pool = ['SHIPX', 'SHIPX.OL'] + ['T%02d' % i for i in range(10)]
    mcap = [5e9, 5e9] + [1e9 + 1e6 * i for i in range(10)]
    sector = {s: 'Technology' for s in pool}
    sector.update({'SHIPX': 'Industrials', 'SHIPX.OL': 'Industrials'})
    bo, cdx, tickers = _es_inputs(pool, sector, {s: 'Software' for s in pool},
                                  monkeypatch, tmp_path, mcap=mcap)
    tickers['name'] = tickers['symbol'].map(lambda s: 'Ship X Ltd' if s.startswith('SHIPX')
                                            else 'N' + s)
    ded = co.dedup_to_issuers(bo, cdx, sector, dict(zip(tickers['symbol'], tickers['name'])))
    surv = ded['member_to_survivor']['SHIPX']
    assert ded['member_to_survivor']['SHIPX.OL'] == surv, 'fixture must form ONE issuer'
    other = ({'SHIPX', 'SHIPX.OL'} - {surv}).pop()
    industry = {s: 'Software' for s in pool if not s.startswith('SHIPX')}
    industry[other] = 'Marine Shipping'
    monkeypatch.setattr(co, '_load_industry_map', lambda *a, **k: dict(industry))
    part = co.partition_universe(bo, cdx, tickers, dedup=True, replay_label='test')
    assert list(part['cohorts'][co.ENERGY_SHIPPING]['source']) == [surv]
    assert surv not in set(part['general']['source'])
    assert part['diagnostics']['dedup']['industry_filled'] == {surv: 'Marine Shipping'}
    assert 'filled a missing survivor industry' in capsys.readouterr().out


def test_the_deck_survives_an_EMPTY_cohort_stored_as_None():
    """F1 knock-on.  postBo stores an empty cohort's side list as None; four deck sites called
    `.get` on it (AttributeError in `_page_tickers`, a silently lost percentile bundle in
    `compute_cohort_percentiles`)."""
    import types
    import generate_presentation as gp
    pr = pd.DataFrame({'source': ['A'], 'AggScore': [1.0]})
    sl = {co.ENERGY_SHIPPING: None,
          'REIT': {'postRank': pd.DataFrame({'source': ['B'], 'AggScore': [1.0]})}}
    data = {'postrank_df': pr, 'carveout_sidelists': sl, 'carveout_labels': None,
            'cdx_df': pd.DataFrame({'source': ['A', 'B'], 'date': pd.Timestamp('2025-01-01')})}
    assert gp.build_cohort_membership(data) == {'general': ['A'], 'REIT': ['B']}
    ns = types.SimpleNamespace(data=data)
    assert gp.PresentationBuilder._page_tickers(ns) == ['A', 'B']
    assert gp.PresentationBuilder.get_rank_row(ns, 'B')['source'] == 'B'
    msgs = []
    import unittest.mock as um
    with um.patch.object(gp.log, 'warning', lambda m, *a, **k: msgs.append(str(m))):
        gp.compute_cohort_percentiles(data)
    #  it may still stop later on this toy cdx, but NOT on the None side list
    assert not any('NoneType' in m for m in msgs), msgs
    #  and the carve fallback (no side lists at all) is the same case
    data2 = dict(data, carveout_sidelists=None)
    assert gp.build_cohort_membership(data2) == {'general': ['A']}
    assert gp.PresentationBuilder._page_tickers(types.SimpleNamespace(data=data2)) == ['A']
