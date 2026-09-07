"""Cross-field impossibility (nan_policy section 5) -- it must ABSTAIN, and it must not
over-reach.

Every fixture below is the REAL row from the 2026-08-13 CUR3K panel, not a synthetic, so a
test failing here means the shipped rule stopped catching the shipped defect.
"""
import numpy as np
import pandas as pd
import pytest

import nan_policy as npol


def _frame(rows):
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
#  THE TWO NAMES THAT MOTIVATED THE CHANGE                                     #
# --------------------------------------------------------------------------- #
def test_jhx_newest_row_assets_are_one_millionth_of_liabilities_plus_equity():
    """JHX 2026-04-01: totalAssets 1.3493e4 while L + E = 1.34934e10.

    THE IDENTITY LIMB MUST BE TWO-SIDED.  The first implementation tested only
    `ratio >= factor` and MISSED this -- the ratio is 1e-6, not 1e6 -- which is the whole
    reason `IMPOSSIBLE_RELATIONS` carries a `two_sided` flag.
    """
    df = _frame([{'source': 'JHX', 'date': '2026-04-01', 'totalAssets': 1.3493e4,
                  'totalLiabilities': 6.9528e9, 'totalStockholdersEquity': 6.5406e9}])
    out, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert set(rep['relation']) == {'balance_sheet_identity'}
    assert np.isnan(out.loc[0, 'totalAssets'])
    #  BOTH sides refused: the panel does not say which of the two is wrong.
    assert np.isnan(out.loc[0, 'totalLiabilities'])
    assert np.isnan(out.loc[0, 'totalStockholdersEquity'])


def test_rdzn_current_liabilities_exceed_total_liabilities_by_a_million():
    """RDZN 2024-10-01: totalCurrentLiabilities 6.136344e13, totalLiabilities 6.2476e7."""
    df = _frame([{'source': 'RDZN', 'date': '2024-10-01',
                  'totalCurrentLiabilities': 6.136344e13, 'totalLiabilities': 6.247641e7}])
    out, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert 'current_liabilities_within_liabilities' in set(rep['relation'])
    assert np.isnan(out.loc[0, 'totalCurrentLiabilities'])


def test_rdzn_sga_spike_is_caught_by_the_time_rule_not_by_a_ratio_bound():
    """RDZN 2025-10-01: SG&A 1.090059e13 between 1.006e7 and 1.542e7.

    No cross-field identity contains it -- `SGA <= grossProfit - operatingIncome` was
    measured and REFUSED because its denominator degenerates on real companies -- so this is
    what the isolated-spike rule exists for.
    """
    df = _frame([
        {'source': 'RDZN', 'date': '2025-07-01',
         'sellingGeneralAndAdministrativeExpenses': 1.005913e7},
        {'source': 'RDZN', 'date': '2025-10-01',
         'sellingGeneralAndAdministrativeExpenses': 1.090059e13},
        {'source': 'RDZN', 'date': '2026-01-01',
         'sellingGeneralAndAdministrativeExpenses': 1.541902e7},
    ])
    out, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert list(rep['relation']) == [
        'isolated_scale_spike:sellingGeneralAndAdministrativeExpenses']
    assert np.isnan(out.loc[1, 'sellingGeneralAndAdministrativeExpenses'])
    #  the neighbours are untouched -- a spike refuses ONE cell, not the series
    assert out.loc[0, 'sellingGeneralAndAdministrativeExpenses'] == 1.005913e7
    assert out.loc[2, 'sellingGeneralAndAdministrativeExpenses'] == 1.541902e7


def test_hban_current_liabilities_collapse_is_caught():
    """HBAN 2025-07-01: 2.52e8 between two ~1.6e11 quarters -- a real $200bn bank.

    Included because it is the evidence that these unit errors are NOT confined to
    micro-caps, which is the finding that most justifies shipping the rule.
    """
    df = _frame([
        {'source': 'HBAN', 'date': '2025-04-01', 'totalCurrentLiabilities': 1.63956e11},
        {'source': 'HBAN', 'date': '2025-07-01', 'totalCurrentLiabilities': 2.52e8},
        {'source': 'HBAN', 'date': '2025-10-01', 'totalCurrentLiabilities': 1.47099e11},
    ])
    _, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert len(rep) == 1 and rep.iloc[0]['field'] == 'totalCurrentLiabilities'


# --------------------------------------------------------------------------- #
#  IT MUST NOT OVER-REACH -- a genuinely unusual company still scores          #
# --------------------------------------------------------------------------- #
def test_pre_revenue_company_with_sga_thousands_of_times_revenue_is_untouched():
    """GXAI: sgaTTM/salesTTM of 9,456 -- LEGITIMATE (pre-revenue, ramping).

    This is why the proposed `SGA / revenue` threshold was refused: GXAI's legitimate value
    and RDZN's corrupt one are only 20x apart on that axis.  An identity has no such tail, so
    a pre-revenue company must pass every relation.
    """
    df = _frame([{'source': 'GXAI', 'date': '2024-04-01', 'revenue': 275.0,
                  'sellingGeneralAndAdministrativeExpenses': 2.6e6,
                  'totalAssets': 1.0e7, 'totalLiabilities': 7.2e5,
                  'totalStockholdersEquity': 9.28e6,
                  'totalCurrentAssets': 8.0e6, 'totalCurrentLiabilities': 5.0e5,
                  'propertyPlantEquipmentNet': 1.0e5}])
    _, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert len(rep) == 0, ('a pre-revenue company was refused: %s'
                           % rep[['relation', 'field']].to_dict('records'))


def test_leveraged_balance_sheet_with_negative_equity_is_untouched():
    """Liabilities far exceeding equity is DISTRESS, not corruption; the identity still holds."""
    df = _frame([{'source': 'LEVERED', 'date': '2026-01-01', 'totalAssets': 3.2e7,
                  'totalLiabilities': 6.2e7, 'totalStockholdersEquity': -3.0e7,
                  'totalCurrentLiabilities': 5.8e7,
                  'totalCurrentAssets': 3.0e7, 'propertyPlantEquipmentNet': 1.9e6}])
    _, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert len(rep) == 0


def test_bank_with_current_liabilities_far_above_reported_total_liabilities_is_untouched():
    """323410.KS (KakaoBank) reaches TCL/TL = 247.5 under FMP's populating convention, and
    SLF.TO (Sun Life) 18.9.  A factor-10 or factor-100 cut would refuse their rows -- which is
    why that one limb carries 500 and not 10.  The empty band is 247.5 -> 957.7, so 500 clears
    the bank by 2x and still catches ALAQU.PA's six rows, which a cut at 1,000 missed."""
    df = _frame([{'source': '323410.KS', 'date': '2023-04-01',
                  'totalCurrentLiabilities': 2.571016e13, 'totalLiabilities': 1.03896e11,
                  'totalAssets': 5.052698e13, 'totalStockholdersEquity': 5.87806e12}])
    _, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert len(rep) == 0, (
        'a real bank was refused at TCL/TL = 247.5; the limb must clear it.')
    #  ALAQU.PA at 957.7-999.8 must be caught -- the cut at 1,000 sat ON that cluster and
    #  fired on 1 row while its comment claimed 7.
    alaqu = _frame([{'source': 'ALAQU.PA', 'date': '2016-04-01',
                     'totalCurrentLiabilities': 4764730.0, 'totalLiabilities': 4975.0}])
    _, rep2 = npol.refuse_impossible_cells(alaqu, verbose=False)
    assert 'current_liabilities_within_liabilities' in set(rep2['relation'])


def test_a_sustained_level_change_is_not_a_spike():
    """SOFI's SPAC merger: totalAssets 4.66e5 -> 8.56e9 -> 8.06e8.  The level MOVES and STAYS,
    so it is not a spike and must not be refused."""
    df = _frame([
        {'source': 'SOFI', 'date': '2020-07-01', 'totalAssets': 4.66179e5},
        {'source': 'SOFI', 'date': '2020-10-01', 'totalAssets': 8.563499e9},
        {'source': 'SOFI', 'date': '2021-01-01', 'totalAssets': 8.058174e8},
    ])
    _, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert len(rep) == 0


def test_a_near_zero_earnings_quarter_is_not_a_spike():
    """BMV.L earns GBP 24 between two GBP 1-3M quarters, VIVK's CFO passes through 35.

    A FLOW legitimately passes near zero.  That is why the spike field set is restricted to
    balance-sheet STOCKS plus an UP-ONLY limb on SG&A -- applying it to netIncome or operating
    cash flow over-reaches immediately and measurably.
    """
    assert 'netIncome' not in npol.SCALE_SPIKE_FIELDS
    assert 'netCashProvidedByOperatingActivities' not in npol.SCALE_SPIKE_FIELDS
    assert 'ebitda' not in npol.SCALE_SPIKE_FIELDS
    df = _frame([
        {'source': 'BMV.L', 'date': '2024-04-01', 'netIncome': 9.22e5},
        {'source': 'BMV.L', 'date': '2024-10-01', 'netIncome': 24.142},
        {'source': 'BMV.L', 'date': '2025-04-01', 'netIncome': 2.622263e6},
    ])
    _, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert len(rep) == 0


def test_sga_down_spike_is_allowed_up_spike_is_not():
    """A shell reporting almost no SG&A for a quarter is odd; one reporting 1,000x its own
    neighbours while everything else continues normally is not a quarter a going concern has."""
    assert npol.SCALE_SPIKE_FIELDS['sellingGeneralAndAdministrativeExpenses'] == 'up'
    down = _frame([
        {'source': 'S', 'date': '2024-01-01',
         'sellingGeneralAndAdministrativeExpenses': 2.1e6},
        {'source': 'S', 'date': '2024-04-01',
         'sellingGeneralAndAdministrativeExpenses': 6.1e2},
        {'source': 'S', 'date': '2024-07-01',
         'sellingGeneralAndAdministrativeExpenses': 6.15e5},
    ])
    _, rep = npol.refuse_impossible_cells(down, verbose=False)
    assert len(rep) == 0


# --------------------------------------------------------------------------- #
#  IT ABSTAINS -- it never ejects                                              #
# --------------------------------------------------------------------------- #
def test_it_never_removes_a_row_or_a_source():
    """The CEO ruled ABSTAIN.  `data_quality.check_price_sanity` was the obvious home and is
    the wrong one: a False there makes `filter_invalid_data` delete every row AT OR BEFORE the
    flagged one, so JHX -- whose corrupt cell is its NEWEST row -- would lose its entire
    history."""
    df = _frame([{'source': 'JHX', 'date': '2026-04-01', 'totalAssets': 1.3493e4,
                  'totalLiabilities': 6.9528e9, 'totalStockholdersEquity': 6.5406e9,
                  'revenue': 1.4746e9},
                 {'source': 'JHX', 'date': '2026-01-01', 'totalAssets': 1.36886e10,
                  'totalLiabilities': 7.2631e9, 'totalStockholdersEquity': 6.4255e9,
                  'revenue': 1.4039e9}])
    out, _ = npol.refuse_impossible_cells(df, verbose=False)
    assert len(out) == len(df)
    assert list(out['source']) == list(df['source'])
    #  fields the relation does not name are untouched -- this is a CELL refusal
    assert out.loc[0, 'revenue'] == 1.4746e9


def test_a_refused_primary_field_does_NOT_eject_the_source():
    """THE BLOCKING DEFECT THIS FILE ORIGINALLY MISSED (review S1, 2026-08-14).

    `test_it_never_removes_a_row_or_a_source` above promises exactly this property IN ITS NAME
    and asserts it only about `refuse_impossible_cells` IN ISOLATION -- which is why it passed
    while the change ejected JHX and SZZL from the universe.  `totalStockholdersEquity` is in
    `PRIMARY_PRESENT`, whose limb is `isna()` on the newest row, and `primary_eject` removes
    the WHOLE SOURCE.  Blanking equity therefore deleted the $10bn company the guard exists to
    protect.  This test closes the door one along, against the real coupling.
    """
    df = _frame([
        {'source': 'JHX', 'date': '2026-01-01', 'price': 40.0, 'marketCap': 1.0e10,
         'weightedAverageShsOut': 2.5e8, 'netIncome': 2.85e7,
         'netCashProvidedByOperatingActivities': 1.0e8,
         'totalStockholdersEquity': 6.4255e9, 'totalAssets': 1.36886e10,
         'totalLiabilities': 7.2631e9, 'revenue': 1.4039e9},
        {'source': 'JHX', 'date': '2026-04-01', 'price': 40.0, 'marketCap': 1.0e10,
         'weightedAverageShsOut': 2.5e8, 'netIncome': 1.043e8,
         'netCashProvidedByOperatingActivities': 1.0e8,
         'totalStockholdersEquity': 6.5406e9, 'totalAssets': 1.3493e4,
         'totalLiabilities': 6.9528e9, 'revenue': 1.4746e9},
    ])
    assert npol.primary_eject(df, verbose=False).empty, 'fixture must not eject before the guard'
    out, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert np.isnan(out.loc[1, 'totalStockholdersEquity']), 'the cell must still be refused'
    ej = npol.primary_eject(out, verbose=False)
    assert ej.empty, (
        'the input-sanity guard EJECTED the source through primary_eject: %s. A refused cell '
        'is a deliberate abstention, not an absent primary input.'
        % ej[['source', 'field', 'limb']].to_dict('records'))


def test_the_refusal_stamp_is_carried_on_the_row_and_is_idempotent():
    df = _frame([
        {'source': 'X', 'date': '2026-01-01', 'totalAssets': 1.0e10,
         'totalLiabilities': 5.0e9, 'totalStockholdersEquity': 5.0e9},
        {'source': 'X', 'date': '2026-04-01', 'totalAssets': 1.0e4,
         'totalLiabilities': 5.0e9, 'totalStockholdersEquity': 5.0e9},
    ])
    out, _ = npol.refuse_impossible_cells(df, verbose=False)
    stamp = str(out.loc[1, npol.SANITY_REFUSED_COLUMN])
    assert set(stamp.split('|')) == {'totalAssets', 'totalLiabilities',
                                     'totalStockholdersEquity'}
    assert not str(out.loc[0, npol.SANITY_REFUSED_COLUMN] or '')
    #  running the guard twice must refuse nothing further -- filter_invalid_data runs TWICE
    _, rep2 = npol.refuse_impossible_cells(out, verbose=False)
    assert len(rep2) == 0


def test_a_frame_without_the_stamp_column_behaves_exactly_as_before():
    """Every pre-section-5 panel and every external caller keeps its previous verdict."""
    df = _frame([{'source': 'Y', 'date': '2026-01-01', 'price': 10.0, 'marketCap': 1.0e9,
                  'weightedAverageShsOut': 1.0e8, 'netIncome': 1.0e7,
                  'netCashProvidedByOperatingActivities': 1.0e7,
                  'totalStockholdersEquity': np.nan, 'totalAssets': 1.0e9,
                  'revenue': 1.0e8}])
    assert npol.SANITY_REFUSED_COLUMN not in df.columns
    ej = npol.primary_eject(df, verbose=False)
    assert len(ej) == 1 and ej.iloc[0]['field'] == 'totalStockholdersEquity', (
        'a genuinely ABSENT primary input must still eject -- the exemption is for REFUSED '
        'cells only, not a blanket amnesty on NaN.')


def test_the_evidence_csv_logs_the_original_value_not_a_value_it_already_blanked():
    """Review S4: 29 of 326 records logged NaN because the value was read from the frame the
    loop was mutating.  ALAQU.PA-shaped: one row failing two relations that share a field."""
    df = _frame([{'source': 'ALAQU.PA', 'date': '2016-04-01', 'totalAssets': 7213.0,
                  'totalCurrentAssets': 6185856.0, 'totalLiabilities': 4975.0,
                  'totalStockholdersEquity': 2237810.0,
                  'propertyPlantEquipmentNet': 182518.0}])
    _, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert len(rep) > 0
    assert rep['value'].notna().all(), (
        'the CSV logged NaN as an ORIGINAL value for %d record(s); its stated purpose is that '
        'a refusal can be argued with.'
        % int(rep['value'].isna().sum()))
    ta = rep[rep['field'] == 'totalAssets']['value'].unique()
    assert list(ta) == [7213.0]


def test_a_duplicated_index_does_not_raise_and_preserves_the_caller_index():
    """Review S9: `float(ratio.loc[idx])` raised TypeError on duplicate labels -- in the fetch
    the per-ticker guard swallowed it and the abstention silently did not happen."""
    df = _frame([
        {'source': 'S', 'date': '2025-04-01', 'totalCurrentLiabilities': 1.63956e11},
        {'source': 'S', 'date': '2025-07-01', 'totalCurrentLiabilities': 2.52e8},
        {'source': 'S', 'date': '2025-10-01', 'totalCurrentLiabilities': 1.47099e11},
    ])
    df.index = [7, 7, 7]
    out, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert len(rep) == 1
    assert list(out.index) == [7, 7, 7], 'the caller must not get a reindexed frame back'


def test_absent_columns_skip_the_relation_rather_than_failing_it():
    """A ragged payload must not be reported as corruption."""
    df = _frame([{'source': 'X', 'date': '2026-01-01', 'totalAssets': 1.0e9}])
    out, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert len(rep) == 0 and out.loc[0, 'totalAssets'] == 1.0e9


def test_empty_and_none_frames_are_safe():
    out, rep = npol.refuse_impossible_cells(pd.DataFrame([]), verbose=False)
    assert len(rep) == 0
    out, rep = npol.refuse_impossible_cells(None, verbose=False)
    assert out is None and len(rep) == 0


def test_orientation_does_not_change_the_answer():
    """This repo carries both newest-first and oldest-first frames; the spike rule sorts."""
    rows = [
        {'source': 'S', 'date': '2025-04-01', 'totalCurrentLiabilities': 1.63956e11},
        {'source': 'S', 'date': '2025-07-01', 'totalCurrentLiabilities': 2.52e8},
        {'source': 'S', 'date': '2025-10-01', 'totalCurrentLiabilities': 1.47099e11},
    ]
    _, a = npol.refuse_impossible_cells(_frame(rows), verbose=False)
    _, b = npol.refuse_impossible_cells(_frame(rows[::-1]), verbose=False)
    assert len(a) == len(b) == 1
    assert a.iloc[0]['value'] == b.iloc[0]['value'] == 2.52e8


# --------------------------------------------------------------------------- #
#  THE TABLE ITSELF                                                            #
# --------------------------------------------------------------------------- #
def test_only_the_identity_is_two_sided():
    two = {n for n, _, _, _, ts, _ in npol.IMPOSSIBLE_RELATIONS if ts}
    assert two == {'balance_sheet_identity'}, (
        'a CONTAINMENT relation must not be two-sided: current assets being far SMALLER than '
        'total assets is the normal case.')


def test_containment_relations_do_not_fire_on_the_normal_case():
    df = _frame([{'source': 'N', 'date': '2026-01-01', 'totalAssets': 1.0e9,
                  'totalCurrentAssets': 1.0e5, 'propertyPlantEquipmentNet': 1.0e3,
                  'totalCurrentLiabilities': 1.0e3, 'totalLiabilities': 5.0e8,
                  'totalStockholdersEquity': 5.0e8}])
    _, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert len(rep) == 0


# --------------------------------------------------------------------------- #
#  Q-94 -- THE EIGHT MUTUAL-CONTAINMENT COUPLINGS: THE UNION STANDS           #
# --------------------------------------------------------------------------- #
#  THE ESCALATED QUESTION was whether two containment/identity producers firing on the same row
#  should refuse the INTERSECTION of their named fields (equivalently: only the field both name)
#  rather than the UNION.  The answer is NO for all four pairs, and it is an ADJUDICATION -- see
#  the Q-94 block in `nan_policy` for the counts and the per-pair reasons.
#
#  THE WHOLE RESIDUAL POPULATION, measured over five panels [CUR3K 2026-08-11, CUR3K 2026-08-13,
#  NA1_EU1 2026-01-08, 2026-01-09, 2025-12-10], is TWELVE ROWS -- the same six rows of ALAQU.PA
#  on both CUR3K panels and ZERO rows on all three NA1_EU1 panels.  So the fixture below is not
#  an example of the population; it IS the population.

#  ALAQU.PA, verbatim from the 2026-08-11 CUR3K panel.  Two shapes:
#  rows 0-1  `balance_sheet_identity` + `current_liabilities_within_liabilities` fire
#            -> global intersection {totalLiabilities}
#  rows 2-5  three or four relations fire -> global intersection EMPTY
_ALAQU_MULTI_CELL_SCALE_BREAK = [
    {'source': 'ALAQU.PA', 'date': '2014-10-01', 'totalAssets': 7914.0,
     'totalLiabilities': 4986.0, 'totalStockholdersEquity': 2927820.0,
     'totalCurrentAssets': 7061990.0, 'totalCurrentLiabilities': 4969910.0,
     'propertyPlantEquipmentNet': 161.82},
    {'source': 'ALAQU.PA', 'date': '2015-04-01', 'totalAssets': 7051.0,
     'totalLiabilities': 4728.0, 'totalStockholdersEquity': 2322580.0,
     'totalCurrentAssets': 6186.0, 'totalCurrentLiabilities': 4596220.0,
     'propertyPlantEquipmentNet': 169.234},
    {'source': 'ALAQU.PA', 'date': '2015-10-01', 'totalAssets': 8309.0,
     'totalLiabilities': 5557.8, 'totalStockholdersEquity': 2751580.0,
     'totalCurrentAssets': 7312510.0, 'totalCurrentLiabilities': 5546770.0,
     'propertyPlantEquipmentNet': 148596.0},
    {'source': 'ALAQU.PA', 'date': '2016-04-01', 'totalAssets': 7213.0,
     'totalLiabilities': 4975.0, 'totalStockholdersEquity': 2237810.0,
     'totalCurrentAssets': 6185860.0, 'totalCurrentLiabilities': 4764730.0,
     'propertyPlantEquipmentNet': 182518.0},
    {'source': 'ALAQU.PA', 'date': '2016-10-01', 'totalAssets': 6399.0,
     'totalLiabilities': 3784.0, 'totalStockholdersEquity': 2614820.0,
     'totalCurrentAssets': 5587820.0, 'totalCurrentLiabilities': 3783210.0,
     'propertyPlantEquipmentNet': 167.495},
    {'source': 'ALAQU.PA', 'date': '2017-04-01', 'totalAssets': 6714.0,
     'totalLiabilities': 4620.0, 'totalStockholdersEquity': 2094600.0,
     'totalCurrentAssets': 5871010.0, 'totalCurrentLiabilities': 4492740.0,
     'propertyPlantEquipmentNet': 203666.0},
]

_CONTAINMENT_RELATIONS = tuple(r[0] for r in npol.IMPOSSIBLE_RELATIONS)


def _global_intersection(relations):
    """The fields EVERY firing relation names -- the single-cell explanation candidate."""
    refuse = {n: set(r) for n, _num, _den, _f, _t, r in
              ((x[0], x[1], x[2], x[3], x[4], x[5]) for x in npol.IMPOSSIBLE_RELATIONS)}
    out = None
    for r in relations:
        out = set(refuse[r]) if out is None else (out & refuse[r])
    return out or set()


def test_the_UNION_stands_on_the_mutual_containment_pairs():
    """*** THE Q-94 ADJUDICATION, EXECUTABLE.  The intersection rule would SPARE A CELL THE
    PRODUCERS' OWN EVIDENCE INDICTS. ***

    ALAQU.PA's defect is MULTI-CELL: `totalAssets` AND `totalLiabilities` are both divided by
    1,000 while equity and the current-asset/liability lines are full-scale.  The identity
    closes only when BOTH are multiplied back -- asserted below, so the claim is arithmetic and
    not an impression.

    On rows 0-1 the global intersection is `{totalLiabilities}`, so the intersection rule would
    refuse the liability side and SPARE `totalAssets` -- a cell independently indicted on the
    same row (A = 7,914 against L + E = 2.93e6, and totalCurrentAssets exceeds A by ~892x).
    That is the over-spare the escalation asked about, and it is real.

    On rows 2-5 the global intersection is EMPTY, so the rule has no answer at all: refusing
    nothing loses every refusal, which is strictly worse than the coupling it was meant to fix.

    CANNOT DETECT: whether the union's collateral damage is acceptable.  It is real --
    `ppe_within_assets` still blanks a sound PP&E off a corrupt `totalAssets` wherever the spike
    rule has no verdict.  What this pins is that the PROPOSED REMEDY is worse on the only
    population that exists.
    """
    df = _frame(_ALAQU_MULTI_CELL_SCALE_BREAK)
    out, rep = npol.refuse_impossible_cells(df, verbose=False)

    #  --- the premise: TWO cells are corrupt, not one ---------------------------------------
    for i in range(len(df)):
        a, l, e = (df.at[i, 'totalAssets'], df.at[i, 'totalLiabilities'],
                   df.at[i, 'totalStockholdersEquity'])
        assert abs(a * 1000.0 - (l * 1000.0 + e)) / (a * 1000.0) < 0.01, (
            'row %d no longer closes on A x1000 == L x1000 + E, so it is no longer the '
            'two-cell break this test is about' % i)
        #  and it does NOT close on either cell alone
        assert abs(a * 1000.0 - (l + e)) / (a * 1000.0) > 0.5

    #  --- at least two relations fire per row, which is what makes them coupled -------------
    fired = rep.groupby(['date'])['relation'].apply(
        lambda s: {x for x in s if x in _CONTAINMENT_RELATIONS})
    assert (fired.map(len) >= 2).all(), fired.to_dict()

    #  --- the two shapes, and what the intersection would do to each -----------------------
    empty_intersection = 0
    over_spare = 0
    for i in range(len(df)):
        rels = {r for r in rep.loc[rep['date'] == df.at[i, 'date'], 'relation']
                if r in _CONTAINMENT_RELATIONS}
        gi = _global_intersection(rels)
        if not gi:
            empty_intersection += 1
            continue
        assert gi == {'totalLiabilities'}, (i, sorted(gi))
        #  THE SPARED CELL IS `totalAssets`, AND IT IS CORRUPT -- established from the row's own
        #  arithmetic, asserted above: A x 1000 closes the identity and A alone does not, so the
        #  asset line is out by three decades on exactly the row the intersection would spare.
        #  (The `totalCurrentAssets` excess is the other evidence and it is present on some of
        #  these rows and not others -- on 2015-04 TCA is itself divided by 1,000, which is why
        #  `current_assets_within_assets` does not fire there.  The identity argument holds on
        #  every row, so it is the one asserted.)
        assert 'totalAssets' not in gi
        a, l, e = (float(df.at[i, 'totalAssets']), float(df.at[i, 'totalLiabilities']),
                   float(df.at[i, 'totalStockholdersEquity']))
        assert abs(a) / abs(l + e) < 0.01, (i, a, l, e)
        over_spare += 1
    assert over_spare >= 1 and empty_intersection >= 1, (over_spare, empty_intersection)

    #  --- SHIPPED BEHAVIOUR: the union.  Every named cell of every firing relation is NaN ----
    for i in range(len(df)):
        rels = {r for r in rep.loc[rep['date'] == df.at[i, 'date'], 'relation']
                if r in _CONTAINMENT_RELATIONS}
        union = set()
        for n, _num, _den, _f, _t, refuse in npol.IMPOSSIBLE_RELATIONS:
            if n in rels:
                union |= set(refuse)
        for f in union:
            assert pd.isna(out.at[i, f]), (
                'row %d field %s is not refused, so the pass is no longer refusing the UNION '
                '-- if an intersection rule has been shipped, re-read the Q-94 block in '
                'nan_policy: it spares a cell this row itself indicts' % (i, f))


def test_the_JOINT_EXPLANATION_test_binds_on_NOBODY_which_is_why_it_is_not_shipped():
    """The conditional form of the intersection rule -- refuse the shared field only when
    REPAIRING it via the identity clears every other firing relation -- measured, so the next
    reader does not rebuild it.

    On all twelve residual rows across five panels it holds ZERO times, because the break is
    multi-cell.  Repairing `totalAssets` to |L + E| leaves the current-asset containment still
    violated, and repairing `totalLiabilities` to |A - E| leaves it violated too.  A rule that
    binds on nobody is a no-op with an unmeasured false-spare surface, which is exactly what
    this module's over-reach line forbids.

    CANNOT DETECT: whether the conditional form would bind on a panel nobody has looked at.
    """
    df = _frame(_ALAQU_MULTI_CELL_SCALE_BREAK)
    bound = 0
    for i in range(len(df)):
        a, l, e = (float(df.at[i, 'totalAssets']), float(df.at[i, 'totalLiabilities']),
                   float(df.at[i, 'totalStockholdersEquity']))
        tca, tcl = (float(df.at[i, 'totalCurrentAssets']),
                    float(df.at[i, 'totalCurrentLiabilities']))
        ppe = float(df.at[i, 'propertyPlantEquipmentNet'])
        #  BOTH repair legs are tried -- the identity pins THREE cells, so "repair the shared
        #  field" is ambiguous and testing only the asset leg would understate the candidate.
        for repaired_a, repaired_l in ((abs(l + e), l), (a, abs(a - e))):
            #  EVERY relation is re-tested, INCLUDING the identity itself.  Omitting the
            #  identity is what makes this test pass by accident: repairing `totalLiabilities`
            #  to |A - E| clears the two containments on 2015-04 but leaves
            #  A / (L' + E) = 0.0015, i.e. the identity still violated by three decades.
            cleared = ((abs(tca) / abs(repaired_a) < 10.0)
                       and (abs(ppe) / abs(repaired_a) < 10.0)
                       and (abs(tcl) / abs(repaired_l) < 500.0)
                       and (0.01 < abs(repaired_a) / abs(repaired_l + e) < 100.0))
            bound += int(cleared)
    assert bound == 0, (
        'the joint-explanation test now binds on %d repair candidate(s); it was measured at '
        'zero across five panels, so either the fixture or the population has changed and the '
        'Q-94 decision should be re-argued rather than assumed' % bound)


# --------------------------------------------------------------------------- #
#  Q-92 -- A DERIVED FIELD MUST NOT OUTLIVE THE CELL IT CAME FROM             #
# --------------------------------------------------------------------------- #
#  `getData_fmp.fillPreReqdf` stamps `price`, `epsTTM` and `grahamNumber` BEFORE
#  `refuse_impossible_cells` runs, so a derived cell computed from a refused raw cell kept a
#  finite value.  MEASURED on the saved panels: `grahamNumber` stays finite on 35 rows of each
#  2026-08 CUR3K panel where `bookValuePerShare` is refused (248 / 171 / 279 on the three
#  NA1_EU1 panels), with `grahamUndefinedReason` reading '' -- "Graham is defined" -- which is
#  false.  `price` measures ZERO, because `price` is itself in `PRICE_SCALE_REFUSE`; the
#  register's framing of this item on `price` does not survive measurement, and the fix makes
#  that a STRUCTURAL property rather than a coincidence of one refuse tuple.


def _price_scale_frame(n=5, mcap=1e6, equity=1e9, shares=1e6):
    """A source whose market cap contradicts its own equity by 1,000x -- the ATRI shape, which
    the unconditional floor refuses."""
    return _frame([{'source': 'T', 'date': '20%02d-01-01' % (20 + i),
                    'marketCap': mcap, 'totalStockholdersEquity': equity,
                    'weightedAverageShsOut': shares,
                    'netIncome': 1e8, 'bookValuePerShare': equity / shares,
                    'earningsYield': 0.05,
                    'price': mcap / shares, 'epsTTM': np.nan, 'grahamNumber': np.nan,
                    'grahamUndefinedReason': '',
                    'reportingFrequency': 'quarterly'} for i in range(n)])


def test_a_refused_bookValuePerShare_no_longer_leaves_a_finite_grahamNumber():
    """*** THE LIVE LEAK, CLOSED.  `grahamNumber` = sqrt(22.5 x epsTTM x bookValuePerShare), and
    the price-scale rule refuses `bookValuePerShare`. ***

    Before the re-stamp the number survived its own input and `grahamUndefinedReason` said the
    Graham value was DEFINED.  Both consumers of that column -- `nan_policy.graham_adverse_mask`
    and the run's GRAHAM UNDEFINED banner -- were reading a false statement.

    CANNOT DETECT: a derived field nobody added to `getData_fmp.DERIVED_FROM_REFUSABLE`.
    `test_every_field_derived_from_a_refusable_cell_is_RE_STAMPED` covers the three that exist.
    """
    import getData_fmp as gdf
    df = _price_scale_frame(n=8)
    #  stamp the derived fields the way the fetch does, BEFORE the refusal
    df = gdf.stamp_price(df)
    df = gdf.stamp_graham_and_epsTTM(df, 4)
    #  `grahamNumber` is a TTM quantity, so the OLDEST rpy-1 rows of any frame are undefined for
    #  a coverage reason and were never a leak.  The leak is on the rows where it IS defined.
    leaked = df['grahamNumber'].notna()
    assert int(leaked.sum()) >= 2, df['grahamNumber'].tolist()
    assert (df.loc[leaked, 'grahamUndefinedReason'] == '').all()

    out, rep = npol.refuse_impossible_cells(df, verbose=False)
    assert npol.refused_fields_mask(out, 'bookValuePerShare').all(), rep
    #  THE DEFECT, as it stood: the input is gone and the derived value is not
    assert out.loc[leaked, 'grahamNumber'].notna().all(), (
        'the refusal pass now blanks grahamNumber directly -- this test no longer describes '
        'the ordering it exists for')

    #  THE FIX
    out2, extra = gdf.restamp_derived_after_refusal(out)
    assert out2['grahamNumber'].isna().all(), (
        'grahamNumber survived a refused bookValuePerShare')
    #  every row now carries the refusal reason -- including the coverage-undefined ones, whose
    #  book value is also refused, which is the truthful statement about them too
    assert (out2['grahamUndefinedReason']
            == npol.GRAHAM_REASON_INPUT_REFUSED).all(), (
        out2['grahamUndefinedReason'].tolist())
    #  ...and the refusal-induced absence is NOT adverse, so the metric abstains at the column
    #  median rather than taking the 0.0 boundary -- the CEO's "do not punish them again".
    assert not npol.graham_adverse_mask(out2).any()


def test_a_re_derived_blank_is_RECORDED_so_data_quality_can_still_see_the_real_value():
    """*** THE SECOND-ORDER EFFECT, CLOSED IN ADVANCE.  This is the third time an ordering fix
    in this file has had one: the refusal blinded `data_quality`'s deletion pass, and the ingest
    coercion destroyed the stamp. ***

    `data_quality` PASS 1 reads `nan_policy.refusal_restore_map` to evaluate its checks against
    PRE-refusal values, because a check whose input is NaN does not abstain -- it PASSES, and
    the prefix deletion it would have triggered silently does not happen.  A cell blanked by
    re-derivation with no report record and no stamp is invisible to that map.

    So the re-derived blanks join the SAME two artifacts the primary refusals use.

    CANNOT DETECT: whether `data_quality` actually restores them -- that is
    `test_price_scale_refusal.test_the_refusal_does_NOT_suppress_a_data_quality_deletion`'s job,
    on the primary path.  This pins the input that test relies on.
    """
    import getData_fmp as gdf
    df = _price_scale_frame(n=8)
    df = gdf.stamp_price(df)
    df = gdf.stamp_graham_and_epsTTM(df, 4)
    #  `grahamNumber` needs FOUR trailing quarters, so the oldest three rows of any frame are
    #  undefined for a coverage reason and were never a leak.  Only the defined ones can be
    #  recorded, which is what the next test pins from the other side.
    defined = df['grahamNumber'].notna()
    before = df.loc[defined, 'grahamNumber'].tolist()
    assert len(before) >= 2, df['grahamNumber'].tolist()

    out, rep = npol.refuse_impossible_cells(df, verbose=False)
    out2, extra = gdf.restamp_derived_after_refusal(out)

    #  the report record: right shape, right relation, and the PRE-refusal value
    assert list(extra.columns) == npol._SANITY_REPORT_COLS, list(extra.columns)
    gr = extra[extra['field'] == 'grahamNumber']
    assert (gr['relation'] == npol.derived_refusal_relation('grahamNumber')).all()
    assert sorted(gr['value'].tolist()) == pytest.approx(sorted(before))
    #  the stamp, on exactly the rows that lost a value
    assert npol.refused_fields_mask(out2, 'grahamNumber')[defined].all()
    #  and the restore map -- the thing `data_quality` actually reads -- now reaches it
    both = pd.concat([rep, extra], ignore_index=True)
    m = npol.refusal_restore_map(both)
    assert m, 'the restore map is empty'
    assert sum(1 for v in m.values() if 'grahamNumber' in v) == len(before)
    assert all('bookValuePerShare' in v for v in m.values()), m


def test_a_cell_that_was_ALREADY_absent_is_not_reported_as_a_refusal():
    """A coverage gap is not an abstention, and counting it as one would inflate the refusal
    count with vendor holes -- which would then be indistinguishable from over-reach in the
    run's own evidence."""
    import getData_fmp as gdf
    df = _price_scale_frame(n=8)
    df = gdf.stamp_price(df)
    df = gdf.stamp_graham_and_epsTTM(df, 4)
    defined = df['grahamNumber'].notna()
    assert int(defined.sum()) >= 2
    #  knock out ONE row that WAS defined: its Graham is now absent for a coverage reason and
    #  must not be reported as an abstention.
    victim = df.index[defined][0]
    df.loc[victim, 'grahamNumber'] = np.nan
    out, _ = npol.refuse_impossible_cells(df, verbose=False)
    _, extra = gdf.restamp_derived_after_refusal(out)
    #  keyed on the RECORDED DATE, not on the record frame's own RangeIndex
    got = set(extra.loc[extra['field'] == 'grahamNumber', 'date'].astype(str))
    assert str(df.at[victim, 'date']) not in got, got
    assert len(got) == int(defined.sum()) - 1


def test_price_is_reproduced_EXACTLY_by_the_frame_based_derivation():
    """`stamp_price` reads the FRAME, where the old form divided the two aligned statement
    frames.  The change is only safe if the two agree exactly, and "approximately" is not good
    enough for a quantity the Tier-S unity test `grahamNumber/price > 1` is measured against.

    MEASURED on the saved panels: 60,754 of 60,754 computable rows EXACT on CUR3K 2026-08-11 and
    60,853 of 60,853 on CUR3K 2026-08-13, with zero rows where one side is NaN and the other is
    not.  Pinned here as a property.

    CANNOT DETECT: the three NA1_EU1 panels do NOT satisfy the identity (517 of 211,504) -- they
    predate the 2026-07-19 price fix and carry the old PE x EPS price.  That is the expected
    answer, not a counter-example, and no fixture can express it.
    """
    import getData_fmp as gdf
    df = _price_scale_frame()
    got = gdf.stamp_price(df.copy())['price']
    want = (pd.to_numeric(df['marketCap'], errors='coerce')
            / pd.to_numeric(df['weightedAverageShsOut'], errors='coerce'))
    assert (got == want).all()
    #  shares == 0 must yield NaN, not inf: `checkIfValidFS` reads `price` before the ingest
    #  inf->NaN sweep, so an infinite price would read as PRESENT
    z = df.copy()
    z['weightedAverageShsOut'] = 0.0
    assert gdf.stamp_price(z)['price'].isna().all()


def test_every_field_derived_from_a_refusable_cell_is_RE_STAMPED():
    """THE DERIVATION GUARD.  A field computed from a cell any producer in `nan_policy` can
    refuse must be in `DERIVED_FROM_REFUSABLE`, or the ordering defect is back on that field.

    Checked from the producers' own tables rather than a hand list: `epsTTM` is included even
    though NO producer refuses `netIncome` or `weightedAverageShsOut` today, precisely because
    that is a property of today's three rule tables and not of the design.

    CANNOT DETECT: a derived field added to `getData_fmp` and to no table at all.
    """
    import getData_fmp as gdf
    refusable = set(npol.PRICE_SCALE_REFUSE) | set(npol.SCALE_SPIKE_FIELDS)
    for _n, _num, _den, _f, _t, refuse in npol.IMPOSSIBLE_RELATIONS:
        refusable |= set(refuse)
    #  the inputs of each derived field, from the module that declares them
    inputs = {'price': ('marketCap', 'weightedAverageShsOut'),
              'epsTTM': npol.GRAHAM_INPUT_FIELDS,
              'grahamNumber': npol.GRAHAM_INPUT_FIELDS}
    for field, ins in inputs.items():
        if set(ins) & refusable:
            assert field in gdf.DERIVED_FROM_REFUSABLE, (
                '%s is derived from a refusable cell (%s) but is not re-stamped after the '
                'refusal pass' % (field, sorted(set(ins) & refusable)))
    #  and nothing is in the tuple that is not actually derived
    assert set(gdf.DERIVED_FROM_REFUSABLE) <= set(inputs)


def test_the_RE_STAMP_reads_the_frames_OWN_frequency_and_does_not_reclassify():
    """`rpy` decides the TTM window, and by the time the re-stamp runs
    `utils.setDatesToQuarterly` has SNAPPED the dates -- so a semi-annual filer can look
    quarterly.  Re-classifying here would be a second classification of one source (the defect
    `stamp_frequency_and_graham`'s "THE ONE CLASSIFICATION" note exists to prevent) AND would
    get it wrong.

    A semi-annual frame is given SNAPPED quarterly-looking dates and a stamped semi-annual
    verdict; the re-stamp must sum TWO rows, which is what the verdict says, not four.
    """
    import getData_fmp as gdf
    import reporting_period as rp
    n = 8
    df = _frame([{'source': 'T', 'date': pd.Timestamp('2026-04-01')
                  - pd.DateOffset(months=3 * i),
                  'marketCap': 1e9, 'totalStockholdersEquity': 1e9,
                  'weightedAverageShsOut': 1.0, 'netIncome': 1.0,
                  'bookValuePerShare': 1.0, 'earningsYield': 0.05,
                  'price': np.nan, 'epsTTM': np.nan, 'grahamNumber': np.nan,
                  'grahamUndefinedReason': '',
                  rp.FREQ_COLUMN: rp.SEMIANNUAL} for i in range(n)])
    out, _ = gdf.restamp_derived_after_refusal(df)
    #  two rows of netIncome 1.0 over 1.0 share = 2.0, not 4.0
    assert float(out['epsTTM'].iloc[0]) == pytest.approx(2.0), out['epsTTM'].tolist()
    #  and the stamped verdict is untouched
    assert (out[rp.FREQ_COLUMN] == rp.SEMIANNUAL).all()


def test_the_FETCH_LOOP_re_stamps_IMMEDIATELY_after_the_refusal():
    """THE ORDERING, PINNED AT THE CALL SITE -- because the function being correct is worth
    nothing if the loop stops calling it, and one deleted line is all that takes.

    Two properties, and the second is the one a reader would miss:
      * `restamp_derived_after_refusal` is called in `get_fundamentals_fmp`, and
      * it is called INSIDE the same `try` as `refuse_impossible_cells`.  A re-derivation that
        raised while the refusal succeeded would leave the frame HALF-CORRECTED -- cells
        blanked, derived values stale -- which is worse than either outcome the per-ticker
        guard was written for.
    And the derived report must reach `sanity_refusals`, or `data_quality`'s restore map never
    sees the re-derived blanks and a blanked `price` silently suppresses a prefix deletion.

    *** THIRD PROPERTY, ADDED FOR REVIEW F-3: THE PRIMARY REPORT IS BANKED **BEFORE** THE
    RE-STAMP.  It used to be appended after, so a raise inside the re-stamp landed in the
    `except` with the frame ALREADY BLANKED (`tempfund` is rebound by the refusal call) and the
    report DROPPED -- the worst available combination, because `data_quality`'s restore map then
    never sees the refused values, checks 3/5/6 skip on exactly the rows most likely to be
    corrupt, a prefix deletion silently does not happen, and the warning printed in the `except`
    says the RAW values are in use.  The ordering is the whole fix, so the ordering is what is
    asserted. ***

    CANNOT DETECT: a THIRD statement inserted between the two calls that reads a derived field.
    Nothing today does, and an AST test cannot bound that without becoming a source-order
    assertion nobody can maintain.
    """
    import ast
    import inspect
    import getData_fmp as gdf

    src = inspect.getsource(gdf.get_fundamentals_fmp)
    #  a module-level function's source is already unindented, so it parses on its own
    tree = ast.parse(src)

    def _calls(node):
        return {n.func.attr if isinstance(n.func, ast.Attribute) else
                getattr(n.func, 'id', None)
                for n in ast.walk(node) if isinstance(n, ast.Call)}

    tries = [n for n in ast.walk(tree) if isinstance(n, ast.Try)]
    guarded = [t for t in tries
               if 'refuse_impossible_cells' in _calls(t)
               and 'restamp_derived_after_refusal' in _calls(t)]
    assert guarded, (
        'the fetch loop no longer re-derives the fields computed from refusable cells inside '
        'the same guarded block as the refusal itself, so either the ordering defect is back '
        'or a raise can leave the frame half-corrected')
    #  the derived report is appended to the run's refusal report, not dropped
    assert 'sanity_refusals.append(_derived_rep)' in src

    #  F-3: the PRIMARY report is banked BEFORE the re-stamp can raise.  Order-in-source is the
    #  honest instrument here -- the alternative is standing up a whole fetch harness to make a
    #  monkeypatched raise observable, and the property being protected IS a statement order.
    i_refuse = src.index('npol.refuse_impossible_cells(')
    i_bank = src.index('sanity_refusals.append(_sanity_rep)')
    i_restamp = src.index('restamp_derived_after_refusal(tempfund)')
    assert i_refuse < i_bank < i_restamp, (
        'the primary refusal report is no longer banked between the refusal and the re-stamp '
        '(refuse=%d, bank=%d, restamp=%d).  A raise in the re-stamp would now discard the '
        'report while keeping the blanks, which suppresses a `data_quality` prefix deletion '
        'while the warning claims the raw values are in use.' % (i_refuse, i_bank, i_restamp))


def test_a_refused_book_value_does_NOT_erase_a_NEGATIVE_EPS():
    """*** REVIEW F-1: THE REASON PRECEDENCE WAS REWARDING LOSS-MAKERS, AND EVERY AFFECTED ROW
    WAS THE WRONG CASE. ***

    `bookValuePerShare` is the ONLY Graham input any producer refuses.  `epsTTM` is built from
    `netIncome` / `weightedAverageShsOut`, which nothing in `nan_policy` refuses -- so on a
    refused row the trailing EPS is still a FINITE, MEASURED, NEVER-REFUSED number.  The first
    version of `stamp_graham_and_epsTTM` tested `_refused` first and unconditionally, which
    stripped `graham_undefined_negative_eps` off every such row.

    WHY THAT IS SCORE-REACHABLE AND NOT COSMETIC.  `nan_policy.graham_adverse_mask` feeds
    `window_verdict`'s `boundary_ok`, which decides what an ALL-NaN Stage-2 window RESOLVES TO:
    adverse -> `BOUNDARY_LIMIT['grahamNumberToPrice'] = 0.0`, the metric floor and below every
    observed name; not adverse -> the column MEDIAN.  So a loss-maker moved from the floor to
    neutral.  "The ratio is NaN either way because `price` is refused too" is true per row and
    beside the point -- the boundary is what the NaN resolves to.

    MEASURED under the shipped ARMED configuration: 371 rows / 97 sources on 2026-08-29 CUR6K
    and 44 / 21 on 2026-08-11 CUR3K, of which 100% were negative-EPS and NOT ONE was
    negative-book-value.  Disarmed: 228 / 46 and 22 / 10 -- so arming raised the exposure 1.6x
    in rows and 2.1x in sources, two separately-reviewed changes compounding.  After the fix the
    adverse-mask total is UNCHANGED at both settings (19,068 and 75,353).

    CANNOT DETECT: a future producer that refuses `netIncome` or `weightedAverageShsOut`.  Then
    `epsTTM` really would be an abstention and this precedence would need re-arguing --
    `test_every_field_derived_from_a_refusable_cell_is_RE_STAMPED` is the tripwire for that.
    """
    import getData_fmp as gdf
    #  a LOSS-MAKER whose market cap contradicts its own equity: net income negative throughout,
    #  so `epsTTM` is finite and negative, while `bookValuePerShare` is refused by the floor.
    df = _price_scale_frame(n=8)
    df['netIncome'] = -1e8
    df = gdf.stamp_price(df)
    df = gdf.stamp_graham_and_epsTTM(df, 4)

    #  `epsTTM` is a TTM quantity, so the OLDEST rpy-1 rows have no trailing window and are
    #  `graham_missing_inputs` for a coverage reason.  The precedence question only exists where
    #  the EPS is DEFINED, so that is the subset this test is about.
    has_eps = pd.to_numeric(df['epsTTM'], errors='coerce').notna()
    assert int(has_eps.sum()) >= 4, df['epsTTM'].tolist()

    #  the premise: pre-refusal these rows are ADVERSE, not missing
    pre = df['grahamUndefinedReason'].astype(str)
    assert (pre[has_eps] == 'graham_undefined_negative_eps').all(), pre.tolist()
    assert npol.graham_adverse_mask(df)[has_eps].all()

    out, _ = npol.refuse_impossible_cells(df, verbose=False)
    assert npol.refused_fields_mask(out, 'bookValuePerShare').all()
    out2, _ = gdf.restamp_derived_after_refusal(out)

    #  --- THE FIX ---------------------------------------------------------------------------
    #  `epsTTM` is finite, negative and NOT refused, so the adverse fact stands
    eps = pd.to_numeric(out2['epsTTM'], errors='coerce')
    assert (eps[has_eps] < 0).all(), eps.tolist()
    assert not npol.refused_fields_mask(out2, 'epsTTM').any(), (
        'epsTTM is now refused by something, which would change this precedence argument')
    got = out2['grahamUndefinedReason'].astype(str)
    assert (got[has_eps] == 'graham_undefined_negative_eps').all(), (
        'a refused book value erased the negative-EPS label on %d row(s): %s -- the loss-maker '
        'now resolves to the column MEDIAN instead of the 0.0 metric floor (review F-1)'
        % (int((got[has_eps] != 'graham_undefined_negative_eps').sum()), got.tolist()))
    assert npol.graham_adverse_mask(out2)[has_eps].all(), (
        'the row left the adverse set, so `window_verdict` will resolve its all-NaN window to '
        'the column median rather than the 0.0 boundary')
    #  ...and it is NOT relabelled as our own abstention
    assert not (got[has_eps] == npol.GRAHAM_REASON_INPUT_REFUSED).any()
    #  the coverage-undefined rows DO carry the abstention label -- their book value is refused
    #  too and there is no adverse fact on them to preserve
    assert (got[~has_eps] == npol.GRAHAM_REASON_INPUT_REFUSED).all(), got.tolist()


def test_a_refused_book_value_with_a_POSITIVE_eps_IS_named_an_abstention():
    """The other side of the same precedence, so the fix is not "never say refused".

    With a POSITIVE trailing EPS there is no adverse fact to preserve: the Graham value is
    undefined only because we disowned the book value, and the honest label is our own
    abstention -- which is NOT adverse, so the metric lands at the column median.  That is the
    CEO's "I don't think we should punish them again for it" applied to the label.
    """
    import getData_fmp as gdf
    df = _price_scale_frame(n=8)          # netIncome +1e8 by default
    df = gdf.stamp_price(df)
    df = gdf.stamp_graham_and_epsTTM(df, 4)
    out, _ = npol.refuse_impossible_cells(df, verbose=False)
    out2, _ = gdf.restamp_derived_after_refusal(out)
    eps = pd.to_numeric(out2['epsTTM'], errors='coerce')
    assert eps.notna().any() and (eps.dropna() > 0).all(), eps.tolist()
    assert (out2['grahamUndefinedReason'].astype(str)
            == npol.GRAHAM_REASON_INPUT_REFUSED).all(), (
        out2['grahamUndefinedReason'].tolist())
    assert not npol.graham_adverse_mask(out2).any()


def test_the_reason_precedence_is_UNCHANGED_on_a_frame_with_no_refusals():
    """THE NARROWNESS OF THE F-1 FIX, PINNED.  The obvious repair -- hoist `_neg_eps` above
    everything -- would also relabel an UNREFUSED row with a finite negative EPS and an absent
    `bookValuePerShare` from `graham_missing_inputs` to `graham_undefined_negative_eps`, which
    imposes the 0.0 floor on a VENDOR GAP.  That is a fresh punishment of exactly the kind the
    CEO ruled out, so `_missing` keeps its precedence on rows the pass did not touch and only
    the REFUSAL yields.

    All four pre-refusal cases are walked, so this is the whole precedence and not one example.
    """
    import getData_fmp as gdf
    cases = [
        #  (netIncome, bookValuePerShare, expected reason)
        (1e8,  100.0, ''),                                   # computable
        (-1e8, 100.0, 'graham_undefined_negative_eps'),      # adverse: a real loss
        (-1e8, np.nan, 'graham_missing_inputs'),             # *** the one that must NOT move
        (1e8,  -50.0, 'graham_undefined_negative_bv'),       # adverse: insolvent
        (np.nan, 100.0, 'graham_missing_inputs'),            # no earnings data at all
    ]
    for ni, bvps, expect in cases:
        df = _price_scale_frame(n=8, mcap=1e9, equity=1e9)   # pb = 1.0 -> nothing is refused
        df['netIncome'] = ni
        df['bookValuePerShare'] = bvps
        df = gdf.stamp_price(df)
        df = gdf.stamp_graham_and_epsTTM(df, 4)
        assert npol.SANITY_REFUSED_COLUMN not in df.columns, 'the fixture must be unrefused'
        got = df['grahamUndefinedReason'].astype(str)
        #  the NEWEST row is the one with a full trailing window
        assert got.iloc[0] == expect, (
            'pre-refusal reason for netIncome=%r bvps=%r is %r, expected %r -- the F-1 fix has '
            'changed the precedence on a frame the refusal never touched'
            % (ni, bvps, got.iloc[0], expect))
