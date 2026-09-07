"""Why `EPStoEPSmean` is NaN, and which absences the penalty multiplier may charge -- Q-97.

THE DEFECT.  `postBoRank.ADVERSE_ABSENCE_MULTIPLIER` charges a missing `EPStoEPSmean` at x2.0
on the CEO's 2026-09-01 ruling, because for that column absence is USUALLY the adverse fact: the
metric is NaN because a recent quarter was a loss, and the median fill would otherwise score a
loss-maker as typical.  The gate that establishes the loss is `all(eps.iloc[0:rpy] > 0)` -- and
`NaN > 0` is ALSO False, so a single MISSING recent EPS fails the same gate and would be charged
as though it were a loss.  The `den <= EPS_MEAN_FLOOR_FRAC * scale` floor is reason-blind for the
same reason.  `postBoRank` recorded both as a known open item because `stage2_metrics.py` was
outside that change's file scope.

WHAT THESE TESTS PIN, and it is deliberately three separate things:
  1. the METRIC names the reason, and names it correctly for each of the five paths;
  2. the metric's RETURN VALUE is unchanged by the split -- this is a reason stamp, not a
     scoring change;
  3. the CHARGE reads the reason: a vendor gap and an arithmetic floor are charged at x1.0
     while a real recent loss is still charged at x2.0.

WHAT THIS FILE CANNOT DETECT:
  * whether 2.0 is the right level.  `test_investability_floors.test_the_adverse_absence_
    multiplier_LEVEL` owns that; nothing here moves if the level changes.
  * whether the vendor-gap path ever FIRES on real data.  MEASURED: 0 of 2,624 sources on the
    2026-08-11 CUR3K panel and 0 of 4,934 on the 2026-08-29 CUR6K panel, so this fix changes no
    score today and the tests below are fixtures rather than reproductions of a live case.  The
    FLOOR path is live at 2 sources per universe (AQN.TO / QNST on 08-11, 039840.KQ / 0AAJ.L on
    08-29), neither in either top-100.
  * a reason-blind path in a DIFFERENT Type-D column.  `grahamNumberToPrice` is the only other
    one and it takes a column-space boundary instead, so it never reaches the ladder -- see
    `test_investability_floors.test_grahamNumberToPrice_is_DELIBERATELY_EXCLUDED...`.
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import adhoc_penalty as ap
import nan_policy as npol
import postBoRank as pbr
import reporting_period as rp
import stage2_metrics as sm


def _cdx(eps_by_period, rpy=4, n=None, dates=None):
    """A newest-first per-source frame carrying `netIncome` / `weightedAverageShsOut` such that
    EPS equals `eps_by_period` (newest first), padded with a positive tail so the baseline
    window and the calendar-gap gate are both satisfied.

    Shares are held at 1.0 so EPS *is* netIncome -- the metric divides them, and a share count
    that varied would make the fixture's arithmetic unreadable without changing what it tests.
    """
    vals = list(eps_by_period)
    n = n or max(24, len(vals) + 8)
    vals = vals + [10.0] * (n - len(vals))
    if dates is None:
        step = 3 if rpy == 4 else 6
        dates = [pd.Timestamp('2026-04-01') - pd.DateOffset(months=step * i)
                 for i in range(n)]
    return pd.DataFrame({
        'source': ['T'] * n,
        'date': dates,
        'netIncome': vals,
        'weightedAverageShsOut': [1.0] * n,
        rp.FREQ_COLUMN: [rp.QUARTERLY if rpy == 4 else rp.SEMIANNUAL] * n,
    })


def _gapped_dates(n=24, gap_at=(3, 6), gap_months=30):
    """Newest-first quarter-ends with two long filing stoppages inside the scoring window.

    `nan_policy.MAX_CALENDAR_GAPS` is 1, so TWO holes are what trips the name-level refusal --
    one is tolerated by design (a single late filing is not a stopped company).
    """
    out = [pd.Timestamp('2026-04-01')]
    for i in range(1, n):
        out.append(out[-1] - pd.DateOffset(months=(gap_months if i in gap_at else 3)))
    return out


def _reason(frame, rpy=4):
    why = []
    val = sm.eps_to_eps_mean(frame, rpy=rpy, reason=why)
    return val, (why[0] if why else sm.EPS_MEAN_REASON_COMPUTED)


# --------------------------------------------------------------------------- #
#  1.  THE METRIC NAMES ITS OWN REASON                                        #
# --------------------------------------------------------------------------- #

def test_a_MISSING_recent_EPS_is_named_a_VENDOR_GAP_and_not_a_loss():
    """*** THE DEFECT, AS ONE ASSERTION.  `NaN > 0` is False, so before this the missing
    quarter was indistinguishable from a loss -- and the multiplier charges only losses. ***

    One recent quarter absent, every other quarter comfortably profitable.  The metric is still
    NaN (that is unchanged and correct: an EWMA over the recent year cannot be computed with a
    hole in it) but the REASON is now the vendor's, not the company's.
    """
    f = _cdx([np.nan, 10.0, 11.0, 12.0])
    val, why = _reason(f)
    assert pd.isna(val), 'the metric must still abstain -- this is a reason stamp, not a value'
    assert why == sm.EPS_MEAN_REASON_VENDOR_GAP, why
    assert why not in sm.EPS_MEAN_ADVERSE_REASONS


def test_a_REAL_recent_loss_is_still_named_ADVERSE():
    """The case the multiplier exists for -- PBYI's shape.  It must not be softened by the
    split, or the fix has traded one wrong answer for another."""
    f = _cdx([-5.0, 10.0, 11.0, 12.0])
    val, why = _reason(f)
    assert pd.isna(val)
    assert why == sm.EPS_MEAN_REASON_ADVERSE_LOSS
    assert why in sm.EPS_MEAN_ADVERSE_REASONS


def test_a_recent_ZERO_EPS_is_ADVERSE_because_the_gate_is_STRICTLY_positive():
    """The boundary of the positivity gate, pinned, because `> 0` and `>= 0` are one character
    apart and the difference decides whether a break-even quarter is charged.

    Unchanged behaviour: the shipped gate is `> 0`, so exactly zero fails it and is a real
    measurement of the company (it earned nothing), not an absence.
    """
    f = _cdx([0.0, 10.0, 11.0, 12.0])
    val, why = _reason(f)
    assert pd.isna(val)
    assert why == sm.EPS_MEAN_REASON_ADVERSE_LOSS


def test_the_EPS_MEAN_FLOOR_is_named_FLOOR_and_is_NOT_adverse():
    """THE REVIEWER'S SECOND REASON-BLIND PATH.  A swinging EPS series whose mean cancels to
    near zero makes the ratio explode on the DENOMINATOR, so the metric returns NaN for an
    arithmetic reason.  Every recent quarter here is POSITIVE -- the positivity gate passes --
    so nothing about this row says the company had a bad year.

    The fixture alternates +/-100 with a +0.001 nudge, so `|mean|` is far below 1% of
    `mean|EPS|` while `eps.iloc[0:4]` is all positive.
    """
    n = 24
    vals = [100.0 if i % 2 == 0 else -100.0 for i in range(n)]
    vals[0:4] = [100.0, 100.0, 100.0, 100.0]
    #  cancel the four positive recent quarters out of the tail so the window mean stays ~0
    vals[4:8] = [-100.0, -100.0, -100.0, -100.0]
    f = _cdx(vals, n=n)
    den = abs(pd.Series(vals).mean())
    scale = pd.Series(vals).abs().mean()
    assert den <= sm.EPS_MEAN_FLOOR_FRAC * scale, (den, scale)
    val, why = _reason(f)
    assert pd.isna(val)
    assert why == sm.EPS_MEAN_REASON_FLOOR, why
    assert why not in sm.EPS_MEAN_ADVERSE_REASONS


def test_a_NAME_LEVEL_calendar_gap_is_named_WINDOW_REFUSED():
    """The `nan_policy` name-level refusal -- the company stopped filing -- reaches this metric
    through the shared `_reduce` seam and is not adversity either.

    STRT and PET.TO are the real instances on the 2026-08-11 pool; both are EXCLUDED by the
    imputation ladder's top rung rather than charged, so this token is belt-and-braces.  It is
    still named, because "the ladder catches it first" is a property of a CEO-tunable cut and
    not of the reason.
    """
    f = _cdx([10.0] * 24, n=24, dates=_gapped_dates())
    #  the premise: it really is the calendar-gap limb, not some other refusal
    assert npol.calendar_gap_count(pd.Series(_gapped_dates()), 4) > npol.MAX_CALENDAR_GAPS
    val, why = _reason(f)
    assert pd.isna(val)
    assert why == sm.EPS_MEAN_REASON_WINDOW_REFUSED, why
    assert why not in sm.EPS_MEAN_ADVERSE_REASONS
    #  ...and with the SAME earnings and NO gaps it computes, so the gap is what did it
    assert not pd.isna(_reason(_cdx([10.0] * 24, n=24))[0])


def test_a_COMPUTED_value_records_NO_reason():
    """`reason == []` and "no reason" are the same statement, so a caller cannot mistake a
    computed metric for an unrecorded one."""
    f = _cdx([12.0, 11.0, 10.0, 9.0])
    val, why = _reason(f)
    assert not pd.isna(val)
    assert why == sm.EPS_MEAN_REASON_COMPUTED == ''


def test_every_declared_reason_is_REACHABLE_and_the_vocabulary_is_CLOSED():
    """A vocabulary with an unreachable token is a claim the code does not make, and a code
    path with no token is the defect this file exists for.  Both directions, on one sweep.

    `short-history` is reached by a frame shorter than the positivity gate needs -- the case the
    offline survivorship-clean reproduction's dead-merged universe actually contains.
    """
    seen = set()
    for f, rpy in ((_cdx([np.nan, 10.0, 11.0, 12.0]), 4),
                   (_cdx([-5.0, 10.0, 11.0, 12.0]), 4),
                   (_cdx([12.0, 11.0, 10.0, 9.0]), 4)):
        seen.add(_reason(f, rpy)[1])
    #  floor
    n = 24
    vals = [100.0 if i % 2 == 0 else -100.0 for i in range(n)]
    vals[0:4] = [100.0] * 4
    vals[4:8] = [-100.0] * 4
    seen.add(_reason(_cdx(vals, n=n))[1])
    #  window-refused
    seen.add(_reason(_cdx([10.0] * 24, n=24, dates=_gapped_dates()))[1])
    #  short-history: fewer rows than max(4, rpy)
    seen.add(_reason(_cdx([10.0, 11.0, 12.0], n=3))[1])
    seen.discard(sm.EPS_MEAN_REASON_COMPUTED)
    assert seen == set(sm.EPS_MEAN_REASONS), (
        'declared but unreachable: %s ; reached but undeclared: %s'
        % (sorted(set(sm.EPS_MEAN_REASONS) - seen), sorted(seen - set(sm.EPS_MEAN_REASONS))))
    #  exactly one reason is adverse, and it is the loss
    assert sm.EPS_MEAN_ADVERSE_REASONS == (sm.EPS_MEAN_REASON_ADVERSE_LOSS,)


def test_the_reason_stamp_does_NOT_change_the_metric_VALUE():
    """THE REGRESSION THAT MATTERS.  The gate was SPLIT (the NaN test now runs before the
    positivity test) so that a gap cannot be reported as a loss.  Splitting a condition is
    exactly where an arithmetic change hides, so the value is checked against the same call
    made WITHOUT a reason list, across every path, including the computed one.

    On the real 2026-08-11 top-100 pool this function reproduces the panel's own stored
    `EPStoEPSmean` column on 100 of 100 names, bit-for-bit -- recorded here because a fixture
    cannot establish that and the panel can.
    """
    cases = [_cdx([12.0, 11.0, 10.0, 9.0]),
             _cdx([np.nan, 10.0, 11.0, 12.0]),
             _cdx([-5.0, 10.0, 11.0, 12.0]),
             _cdx([0.0, 10.0, 11.0, 12.0]),
             _cdx([10.0, 11.0], n=3)]
    for f in cases:
        with_reason = sm.eps_to_eps_mean(f, rpy=4, reason=[])
        without = sm.eps_to_eps_mean(f, rpy=4)
        assert (pd.isna(with_reason) and pd.isna(without)) or (
            with_reason == without), (with_reason, without)


def test_a_SEMIANNUAL_filer_is_judged_over_TWO_rows_not_four():
    """`rpy` scales the positivity window, and the reason must scale with it.  A semi-annual
    filer's recent YEAR is 2 rows; a gap in row 2 is OUTSIDE its recent year and must not be
    reported as a vendor gap in it."""
    f = _cdx([10.0, 11.0, np.nan, 12.0], rpy=2)
    val, why = _reason(f, rpy=2)
    assert not pd.isna(val), 'the gap is outside the semi-annual recent year'
    assert why == sm.EPS_MEAN_REASON_COMPUTED
    #  ...and INSIDE it, it is a gap
    g = _cdx([10.0, np.nan, 11.0, 12.0], rpy=2)
    assert _reason(g, rpy=2)[1] == sm.EPS_MEAN_REASON_VENDOR_GAP


# --------------------------------------------------------------------------- #
#  2.  THE CHARGE READS THE REASON                                            #
# --------------------------------------------------------------------------- #
#  A weight vector whose SHAPE matters: `EPStoEPSmean` must be a small enough share of it that
#  a name with that one column imputed lands in the ladder's CHARGING band and not above
#  `IMPUTED_EXCLUDE_AT`.  An excluded name is not charged at all, so a fixture that accidentally
#  ejects its own names would pass the uplift assertions and prove nothing about the charge.
#  0.0567 of 0.9067 = 6.25%, against a cut of 20%.
_W = {'EPStoEPSmean': 0.0567, 'currentRatio': 0.05, 'bVpRatio': 0.10,
      'earnYield': 0.40, 'Piotroski': 0.30}
_W_COLS = tuple(_W)


def _fill_report(reasons):
    """`missing_data_fill_report`'s per-name half for three names that all have an ABSENT
    `EPStoEPSmean` and an identical imputed-weight share, differing ONLY in the recorded reason.

    That is the comparison that isolates the fix: under the pre-Q-97 code all three are
    charged identically, because the only thing looked at was which column was NaN.
    """
    raw = pd.DataFrame({'source': ['ADV', 'GAP', 'FLR'],
                        'EPStoEPSmean': [np.nan, np.nan, np.nan],
                        'currentRatio': [2.0, 2.1, 2.2],
                        'bVpRatio': [3.0, 3.1, 3.2],
                        'earnYield': [0.1, 0.2, 0.3],
                        'Piotroski': [5.0, 6.0, 7.0]})
    norm = raw.copy()
    for c in _W_COLS:
        norm[c] = pd.to_numeric(raw[c], errors='coerce').fillna(0.0)
    return pbr.missing_data_fill_report(raw, norm, _W, pool='general', csv=False,
                                        verbose=False, nan_reasons=reasons)[1]


def test_a_VENDOR_GAP_is_charged_at_1x_and_a_LOSS_at_2x():
    """*** THE FIX, AS THE COMPARISON THE REGISTER ASKED FOR.  Three names, one imputed
    column, one imputed-weight share, three reasons -- and now three charges. ***

    `adverse_charge_uplift` is `sum (mult - 1) * weight_share` over the columns whose absence
    IS the adverse fact.  At MULT = 2.0 the adverse name's uplift equals its own weight share
    and the other two are exactly zero, so the ladder charges them the pre-ruling amount.
    """
    reasons = {('ADV', 'EPStoEPSmean'): sm.EPS_MEAN_REASON_ADVERSE_LOSS,
               ('GAP', 'EPStoEPSmean'): sm.EPS_MEAN_REASON_VENDOR_GAP,
               ('FLR', 'EPStoEPSmean'): sm.EPS_MEAN_REASON_FLOOR}
    name_df = _fill_report(reasons).set_index('source')
    tot = sum(abs(v) for v in _W.values())
    share = _W['EPStoEPSmean'] / tot
    mult = pbr.ADVERSE_ABSENCE_MULTIPLIER['EPStoEPSmean']

    assert name_df.loc['ADV', 'adverse_charge_uplift'] == pytest.approx(
        share * (mult - 1.0), abs=5e-5)
    assert name_df.loc['GAP', 'adverse_charge_uplift'] == 0.0, (
        'a VENDOR GAP is charged the adverse multiplier -- the reason is being ignored')
    assert name_df.loc['FLR', 'adverse_charge_uplift'] == 0.0, (
        'an arithmetic FLOOR is charged the adverse multiplier -- the reason is being ignored')
    #  the imputed share itself is IDENTICAL for all three: the only thing that differs is the
    #  reason, which is what makes this an isolation rather than a comparison of two shapes.
    assert len(set(name_df['imputed_weight_share'])) == 1, name_df['imputed_weight_share']


def test_the_LADDER_charge_for_a_vendor_gap_equals_the_PRE_RULING_amount():
    """End to end through the real `imputation_ladder` and a real `PenaltyBook`, because the
    uplift column is only half the mechanism -- the points are `ceil((share + uplift) / STEP)`
    and a rounding step could swallow or amplify the difference.

    Asserted against the formula rather than a remembered number, so it survives a re-levelling
    of the cut or the step.
    """
    reasons = {('ADV', 'EPStoEPSmean'): sm.EPS_MEAN_REASON_ADVERSE_LOSS,
               ('GAP', 'EPStoEPSmean'): sm.EPS_MEAN_REASON_VENDOR_GAP,
               ('FLR', 'EPStoEPSmean'): sm.EPS_MEAN_REASON_FLOOR}
    name_df = _fill_report(reasons)
    book = ap.PenaltyBook()
    pbr.imputation_ladder(name_df, penalty_book=book, pool_label='general', verbose=False)
    #  `penalty_series` returns a POSITIONALLY-indexed Series in the order asked for, not one
    #  keyed by source -- read it by position, the way the other suites in this repo do.
    adv, gap, flr = (float(x) for x in book.penalty_series(['ADV', 'GAP', 'FLR']))
    share = float(name_df['imputed_weight_share'].iloc[0])
    #  the premise: all three names are in the CHARGING band, not ejected by the top rung --
    #  an ejected name is charged 0.0 and would satisfy nothing below by accident
    assert share < pbr.IMPUTED_EXCLUDE_AT, (
        'the fixture ejects its own names (share %.4f >= cut %.4f), so no charge is measured'
        % (share, pbr.IMPUTED_EXCLUDE_AT))
    pre_ruling = -ap.WEIGHT * math.ceil(share / pbr.IMPUTED_LADDER_STEP)
    assert gap == pytest.approx(pre_ruling, abs=1e-12)
    assert flr == pytest.approx(pre_ruling, abs=1e-12)
    assert adv < pre_ruling, (
        'the adverse name is no longer charged MORE than the vendor gap -- the multiplier has '
        'stopped acting: adverse %+.4f vs gap %+.4f' % (adv, gap))


def test_NO_reasons_supplied_charges_the_PRE_Q97_amount_and_SAYS_SO(capsys):
    """THE FALLBACK DIRECTION, CHOSEN RATHER THAN INHERITED.  A caller that does not thread
    `nan_reasons` -- the offline reproduction, any hand-built frame -- must charge EXACTLY what
    it charged before, so this change cannot silently zero the CEO's 2026-09-01 ruling on a path
    nobody re-measured.  And the log must say the split was not measured, because "no adverse
    absence" and "nobody looked" read identically otherwise.
    """
    #  TWO names, because `missing_data_fill_report` computes a fill PERCENTILE inside the
    #  observed z distribution and a one-name pool has none -- the report then abstains and the
    #  test would be asserting against `None`.
    raw = pd.DataFrame({'source': ['X', 'Y'], 'EPStoEPSmean': [np.nan, 1.0],
                        'currentRatio': [2.0, 2.5], 'bVpRatio': [3.0, 3.5],
                        'earnYield': [0.1, 0.2], 'Piotroski': [5.0, 6.0]})
    norm = raw.copy()
    for c in _W_COLS:
        norm[c] = pd.to_numeric(raw[c], errors='coerce').fillna(0.0)
    _, name_df = pbr.missing_data_fill_report(raw, norm, _W, pool='general', csv=False,
                                              verbose=True, nan_reasons=None)
    assert name_df is not None, 'the fill report abstained, so this test proves nothing'
    name_df = name_df.set_index('source').loc[['X']].reset_index()
    tot = sum(abs(v) for v in _W.values())
    share = _W['EPStoEPSmean'] / tot
    mult = pbr.ADVERSE_ABSENCE_MULTIPLIER['EPStoEPSmean']
    assert float(name_df['adverse_charge_uplift'].iloc[0]) == pytest.approx(
        share * (mult - 1.0), abs=5e-5), 'the no-reason fallback changed the charge'
    text = capsys.readouterr().out
    assert 'ADVERSE-ABSENCE REASONS' in text and 'NOT MEASURED' in text
    assert 'NOT a finding' in text, (
        'the log does not distinguish "no non-adverse absence" from "nobody looked"')


def test_the_reason_TABLE_is_DERIVED_from_the_metric_module_not_restated():
    """`postBoRank` must not hold its own opinion about why a Stage-2 metric is NaN.  One fact
    stated in two places drifting apart is this repo's most-logged defect, and here the two
    places would be a scoring module and a ranking module.

    Also: every column carrying a multiplier must have a reason source, or the gate is a no-op
    for it and the defect is back on that column.
    """
    spec = pbr.ADVERSE_ABSENCE_REASONS['EPStoEPSmean']
    assert spec == (sm.EPS_MEAN_REASONS, sm.EPS_MEAN_ADVERSE_REASONS)
    missing = set(pbr.ADVERSE_ABSENCE_MULTIPLIER) - set(pbr.ADVERSE_ABSENCE_REASONS)
    assert not missing, (
        '%s carry an adverse-absence multiplier with NO reason source, so every absence in '
        'them is charged as adverse -- the Q-97 defect, on a new column' % sorted(missing))
    #  and a multiplier column must be Type D, which is the pre-existing derivation guard
    assert set(pbr.ADVERSE_ABSENCE_REASONS) <= set(npol.TYPE_D)


def test_the_SCORING_call_site_threads_the_reason():
    """The stamp is worthless if the live path does not collect it, and the live path is one
    keyword argument away from silently not collecting it.  Parsed rather than asserted at
    runtime, because running `_compute_ticker_metrics` needs a whole Stage-2 frame.

    CANNOT DETECT: a second call site added elsewhere.  There is one today.
    """
    import ast
    import inspect
    src = inspect.getsource(pbr)
    tree = ast.parse(src)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == 'eps_to_eps_mean':
            found.append({k.arg for k in node.keywords})
        if isinstance(f, ast.Name) and f.id == '_compute_ticker_metrics':
            assert 'nan_reasons' in {k.arg for k in node.keywords}, (
                'the scoring loop no longer passes `nan_reasons`, so every EPStoEPSmean '
                'absence is charged as adverse again')
    assert found, 'postBoRank no longer calls eps_to_eps_mean'
    for kw in found:
        assert 'reason' in kw, (
            'a postBoRank call to eps_to_eps_mean does not collect the reason: %s' % kw)
    assert 'nan_reasons=_nan_reasons' in src
