"""`free_cash_flow_per_share_growth` must state a growth rate or state nothing.

WHAT THESE TESTS ARE FOR.  Until 2026-10-05 the metric was a MEAN OF SIXTEEN per-quarter
`pct_change(-rpy)` cells.  Every cell divides by one quarter's free cash flow, and that
divisor is routinely negative (the quotient's sign INVERTS) and routinely near zero (the
magnitude becomes arbitrary).  The scored column therefore said things about companies that
were not true of them -- `BOSS.DE` read -7.82, nearly the largest penalty the metric can
award, on a name whose trailing-year FCF/share went from EUR 0.21 to EUR 8.95.

Each test below is written against a PROPERTY of the quantity, not against the current
implementation's output, and each one FAILS on the pre-fix code.  The pre-fix values are
recorded in the assertion messages so a future reader can see what was being asserted away.

NOT pinned here, deliberately: the exact set of names the metric refuses on any panel.  That
is a fact about a data panel, not about the function, and a test that pins it would have to be
edited on every fetch -- which is how a test stops being read.
"""
import numpy as np
import pandas as pd
import pytest

import stage2_metrics as sm
import reporting_period as rp

NQ = 16


def _frame(fcf_per_share, rpy=4):
    """One source's frame, NEWEST-FIRST, with one share outstanding.

    Share count is 1.0 on every row so `freeCashFlow / weightedAverageShsOut` IS the list
    given -- the tests are about the growth estimator, and a varying share count would put a
    second moving part into a fixture whose point is the first one.  Dates are spaced at the
    filer's own cadence so the NAME-level calendar-gap test inside the seam passes.
    """
    v = np.asarray(fcf_per_share, dtype=float)
    dates = pd.date_range(end='2026-04-01', periods=len(v),
                          freq=pd.DateOffset(months=12 // rpy))[::-1]
    return pd.DataFrame({'date': dates, 'freeCashFlow': v,
                         'weightedAverageShsOut': np.ones(len(v))})


def _value(frame, rpy=4):
    return sm.free_cash_flow_per_share_growth(
        frame.freeCashFlow, frame.weightedAverageShsOut, NQ, rpy=rpy, tempcdx=frame)


#  Four years of quarters, newest-first, on a steady climb.  The oldest year inside the
#  16-row window sums to 8.0 and the newest to 16.0, so the compound rate is 2 ** (1/3) - 1.
_CLEAN = [4, 4, 4, 4,  3.5, 3.5, 3.5, 3.5,  2.5, 2.5, 2.5, 2.5,  2, 2, 2, 2,
          1.8, 1.8, 1.8, 1.8,  1.7, 1.7, 1.7, 1.7]


# =========================================================================== #
#  1.  THE SIGN                                                               #
# =========================================================================== #
def test_a_company_whose_cash_flow_IMPROVED_is_never_scored_as_DECLINING():
    """The headline defect.  FCF/share here runs -2 -> -1 -> +1 -> +2 -> +3 per quarter:
    every step is an improvement and the company crosses into positive cash generation.

    The pre-fix mean-of-ratios returned **-0.25**, i.e. it scored a turnaround as a 25%
    annual DECLINE, because each cell divided by a negative base and inverted.  The right
    answer is not a smaller negative number and it is not a positive one: a compound rate
    between a loss and a profit does not exist, so the metric must ABSTAIN.  Absence is then
    handled by the ordinary Stage-2 coverage policy (column median = neutral), and the LEVEL
    of this company's cash flow is still scored, by `freeCashFlowYield`.
    """
    f = _frame([3, 3, 3, 3,  2, 2, 2, 2,  1, 1, 1, 1,  -1, -1, -1, -1,  -2, -2, -2, -2])
    out = _value(f)
    assert np.isnan(out), (
        'an improving cash flow was given a finite growth score of %r. The pre-fix code '
        'returned -0.25 here -- a DECLINE, for a company that went from burning cash to '
        'generating it.' % out)


def test_a_company_whose_cash_BURN_QUADRUPLED_is_never_scored_as_GROWING():
    """The same inversion seen from the other side, and the more dangerous one because it
    pushes a name UP the ranking.  FCF/share runs -1 -> -2 -> -3 -> -4: the burn quadruples.

    Pre-fix this returned **+0.4583** -- a 46% annual GROWTH rate -- because a ratio of two
    negatives is positive.  A name can reach the shortlist on a number like that, which is
    exactly the failure the CEO's criterion names.
    """
    f = _frame([-4, -4, -4, -4,  -3, -3, -3, -3,  -2, -2, -2, -2,  -1, -1, -1, -1,
                -1, -1, -1, -1])
    out = _value(f)
    #  2026-11-30 (owner, strict): burning cash NOW takes the metric floor, not the median.
    assert out == sm.FCF_GROWTH_BURN_FLOOR, (
        'a quadrupling cash burn was given a growth score of %r. The pre-fix code returned '
        '+0.4583 here.' % out)
    #  and a name that STARTED burning cash (positive base) takes the same floor
    assert _value(_frame([-1] * 4 + [2] * 16)) == sm.FCF_GROWTH_BURN_FLOOR


# =========================================================================== #
#  2.  THE MAGNITUDE                                                          #
# =========================================================================== #
def test_one_near_zero_but_POSITIVE_quarter_cannot_inflate_the_rate():
    """Refusing non-positive bases would NOT have caught this, which is why the estimator was
    replaced rather than guarded.  Every base here is positive; one quarter in the oldest year
    is merely SMALL (+0.1 per share against ~3 elsewhere).

    This is `META`'s real shape on the 2026-10-05 panel: its 2022-07-01 quarter was +0.118 per
    share, the cell dividing by it read +44.7, and the sixteen-cell mean came out at +2.864 --
    "FCF per share grew 286% a year" for a company whose trailing-year FCF/share actually went
    from 9.28 to 16.23, i.e. +20.5% a year.  META was ranked 14 on that number and ranks 23 on
    the honest one.

    On this fixture the pre-fix code returned **+3.7214** against a true compound rate of
    +0.7472.  The assertion is against the closed form, not against a recorded output: the
    trailing years are 16.0 and 3.0, over three years.
    """
    f = _frame([4, 4, 4, 4,  3.5, 3.5, 3.5, 3.5,  3, 3, 3, 3,  2.3, 0.1, 0.3, 0.3,
                0.2, 0.2, 0.2, 0.2])
    expected = (16.0 / 3.0) ** (1.0 / 3.0) - 1.0
    out = _value(f)
    assert out == pytest.approx(expected), (
        'got %r, expected the compound rate between the two trailing years (%r). The pre-fix '
        'code returned +3.7214 -- five times the truth, set by one small quarter.'
        % (out, expected))
    assert out < 1.0, 'a 5.33x three-year move must not read as more than 100%/yr'


def test_the_value_is_the_compound_rate_between_the_two_TRAILING_YEARS():
    """The arithmetic itself, stated once so the rest of the file can lean on it.

    Newest trailing year = rows 0..3 = 16.0.  Oldest trailing year INSIDE THE 16-ROW WINDOW =
    rows 12..15 = 8.0.  The two blocks are 12 rows = 3 years apart, so the rate is
    2 ** (1/3) - 1 = 0.2599.  Note the span is (rows - rpy) / rpy and NOT the full window:
    the endpoints are year-long blocks, and their separation is measured between the blocks,
    not across them.  Rows 16..23 are outside the window and must not enter.
    """
    out = _value(_frame(_CLEAN))
    assert out == pytest.approx(2.0 ** (1.0 / 3.0) - 1.0)


# =========================================================================== #
#  3.  REFUSAL, NEVER CORRECTION                                              #
# =========================================================================== #
def test_an_INCOMPLETE_trailing_year_is_refused_and_never_summed_SHORT():
    """One missing quarter in the oldest year leaves a 3-of-4 sum facing a 4-of-4 sum, which
    understates growth by an arithmetic artifact.  `altman_z` already refuses a part-year
    trailing sum for this reason and so does this.

    The seam is deliberately NOT what catches this: 15 of 16 rows present is 94% coverage with
    a single interior run, so the window verdict is a clean PASS -- it has no way to know that
    the one missing row is an ENDPOINT.  Pre-fix, the mean-of-ratios simply skipped the
    affected cells and returned **+0.2298**.
    """
    v = list(_CLEAN)
    v[15] = np.nan
    out = _value(_frame(v))
    assert np.isnan(out), (
        'a trailing year missing one of its four quarters produced %r instead of a refusal; '
        'the pre-fix code returned +0.2298 here.' % out)


def test_a_refused_name_gets_NaN_and_not_a_zero_or_a_floor():
    """NaN is the Stage-2 vocabulary for "not computable" and it imputes to the column median.
    0.0 would be a CLAIM -- "this company's cash flow per share did not grow" -- made from
    data that does not support it, on a column with a positive weight.  Same rule
    `nav_per_share_growth` states for a non-positive book value.
    """
    out = _value(_frame([1] * 4 + [-1] * 16))       # a TURNAROUND: refused, median + charge
    assert out is not None and np.isnan(out) and not isinstance(out, bool)
    assert out != 0.0 or np.isnan(out)


# =========================================================================== #
#  4.  FREQUENCY                                                              #
# =========================================================================== #
def test_a_SEMI_ANNUAL_filer_and_a_quarterly_one_on_the_SAME_cash_flow_path_agree():
    """Both legs are trailing-YEAR sums and the exponent is derived from the row count and
    `rpy`, so the frequency cancels EXACTLY rather than approximately.  The semi-annual frame
    below is the quarterly one with each pair of quarters added together -- the same company,
    reporting twice a year instead of four times.

    Pre-fix the two disagreed (0.22367 quarterly against 0.22274 semi-annual) because a mean
    over 16 cells and a mean over 8 cells weight the same calendar path differently.  Small
    here; not small in general, and not a difference anyone could defend as a fact about the
    company.  The path has to vary WITHIN each year for the fixture to see it -- on a path
    that is flat inside every year the two cadences aggregate proportionally and even the
    pre-fix form agrees, which is why `_CLEAN` is not used here.
    """
    q = [4, 3.5, 4.5, 4,  3, 3.2, 3.4, 3.4,  2.6, 2.4, 2.5, 2.5,  2, 2, 2, 2,
         1.8, 1.8, 1.8, 1.8,  1.7, 1.7, 1.7, 1.7]
    h = [q[2 * i] + q[2 * i + 1] for i in range(len(q) // 2)]
    assert rp.scale_window(NQ, 2) == 8, 'fixture assumes the semi-annual window is 8 rows'
    assert _value(_frame(q, rpy=4)) == pytest.approx(_value(_frame(h, rpy=2), rpy=2))


# =========================================================================== #
#  5.  DIRECTION                                                              #
# =========================================================================== #
def test_more_recent_cash_flow_scores_HIGHER_and_more_past_cash_flow_scores_LOWER():
    """Sign check against the +0.0818 weight: this column is high-is-good, so a bigger newest
    year must raise the value and a bigger base year must lower it.  Cheap, and it is the one
    property a sign error would survive every other test in this file.

    THIS IS THE ONE TEST HERE THAT ALSO PASSES ON THE PRE-FIX CODE, and that is stated rather
    than left to be discovered: the old estimator had the sign right on a clean all-positive
    path.  It is a guard against a FUTURE sign error, not evidence about the change.
    """
    base = _value(_frame(_CLEAN))
    richer_now = list(_CLEAN)
    richer_now[0] += 4
    poorer_then = list(_CLEAN)
    poorer_then[12] -= 1
    assert _value(_frame(richer_now)) > base
    assert _value(_frame(poorer_then)) > base
