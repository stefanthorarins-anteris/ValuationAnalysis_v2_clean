"""THE UNUSUAL-EARNINGS METRICS, THEIR FIXED ONE-SIDED RULER, AND THE WEIGHT SWITCH (2026-12-16).

Pins, in order:
  A. the definitions -- `earningsVsHistory` (A) and `nonOperatingShare` (C) as pre-declared in
     projects/investment-filter/reports/unusual-earnings-2026-12-16/ud_definitions.txt and
     implemented by its reference ud_det.py: one-year sums by calendar span, loss years in the
     history, the short-history FILL and its reason/count, half-year rows that are an annual
     total split in two, restated (duplicate-dated) rows;
  B. the ruler -- no bonus at or below x0, monotone above it, NaN -> 0, pool-independent, and
     the exemptions it needs inside `normalizeAndDropNA` (row drop, ties audit);
  C. live == backtest -- the live metric loop and the offline PIT loop produce the same raw
     values, and the scoring step gives the same contributions;
  D. the weight switch -- the named sets, their sums, and the backtest override.

No network, no pickles.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

_REPO = os.path.dirname(os.path.abspath(__file__))
for _p in (_REPO, os.path.join(_REPO, 'baseline_tools')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nan_policy as npol
import adhoc_penalty as ap
import postBoRank as pbr
import scoringWeights as sw
import stage2_metrics as sm

FILL = npol.SHORT_HISTORY_FILL['earningsVsHistory'][0]
GAP_FILL = npol.MISSING_FILL['earningsVsHistory'][0]
NONOP_GAP_FILL = npol.MISSING_FILL['nonOperatingShare'][0]


def _evh_scored(f, why):
    """The SCORED value of A (delta review D-2): the metric itself returns NaN + reason when
    unmeasurable; `scoring_fill` prices the absence.  Asserts the split as it goes: a filled
    value never comes out of the metric itself."""
    raw = sm.earnings_vs_history(f, reason=why)
    if why:
        assert np.isnan(raw), 'an unmeasurable A must be NaN in the raw (published) value'
    return sm.scoring_fill('earningsVsHistory', raw, why[0] if why else '')


def _nonop_scored(f, why=None):
    why = [] if why is None else why
    raw = sm.non_operating_share(f, reason=why)
    if why:
        assert np.isnan(raw), 'an unmeasurable C must be NaN in the raw (published) value'
    return sm.scoring_fill('nonOperatingShare', raw, why[0] if why else '')


def _q(ni, ibt=None, oi=None, end='2024-10-01', freq='QS'):
    """A NEWEST-FIRST quarterly frame; `ni` is given OLDEST-first (one value per quarter)."""
    n = len(ni)
    d = pd.date_range(end=end, periods=n, freq=freq)
    f = pd.DataFrame({'source': 'X', 'date': d, 'netIncome': np.asarray(ni, float)})
    f['incomeBeforeTax'] = np.asarray(ibt if ibt is not None else ni, float)
    f['operatingIncome'] = np.asarray(oi if oi is not None else ni, float)
    return f.iloc[::-1].reset_index(drop=True)


def _annual_ni(years_oldest_first):
    """Quarterly rows whose four quarters sum to each given annual figure."""
    return [y / 4.0 for y in years_oldest_first for _ in range(4)]


# --------------------------------------------------------------------------- #
#  A.  definitions                                                            #
# --------------------------------------------------------------------------- #
def test_A_is_ttm_minus_the_median_prior_year_over_mean_absolute_prior():
    prior = [100, 120, 80, 110]                 # oldest first; then the TTM year
    f = _q(_annual_ni(prior + [300]))
    want = (300 - np.median(prior)) / np.mean(np.abs(prior))
    assert sm.earnings_vs_history(f) == pytest.approx(want, abs=1e-12)


def test_A_handles_LOSS_years_in_the_history_without_cancelling():
    """A loss year enters the median and the mean ABSOLUTE value -- a swinging history cannot
    cancel the denominator to zero the way a signed mean would."""
    prior = [100, -100, 100, -100]
    f = _q(_annual_ni(prior + [50]))
    assert sm.earnings_vs_history(f) == pytest.approx((50 - 0.0) / 100.0, abs=1e-12)
    #  a TTM LOSS reads as cold (negative) -- the ruler then charges nothing for it
    f2 = _q(_annual_ni([100, 110, 90, 100] + [-40]))
    assert sm.earnings_vs_history(f2) < 0


def test_A_uses_at_most_TEN_prior_years():
    old = [1000.0] * 5                           # would move the median if counted
    recent = [100.0] * 10
    f = _q(_annual_ni(old + recent + [200]))
    assert sm.earnings_vs_history(f) == pytest.approx((200 - 100) / 100.0, abs=1e-12)


def test_short_history_is_FILLED_at_the_declared_p90_with_a_reason_and_a_count():
    npol.reset_counts('general')
    why = []
    f = _q(_annual_ni([100, 100] + [300]))       # only 2 prior years
    assert _evh_scored(f, why) == FILL
    assert why == [sm.EVH_REASON_SHORT_HISTORY]
    c = npol.counts_frame()
    assert ((c['column'] == 'earningsVsHistory')
            & (c['rule'] == npol.RULE_SHORT_HISTORY_FILL)).any()
    #  a frame with too few rows for even one valid year is short history as well
    why = []
    assert _evh_scored(_q([10.0, 10.0]), why) == FILL
    assert why == [sm.EVH_REASON_SHORT_HISTORY]
    assert FILL == pytest.approx(2.341)


def test_a_long_history_broken_by_a_GAP_is_COMPUTED_from_both_sides():
    """2026-12-16 (later): five clean years, a two-year filing gap, two more years, then the
    TTM year.  The reference stopped at the gap (-> short-history fill); now every valid prior
    block counts, so the name is computed on its 7 valid prior years."""
    f_old = _q(_annual_ni([100] * 5), end='2018-10-01')
    f_new = _q(_annual_ni([100, 100] + [300]), end='2024-10-01')
    f = pd.concat([f_new, f_old], ignore_index=True)
    why = []
    val = sm.earnings_vs_history(f, reason=why)
    assert why == [] and val == pytest.approx((300 - 100) / 100.0, abs=1e-12)
    #  but fewer than 3 valid prior blocks IN TOTAL is still short history
    f2 = pd.concat([_q(_annual_ni([100] + [300]), end='2024-10-01'),
                    _q(_annual_ni([100]), end='2018-10-01')], ignore_index=True)
    why = []
    assert _evh_scored(f2, why) == FILL and why == [sm.EVH_REASON_SHORT_HISTORY]


def test_a_DATA_GAP_costs_the_TYPICAL_charge_never_a_bonus():
    """A missing A for any reason other than short history is filled at the typical charge
    (median value among charged names, 1.1537): not 0 (the best score on a one-sided ruler) and
    not the short-history p90."""
    npol.reset_counts('general')
    #  a vendor gap in ONE of four prior years costs that year only: computed on the other three
    ni = _annual_ni([100, 100, 100, 130] + [200])
    ni[5] = np.nan
    why = []
    assert _evh_scored(_q(ni), why) == pytest.approx(
        (200 - 100) / np.mean([100, 100, 130]), abs=1e-12)
    assert why == []
    #  ...but with only three prior years, one gap leaves too few usable years -> typical fill
    ni = _annual_ni([100, 100, 100] + [200])
    ni[1] = np.nan
    why = []
    assert _evh_scored(_q(ni), why) == GAP_FILL
    assert why == [sm.EVH_REASON_VENDOR_GAP]
    #  and a gap in the TRAILING year is a typical fill whatever the history
    ni = _annual_ni([100, 100, 100, 100] + [200])
    ni[-1] = np.nan
    why = []
    assert _evh_scored(_q(ni), why) == GAP_FILL
    #  a zero denominator
    why = []
    assert _evh_scored(_q(_annual_ni([0, 0, 0, 0] + [50])), why) == GAP_FILL
    assert why == [sm.EVH_REASON_FLOOR]
    #  enough history, but the newest year is not a valid block (a recent filing gap)
    f = pd.concat([_q([25.0], end='2024-10-01'),
                   _q(_annual_ni([100] * 5), end='2023-01-01')], ignore_index=True)
    f.loc[0, 'date'] = pd.Timestamp('2024-10-01')
    why = []
    assert _evh_scored(f, why) == GAP_FILL
    assert why == [sm.EVH_REASON_NO_TTM_BLOCK]
    #  no rows
    why = []
    assert _evh_scored(_q([])[:0], why) == GAP_FILL
    c = npol.counts_frame()
    assert ((c['column'] == 'earningsVsHistory')
            & (c['rule'] == npol.RULE_MISSING_TYPICAL_FILL)).any()
    x0, s_ = pbr.FIXED_ONE_SIDED_RULER['earningsVsHistory']
    assert 0 < (GAP_FILL - x0) / s_ < (FILL - x0) / s_
    assert GAP_FILL == pytest.approx(1.1537)


def test_HALF_YEAR_rows_that_split_an_annual_total_give_the_annual_answer():
    """Pre-2015 semi-annual rows are often the annual figure split in two, so any HALF-level
    variation is fake.  One-year sums are immune: the two halves sum back to the year."""
    years = [100, 120, 80, 110, 300]
    q = _q(_annual_ni(years))
    h = _q([y / 2.0 for y in years for _ in range(2)], freq='2QS')
    assert sm.earnings_vs_history(h) == pytest.approx(sm.earnings_vs_history(q), abs=1e-12)


def test_KNOWN_LIMITATION_a_half_year_to_quarterly_SWITCH_breaks_one_block():
    """PINNED, NOT ENDORSED (reported 2026-12-16).  The definition credits each row with
    `date - previous date`, and `date` is the period START, so that is the PREVIOUS row's
    length.  At a half-year -> quarterly switch the first quarterly row is credited ~184 days,
    its block overshoots 410 and is invalid, and that year is LOST (since the gap fix the years
    before it still count).  Here: two quarterly years after three half-year years -> the 2023
    block (110) is invalid and A is computed on the four half-year years 2022..2019 -- the
    switch year is the only one lost.  Measured on the 5,142
    diagnostic name-anchors (pre gap-fix) a
    forward-span variant reclassifies ~4% of rows IN BOTH DIRECTIONS (the newest row then has
    to take the median spacing), and `periodEndDate - date` reads ~90 days even on
    semi-annual rows, so neither is a clean fix; the validated definition is kept."""
    mixed = pd.concat([_q(_annual_ni([110, 300])),
                       _q([y / 2.0 for y in [90, 100, 120, 80] for _ in range(2)],
                          end='2022-07-01', freq='2QS')], ignore_index=True)
    bl = sm.annual_blocks(mixed)
    assert bl[0]['ok'] and not bl[1]['ok']
    why = []
    assert _evh_scored(mixed, why) == pytest.approx(
        (300 - np.median([80, 120, 100, 90])) / np.mean([80, 120, 100, 90]), abs=1e-12)
    assert why == []


def test_a_RESTATED_period_reads_the_LAST_INGESTED_row():
    f = _q(_annual_ni([100, 100, 100, 100] + [200]))
    dup = f.iloc[[0]].copy()
    dup['netIncome'] = 1000.0                    # ingested LATER, same date
    g = pd.concat([f, dup], ignore_index=True)
    #  newest-first, ties in ingestion order -- the scorer's boundary sort is stable
    g = g.sort_values('date', ascending=False, kind='stable')
    want = (150 + 1000 - 100) / 100.0
    assert sm.earnings_vs_history(g) == pytest.approx(want, abs=1e-12)


def test_C_is_the_non_operating_share_of_TTM_pretax_income():
    ni = [10.0] * 8
    f = _q(ni, ibt=[10.0] * 4 + [30.0] * 4, oi=[10.0] * 4 + [20.0] * 4)
    assert sm.non_operating_share(f) == pytest.approx((120 - 80) / 120.0, abs=1e-12)
    #  a pre-tax LOSS uses |IBT|: a loss made worse below the line reads negative
    f2 = _q(ni, ibt=[-30.0] * 8, oi=[-10.0] * 8)
    assert sm.non_operating_share(f2) == pytest.approx((-120 + 40) / 120.0, abs=1e-12)
    #  unmeasurable -> the TYPICAL CHARGE, never NaN (review F4-1: NaN scored 0, the best)
    assert _nonop_scored(_q(ni, ibt=[0.0] * 8)) == NONOP_GAP_FILL
    assert _nonop_scored(_q([1.0, 1.0])) == NONOP_GAP_FILL    # no valid TTM block


def test_an_unmeasurable_C_costs_the_TYPICAL_charge_never_the_best_score():
    """Review F4-1.  NaN went through the one-sided ruler as 0 -- the BEST score -- so a
    missing share escaped the charge.  It is now filled at the typical charge -- the median of
    the CHARGED names -- like earningsVsHistory's data gap.  Since review F4 (2026-12-20) the
    ruler is anchored at 0, so the charged names are those above 0 and the fill is 0.0980 (it
    was 0.0131, the median above the old median anchor -0.0925)."""
    npol.reset_counts('general')
    ni = [10.0] * 8
    assert _nonop_scored(_q(ni, ibt=[np.nan] * 8)) == NONOP_GAP_FILL   # missing leg
    assert _nonop_scored(_q([])[:0]) == NONOP_GAP_FILL                 # no rows
    assert NONOP_GAP_FILL == pytest.approx(0.0980)
    c = npol.counts_frame()
    assert ((c['column'] == 'nonOperatingShare')
            & (c['rule'] == npol.RULE_MISSING_TYPICAL_FILL)).any()
    x0, s_ = pbr.FIXED_ONE_SIDED_RULER['nonOperatingShare']
    z = pbr.fixed_one_sided_ruler(pd.Series([NONOP_GAP_FILL]), x0, s_).iloc[0]
    assert z > 0.0                       # charged -- no longer the best score
    assert (NONOP_GAP_FILL - x0) / s_ == pytest.approx(0.328, abs=0.001)


def test_C_is_charged_only_ABOVE_ZERO_so_net_cash_is_not_charged_more_than_leverage():
    """Review F4 (2026-12-20).  With x0 at the universe median (-0.0925) a name with NO
    non-operating result paid 0.0108, a net-cash name earning interest paid more, and a name
    whose interest bill was 9%+ of pre-tax income paid nothing.  Anchored at 0: zero and every
    negative share (net interest expense) cost nothing, any positive share costs something,
    the slope s is unchanged, and the bound is still |w| * k."""
    x0, s_ = pbr.FIXED_ONE_SIDED_RULER['nonOperatingShare']
    assert x0 == 0.0 and s_ == pytest.approx(0.2984)
    z = pbr.fixed_one_sided_ruler(pd.Series([-0.46, -0.094, -0.01, 0.0, 0.004, 0.05, 0.27, 50.0]),
                                  x0, s_).to_numpy(float)
    assert (z[:4] == 0.0).all()                       # leverage and zero: no charge
    assert (z[4:] > 0.0).all() and (np.diff(z[4:]) > 0).all()
    assert z[-1] < pbr.SQUASH_K                       # bounded: charge < |w| * k = 0.105
    w = abs(sw.DEPLOYED['nonOperatingShare'])
    assert w * pbr.SQUASH_K == pytest.approx(0.105)


def test_the_C_fill_is_INERT_at_weight_0_AggScore_bit_identical():
    """The reviewer's weight-0 neutrality check, as a test: score one pool with the missing
    C values as NaN (before F4-1) and as the typical fill (after), under the BLOCK-MODEL set
    (`pre_unusual_earnings`, deployed until 2026-12-20, C at weight 0 -- read by NAME so the
    strict check keeps its meaning after the switch).  Every other normalised column, the
    weighted AggScore and the fill report are identical to the last bit; only C's own (weight-0)
    normalised column moves.  The DEPLOYED-set counterpart, where the fill now COSTS, is
    `test_the_C_fill_COSTS_exactly_its_typical_charge_under_the_deployed_set` below."""
    rng = np.random.default_rng(21)
    n = 60
    base = _pool(n, rng)
    base.loc[0:5, 'RoA'] = np.nan              # ordinary NaNs elsewhere (disjoint, so no row
    base.loc[6:11, 'earnYield'] = np.nan       # is all-NaN and dropped)
    miss = rng.choice(n, 8, replace=False)
    before, after = base.copy(), base.copy()
    before.loc[miss, 'nonOperatingShare'] = np.nan
    after.loc[miss, 'nonOperatingShare'] = NONOP_GAP_FILL
    _pre = sw.WEIGHT_SETS[sw.WEIGHT_SET_PRE_UE]
    w = {k: _pre.get(k, 0.0) for k in ('RoA', 'earnYield', 'earningsVsHistory',
                                       'nonOperatingShare')}
    assert w['nonOperatingShare'] == 0.0 and w['RoA'] != 0.0

    def score(raw):
        norm, dropped = pbr.normalizeAndDropNA(raw.copy())
        wt = norm[['source']].copy()
        for k, v in w.items():
            wt[k] = norm[k] * v
        agg = pbr.getAggScore(wt.copy())
        _c, name = pbr.missing_data_fill_report(raw, norm, w, csv=False, verbose=False)
        return norm, dropped, agg, name

    nb, db, ab, fb = score(before)
    na, da, aa, fa = score(after)
    assert db == da
    for k in ('RoA', 'earnYield', 'earningsVsHistory'):
        np.testing.assert_array_equal(nb[k].to_numpy(float), na[k].to_numpy(float))
    assert list(ab['source']) == list(aa['source'])
    np.testing.assert_array_equal(ab['AggScore'].to_numpy(float), aa['AggScore'].to_numpy(float))
    pd.testing.assert_frame_equal(fb.reset_index(drop=True), fa.reset_index(drop=True))
    #  not vacuous: C's own normalised value DID move for the missing names (0 -> a charge)
    moved = nb['nonOperatingShare'].to_numpy(float) != na['nonOperatingShare'].to_numpy(float)
    assert moved.sum() == len(miss) and (nb['nonOperatingShare'].to_numpy(float)[moved] == 0).all()


def test_the_C_fill_COSTS_exactly_its_typical_charge_under_the_deployed_set():
    """2026-12-20: C carries -0.035 in the DEPLOYED set, so the typical fill is now a real
    charge.  Same pool as the weight-0 test: every name's AggScore is bit-identical EXCEPT the
    unmeasurable ones, which move by EXACTLY w_C * zeta(0.0980) -- the typical charge, once --
    and no other normalised column moves."""
    rng = np.random.default_rng(21)
    n = 60
    base = _pool(n, rng)
    base.loc[0:5, 'RoA'] = np.nan
    base.loc[6:11, 'earnYield'] = np.nan
    miss = rng.choice(n, 8, replace=False)
    before, after = base.copy(), base.copy()
    before.loc[miss, 'nonOperatingShare'] = np.nan
    after.loc[miss, 'nonOperatingShare'] = NONOP_GAP_FILL
    w = {k: sw.DEPLOYED.get(k, 0.0) for k in ('RoA', 'earnYield', 'earningsVsHistory',
                                              'nonOperatingShare')}
    assert w['nonOperatingShare'] == -0.035 and w['earningsVsHistory'] == -0.05

    def score(raw):
        norm, _d = pbr.normalizeAndDropNA(raw.copy())
        wt = norm[['source']].copy()
        for k, v in w.items():
            wt[k] = norm[k] * v
        return norm, pbr.getAggScore(wt.copy()).set_index('source')['AggScore']

    nb, ab = score(before)
    na, aa = score(after)
    for k in ('RoA', 'earnYield', 'earningsVsHistory'):
        np.testing.assert_array_equal(nb[k].to_numpy(float), na[k].to_numpy(float))
    x0, s_ = pbr.FIXED_ONE_SIDED_RULER['nonOperatingShare']
    zeta = pbr.fixed_one_sided_ruler(pd.Series([NONOP_GAP_FILL]), x0, s_).iloc[0]
    assert zeta > 0.0
    missing = set(base.loc[miss, 'source'])
    delta = (aa - ab.reindex(aa.index))
    for s_name, d in delta.items():
        if s_name in missing:
            assert d == pytest.approx(-0.035 * zeta, abs=1e-15), s_name
        else:
            assert d == 0.0, s_name


def test_both_are_REGISTERED_outside_the_row_coverage_seam():
    for k in ('earningsVsHistory', 'nonOperatingShare'):
        assert sm.STAGE2_METRIC_SPEC[k][0] == sm.WINDOW_ANNUAL_BLOCKS
        assert k not in sm.windowed_metric_keys()
        assert sm.window_quarters(k, 16) is None
        assert sm.flow_factor(k, 2) == 1.0


# --------------------------------------------------------------------------- #
#  B.  the fixed one-sided ruler                                              #
# --------------------------------------------------------------------------- #
def test_the_ruler_gives_NO_BONUS_at_or_below_x0_and_rises_above_it():
    x0, s = sm.EVH_RULER_X0, sm.EVH_RULER_S
    x = pd.Series([-50.0, -1.0, 0.0, x0, x0 + 0.5, x0 + 1.0, x0 + 2.0, 1e6, np.nan, np.inf])
    z = pbr.fixed_one_sided_ruler(x, x0, s)
    assert (z.iloc[:4] == 0.0).all()
    assert z.iloc[4] < z.iloc[5] < z.iloc[6] < z.iloc[7] < pbr.SQUASH_K
    assert z.iloc[5] == pytest.approx(pbr.squash(pd.Series([1.0 / s])).iloc[0])
    assert z.iloc[8] == 0.0 and z.iloc[9] == 0.0
    assert (z >= 0).all()


def test_the_short_history_fill_lands_near_squash_input_two():
    x0, s = FIXED = pbr.FIXED_ONE_SIDED_RULER['earningsVsHistory']
    assert (FILL - x0) / s == pytest.approx(1.90, abs=0.01)


def _pool(n, rng, a=None, c=None):
    df = pd.DataFrame({'source': ['S%03d' % i for i in range(n)],
                       'RoA': rng.normal(size=n), 'earnYield': rng.normal(size=n)})
    df['earningsVsHistory'] = a if a is not None else rng.normal(1.0, 1.5, n)
    df['nonOperatingShare'] = c if c is not None else rng.normal(0.0, 0.4, n)
    return df


def test_normalizeAndDropNA_scores_them_on_the_FIXED_ruler_not_the_pool():
    """Pool-independent: the same raw value gets the same score in a hot pool and a cold one.
    That is the whole point -- the pool ruler would centre on a hot top-100 and pay the cold."""
    rng = np.random.default_rng(3)
    probe = _pool(5, rng, a=np.array([-2.0, 0.0, 0.4616, 1.5, 4.0]))
    want = pbr.fixed_one_sided_ruler(probe['earningsVsHistory'],
                                     *pbr.FIXED_ONE_SIDED_RULER['earningsVsHistory']).to_numpy()
    outs = {}
    for label, centre in (('hot', 3.0), ('cold', -1.0)):
        rest = _pool(60, rng, a=rng.normal(centre, 1.0, 60))
        out, _ = pbr.normalizeAndDropNA(pd.concat([probe, rest], ignore_index=True))
        outs[label] = out
        np.testing.assert_allclose(out['earningsVsHistory'].iloc[:5].to_numpy(), want,
                                   rtol=0, atol=1e-15)
        assert (out['earningsVsHistory'] >= 0).all()
    #  a COLD pool's names are not paid for being below the pool centre
    assert outs['cold']['earningsVsHistory'].iloc[5:].min() == 0.0


def test_the_rank_path_leaves_them_on_the_fixed_ruler_too():
    rng = np.random.default_rng(5)
    raw = _pool(40, rng)
    out, _ = pbr.normalizeAndDropNA(raw.copy(), method=pbr.NORM_RANK)
    want = pbr.fixed_one_sided_ruler(raw['nonOperatingShare'],
                                     *pbr.FIXED_ONE_SIDED_RULER['nonOperatingShare'])
    np.testing.assert_allclose(out['nonOperatingShare'].to_numpy(), want.to_numpy(), atol=1e-15)


def test_a_filled_column_does_NOT_rescue_an_otherwise_empty_row():
    """Pre-change, a row with every metric NaN was dropped.  A short-history earningsVsHistory
    is never NaN, so letting it vote would keep that row -- a silent pool change."""
    rng = np.random.default_rng(7)
    raw = _pool(10, rng)
    raw.loc[0, ['RoA', 'earnYield', 'nonOperatingShare']] = np.nan
    raw.loc[0, 'earningsVsHistory'] = FILL
    out, dropped = pbr.normalizeAndDropNA(raw.copy())
    assert dropped == ['S000'] and 'S000' not in set(out['source'])


def test_the_ties_audit_does_NOT_fire_on_the_one_sided_collapse(capsys):
    rng = np.random.default_rng(9)
    raw = _pool(30, rng, a=np.r_[np.full(15, -1.0) + rng.normal(0, .1, 15),
                                 rng.normal(2, 1, 15)])
    pbr.normalizeAndDropNA(raw.copy())
    assert 'COLLAPSED DISTINCTIONS' not in capsys.readouterr().out


# --------------------------------------------------------------------------- #
#  C.  live == backtest                                                       #
# --------------------------------------------------------------------------- #
_FIXTURE_COLS = ['returnOnAssets', 'earningsYield', 'grahamNumber', 'pbRatio', 'revenue',
                 'incomeQuality', 'returnOnEquity', 'returnOnCapitalEmployed', 'currentRatio',
                 'grossProfitMargin', 'freeCashFlow', 'weightedAverageShsOut', 'marketCap',
                 'netIncome', 'operatingIncome', 'incomeBeforeTax', 'interestExpense',
                 'bookValuePerShare', 'totalAssets', 'totalLiabilities', 'totalCurrentAssets',
                 'totalCurrentLiabilities', 'totalStockholdersEquity',
                 'tangibleBookValuePerShare', 'price', 'longTermDebt',
                 'netCashProvidedByOperatingActivities', 'grossProfit']


def _full_cdx(rng):
    parts = []
    for src, n, ni in (('AAA', 48, 10.0), ('BBB', 8, 10.0), ('CCC', 30, 40.0), ('DDD', 44, 5.0)):
        d = pd.date_range(end='2024-10-01', periods=n, freq='QS')[::-1]
        f = pd.DataFrame({'source': src, 'date': d})
        for c in _FIXTURE_COLS:
            f[c] = rng.uniform(1, 2, n) * 100
        f['netIncome'] = ni * rng.uniform(.5, 1.5, n)
        f.loc[:3, 'netIncome'] *= 3.0                 # a hot trailing year
        f['period'] = 'Q1'
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def test_the_LIVE_loop_and_the_BACKTEST_loop_give_the_same_values_and_scores():
    import createDicts as cdic
    import reporting_period as rp
    import stage2_pit as s2
    rng = np.random.default_rng(11)
    cdx = _full_cdx(rng)
    bst = pd.DataFrame({'source': ['AAA', 'BBB', 'CCC', 'DDD'], 'score': [4., 3., 2., 1.]})
    off = s2._stage2_metric_loop_offline(bst, s2._sort_newest_first(cdx).reset_index(drop=True),
                                         nq=16)
    pbm, pnew = cdic.getPostDict()
    live = pd.DataFrame({'source': bst['source']})
    for k in list(pbm) + list(pnew):
        live[k] = np.nan
    cs = pbr._sort_cdx_newest_first(cdx)
    cs['mcapQuants'] = 0.0
    fm = rp.frequency_by_source(cs)
    reasons = {}
    for i, t in enumerate(bst['source']):
        pbr._compute_ticker_metrics(t, cs[cs['source'] == t], pd.DataFrame(), bst, 16, i + 1,
                                    pbm, pnew, live, rpy=rp.rows_per_year(fm, t),
                                    nan_reasons=reasons)
    cols = ['earningsVsHistory', 'nonOperatingShare']
    np.testing.assert_allclose(off[cols].astype(float).to_numpy(),
                               live[cols].astype(float).to_numpy(), rtol=0, atol=0)
    assert float(live.loc[live['source'] == 'BBB', 'earningsVsHistory'].iloc[0]) == FILL
    assert reasons[('BBB', 'earningsVsHistory')] == sm.EVH_REASON_SHORT_HISTORY
    assert reasons[('AAA', 'earningsVsHistory')] == sm.EVH_REASON_COMPUTED
    #  the scoring step is the ONE shared normaliser, so the contributions agree as well
    zo, _ = pbr.normalizeAndDropNA(off[['source'] + cols].copy())
    zl, _ = pbr.normalizeAndDropNA(live[['source'] + cols].copy())
    np.testing.assert_allclose(zo[cols].to_numpy(float), zl[cols].to_numpy(float), atol=0)


def test_a_RAISING_unweighted_metric_costs_one_name_NaN_not_the_live_Stage_2(monkeypatch, capsys):
    """Insurance for the unattended run: either metric raising gives that name NaN plus one
    loud line; every other metric of the name, and every other name, is still computed."""
    import createDicts as cdic
    import reporting_period as rp
    rng = np.random.default_rng(17)
    cdx = _full_cdx(rng)
    bst = pd.DataFrame({'source': ['AAA', 'BBB'], 'score': [2., 1.]})
    pbm, pnew = cdic.getPostDict()
    live = pd.DataFrame({'source': bst['source']})
    for k in list(pbm) + list(pnew):
        live[k] = np.nan
    cs = pbr._sort_cdx_newest_first(cdx)
    cs['mcapQuants'] = 0.0
    fm = rp.frequency_by_source(cs)

    def boom(*a, **k):
        raise ZeroDivisionError('synthetic')
    real_evh = sm.earnings_vs_history
    monkeypatch.setattr(sm, 'non_operating_share', boom)
    monkeypatch.setattr(sm, 'earnings_vs_history',
                        lambda t, reason=None: boom() if t['source'].iloc[0] == 'AAA'
                        else real_evh(t, reason=reason))
    reasons = {}
    for i, t in enumerate(bst['source']):
        pbr._compute_ticker_metrics(t, cs[cs['source'] == t], pd.DataFrame(), bst, 16, i + 1,
                                    pbm, pnew, live, rpy=rp.rows_per_year(fm, t),
                                    nan_reasons=reasons)
    out = capsys.readouterr().out
    assert live['nonOperatingShare'].isna().all()
    assert np.isnan(float(live.loc[live['source'] == 'AAA', 'earningsVsHistory'].iloc[0]))
    assert float(live.loc[live['source'] == 'BBB', 'earningsVsHistory'].iloc[0]) == FILL
    assert live.loc[live['source'] == 'AAA', 'RoA'].notna().all()          # the rest computed
    assert out.count('!!! [stage2] nonOperatingShare RAISED') == 2
    assert out.count('!!! [stage2] earningsVsHistory RAISED for AAA') == 1
    assert reasons[('AAA', 'earningsVsHistory')].startswith('exception')


def test_both_scorers_and_both_loops_go_through_the_shared_code():
    import inspect
    import stage2_pit as s2
    live_loop = inspect.getsource(pbr._compute_ticker_metrics)
    off_loop = inspect.getsource(s2._stage2_metric_loop_offline)
    for src in (live_loop, off_loop):
        assert 'sm.ue_metric_for_scoring(' in src          # ONE helper, both loops
    assert 'normalizeAndDropNA(' in inspect.getsource(s2.reproduce_pit_top)
    assert 'normalizeAndDropNA(' in inspect.getsource(pbr.postBoScoreRanking)
    assert '_apply_fixed_rulers(' in inspect.getsource(pbr.normalizeAndDropNA)


def test_the_fill_is_SHOWN_as_imputed_but_NOT_charged_again_by_the_ladder():
    """Delta review D-2.  The published raw cell is BLANK; the fill report sees that blank, so
    `imputed_weight_share` (what the deck shows) counts it -- under the candidate set a name
    with A filled must not read 0% imputed.  The ladder charges `charged_weight_share`, which
    leaves out cells the scorer already priced (reason recorded) -- no double charge.  A NaN
    with NO recorded fill reason (an exception) is still charged, as before."""
    raw = pd.DataFrame({'source': ['A', 'B', 'C', 'D'], 'RoA': [1.0, 2.0, 3.0, 4.0],
                        'earningsVsHistory': [np.nan, np.nan, np.nan, 0.3],
                        'nonOperatingShare': [0.0, 0.1, 0.2, np.nan]})
    reasons = {('A', 'earningsVsHistory'): sm.EVH_REASON_SHORT_HISTORY,
               ('B', 'earningsVsHistory'): sm.EVH_REASON_VENDOR_GAP,
               ('C', 'earningsVsHistory'): 'exception: ZeroDivisionError',
               ('D', 'nonOperatingShare'): sm.NONOP_REASON_ZERO_PRETAX}
    norm, _ = pbr.normalizeAndDropNA(pbr.ue_scoring_frame(
        raw.copy(), _reasons_frame(raw, reasons)))
    w = {'RoA': 0.5, 'earningsVsHistory': -0.10, 'nonOperatingShare': -0.035}
    _col, name = pbr.missing_data_fill_report(raw, norm, w, csv=False, verbose=False,
                                              nan_reasons=reasons)
    by = name.set_index('source')
    tot = 0.5 + 0.10 + 0.035
    assert by.loc['A', 'imputed_weight_share'] == round(0.10 / tot, 4)     # SHOWN
    assert by.loc['A', 'charged_weight_share'] == 0.0                       # not re-charged
    assert by.loc['B', 'charged_weight_share'] == 0.0
    assert by.loc['D', 'imputed_weight_share'] == round(0.035 / tot, 4)
    assert by.loc['D', 'charged_weight_share'] == 0.0
    assert by.loc['C', 'charged_weight_share'] == round(0.10 / tot, 4)     # no fill reason
    #  the column CALIBRATION (z=0 fill) does not describe the fixed-ruler columns
    assert set(_col['column']) == {'RoA'}


def _reasons_frame(raw, reasons):
    rs = pd.DataFrame({'source': raw['source'].values})
    for c in sm.UE_SCORING_FILL_COLUMNS:
        rs[c + '_reason'] = [reasons.get((x, c), '') for x in raw['source']]
    return rs


def test_the_PUBLISHED_raw_cell_is_BLANK_with_its_reason_and_the_SCORE_is_unchanged():
    """Delta review D-2, end to end on the live loop: the scoring frame carries the fill (so
    every score is what it was), the published raw snapshot is blank where the value could not
    be measured, the reason frame says why, and `ue_scoring_frame` recovers the scoring view
    from the published pair exactly."""
    import createDicts as cdic
    import reporting_period as rp
    import stage2_pit as s2
    rng = np.random.default_rng(11)
    cdx = _full_cdx(rng)
    bst = pd.DataFrame({'source': ['AAA', 'BBB', 'CCC', 'DDD'], 'score': [4., 3., 2., 1.]})
    pbm, pnew = cdic.getPostDict()
    live = pd.DataFrame({'source': bst['source']})
    for k in list(pbm) + list(pnew):
        live[k] = np.nan
    cs = pbr._sort_cdx_newest_first(cdx)
    cs['mcapQuants'] = 0.0
    fm = rp.frequency_by_source(cs)
    reasons = {}
    for i, t in enumerate(bst['source']):
        pbr._compute_ticker_metrics(t, cs[cs['source'] == t], pd.DataFrame(), bst, 16, i + 1,
                                    pbm, pnew, live, rpy=rp.rows_per_year(fm, t),
                                    nan_reasons=reasons)
    cols = list(sm.UE_SCORING_FILL_COLUMNS)
    assert float(live.loc[live['source'] == 'BBB', 'earningsVsHistory'].iloc[0]) == FILL
    raw, rs = pbr.ue_publish_raw(live.copy(), reasons)
    assert np.isnan(float(raw.loc[raw['source'] == 'BBB', 'earningsVsHistory'].iloc[0]))
    assert rs.set_index('source').loc['BBB', 'earningsVsHistory_reason'] == \
        sm.EVH_REASON_SHORT_HISTORY
    assert rs.set_index('source').loc['AAA', 'earningsVsHistory_reason'] == ''
    #  measured cells untouched; every other column untouched
    other = [c for c in live.columns if c not in cols]
    pd.testing.assert_frame_equal(raw[other], live[other])
    np.testing.assert_array_equal(
        raw.loc[raw['source'] == 'AAA', cols].to_numpy(float),
        live.loc[live['source'] == 'AAA', cols].to_numpy(float))
    #  the published pair re-scores to the scoring frame exactly
    back = pbr.ue_scoring_frame(raw, rs)
    np.testing.assert_array_equal(back[cols].to_numpy(float), live[cols].to_numpy(float))
    #  the offline loop threads the SAME reasons (lockstep)
    off_reasons = {}
    s2._stage2_metric_loop_offline(bst, s2._sort_newest_first(cdx).reset_index(drop=True),
                                   nq=16, reasons=off_reasons)
    for t in bst['source']:
        for c in cols:
            assert (off_reasons[(t, c)] or '') == (reasons[(t, c)] or ''), (t, c)


def test_the_DECK_shows_measured_values_only_with_the_reason():
    """Delta review D-2: reviewReference's raw pool (deck markers AND the peer percentile
    distribution) carries the MEASURED value -- NaN when unmeasurable -- and the reason."""
    import reviewReference as rr
    rng = np.random.default_rng(11)
    cdx = _full_cdx(rng)
    pool = rr._pool_raw_fast(['AAA', 'BBB'], cdx).set_index('source')
    assert np.isnan(pool.loc['BBB', 'earningsVsHistory'])
    assert pool.loc['BBB', 'earningsVsHistory_reason'] == sm.EVH_REASON_SHORT_HISTORY
    assert np.isfinite(pool.loc['AAA', 'earningsVsHistory'])
    assert pool.loc['AAA', 'earningsVsHistory_reason'] == ''
    #  the peer distribution the deck builds percentiles from excludes it
    dist = rr._finite_series(pool['earningsVsHistory']).dropna()
    assert FILL not in set(dist.values) and len(dist) == 1


def _art1(rr, pool, top_raw_pool):
    top = pd.DataFrame({'source': ['AAA', 'BBB'], 'AggScore': [1.0, 0.5]})
    labels = pd.Series({'AAA': 'general', 'BBB': 'general'})
    art1, _ = rr.build({'general': pool}, top, labels, top_raw_pool=top_raw_pool)
    return art1.set_index('source')


def test_RawMetricsTop100_carries_the_reason_beside_the_blank_cell():
    """Round-2 check R2-1: raw_top_table kept only the playbook columns, so ARTIFACT 1 showed
    an unmeasurable cell blank with NO reason.  Through `build()` -- the live path
    (`emit_live` attaches the run's reasons) -- the reason sits right after its column."""
    import reviewReference as rr
    rng = np.random.default_rng(11)
    cdx = _full_cdx(rng)
    pool = rr._pool_raw_fast(['AAA', 'BBB'], cdx)
    live_raw = pool.drop(columns=[c + '_reason' for c in sm.UE_SCORING_FILL_COLUMNS])
    rs = pool[['source'] + [c + '_reason' for c in sm.UE_SCORING_FILL_COLUMNS]]
    raw, how = rr.attach_ue_reasons(live_raw, rs)
    assert how == 'recorded'
    a = _art1(rr, pool, raw)
    cols = list(a.columns)
    for c in sm.UE_SCORING_FILL_COLUMNS:
        assert cols.index(c + '_reason') == cols.index(c) + 1, c
    assert np.isnan(a.loc['BBB', 'earningsVsHistory'])
    assert a.loc['BBB', 'earningsVsHistory_reason'] == sm.EVH_REASON_SHORT_HISTORY
    assert a.loc['AAA', 'earningsVsHistory_reason'] == ''
    #  no raw pool handed in -> the distribution pool (which carries reasons) supplies them
    b = _art1(rr, pool, None)
    assert b.loc['BBB', 'earningsVsHistory_reason'] == sm.EVH_REASON_SHORT_HISTORY


def test_a_REPLAY_from_a_pickle_without_reasons_derives_them_or_says_not_recorded():
    """Round-2 check R2-1, saved-pickle path: an older pickle's raw snapshot held the scoring
    FILL in the unmeasurable cell and saved no reasons.  `emit_from_saved` derives them from
    the pickle's own cdx (blanking the fill); with no way to derive, a blank cell says the
    reason was not recorded -- never blank-with-nothing."""
    import inspect
    import reviewReference as rr
    rng = np.random.default_rng(11)
    cdx = _full_cdx(rng)
    pool = rr._pool_raw_fast(['AAA', 'BBB'], cdx)
    old = pool.drop(columns=[c + '_reason' for c in sm.UE_SCORING_FILL_COLUMNS])
    old.loc[old['source'] == 'BBB', 'earningsVsHistory'] = FILL      # pre-D-2 snapshot
    raw, how = rr.attach_ue_reasons(old, None, cdx)
    assert how == 'derived'
    a = _art1(rr, pool, raw)
    assert np.isnan(a.loc['BBB', 'earningsVsHistory'])
    assert a.loc['BBB', 'earningsVsHistory_reason'] == (sm.EVH_REASON_SHORT_HISTORY
                                                       + rr.UE_REASON_DERIVED_SUFFIX)
    assert a.loc['AAA', 'earningsVsHistory_reason'] == ''
    assert a.loc['AAA', 'earningsVsHistory'] == pool.set_index('source').loc[
        'AAA', 'earningsVsHistory']
    #  nothing to derive from: a blank cell still says why it has no reason
    blank_old = old.copy()
    blank_old.loc[blank_old['source'] == 'BBB', 'earningsVsHistory'] = np.nan
    c = _art1(rr, pool.drop(columns=['earningsVsHistory_reason']),
              rr.attach_ue_reasons(blank_old, None, None)[0])
    assert c.loc['BBB', 'earningsVsHistory_reason'] == rr.UE_REASON_NOT_RECORDED
    assert c.loc['AAA', 'earningsVsHistory_reason'] == ''
    #  and the saved-pickle emitter is wired to it
    src = inspect.getsource(rr.emit_from_saved)
    assert "attach_ue_reasons(dmdic['postScoreMetric_raw']" in src
    assert "dmdic.get('postScoreMetric_reasons')" in src


def test_the_shared_helper_REFUSES_a_column_it_has_no_function_for(monkeypatch):
    """Round-2 check: the dispatch sent every non-EVH column to non_operating_share, so a third
    column added to UE_SCORING_FILL_COLUMNS would have computed nonOperatingShare under its own
    name and every guard would pass.  It now raises."""
    monkeypatch.setattr(sm, 'UE_SCORING_FILL_COLUMNS',
                        sm.UE_SCORING_FILL_COLUMNS + ('newUeMetric',))
    with pytest.raises(KeyError, match='newUeMetric'):
        sm.ue_metric_for_scoring('newUeMetric', pd.DataFrame())


def test_D2_is_INERT_at_weight_0_AggScore_ranks_n_missing_and_charges_bit_identical():
    """Delta review D-2, the existing bit-identity style: the same pool scored and charged with
    the published raw as it was BEFORE D-2 (fills in the raw cells) and AFTER (blank + reason),
    under the BLOCK-MODEL set (A and C at weight 0; deployed until 2026-12-20, read by NAME).  The
    deployed-set counterpart is `test_D2_under_the_DEPLOYED_set_a_fill_is_charged_ONCE` below.  The scoring frame is the same object in both, so AggScore and
    ranks are identical; n_missing (imputed cols), the imputed share and the ladder's charges
    and exclusions are identical to the last bit."""
    rng = np.random.default_rng(23)
    n = 50
    scoring = _pool(n, rng)
    scoring.loc[0:5, 'RoA'] = np.nan
    scoring.loc[6:9, 'earnYield'] = np.nan
    short, gap, nonop = [10, 11, 12], [13, 14], [15, 16, 17]
    scoring.loc[short, 'earningsVsHistory'] = FILL
    scoring.loc[gap, 'earningsVsHistory'] = GAP_FILL
    scoring.loc[nonop, 'nonOperatingShare'] = NONOP_GAP_FILL
    reasons = {}
    for i in short:
        reasons[(scoring.loc[i, 'source'], 'earningsVsHistory')] = sm.EVH_REASON_SHORT_HISTORY
    for i in gap:
        reasons[(scoring.loc[i, 'source'], 'earningsVsHistory')] = sm.EVH_REASON_VENDOR_GAP
    for i in nonop:
        reasons[(scoring.loc[i, 'source'], 'nonOperatingShare')] = sm.NONOP_REASON_MISSING_LEG
    before_raw = scoring.copy()                                  # fills in the raw (pre-D-2)
    after_raw, _rs = pbr.ue_publish_raw(scoring.copy(), reasons)  # blank + reason (D-2)
    assert after_raw['earningsVsHistory'].isna().sum() == len(short) + len(gap)
    _pre = sw.WEIGHT_SETS[sw.WEIGHT_SET_PRE_UE]
    w = {k: _pre.get(k, 0.0) for k in ('RoA', 'earnYield', 'earningsVsHistory',
                                       'nonOperatingShare')}
    assert w['earningsVsHistory'] == 0.0 and w['nonOperatingShare'] == 0.0

    norm, dropped = pbr.normalizeAndDropNA(scoring.copy())
    wt = norm[['source']].copy()
    for k, v in w.items():
        wt[k] = norm[k] * v
    agg = pbr.getAggScore(wt.copy())

    out = {}
    for label, raw in (('before', before_raw), ('after', after_raw)):
        col, name = pbr.missing_data_fill_report(raw, norm, w, csv=False, verbose=False,
                                                 nan_reasons=reasons)
        exc, n_ch = pbr.imputation_ladder(name, verbose=False)
        out[label] = (col, name, exc, n_ch)
    cb, nb, eb, chb = out['before']
    ca, na, ea, cha = out['after']
    pd.testing.assert_frame_equal(cb.reset_index(drop=True), ca.reset_index(drop=True))
    for c in ('n_imputed_cols', 'imputed_weight_share', 'imputed_cols',
              'adverse_imputed_weight_share', 'adverse_charge_uplift'):
        assert list(nb[c]) == list(na[c]), c
    assert list(na['charged_weight_share']) == list(na['imputed_weight_share'])
    assert eb == ea and chb == cha
    #  The scoring input is the pre-D-2 frame itself (fills in place), so AggScore/ranks are
    #  those of today; publishing (blank + reason) did not touch it.
    pd.testing.assert_frame_equal(scoring, before_raw)
    assert dropped == [] and len(agg) == n


def test_D2_under_the_DEPLOYED_set_a_fill_is_charged_ONCE():
    """2026-12-20: A (-0.05) and C (-0.035) now score, so the fills are real charges.  The
    property that must hold is ONCE, NOT TWICE: a short-history or data-gap fill is charged at
    SCORING (the fill on the one-sided ruler) and must NOT also be charged by the imputation
    ladder, nor push a name toward its exclusion rung.  An EXCEPTION-NaN (no fill) is the
    opposite case: it scores 0 on the ruler and is charged once, by the ladder.

    Measured on the same pool as the weight-0 test: the published raw (blank + reason) shows
    the fills as imputed (`imputed_weight_share` -- the reader sees them), while the share the
    ladder CHARGES (`charged_weight_share`), its points and its exclusions are bit-identical to
    the pre-D-2 frame where the fills sat in the raw cells and nothing was imputed."""
    rng = np.random.default_rng(23)
    n = 50
    scoring = _pool(n, rng)
    scoring.loc[0:5, 'RoA'] = np.nan
    scoring.loc[6:9, 'earnYield'] = np.nan
    short, gap, nonop, exc = [10, 11, 12], [13, 14], [15, 16, 17], [18]
    scoring.loc[short, 'earningsVsHistory'] = FILL
    scoring.loc[gap, 'earningsVsHistory'] = GAP_FILL
    scoring.loc[nonop, 'nonOperatingShare'] = NONOP_GAP_FILL
    scoring.loc[exc, 'nonOperatingShare'] = np.nan               # an exception: NOT filled
    reasons = {}
    for i in short:
        reasons[(scoring.loc[i, 'source'], 'earningsVsHistory')] = sm.EVH_REASON_SHORT_HISTORY
    for i in gap:
        reasons[(scoring.loc[i, 'source'], 'earningsVsHistory')] = sm.EVH_REASON_VENDOR_GAP
    for i in nonop:
        reasons[(scoring.loc[i, 'source'], 'nonOperatingShare')] = sm.NONOP_REASON_MISSING_LEG
    for i in exc:
        reasons[(scoring.loc[i, 'source'], 'nonOperatingShare')] = 'exception: ValueError'
    before_raw = scoring.copy()
    after_raw, _rs = pbr.ue_publish_raw(scoring.copy(), reasons)
    w = {k: sw.DEPLOYED.get(k, 0.0) for k in ('RoA', 'earnYield', 'earningsVsHistory',
                                              'nonOperatingShare')}
    assert w['earningsVsHistory'] == -0.05 and w['nonOperatingShare'] == -0.035
    tot = sum(abs(v) for v in w.values())

    norm, _dropped = pbr.normalizeAndDropNA(scoring.copy())
    out = {}
    for label, raw in (('before', before_raw), ('after', after_raw)):
        _col, name = pbr.missing_data_fill_report(raw, norm, w, csv=False, verbose=False,
                                                  nan_reasons=reasons)
        book = ap.PenaltyBook()
        exc_set, n_ch = pbr.imputation_ladder(name, penalty_book=book, verbose=False)
        out[label] = (name.set_index('source'), exc_set, n_ch,
                      book.penalty_series(list(name['source'])).to_numpy())
    nb, eb, chb, pb_ = out['before']
    na, ea, cha, pa_ = out['after']
    #  the CHARGE is identical: fills are not charged a second time, and cannot eject a name
    assert list(nb['charged_weight_share']) == list(na['charged_weight_share'])
    assert eb == ea and chb == cha
    np.testing.assert_array_equal(pb_, pa_)
    #  the READER still sees every fill as imputed weight, at the metric's own weight
    for i in short + gap:
        s_name = scoring.loc[i, 'source']
        assert na.loc[s_name, 'imputed_weight_share'] == pytest.approx(
            nb.loc[s_name, 'imputed_weight_share'] + 0.05 / tot, abs=1e-4), s_name
        assert na.loc[s_name, 'charged_weight_share'] == nb.loc[s_name, 'charged_weight_share']
    for i in nonop:
        s_name = scoring.loc[i, 'source']
        assert na.loc[s_name, 'imputed_weight_share'] == pytest.approx(
            nb.loc[s_name, 'imputed_weight_share'] + 0.035 / tot, abs=1e-4), s_name
    #  the EXCEPTION is charged by the ladder -- in both frames, since its raw cell is NaN in both
    s_exc = scoring.loc[exc[0], 'source']
    assert na.loc[s_exc, 'charged_weight_share'] == pytest.approx(0.035 / tot, abs=1e-4)
    #  ...and scores 0 (no charge) on the ruler, so it is charged ONCE there too
    assert norm.loc[norm['source'] == s_exc, 'nonOperatingShare'].iloc[0] == 0.0


# --------------------------------------------------------------------------- #
#  D.  the weight switch                                                      #
# --------------------------------------------------------------------------- #
def test_the_candidate_set_is_the_owners_numbers_and_the_block_model_stays_deployed():
    """2026-12-16 (later): the unusual-earnings set is a named CANDIDATE.  The block-model set
    was DEPLOYED until 2026-12-20 and is still pinned here exactly, by name; the deployed set is
    now `unusual_earnings_slight` (next test)."""
    pre, ue = sw.WEIGHT_SETS[sw.WEIGHT_SET_PRE_UE], sw.WEIGHT_SETS[sw.WEIGHT_SET_UE]
    assert sw.ACTIVE_WEIGHT_SET != sw.WEIGHT_SET_UE        # the 12-16 set is still a candidate
    assert ue['earningsVsHistory'] == -0.10
    assert ue['nonOperatingShare'] == -0.035
    assert ue['CycleHeat'] == 0.0 and ue['EPStoEPSmean'] == 0.0
    moved = {k for k in sw.METRIC_KEYS if pre[k] != ue[k]}
    assert moved == set(sw.UE_REPLACEMENT)
    assert pre['earningsVsHistory'] == 0.0 and pre['nonOperatingShare'] == 0.0
    assert sw.sum_abs(pre) == 1.0
    assert sw.sum_abs(ue) == pytest.approx(1.0 - sw.UE_HELD_UNSPENT, abs=1e-15)
    assert sw.UE_HELD_UNSPENT == pytest.approx(0.141667 - 0.135, abs=1e-6)


def test_the_DEPLOYED_set_is_the_owners_slight_penalty_and_nothing_else_moved():
    """Stefán, 2026-12-20: earningsVsHistory -0.05, nonOperatingShare -0.035, paid for by
    CycleHeat 0.085 -> 0, general vector only.  EPStoEPSmean KEPT.  Every other weight is
    BIT-IDENTICAL to the block-model set, and Sigma|w| is exactly 1."""
    pre, dep = sw.WEIGHT_SETS[sw.WEIGHT_SET_PRE_UE], sw.WEIGHT_SETS[sw.WEIGHT_SET_UE_SLIGHT]
    assert sw.ACTIVE_WEIGHT_SET == sw.WEIGHT_SET_UE_SLIGHT == 'unusual_earnings_slight'
    assert sw.DEPLOYED == dep and sw.deployed_weights() == sw.weight_set(sw.WEIGHT_SET_UE_SLIGHT)
    assert dep['earningsVsHistory'] == -0.05
    assert dep['nonOperatingShare'] == -0.035
    assert dep['CycleHeat'] == 0.0
    assert dep['EPStoEPSmean'] == pre['EPStoEPSmean'] > 0          # KEPT
    moved = {k for k in sw.METRIC_KEYS if pre[k] != dep[k]}
    assert moved == {'CycleHeat', 'earningsVsHistory', 'nonOperatingShare'}
    for k in set(sw.METRIC_KEYS) - moved:
        assert dep[k] == pre[k], k                                  # bit-identical
    assert abs(pre['CycleHeat']) == abs(dep['earningsVsHistory']) + abs(dep['nonOperatingShare'])
    assert sw.sum_abs(dep) == 1.0 and sw.WEIGHT_SET_SUM_ABS[sw.WEIGHT_SET_UE_SLIGHT] == 1.0
    #  getPostDict (what the live scorer reads) carries it
    import createDicts as cdic
    pbm, pnew = cdic.getPostDict()
    W = {**{k: v['w'] for k, v in pbm.items()}, **{k: v['w'] for k, v in pnew.items()}}
    assert W == dep


def test_the_cohort_vectors_are_UNTOUCHED_by_the_replacement():
    for label in sw.COHORT_LABELS:
        assert sw.COHORT_WEIGHTS_RAW[label]['earningsVsHistory'] == 0.0
        assert sw.COHORT_WEIGHTS_RAW[label]['nonOperatingShare'] == 0.0
    assert sw.COHORT_WEIGHTS['Mining']['CycleHeat'] < 0
    #  and CycleHeat is still MINING's largest weight -- the deployed general change (CycleHeat 0)
    #  cannot reach it, because the cohorts derive from GENERAL_BUDGETS via Rule PROP
    _m = sw.COHORT_WEIGHTS_RAW['Mining']
    assert max(_m, key=lambda k: abs(_m[k])) == 'CycleHeat'
    #  the cohorts are a pure function of the block model: re-deriving them gives the same floats
    for label in sw.COHORT_LABELS:
        again = {k: 0.0 for k in sw.METRIC_KEYS}
        again.update(sw._block_vector(sw._cohort_budgets(label), sw._cohort_assignment(label)))
        assert again == sw.COHORT_WEIGHTS_RAW[label], label


def test_a_HOT_name_scores_LOWER_and_a_cold_one_is_not_rewarded():
    """The sign, end to end through the normaliser and the deployed weight."""
    rng = np.random.default_rng(13)
    raw = _pool(30, rng)
    raw.loc[0, 'earningsVsHistory'] = 5.0
    raw.loc[1, 'earningsVsHistory'] = -5.0
    out, _ = pbr.normalizeAndDropNA(raw.copy())
    contrib = out['earningsVsHistory'] * sw.WEIGHT_SETS[sw.WEIGHT_SET_UE]['earningsVsHistory']
    assert contrib.iloc[0] < -0.15
    assert contrib.iloc[1] == 0.0
    assert (contrib <= 0).all()


def test_the_backtest_can_score_either_named_set_and_a_custom_dict():
    import depth_horizon_grid as dhg
    pre = dhg.build_weight_override(sw.WEIGHT_SET_PRE_UE)
    assert pre == sw.weight_set(sw.WEIGHT_SET_PRE_UE) and set(pre) == set(sw.METRIC_KEYS)
    assert pre['CycleHeat'] < 0 and pre['earningsVsHistory'] == 0.0
    #  the PREVIOUS configuration is scoreable by name and is NOT the default any more
    assert pre != sw.deployed_weights()
    #  the named DEPLOYED set merged over the default vector IS the default vector, so a
    #  default run and a named-set run of the deployed configuration cannot differ
    dep = dhg.build_weight_override(sw.WEIGHT_SET_UE_SLIGHT)
    assert {**sw.deployed_weights(), **dep} == sw.deployed_weights()
    assert dep['earningsVsHistory'] == -0.05 and dep['CycleHeat'] == 0.0
    ue = dhg.build_weight_override(sw.WEIGHT_SET_UE)
    assert ue['earningsVsHistory'] == -0.10 and ue['CycleHeat'] == 0.0
    assert dhg.build_weight_override('default') is None
    v3 = dict(sw.weight_set(sw.WEIGHT_SET_UE), earningsVsHistory=-0.20)
    assert dhg.build_weight_override(v3) == v3
    with pytest.raises(ValueError):
        dhg.build_weight_override({'RoA': 1.0})
    with pytest.raises(ValueError):
        dhg.build_weight_override('no_such_set')
    assert dhg._weights_label(v3).startswith('custom-')
    assert dhg._weights_label(v3) != dhg._weights_label(dict(v3, nonOperatingShare=0.0))
    assert dhg._weights_label(v3) == dhg._weights_label(dict(v3))
    with pytest.raises(KeyError):
        sw.weight_set('no_such_set')


def test_the_EQUAL_weight_arm_leaves_the_pair_at_ZERO():
    """Review F4-2: at +1 the equal-weight arm REWARDED windfall earnings and stopped being
    comparable with the equal-weight runs made before the pair existed."""
    import depth_horizon_grid as dhg
    eq = dhg.build_weight_override('equal')
    assert eq['earningsVsHistory'] == 0 and eq['nonOperatingShare'] == 0
    assert eq['RoA'] == 1 and eq['CycleHeat'] == 1
    assert {v for k, v in eq.items()
            if k not in ('earningsVsHistory', 'nonOperatingShare')} == {1}


def test_validate_REFUSES_a_set_that_drifts_off_its_declared_sum(monkeypatch):
    monkeypatch.setitem(sw.WEIGHT_SETS[sw.WEIGHT_SET_UE], 'earningsVsHistory', -0.11)
    monkeypatch.setitem(sw.DEPLOYED, 'earningsVsHistory', -0.11)
    with pytest.raises(RuntimeError) as ei:
        sw._validate()
    assert 'no longer normalises' in str(ei.value)
