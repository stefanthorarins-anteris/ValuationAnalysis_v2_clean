"""Tests for the takeover/delisting valuation rule (takeover_value.value_position).
Synthetic frames only -- no network, no cache."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import takeover_value as tv  # noqa: E402

BUY, END = "2020-12-31", "2023-12-29"


def _series(start, end, px_fn, vwap_mult=1.0, volume=1000):
    d = pd.bdate_range(start, end)
    px = np.array([px_fn(i, x) for i, x in enumerate(d)], dtype=float)
    return pd.DataFrame({"date": d, "close": px, "adjClose": px,
                         "vwap": px * vwap_mult, "volume": volume})


def _bench(level0=100.0, level_end=150.0):
    """URTH: linear from level0 at BUY to level_end at END."""
    d = pd.bdate_range("2020-12-01", "2024-01-31")
    t0, t1 = pd.Timestamp(BUY), pd.Timestamp(END)
    lv = [level0 + (level_end - level0) * (min(max(x, t0), t1) - t0).days / (t1 - t0).days for x in d]
    return pd.Series(lv, index=d)


def test_acquired_mid_window_books_last_price_then_carries_benchmark():
    #  bought at 10, cash deal pins at 15, last trade 2022-06-30
    s = _series("2020-12-01", "2022-06-30", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 15.0)
    b = _bench()
    v = tv.value_position(s, BUY, END, b)
    assert v["status"] == tv.STATUS_LAST_DAY
    assert v["last_day"] == pd.Timestamp("2022-06-30")
    assert v["r_stock"] == pytest.approx(0.5)
    carry = b[b.index <= END].iloc[-1] / b[b.index <= "2022-06-30"].iloc[-1] - 1
    assert v["r_carry"] == pytest.approx(carry)
    assert v["total_return"] == pytest.approx(1.5 * (1 + carry) - 1)
    assert v["exit_hint"].startswith("acquired_likely")


def test_failed_mid_window_is_booked_near_zero_not_excluded():
    s = _series("2020-12-01", "2022-03-31",
                lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else max(10.0 - 0.03 * i, 0.05))
    v = tv.value_position(s, BUY, END, _bench())
    assert v["status"] == tv.STATUS_LAST_DAY
    assert v["r_stock"] == pytest.approx(0.05 / 10 - 1)
    assert v["total_return"] < -0.99          # carry on 0.5% of capital cannot rescue it
    assert v["exit_hint"].startswith("failed_likely")


def test_last_trading_day_on_or_before_buy_stays_unpriced():
    s = _series("2020-11-01", BUY, lambda i, d: 10.0)
    v = tv.value_position(s, BUY, END, _bench())
    assert v["status"] == tv.STATUS_UNPRICED
    assert v["reason"] == "last_trading_day_not_after_buy"
    #  and a series that ends before the buy date has no buy leg at all
    s2 = _series("2020-06-01", "2020-11-30", lambda i, d: 10.0)
    assert tv.value_position(s2, BUY, END, _bench())["reason"] == "series_has_no_buy_leg"


def test_zero_volume_pinned_tail_is_not_trading():
    s = _series("2020-12-01", "2023-06-30", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 12.0)
    s.loc[s.date > "2022-01-31", "volume"] = 0
    v = tv.value_position(s, BUY, END, _bench())
    assert v["last_day"] <= pd.Timestamp("2022-01-31")
    assert v["status"] == tv.STATUS_LAST_DAY


def test_scale_break_between_buy_and_last_day_is_refused():
    #  ATRI-shape: the close goes to 1/1000 of the tape mid-series while vwap stays real
    def px(i, d):
        return 500.0 if d < pd.Timestamp("2022-01-03") else 0.52
    s = _series("2020-12-01", "2022-08-19", px)
    s["vwap"] = 500.0
    v = tv.value_position(s, BUY, END, _bench())
    assert v["status"] == tv.STATUS_UNPRICED
    assert v["reason"].startswith("refused:level_break")
    assert v["candidate_return"] == v["candidate_return"]    # kept for review, not used


def test_consistent_scale_offset_is_flagged_but_ratio_used():
    s = _series("2020-12-01", "2022-08-19", lambda i, d: 0.40 if d <= pd.Timestamp(BUY) else 0.46,
                vwap_mult=1000.0)
    v = tv.value_position(s, BUY, END, _bench())
    assert v["status"] == tv.STATUS_LAST_DAY
    assert "vwap/close median" in v["flags"]
    assert v["r_stock"] == pytest.approx(0.15)


def test_vwap_on_unadjusted_tape_or_junk_last_vwap_is_not_a_refusal():
    #  CANO-shape: vwap ~100x close before a reverse split (vwap unadjusted), ~1x after;
    #  PTVE-shape: last-session vwap at 1/4 of close.  Neither is a reason to refuse.
    s = _series("2020-12-01", "2022-08-19", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 12.0)
    s.loc[s.date < "2021-06-01", "vwap"] = s["close"] * 100
    s.loc[s.index[-1], "vwap"] = 3.0
    v = tv.value_position(s, BUY, END, _bench())
    assert v["status"] == tv.STATUS_LAST_DAY and v["r_stock"] == pytest.approx(0.2)


def test_genuine_one_day_crash_is_used_and_flagged_not_refused():
    s = _series("2020-12-01", "2022-08-19",
                lambda i, d: 10.0 if d < pd.Timestamp("2022-08-01") else 0.3)
    v = tv.value_position(s, BUY, END, _bench())            # vwap moves with the close
    assert v["status"] == tv.STATUS_LAST_DAY and v["r_stock"] == pytest.approx(-0.97)
    assert "one_day_move" in v["flags"]


def test_last_print_spike_is_refused():
    s = _series("2020-12-01", "2022-08-19", lambda i, d: 10.0)
    s.loc[s.index[-1], ["close", "adjClose", "vwap"]] = 40.0
    v = tv.value_position(s, BUY, END, _bench())
    assert v["status"] == tv.STATUS_UNPRICED and "last_print_spike" in v["reason"]


def test_series_contradicting_grid_interim_return_is_refused():
    s = _series("2020-12-01", "2022-08-19", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 20.0)
    v = tv.value_position(s, BUY, END, _bench(), interim=[("2021-12-31", 0.0)])
    assert v["status"] == tv.STATUS_UNPRICED and "interim_mismatch" in v["reason"]
    ok = tv.value_position(s, BUY, END, _bench(), interim=[("2021-12-31", 0.98)])
    assert ok["status"] == tv.STATUS_LAST_DAY and ok["flags"] == ""


def test_grid_level_mismatch_is_flagged():
    s = _series("2020-12-01", "2022-08-19", lambda i, d: 10.0)
    v = tv.value_position(s, BUY, END, _bench(), grid_buy_px=0.01)
    assert "grid_vs_series_buy_level" in v["flags"]


def test_benchmark_carry_zero_when_priced_at_window_end():
    s = _series("2020-12-01", END, lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 13.0)
    v = tv.value_position(s, BUY, END, _bench())
    assert v["status"] == tv.STATUS_END
    assert v["r_carry"] == 0.0 and v["total_return"] == pytest.approx(0.3)


def test_benchmark_carry_ends_on_bench_end_date():
    s = _series("2020-12-01", "2022-06-30", lambda i, d: 10.0)
    b = _bench()
    v = tv.value_position(s, BUY, END, b, bench_end_date="2023-12-26")
    exp = b[b.index <= "2023-12-26"].iloc[-1] / b[b.index <= "2022-06-30"].iloc[-1] - 1
    assert v["r_carry"] == pytest.approx(exp)
    assert v["total_return"] == pytest.approx(exp)   # flat stock -> return is the carry


def test_ticker_reuse_gap_up_is_refused():
    a = _series("2020-12-01", "2021-09-30", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 11.0)
    c = _series("2022-06-01", "2023-06-30", lambda i, d: 99.0)      # a different issuer
    v = tv.value_position(pd.concat([a, c]), BUY, END, _bench())
    assert v["status"] == tv.STATUS_UNPRICED and "gap_resume_level_up" in v["reason"]
    assert "series_gap" in v["flags"]


def test_same_issuer_resuming_lower_after_gap_is_booked_at_its_real_last_day():
    #  a failing name goes dark, then prints lower on OTC: the LAST trade counts, not the
    #  pre-gap price
    a = _series("2020-12-01", "2021-09-30", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 2.0)
    c = _series("2021-12-01", "2022-03-31", lambda i, d: 0.5)
    v = tv.value_position(pd.concat([a, c]), BUY, END, _bench())
    assert v["status"] == tv.STATUS_LAST_DAY
    assert v["last_day"] == pd.Timestamp("2022-03-31") and v["r_stock"] == pytest.approx(-0.95)
    assert "series_gap" in v["flags"]


def test_missing_or_empty_series():
    assert tv.value_position(None, BUY, END, _bench())["reason"] == "no_daily_series_fetched"
    empty = pd.DataFrame(columns=tv.KEEP_COLS)
    assert tv.value_position(empty, BUY, END, _bench())["reason"] == "vendor_returned_no_history"


class _FakePS:
    """Grid with the buy leg only (the eval leg missing) -- the shape `compute_returns` marks
    terminal today."""
    def __init__(self, lut):
        self._lut = lut

    def price(self, t, a):
        return self._lut.get((t, a))

    def last_before(self, t, a):
        return None


def test_compute_returns_hook_is_off_by_default_and_counts_when_on():
    import returns_core as rc
    ps = _FakePS({("ACQ", BUY): 10.0, ("ALIVE", BUY): 10.0, ("ALIVE", END): 12.0})
    off = rc.compute_returns(["ACQ", "ALIVE"], BUY, END, ps, continuity={})
    assert list(off["status"]) == [rc.STATUS_TERMINAL, rc.STATUS_OK]
    assert off.loc[0, "total_return"] == 0.0        # buy_only: the dropped pick

    s = _series("2020-12-01", "2022-06-30", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 15.0)
    b = _bench()
    res = lambda t, bd, ed: tv.value_position(s if t == "ACQ" else None, bd, ed, b)
    on = rc.compute_returns(["ACQ", "ALIVE"], BUY, END, ps, continuity={}, takeover=res)
    assert on.loc[0, "status"] == rc.STATUS_LAST_DAY and not on.loc[0, "terminal_flag"]
    exp = tv.value_position(s, BUY, END, b)["total_return"]
    assert on.loc[0, "total_return"] == pytest.approx(exp)
    assert on.loc[0, "total_return_floor"] == pytest.approx(exp)
    assert on.loc[1, "total_return"] == pytest.approx(0.2)   # a priced pick is untouched
    #  measured by target_clauses, and not miscounted as a continuity re-attachment
    import target_clauses as tc
    assert len(tc.measured(on)) == 2
    assert rc.continuity_counts(on)["n_reattached"] == 0
    #  attached to the price source works the same way
    ps.takeover = res
    assert rc.compute_returns(["ACQ"], BUY, END, ps, continuity={}).loc[0, "status"] == rc.STATUS_LAST_DAY
    #  an unresolvable pick falls through to the unchanged terminal policy
    ps.takeover = lambda t, bd, ed: tv.value_position(None, bd, ed, b)
    assert rc.compute_returns(["ACQ"], BUY, END, ps, continuity={}).loc[0, "status"] == rc.STATUS_TERMINAL


def test_dividends_added_only_to_an_unadjusted_series():
    s = _series("2020-12-01", "2022-06-30", lambda i, d: 10.0)       # adjClose == close
    divs = pd.DataFrame({"date": pd.to_datetime(["2021-03-15", "2021-09-15", "2019-01-15"]),
                         "adjDividend": [0.5, 0.5, 9.0], "dividend": [0.5, 0.5, 9.0]})
    v = tv.value_position(s, BUY, END, _bench(), divs=divs)
    assert v["div_factor"] == pytest.approx(1.05 * 1.05)            # pre-buy dividend ignored
    assert v["r_stock"] == pytest.approx(1.05 * 1.05 - 1)
    adj = s.copy(); adj["adjClose"] = adj["close"] * 0.9               # vendor already adjusted
    v2 = tv.value_position(adj, BUY, END, _bench(), divs=divs)
    assert v2["div_factor"] == 1.0                                     # never double-counted


def test_reused_ticker_after_registry_delisting_is_cut():
    #  MN shape: the old issuer ends at its registry delisting, the symbol returns years later
    #  as a different company at a LOWER level (the gap-up guard alone would not catch it)
    old = _series("2020-12-01", "2022-10-20", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 12.85)
    new = _series("2023-09-01", "2023-12-29", lambda i, d: 4.0)
    v = tv.value_position(pd.concat([old, new]), BUY, END, _bench(), delisted_date="2022-10-20")
    assert v["status"] == tv.STATUS_LAST_DAY
    assert v["last_day"] == pd.Timestamp("2022-10-20") and v["r_stock"] == pytest.approx(0.285)
    assert "ticker_reuse_cut" in v["flags"]


def test_SHORT_gap_at_the_registry_delisting_is_cut_when_the_level_moves_DOWN():
    """Review F3-4: a cash takeover at 12.85, ticker re-issued THREE months later to a SPAC at
    4.0.  The old cut needed a gap over 180 days, so this ran on to the eval date and booked
    -60%.  It now ends at the last pre-gap day."""
    old = _series("2020-12-01", "2022-10-20", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 12.85)
    new = _series("2023-01-20", "2023-12-29", lambda i, d: 4.0)
    v = tv.value_position(pd.concat([old, new]), BUY, END, _bench(), delisted_date="2022-10-20")
    assert v["status"] == tv.STATUS_LAST_DAY, v["reason"]
    assert v["last_day"] == pd.Timestamp("2022-10-20")
    assert v["r_stock"] == pytest.approx(0.285)
    assert "ticker_reuse_cut" in v["flags"]


def test_MEDS_shape_a_25x_JUMP_after_a_short_gap_at_delisting_stays_REFUSED():
    """Delta review D-1: MEDS printed 7.59 on 2024-09-20 (delist 09-23), went dark 154 days and
    resumed at 190.5 -- x25.1, a 1:25 reverse split of the same issuer by every sign.  The
    pre-F3-4 rule REFUSED it; the short cut must not pre-empt that and book +54%.  The short cut
    may only change a name the uncut rule would have VALUED."""
    pre = _series("2020-12-01", "2022-06-30", lambda i, d: 6.04 if d <= pd.Timestamp(BUY) else 7.59)
    post = _series("2022-12-01", "2023-12-29", lambda i, d: max(190.5 - 0.6 * i, 19.98))
    v = tv.value_position(pd.concat([pre, post]), BUY, END, _bench(), delisted_date="2022-07-01")
    assert v["status"] == tv.STATUS_UNPRICED
    assert "gap_resume_level_up" in v["reason"]
    assert "ticker_reuse_cut" not in v["flags"]
    #  identical to the uncut (pre-F3-4) answer
    u = tv.value_position(pd.concat([pre, post]), BUY, END, _bench(), delisted_date="2022-07-01",
                          _short_reuse_cut=False)
    assert (v["status"], v["reason"]) == (u["status"], u["reason"])


def test_a_cut_series_ends_at_its_last_REAL_trade_not_a_repeated_stale_row():
    """Delta review D-6, STER's shape: last real session 2022-06-29 (close 16.74, volume
    865,786), a zero-volume day, then a padded row on 2022-07-12 repeating that close AND
    volume exactly; then dark past the registry delist date.  The last day is 06-29."""
    s = _series("2020-12-01", "2022-06-29", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 16.74,
                volume=865786)
    pad = pd.DataFrame({"date": pd.to_datetime(["2022-06-30", "2022-07-12"]),
                        "close": [16.74, 16.74], "adjClose": [16.74, 16.74],
                        "vwap": [16.74, 16.74], "volume": [0, 865786]})
    later = _series("2022-09-15", "2022-09-30", lambda i, d: 16.74, volume=865786)
    v = tv.value_position(pd.concat([s, pad, later]), BUY, END, _bench(),
                          delisted_date="2022-07-12")
    assert v["status"] == tv.STATUS_LAST_DAY, v["reason"]
    assert v["last_day"] == pd.Timestamp("2022-06-29")
    assert "stale_tail_dropped" in v["flags"]
    #  a genuinely pinned cash-deal tape (same price, DIFFERENT volume) is not stale
    raw = pd.DataFrame({"date": pd.to_datetime(["2022-01-03", "2022-01-04"]),
                        "close": [5.0, 5.0], "volume": [100, 200]})
    assert len(tv._drop_stale_tail(raw, raw)) == 2
    #  ...nor is a repeat that follows a REAL session (a thin name printing the same twice)
    raw = pd.DataFrame({"date": pd.to_datetime(["2022-01-03", "2022-01-04"]),
                        "close": [5.0, 5.0], "volume": [100, 100]})
    assert len(tv._drop_stale_tail(raw, raw)) == 2


def test_a_gap_FAR_from_the_registry_delisting_is_not_cut():
    """The cut is anchored on the delist date; an ordinary mid-life silence (sparse trading,
    a move to OTC) still runs on to the end and is only flagged."""
    s1 = _series("2020-12-01", "2021-06-30", lambda i, d: 10.0)
    s2 = _series("2021-09-01", "2023-12-29", lambda i, d: 8.0)
    v = tv.value_position(pd.concat([s1, s2]), BUY, END, _bench(), delisted_date="2024-06-30")
    assert "ticker_reuse_cut" not in v["flags"] and "series_gap>" in v["flags"]
    assert v["status"] == tv.STATUS_END


def test_mapped_line_with_unpriced_successor_falls_through_to_takeover():
    import returns_core as rc
    ps = _FakePS({("FAILCO", BUY): 10.0})                 # successor never prices
    cmap = {"FAILCO": {"line": "FAILCO", "successor": "FAILCOQ", "event": "OTC", "reason": "r",
                       "evidence": "e", "source": "s", "currency": ""}}
    s = _series("2020-12-01", "2022-03-31", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 0.2)
    res = lambda t, bd, ed: tv.value_position(s if t == "FAILCO" else None, bd, ed, _bench())
    off = rc.compute_returns(["FAILCO"], BUY, END, ps, continuity=cmap)
    assert off.loc[0, "status"] == rc.STATUS_INDETERMINATE
    on = rc.compute_returns(["FAILCO"], BUY, END, ps, continuity=cmap, takeover=res)
    assert on.loc[0, "status"] == rc.STATUS_LAST_DAY and on.loc[0, "total_return"] < -0.97


def test_no_grid_buy_leg_is_priced_from_the_daily_series_when_it_has_one():
    import returns_core as rc
    ps = _FakePS({})
    s = _series("2020-12-01", "2022-06-30", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 15.0)
    res = lambda t, bd, ed: tv.value_position(s, bd, ed, _bench())
    out = rc.compute_returns(["NOGRID"], BUY, END, ps, continuity={}, takeover=res)
    assert out.loc[0, "status"] == rc.STATUS_LAST_DAY
    assert rc.compute_returns(["NOGRID"], BUY, END, ps, continuity={}).loc[0, "status"] == rc.STATUS_NO_BUY


# --------------------------------------------------------------------------- #
#  F3-1 (review 2026-12-19): consumers that keep "priced" picks keep last_day too            #
# --------------------------------------------------------------------------- #
def _acq_resolver():
    s = _series("2020-12-01", "2022-06-30", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 15.0)
    b = _bench()
    return lambda t, bd, ed: tv.value_position(s if t == "ACQ" else None, bd, ed, b)


def test_PRICED_STATUSES_is_exactly_what_target_clauses_measures():
    """One definition: the priced set and `measured` must partition the same way, so a
    consumer filtering on PRICED_STATUSES and one using `measured` cannot disagree."""
    import returns_core as rc
    import target_clauses as tc
    ps = _FakePS({("ACQ", BUY): 10.0, ("ALIVE", BUY): 10.0, ("ALIVE", END): 12.0,
                  ("DEAD", BUY): 5.0})
    out = rc.compute_returns(["ACQ", "ALIVE", "DEAD", "NOBUY"], BUY, END, ps, continuity={},
                             takeover=_acq_resolver())
    assert list(out["status"]) == [rc.STATUS_LAST_DAY, rc.STATUS_OK, rc.STATUS_TERMINAL,
                                   rc.STATUS_NO_BUY]
    assert list(rc.priced(out)["ticker"]) == list(tc.measured(out)["ticker"]) == ["ACQ", "ALIVE"]
    assert set(rc.PRICED_STATUSES) == {rc.STATUS_OK, rc.STATUS_LAST_DAY}


def test_decile_measurement_cell_KEEPS_a_takeover_valued_pick(monkeypatch):
    """The defect: `status == "ok"` dropped the bought-out pick from the decile cell (and from
    refit's target) -- the bias against value picks the ruling removed."""
    import decile_test as dt
    import returns_core as rc
    ps = _FakePS({("ACQ", BUY): 10.0, ("ALIVE", BUY): 10.0, ("ALIVE", END): 12.0})
    ps.takeover = _acq_resolver()
    monkeypatch.setattr(rc, "benchmark_return", lambda *a, **k: 0.1)
    scores = pd.DataFrame({"source": ["ACQ", "ALIVE"], "score": [2.0, 1.0]})
    cell, bench = dt.measurement_cell(scores, ps, buy=BUY, eval_=END, verbose=False)
    assert set(cell["source"]) == {"ACQ", "ALIVE"} and bench == 0.1
    #  and the scorability floor counts rows PUBLIC by the anchor (review F2-1): ALIVE's
    #  second row started before BUY but was filed after it, so it has ONE public row
    cdx = pd.DataFrame({"source": ["ACQ", "ACQ", "ALIVE", "ALIVE"],
                        "date": ["2020-04-01", "2020-07-01", "2020-07-01", "2020-10-01"],
                        "periodEndDate": ["2020-06-30", "2020-09-30", "2020-09-30", "2020-12-31"],
                        "fillingDate": ["2020-08-01", "2020-11-01", "2020-11-01", "2021-02-15"],
                        "reportingFrequency": "quarterly"})
    cell, _ = dt.measurement_cell(scores, ps, buy=BUY, eval_=END, cdx_df=cdx, min_cdx_rows=2,
                                  verbose=False)
    assert list(cell["source"]) == ["ACQ"]


def test_no_consumer_filters_priced_picks_on_a_bare_ok_status():
    """Source guard for the two sites the review named, and any copy of the pattern: a
    `status == "ok"` FILTER must go through returns_core.PRICED_STATUSES / priced()."""
    import ast
    import glob
    here = os.path.dirname(os.path.abspath(__file__))
    bad = []
    for path in glob.glob(os.path.join(here, "*.py")):
        if os.path.basename(path).startswith("test_"):
            continue
        tree = ast.parse(open(path, encoding="utf-8").read())
        for n in ast.walk(tree):
            #  df[df["status"] == "ok"]  -- a Subscript whose slice is that comparison
            if (isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Compare)
                    and isinstance(n.slice.ops[0], ast.Eq)
                    and isinstance(n.slice.left, ast.Subscript)
                    and getattr(n.slice.left.slice, "value", None) == "status"
                    and getattr(n.slice.comparators[0], "value", None) == "ok"):
                bad.append("%s:%d" % (os.path.basename(path), n.lineno))
    assert not bad, bad


# --------------------------------------------------------------------------- #
#  F3-2 (review 2026-12-19): the takeover basis is stamped and the fall-through counted       #
# --------------------------------------------------------------------------- #
def test_every_consulted_pick_records_its_takeover_outcome():
    import returns_core as rc
    b = _bench()
    refused = _series("2020-12-01", "2022-06-30", lambda i, d: 10.0)
    refused.loc[refused.index[-1], ["adjClose", "close"]] = 100.0          # last-print spike
    acq = _series("2020-12-01", "2022-06-30", lambda i, d: 10.0 if d <= pd.Timestamp(BUY) else 15.0)
    series = {"ACQ": acq, "SPIKE": refused}
    res = lambda t, bd, ed: tv.value_position(series.get(t), bd, ed, b)
    ps = _FakePS({(t, BUY): 10.0 for t in ("ACQ", "SPIKE", "UNC")} | {("ALIVE", BUY): 10.0,
                                                                     ("ALIVE", END): 12.0})
    out = rc.compute_returns(["ACQ", "SPIKE", "UNC", "ALIVE", "NOGRID"], BUY, END, ps,
                             continuity={}, takeover=res)
    assert list(out[rc.TAKEOVER_COL]) == [rc.TK_VALUED, rc.TK_UNPRICED, rc.TK_UNCACHED, "", ""]
    assert rc.takeover_counts(out) == {"n_valued": 1, "n_uncached": 1, "n_unpriced": 1,
                                       "n_off": 0}
    #  rule OFF: the stopped-trading picks are counted as such, not as zero
    off = rc.compute_returns(["ACQ", "ALIVE"], BUY, END, ps, continuity={})
    assert rc.takeover_counts(off)["n_off"] == 1
    #  RETURNS_COLS itself is unchanged; the outcome is an extra trailing column
    assert list(out.columns) == rc.RETURNS_COLS + [rc.TAKEOVER_COL]


def test_the_takeover_state_is_part_of_the_basis():
    import basis_stamp as bs
    import returns_core as rc
    ps = _FakePS({})
    assert rc.takeover_state(ps) == rc.TAKEOVER_OFF
    ps.takeover_state = rc.TAKEOVER_UNAVAILABLE
    assert rc.takeover_state(ps) == rc.TAKEOVER_UNAVAILABLE
    ps.takeover = lambda *a: None
    assert rc.takeover_state(ps) == rc.TAKEOVER_ON
    v = "VETOED (stage-1 solvency gate applied, 991 ejected)"
    on, una = bs.with_takeover(v, "ON"), bs.with_takeover(v, "UNAVAILABLE")
    assert bs.with_takeover(on, "ON") == on                      # idempotent
    assert bs.takeover_of(on) == "ON" and bs.takeover_of(v) is None
    assert bs.tag(on) == "VETOED/tk-ON" and bs.tag(una) == "VETOED/tk-UNAVAILABLE"
    assert bs.tag(v) == "VETOED"                                 # old stamps keep their tag
    #  D-4: the RUN-LEVEL form keeps it -- `of()` appends the ejection summary after the kind,
    #  and callers append provenance; ON, OFF and pre-change runs must never tag alike
    def run(stamp):
        return bs.of({"a": {"basis": stamp}, "b": {"basis": stamp.replace("991", "1125")}})
    off = bs.with_takeover(v, "OFF")
    tags = {bs.tag(run(on)), bs.tag(run(off)), bs.tag(run(v)), bs.tag(run(una))}
    assert tags == {"VETOED/tk-ON", "VETOED/tk-OFF", "VETOED", "VETOED/tk-UNAVAILABLE"}
    assert "ejected each" in run(on)
    assert bs.tag(run(on) + " -- from diag_X.csv") == "VETOED/tk-ON"
    assert bs.tag(bs.with_takeover("un-vetoed (veto DECLINED: x)", "ON")) == "DECLINED/tk-ON"
    #  two anchors on different takeover bases are NOT collapsed into one kind
    assert bs.of({"a": {"basis": on}, "b": {"basis": una}}).startswith("MIXED")
    #  ...while the same basis with different ejection counts still collapses
    on2 = bs.with_takeover(v.replace("991", "1125"), "ON")
    assert not bs.of({"a": {"basis": on}, "b": {"basis": on2}}).startswith("MIXED")


def test_the_grid_stamps_the_state_and_prints_the_fall_through_LOUDLY():
    import depth_horizon_grid as dhg
    import returns_core as rc
    ps = _FakePS({("UNC", BUY): 10.0, ("ACQ", BUY): 10.0})
    ps.takeover = _acq_resolver()
    per = {"b2020": {"basis": "VETOED (stage-1 solvency gate applied, 10 ejected)"}}
    assert dhg.stamp_takeover(per, ps) == rc.TAKEOVER_ON
    assert per["b2020"]["basis"].endswith("[takeover=ON]")
    rdf = rc.compute_returns(["ACQ", "UNC"], BUY, END, ps, continuity={})
    line = dhg.takeover_fallthrough_line("b2020", rdf)
    assert line.startswith("!!! ") and "1 FELL THROUGH" in line and "1 stopped-trading" in line
    cell = dhg._cell_from_returns(rdf, 0.1, "b2020", True, BUY, END, 36, max(dhg.DEPTHS), 2)
    assert cell["n_takeover_valued"] == 1 and cell["n_takeover_uncached"] == 1
    text = "\n".join(dhg._takeover_lines(per, [cell]))
    assert text.splitlines()[0].endswith(": ON")
    assert "!!!" in text and "n_takeover_uncached" in text


def test_attach_takeover_records_UNAVAILABLE_when_the_resolver_cannot_be_built(monkeypatch):
    import pipeline_analysis as pa
    import returns_core as rc
    monkeypatch.setattr(tv, "make_resolver",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no URTH")))
    monkeypatch.setattr(pa, "_resolve_delisted_dir", lambda c: (None, None))
    ps = pa._attach_takeover(_FakePS({}), {}, lambda *a: None)
    assert ps.takeover is None and rc.takeover_state(ps) == rc.TAKEOVER_UNAVAILABLE
    ps = pa._attach_takeover(_FakePS({}), {"takeover": 0}, lambda *a: None)
    assert rc.takeover_state(ps) == rc.TAKEOVER_OFF


def test_decile_and_refit_price_sources_CARRY_the_takeover_rule(monkeypatch):
    """Delta review D-3: decile_test / refit / confound_controls / attribution_arms built a bare
    PriceSource, so `last_day` never reached PRICED_STATUSES.  The shared builder must attach
    the resolver through the pipeline's helper, and no consumer may build its own bare one."""
    import decile_test as dt
    import pipeline_analysis as pa
    import returns_core as rc
    sentinel = lambda t, b, e: None
    monkeypatch.setattr(rc, "PriceSource", lambda *a, **k: _FakePS({}))
    monkeypatch.setattr(tv, "make_resolver", lambda *a, **k: sentinel)
    monkeypatch.setattr(pa, "_resolve_delisted_dir", lambda c: (None, None))
    ps = dt.build_price_source(log=lambda *a: None)
    assert ps.takeover is sentinel and rc.takeover_state(ps) == rc.TAKEOVER_ON
    assert rc.takeover_state(dt.build_price_source(takeover=False, log=lambda *a: None)) \
        == rc.TAKEOVER_OFF
    here = os.path.dirname(os.path.abspath(__file__))
    assert "dt.build_price_source()" in open(os.path.join(here, "refit.py"),
                                             encoding="utf-8").read()


#  module.qualname -> (reason, number of PriceSource constructions allowed there).
BARE_PRICE_SOURCE_EXEMPT = {
    "pipeline_analysis.real_price_source": ("THE builder: attaches the takeover rule", 1),
    "pipeline_analysis.run_level_break_referee_stage":
        ("referee's real leg: prints a disagreement table, measures no return", 1),
    "derived_prices.build_price_source":
        ("route builder's inner real leg; pipeline_analysis._build_price_source attaches the "
         "rule to the composite it returns", 1),
    "derived_price_validate.real_source":
        ("derived-vs-real fidelity validation, no pick return measured", 1),
    "price_grid_audit.audit_price_grid": ("grid coverage audit, no return measured", 1),
    "tradable_at_anchor.Eligibility.__init__":
        ("eligibility (did it trade at the anchor), no return measured", 1),
    "yardstick.Measure.__init__":
        ("applies takeover_value.make_resolver itself, as its declared step 3", 1),
}


def _price_source_constructions(src):
    """[(qualname, line)] -- every `PriceSource(...)` / `x.PriceSource(...)` call, and every
    alias bound to the class (`PS = rc.PriceSource`), in `src`."""
    import ast
    out = []

    def is_ps(n):
        return ((isinstance(n, ast.Name) and n.id == "PriceSource")
                or (isinstance(n, ast.Attribute) and n.attr == "PriceSource"))

    def visit(node, q):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            q = node.name if q is None else q + "." + node.name
        if isinstance(node, ast.Call) and is_ps(node.func):
            out.append((q or "<module>", node.lineno))
        if isinstance(node, ast.Assign) and is_ps(node.value):
            out.append((q or "<module>", node.lineno))
        for ch in ast.iter_child_nodes(node):
            visit(ch, q)

    visit(ast.parse(src), None)
    return out


def test_NO_backtest_module_builds_a_bare_PriceSource():
    """Round-2 check R2-2: tune_run, skill_baseline (standalone) and scoring_compare still built
    a bare PriceSource, so the rule was OFF there -- the tuner fitted weights on a target that
    drops bought-out picks.  There is ONE way to build a backtest price source,
    `pipeline_analysis.real_price_source` (takeover ON by default, configdic opt-out); any
    other construction in a backtest module fails here unless it is a named exemption with
    its count."""
    import test_publication_lag as tpl
    found, live = [], {}
    for path in tpl._backtest_modules():
        mod = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as fh:
            for q, line in _price_source_constructions(fh.read()):
                live.setdefault("%s.%s" % (mod, q), []).append(line)
    for key, lines in sorted(live.items()):
        allowed = BARE_PRICE_SOURCE_EXEMPT.get(key, (None, 0))[1]
        if len(lines) != allowed:
            found.append("%s lines %s (%d here, %d exempt)" % (key, lines, len(lines), allowed))
    assert not found, ("bare PriceSource -- build through pipeline_analysis.real_price_source:"
                       "\n  " + "\n  ".join(found))
    assert set(BARE_PRICE_SOURCE_EXEMPT) <= set(live), \
        sorted(set(BARE_PRICE_SOURCE_EXEMPT) - set(live))
    #  the scan is not vacuous
    shapes = ("def f():\n    return rc.PriceSource(p)\n"
              "class C:\n    def g(self):\n        PS = rc.PriceSource\n"
              "def ok():\n    return pa.real_price_source(p)\n")
    assert _price_source_constructions(shapes) == [("f", 2), ("C.g", 5)]


def test_the_three_late_harnesses_carry_the_rule(monkeypatch):
    """tune_run.FastPitContext, skill_baseline.load_inputs and scoring_compare.run_configs reach
    the builder, ON by default; configdic {'takeover': 0} / --takeover 0 switch it OFF."""
    import pipeline_analysis as pa
    import returns_core as rc
    sentinel = lambda t, b, e: None
    monkeypatch.setattr(rc, "PriceSource", lambda *a, **k: _FakePS({}))
    monkeypatch.setattr(tv, "make_resolver", lambda *a, **k: sentinel)
    monkeypatch.setattr(pa, "_resolve_delisted_dir", lambda c: (None, None))
    ps = pa.real_price_source("grid.csv", log=lambda *a: None)
    assert ps.takeover is sentinel and rc.takeover_state(ps) == rc.TAKEOVER_ON
    assert rc.takeover_state(pa.real_price_source("grid.csv", configdic={"takeover": 0},
                                                  log=lambda *a: None)) == rc.TAKEOVER_OFF
    import inspect
    import scoring_compare as scmp
    import skill_baseline as sb
    import tune_run as tr
    assert "pa.real_price_source(" in inspect.getsource(tr.FastPitContext.__init__)
    assert "pa.real_price_source(" in inspect.getsource(sb.load_inputs)
    assert "pa.real_price_source(" in inspect.getsource(scmp.run_configs)
    assert '"--takeover"' in inspect.getsource(scmp.main)
