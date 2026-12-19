"""Tradable-at-the-anchor eligibility (tradable_at_anchor.Eligibility).  Synthetic grid in a
temp folder; no network, daily cache off."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tradable_at_anchor as ta  # noqa: E402

A = ["2018-12-31", "2019-12-31", "2020-12-31", "2021-12-31"]


@pytest.fixture
def elig(tmp_path):
    rows = []
    #  40 filler US names priced at every anchor so the US venue counts as COVERED; one .KS
    #  name priced at one anchor only, so Korea is covered at 2020 and nowhere else.
    for i in range(40):
        rows += [(a, a, "FILL%d" % i, 10.0) for a in A]
    rows += [(a, a, "LATE", 5.0) for a in A[2:]]            # first trades 2020
    rows += [(A[0], A[0], "HOLE", 7.0), (A[2], A[2], "HOLE", 8.0)]   # missing at 2019
    rows += [(a, a, "SUCC", 3.0) for a in A]                 # successor carries the history
    rows += [(A[2], A[2], "005930.KS", 100.0)]
    g = pd.DataFrame(rows, columns=["date_requested", "date_actual", "symbol", "adjClose"])
    p = tmp_path / "grid.csv"; g.to_csv(p, index=False)
    reg = pd.DataFrame({"symbol": ["DEADCO", "FUTURE"], "entity_id": ["DEADCO", "FUTURE"],
                        "ipoDate": ["2010-01-01", "2021-06-01"],
                        "delistedDate": ["2020-06-30", "2023-01-01"]})
    cmap = {"OLDLINE": {"line": "OLDLINE", "successor": "SUCC"}}
    return ta.Eligibility(grid_paths=[str(p)], registry=reg, continuity=cmap,
                          use_daily_cache=False, first_filing_csv=None)


def test_priced_name_is_eligible(elig):
    assert elig.check("FILL0", A[1]) == (True, "priced")


def test_name_that_first_trades_later_is_dropped(elig):
    assert elig.check("LATE", A[0]) == (False, "never_traded_yet")
    assert elig.check("LATE", A[2]) == (True, "priced")


def test_never_priced_anywhere_is_dropped_and_labelled(elig):
    #  the SKHY / PLSM shape: no grid price ever, no registry listing
    assert elig.check("SKHYLIKE", A[1]) == (False, "no_price_ever")


def test_real_company_with_a_data_hole_is_kept(elig):
    assert elig.check("HOLE", A[1]) == (True, "traded_no_price")
    #  registry says listed at D
    assert elig.check("DEADCO", A[0]) == (True, "traded_no_price")


def test_registry_ipo_after_anchor_is_dropped(elig):
    assert elig.check("FUTURE", A[1]) == (False, "never_traded_yet")


def test_uncovered_venue_is_not_evidence(elig):
    #  Korea is covered only at 2020 on this grid: absence at 2019 proves nothing
    assert elig.check("000660.KS", A[1]) == (True, "venue_not_covered")
    assert elig.check("000660.KS", A[2]) == (False, "no_price_ever")


def test_renamed_line_is_eligible_through_its_successor(elig):
    assert elig.check("OLDLINE", A[0]) == (True, "priced_successor")


def test_filter_reports_every_category(elig):
    kept, rep = elig.filter(["FILL0", "LATE", "SKHYLIKE", "HOLE"], A[1])
    assert kept == ["FILL0", "HOLE"]
    assert rep["never_traded_yet"] == ["LATE"] and rep["no_price_ever"] == ["SKHYLIKE"]
    line = ta.report_line(A[1], rep)
    assert "SKHYLIKE" in line and "HOLE" in line


def test_old_line_beside_its_successor_is_a_duplicate(elig):
    kept, rep = elig.filter(["OLDLINE", "SUCC"], A[0])
    assert kept == ["SUCC"] and rep["duplicate_of_successor"] == ["OLDLINE"]


def test_sibling_line_splits_long_history(tmp_path):
    import tradable_at_anchor as ta2
    t = pd.DataFrame({"symbol": ["FORADR", "FOR.PA", "REEMERG", "REEMERGF"],
                      "name": ["Foreign SA", "Foreign SA", "Reborn Corp", "Reborn Corp"],
                      "exchangeShortName": ["NASDAQ", "PAR", "NYSE", "OTC"]})
    sib = ta2.sibling_symbols(t)
    assert "FORADR" in sib and "REEMERG" not in sib      # an OTC line is not a home line


def test_absent_grid_STOPS_and_names_the_path_and_the_opt_out(tmp_path):
    """Review F3-3: an absent grid used to IndexError on `paths[0]`.  It must stop with a
    message a reader can act on -- never fall back silently (a quiet change of universe)."""
    missing = str(tmp_path / "no_such_grid.csv")
    with pytest.raises(FileNotFoundError) as e:
        ta.Eligibility(grid_paths=[missing], use_daily_cache=False, first_filing_csv=None)
    assert missing in str(e.value) and "tradable=False" in str(e.value)


def test_shared_is_keyed_on_frame_identity_not_on_a_reusable_id(monkeypatch):
    """Review minor: `shared()` keyed on id(); a new frame reusing a freed id got a stale
    Eligibility.  Now the cache holds the frames and compares with `is`."""
    built = []
    monkeypatch.setattr(ta, "Eligibility", lambda registry=None, tickers_df=None:
                        built.append(registry) or object())
    monkeypatch.setattr(ta, "_SHARED", {})
    r1, r2 = pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [1]})
    e1 = ta.shared(r1)
    assert ta.shared(r1) is e1 and len(built) == 1
    assert ta.shared(r2) is not e1 and len(built) == 2
