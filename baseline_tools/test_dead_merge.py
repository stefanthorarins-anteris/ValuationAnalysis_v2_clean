"""
Offline tests for dead_merge (no network -- synthetic entity + guarded real slice).

Covers the wiring that was implemented + the review's must-fixes:
  * live invariant, both cheap (as_of=None) and REAL (override=None -> top-20
    bit-identical to the pre-merge scoring path, on the real pickle if present)
  * per-entity build -> live schema, quarter-START dated, source == entity_id
  * collision handling (prefer_live skips a source already live)
  * INF-SCRUB PARITY: a zero-denominator inf in a dead row is scrubbed to NaN exactly
    like a live row (gdg.forceNumOnDf), so it cannot corrupt the Stage-1 pool median
  * exchange-matched universe (dead side restricted to the NA1 baseline set)
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import createDicts as cdic
import getData_gen as gdg
import dead_merge as dm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_PICKLE = os.path.join(
    REPO, "Boresults_dic-fmp_stock_NA1_EU1_all_2026-01-09_len8106_manelim3692_fails1725.pickle")
DEAD_PICKLE = r"C:/Users/stefanthorarinsson/Documents/HomeGDrive/delisted_out/dead_fundamentals_20260713_104350.pickle"
REGISTRY = r"C:/Users/stefanthorarinsson/Documents/HomeGDrive/delisted_out/delisted_registry.csv"


def _synthetic_entity(symbol="ZZZ", nq=12, start="2015-03-31", zero_mcap_row=None,
                      int_zero_peg=False):
    """A minimal but VALID dead entity: km/fr/inc/bs/cf with every preReq field, real
    period-END dates, priceEarningsRatio present.  `zero_mcap_row` forces marketCap=0
    at that (newest-first) row -> salesToMarketCap = revenue/0 = inf, to exercise the
    inf-scrub (a zero-denominator case correlated with distressed/delisting names).
    `int_zero_peg` stores priceEarningsToGrowthRatio as an INT64 column of exact 0
    (the PMA/MSW crash case: calc_special does 1/PEG before np.where masks it)."""
    preReq = cdic.getDicts()[0]
    dates = pd.date_range(start, periods=nq, freq="QE").strftime("%Y-%m-%d").tolist()
    dates = dates[::-1]  # newest-first, as FMP serves
    rng = np.random.default_rng(0)

    def frame(fields, extra=None):
        df = pd.DataFrame({"date": dates, "symbol": symbol})
        for f in fields:
            df[f] = rng.uniform(1.0, 100.0, size=nq)
        if extra:
            for k, v in extra.items():
                df[k] = v
        return df

    inc = frame(preReq["inc"], extra={
        "fillingDate": dates, "acceptedDate": dates, "filing_date_source": "fixed_lag"})
    inc["netIncome"] = rng.uniform(5.0, 50.0, size=nq)
    inc["weightedAverageShsOut"] = rng.uniform(10.0, 100.0, size=nq)
    bs = frame(preReq["bs"])
    cf = frame(preReq["cf"])
    km = frame(preReq["km"])
    if zero_mcap_row is not None:
        km.loc[zero_mcap_row, "marketCap"] = 0.0
    fr = frame(preReq["fr"], extra={"priceEarningsRatio": rng.uniform(5.0, 25.0, size=nq)})
    if int_zero_peg:
        fr["priceEarningsToGrowthRatio"] = np.zeros(nq, dtype="int64")  # exact int64 0
    return {"km": km, "fr": fr, "inc": inc, "bs": bs, "cf": cf,
            "symbol": symbol, "filing_date_source": "fixed_lag", "short_history": False}


def _mini_dmdic():
    """A tiny survivor dmdic with cdx_df/BoMetric_df columns matching production."""
    preReq = cdic.getDicts()[0]
    cdx_cols = ["date", "source"] + sorted({f for v in preReq.values() for f in v
                                            if f != "price"}) + ["price"]
    bm_cols = ["date", "source", "returnOnAssets", "grahamNetNet", "CFO", "mSalesToMarketCap"]
    cdx = pd.DataFrame(columns=cdx_cols)
    cdx.loc[0] = 0
    cdx["source"] = "LIVEA"
    cdx["date"] = "2019-01-01"
    bm = pd.DataFrame(columns=bm_cols)
    bm.loc[0] = 0
    bm["source"] = "LIVEA"
    bm["date"] = "2019-01-01"
    return {"cdx_df": cdx, "BoMetric_df": bm,
            "Tickers_df": pd.DataFrame({"symbol": ["LIVEA"],
                                        "exchangeShortName": ["NYSE"]})}


def _registry(symbol="ZZZ", entity_id="ZZZ", exchange="NASDAQ",
              ipo="2010-01-01", delisted="2022-06-30"):
    r = pd.DataFrame({"symbol": [symbol], "entity_id": [entity_id],
                      "exchange": [exchange], "ipoDate": [ipo], "delistedDate": [delisted]})
    r["ipoDate"] = pd.to_datetime(r["ipoDate"])
    r["delistedDate"] = pd.to_datetime(r["delistedDate"])
    return r


def test_live_invariant_as_of_none():
    dmdic = _mini_dmdic()
    out, stats = dm.merge_dead_into_dmdic(dmdic, {"ZZZ": _synthetic_entity()},
                                          _registry(), as_of=None)
    assert out is dmdic
    assert stats["merged"] is False


def test_build_produces_live_schema_quarter_start():
    dmdic = _mini_dmdic()
    cdx_cols = list(dmdic["cdx_df"].columns)
    bm_cols = list(dmdic["BoMetric_df"].columns)
    cdx_dead, bm_dead = dm.dead_to_scoring_frames(
        {"ZZZ": _synthetic_entity()}, _registry(), cdx_cols, bm_cols,
        live_sources={"LIVEA"})
    assert list(cdx_dead.columns) == cdx_cols
    assert not cdx_dead.empty
    assert set(cdx_dead["source"]) == {"ZZZ"}
    md = pd.to_datetime(cdx_dead["date"]).dt.day.unique().tolist()
    assert md == [1]  # quarter-START stamp
    assert cdx_dead["price"].notna().any()


def test_collision_prefer_live_skips():
    dmdic = _mini_dmdic()
    cdx_cols = list(dmdic["cdx_df"].columns)
    bm_cols = list(dmdic["BoMetric_df"].columns)
    reg = _registry(symbol="LIVEA", entity_id="LIVEA")
    cdx_dead, _ = dm.dead_to_scoring_frames(
        {"LIVEA": _synthetic_entity(symbol="LIVEA")}, reg, cdx_cols, bm_cols,
        live_sources={"LIVEA"}, collision="prefer_live")
    assert cdx_dead.empty
    assert cdx_dead.attrs["build_stats"]["skipped_collision"] == 1


def test_inf_scrub_parity_with_live():
    """A zero-denominator inf in a dead row must end up NaN, exactly as forceNumOnDf
    (the live post-ingest scrub) turns inf->NaN."""
    dmdic = _mini_dmdic()
    cdx_cols = list(dmdic["cdx_df"].columns)
    bm_cols = list(dmdic["BoMetric_df"].columns)
    ent = _synthetic_entity(zero_mcap_row=0)  # newest quarter has marketCap=0
    _, bm_dead = dm.dead_to_scoring_frames({"ZZZ": ent}, _registry(),
                                           cdx_cols, bm_cols, live_sources=set())
    assert not bm_dead.empty
    num = bm_dead.drop(columns=["date", "source"]).to_numpy(dtype="float64", na_value=np.nan)
    assert not np.isinf(num).any(), \
        "dead frames must be inf-free after fixAfterGetData (live parity)"
    assert bm_dead["mSalesToMarketCap"].isna().any(), \
        "the zero-denominator cell (revenue/0) must be scrubbed to NaN, not survive as inf"
    # parity anchor: the SAME function on a live-like inf frame yields NaN
    live_like = pd.DataFrame({"date": ["2020-01-01"], "source": ["X"],
                              "returnOnAssets": [np.inf]})
    assert gdg.forceNumOnDf(live_like)["returnOnAssets"].isna().all()


def test_floatify_int_and_object_zero_to_float():
    """_floatify coerces BOTH an int64-zero column (PMA/MSW) AND an object column with
    an embedded python int 0 (CDIX) to float64 -- the two real crash cases."""
    df = pd.DataFrame({"date": ["2020-01-01", "2020-04-01"], "symbol": ["X", "X"],
                       "peg_int": np.zeros(2, dtype="int64"),
                       "peg_obj": pd.Series([0.5, 0], dtype="object")})  # python int 0
    assert df["peg_obj"].dtype == object
    out = dm._floatify(df)
    assert str(out["peg_int"].dtype) == "float64" and out["peg_int"].iloc[0] == 0.0
    assert str(out["peg_obj"].dtype) == "float64" and out["peg_obj"].iloc[1] == 0.0
    assert out["date"].dtype == object  # identifier columns untouched


def test_int_zero_peg_builds_without_crash():
    """A dead entity with int64-zero priceEarningsToGrowthRatio (PMA/MSW) must build
    cleanly: int 0 -> 0.0 -> 1/0.0 = inf -> masked by calc_special's np.where."""
    dmdic = _mini_dmdic()
    cdx_cols = list(dmdic["cdx_df"].columns)
    bm_cols = ["date", "source", "PEG"]  # PEG is the calc_special metric at risk
    ent = _synthetic_entity(int_zero_peg=True)
    cdx_dead, bm_dead = dm.dead_to_scoring_frames({"ZZZ": ent}, _registry(),
                                                  cdx_cols, bm_cols, live_sources=set())
    assert not bm_dead.empty and "PEG" in bm_dead.columns
    # the raw statement dtype is float post-build (matches live representation)
    assert str(cdx_dead["priceEarningsToGrowthRatio"].dtype) == "float64"


def test_pit_universe_exchange_matched():
    """Dead names on non-NA1 exchanges must be EXCLUDED; the merged universe = NA1
    live survivors UNION NA1 dead-alive, nothing else."""
    dmdic = _mini_dmdic()  # live survivor LIVEA on NYSE
    reg = pd.DataFrame({
        "symbol": ["DEADNA1", "DEADLSE"], "entity_id": ["DEADNA1", "DEADLSE"],
        "exchange": ["NASDAQ", "LSE"],
        "ipoDate": pd.to_datetime(["2010-01-01", "2010-01-01"]),
        "delistedDate": pd.to_datetime(["2022-06-30", "2022-06-30"])})
    #  tradable=False: synthetic symbols the real price grid has never seen; this test is about
    #  EXCHANGE matching, and the tradable-at-anchor filter has its own tests.
    uni = set(dm.pit_universe(dmdic, reg, as_of="2020-12-31", tradable=False))
    assert "LIVEA" in uni          # NA1 live survivor kept
    assert "DEADNA1" in uni        # NA1 dead-alive included
    assert "DEADLSE" not in uni    # non-NA1 dead EXCLUDED (exchange-matched)


def _merge_content_case(bm_extra_cols, live_values):
    """Merge one synthetic dead entity into a live frame whose BoMetric_df carries
    `bm_extra_cols`, with `live_values` written on the single live row.  Returns the
    SystemExit message, or None when the gate allowed the merge."""
    dmdic = _mini_dmdic()
    bm = dmdic["BoMetric_df"]
    for c in bm_extra_cols:
        bm[c] = live_values.get(c, 0.0)
    dmdic["BoMetric_df"] = bm
    reg = pd.DataFrame({
        "symbol": ["ZZZ"], "entity_id": ["ZZZ"], "exchange": ["NASDAQ"],
        "ipoDate": pd.to_datetime(["2010-01-01"]),
        "delistedDate": pd.to_datetime(["2022-06-30"])})
    try:
        dm.merge_dead_into_dmdic(dmdic, {"ZZZ": _synthetic_entity()}, reg,
                                 as_of="2020-12-31")
    except SystemExit as e:
        return str(e)
    return None


def test_merge_content_gate_scope_is_the_criterion_set():
    """The merge-content gate must refuse on a column the SCORER READS and must NOT
    refuse on a retired one.

    `uIncomeQuality` was retired 2026-07-26 (replaced by `CFOlessEarnings`) but still
    sits in older panels; because the dead side is built by TODAY's code it comes out
    all-NaN there, which the first version of this gate reported as a generation
    mismatch and refused on -- blocking a merge that would have scored FINE, since
    nothing reads the column.  Pin both directions so the scope cannot silently widen
    back to 'every column in the frame'."""
    _b, _m, _d, _u, _s = cdic.getBaseMeanDiffUnitySpecialDicts()
    crit = set(list(_b) + ['m' + k[0].upper() + k[1:] for k in _m]
               + ['d' + k[0].upper() + k[1:] for k in _d]
               + ['u' + k[0].upper() + k[1:] for k in _u] + list(_s))
    assert "uIncomeQuality" not in crit      # retired -> out of scope
    assert "mSalesToMarketCap" in crit       # scored -> in scope

    # (a) RETIRED column all-NaN on the dead side ONLY -> must NOT refuse.
    assert _merge_content_case(["uIncomeQuality"], {"uIncomeQuality": 1.0}) is None

    # (b) SCORED criterion all-NaN on the LIVE side -> MUST refuse, and name it.
    msg = _merge_content_case(["mSalesToMarketCap"], {"mSalesToMarketCap": np.nan})
    assert msg is not None and "mSalesToMarketCap" in msg
    assert "uIncomeQuality" not in msg

    # (c) explicit override proceeds on the same known-invalid basis.
    os.environ["ALLOW_MERGE_CONTENT_MISMATCH"] = "1"
    try:
        assert _merge_content_case(["mSalesToMarketCap"],
                                   {"mSalesToMarketCap": np.nan}) is None
    finally:
        del os.environ["ALLOW_MERGE_CONTENT_MISMATCH"]


@pytest.mark.skipif(not (os.path.exists(REAL_PICKLE) and os.path.exists(DEAD_PICKLE)
                         and os.path.exists(REGISTRY)),
                    reason="real pickles not present (dev-only)")
def test_real_override_none_top20_bit_identical():
    """On the REAL pickle: merging dead names and scoring with universe_override=None
    must reproduce the pre-merge top-20 EXACTLY (dead rows filtered by na1_symbols)."""
    import pickle
    import stage2_pit as s2
    dmdic = pd.read_pickle(REAL_PICKLE)
    with open(DEAD_PICKLE, "rb") as f:
        dead = pickle.load(f)
    reg = dm.load_registry(REGISTRY)
    D = "2020-12-31"
    # SKIP, do not fail, when the real pickle predates the current metric set.  Since
    # 2026-07-26 Stage-1 refuses a panel missing a criterion column (calcScore's schema
    # gate) -- the same posture as the price-basis refusal -- so "bit-identical top-20 on
    # the 07-13 panel" is no longer assertable BY DESIGN.  The test stays valuable for a
    # freshly-fetched panel, so it is skipped with the reason rather than deleted or
    # weakened.
    try:
        base = s2.reproduce_pit_top(dmdic, D, na1_only=True)
    except KeyError as e:
        if "OLDER version of the metric set" in str(e):
            pytest.skip("real pickle predates the current metric set (Stage-1 schema gate): "
                        + str(e)[:120])
        raise
    merged, _ = dm.merge_dead_into_dmdic(dmdic, dead, reg, as_of=D,
                                         entities=list(dead.keys())[:40])
    got = s2.reproduce_pit_top(merged, D, na1_only=True, universe_override=None)
    assert got["top20"] == base["top20"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# --------------------------------------------------------------------------- #
#  2026-12-16: the dead side gets the live input-sanity hook (ATRI)            #
# --------------------------------------------------------------------------- #
def _scaled_entity(pb):
    """A synthetic dead entity whose km marketCap is `pb` x book equity on EVERY row -- the
    ATRI shape at pb=0.003 (FMP serves its marketCap at 1/1000; real P/B ~3)."""
    ent = _synthetic_entity()
    eq = ent["bs"]["totalStockholdersEquity"].to_numpy()
    ent["km"]["marketCap"] = eq * pb
    return ent


def test_dead_build_refuses_the_ATRI_units_error_like_live():
    """marketCap/equity under the live floor (0.02) on every row -> the price-denominated
    cells are REFUSED on the dead side exactly as the live fetch refuses them, and the
    refusal is reported.  Before 2026-12-16 the dead build skipped the hook entirely and
    ATRI ranked #1 of the PIT pool at three anchors on an earnings yield of 6-9."""
    dmdic = _mini_dmdic()
    cdx_cols = list(dmdic["cdx_df"].columns)
    bm_cols = list(dmdic["BoMetric_df"].columns)
    rep = []
    cdx_dead, _ = dm.dead_to_scoring_frames({"ZZZ": _scaled_entity(0.003)}, _registry(),
                                            cdx_cols, bm_cols, live_sources=set(),
                                            sanity_report_out=rep)
    assert not cdx_dead.empty
    assert cdx_dead["marketCap"].isna().all() and cdx_dead["price"].isna().all(), (
        "a 1/1000 market cap must be refused, not scored as the cheapest equity in the pool")
    assert len(rep) == 1 and len(rep[0])
    assert set(rep[0]["relation"]) >= {"price_scale:marketCap_vs_totalStockholdersEquity"}
    assert cdx_dead.attrs["build_stats"]["sanity_refused_sources"] == 1


def test_dead_build_leaves_an_ordinary_valuation_alone():
    """The control: P/B 2 on every row -> nothing refused, prices kept.  The hook abstains on
    contradictions only; it is not a filter on cheapness."""
    dmdic = _mini_dmdic()
    cdx_cols = list(dmdic["cdx_df"].columns)
    bm_cols = list(dmdic["BoMetric_df"].columns)
    rep = []
    cdx_dead, _ = dm.dead_to_scoring_frames({"ZZZ": _scaled_entity(2.0)}, _registry(),
                                            cdx_cols, bm_cols, live_sources=set(),
                                            sanity_report_out=rep)
    assert cdx_dead["marketCap"].notna().all() and cdx_dead["price"].notna().all()
    assert not rep[0]["relation"].astype(str).str.startswith("price_scale").any()


def test_merge_publishes_the_dead_refusal_report_apart_from_the_live_one(monkeypatch):
    #  The refused dead entity is all-NaN on a criterion the one-row live fixture fills, which
    #  is exactly what the merge-content gate exists to refuse; not what this test is about.
    monkeypatch.setenv("ALLOW_MERGE_CONTENT_MISMATCH", "1")
    dmdic = _mini_dmdic()
    dmdic["inputSanityRefusals"] = pd.DataFrame({"source": ["LIVEA"]})
    out, stats = dm.merge_dead_into_dmdic(dmdic, {"ZZZ": _scaled_entity(0.003)},
                                          _registry(), as_of="2018-12-31", listing_grid=None)
    assert stats["sanity_refused_sources"] == 1
    assert set(out["deadInputSanityRefusals"]["source"]) == {"ZZZ"}
    assert list(out["inputSanityRefusals"]["source"]) == ["LIVEA"], (
        "the live restore map must not be polluted with dead rows data_quality never sees")


# --------------------------------------------------------------------------- #
#  2026-12-16: pre-listing rows (TORO) -- two witnesses, never the run alone   #
# --------------------------------------------------------------------------- #
def _pl_cdx(rows):
    """rows: (source, date, price) -> a cdx-like frame."""
    return pd.DataFrame(rows, columns=["source", "date", "price"])


def _grid(sampled, first, venues=("US", "KS")):
    cov = np.array(sorted(pd.to_datetime(sampled)), dtype="datetime64[ns]")
    return ({v: cov for v in venues}, {k: pd.Timestamp(v) for k, v in first.items()})


_YE = ["2018-12-31", "2019-12-31", "2020-12-31", "2021-12-31", "2022-12-30", "2023-12-29"]


def test_TORO_shape_is_convicted_and_its_real_rows_are_kept():
    """Five quarters at one stamped price, then real prices; the grid looked at 2022-12-30
    and found nothing, first prices it 2023-12-29 -> the five rows are pre-listing."""
    q = ["2021-10-01", "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
         "2023-01-01", "2023-04-01", "2023-07-01"]
    cdx = _pl_cdx([("TORO", d, p) for d, p in zip(q, [7.97] * 5 + [1.86, 2.63, 4.05])])
    rows = dm.pre_listing_rows(cdx, _grid(_YE, {"TORO": "2023-12-29"}))
    assert sorted(rows) == [0, 1, 2, 3, 4]


def test_a_repeated_price_on_a_name_the_grid_prices_is_NOT_convicted():
    """THE PPL / NLSN SHAPE.  A leading constant price is common vendor backfill on names
    that demonstrably traded (PPL: 50.89 on 78 rows while the grid prints 20.66 .. 30.96).
    Grid presence acquits: convicting on the run alone ejected ~50 NA1 dead names per anchor,
    mostly heavy losers -- survivorship."""
    q = ["2016-01-01", "2016-04-01", "2016-07-01", "2018-10-01", "2019-01-01"]
    cdx = _pl_cdx([("PPL", d, p) for d, p in zip(q, [50.89] * 4 + [27.0])])
    assert dm.pre_listing_rows(cdx, _grid(_YE, {"PPL": "2018-12-31"})) == []


def test_grid_absence_on_a_date_the_grid_did_not_cover_the_VENUE_is_no_evidence():
    """Stockholm is covered at 2020/2022/2023 only.  A run in 2018-2019 on a name first
    priced 2020-12-31 is NOT convicted: the grid never looked at Stockholm before 2020."""
    cdx = _pl_cdx([("ABC.ST", d, 50.0) for d in ["2018-01-01", "2018-04-01", "2019-01-01"]]
                  + [("ABC.ST", "2020-04-01", 61.0)])
    grid = ({"ST": np.array(pd.to_datetime(["2020-12-31", "2022-12-30"]),
                            dtype="datetime64[ns]")}, {"ABC.ST": pd.Timestamp("2020-12-31")})
    assert dm.pre_listing_rows(cdx, grid) == []


def test_load_listing_grid_marks_a_venue_covered_only_where_it_was(tmp_path):
    p = tmp_path / "g.csv"
    rows = ["date_requested,date_actual,symbol,adjClose"]
    rows += ["2020-12-31,2020-12-31,S%d.ST,1.0" % i for i in range(10)]
    rows += ["2021-12-31,2021-12-31,S0.ST,1.0"]                 # 1 of 10: not covered
    rows += ["2021-12-31,2021-12-31,AAA,1.0", "2020-12-31,2020-12-31,AAA,0.0"]
    p.write_text("\n".join(rows) + "\n")
    covered, first = dm.load_listing_grid([str(p)])
    assert list(covered["ST"]) == [np.datetime64("2020-12-31", "ns")]
    assert first["AAA"] == pd.Timestamp("2021-12-31"), "a non-positive price is not a price"


def test_a_symbol_the_grid_never_priced_is_never_convicted():
    """Grid ABSENCE alone convicts nobody (Korea is 0% covered at year-ends)."""
    cdx = _pl_cdx([("005930.KS", d, 100.0) for d in ["2020-01-01", "2020-04-01"]])
    assert dm.pre_listing_rows(cdx, _grid(_YE, {})) == []


def test_only_the_LEADING_run_counts_and_interior_repeats_are_left_alone():
    q = ["2019-01-01", "2019-04-01", "2019-07-01", "2019-10-01"]
    cdx = _pl_cdx([("X", d, p) for d, p in zip(q, [5.0, 6.0, 6.0, 7.0])])
    assert dm.leading_price_runs(cdx) == {}
    # orientation-free: a newest-first frame finds the same run
    cdx2 = _pl_cdx([("Y", d, p) for d, p in zip(q[::-1], [9.0, 3.0, 3.0, 3.0])])
    assert sorted(dm.leading_price_runs(cdx2)["Y"]) == [1, 2, 3]


def test_drop_pre_listing_rows_removes_both_frames_so_stage1_cannot_read_the_stamp():
    """Stage-1 metrics are precomputed in BoMetric_df, so blanking cdx alone would leave the
    stamped price in every Stage-1 ratio.  Both frames lose the convicted (source, date)."""
    q = ["2022-07-01", "2022-10-01", "2023-01-01"]
    cdx = _pl_cdx([("TORO", d, p) for d, p in zip(q, [7.97, 7.97, 1.86])]
                  + [("KEEP", "2022-07-01", 10.0), ("KEEP", "2022-10-01", 11.0)])
    bm = pd.DataFrame({"source": ["TORO"] * 3 + ["KEEP"] * 2,
                       "date": q + ["2022-07-01", "2022-10-01"], "mEarningsYield": 1.0})
    c2, b2, gone = dm.drop_pre_listing_rows(cdx, bm, _grid(_YE, {"TORO": "2023-12-29"}))
    assert list(c2["source"]) == ["TORO", "KEEP", "KEEP"]
    assert list(zip(b2["source"], b2["date"])) == [("TORO", "2023-01-01"),
                                                   ("KEEP", "2022-07-01"),
                                                   ("KEEP", "2022-10-01")]
    assert len(gone) == 2 and set(gone["source"]) == {"TORO"}


def test_merge_drops_pre_listing_rows_of_a_LIVE_name():
    """TORO is a live-panel name, so the check runs on the MERGED frames, both cohorts."""
    dmdic = _mini_dmdic()
    live = dmdic["cdx_df"]
    extra = pd.DataFrame([dict(live.iloc[0], source="LIVEA", date=d, price=p)
                          for d, p in [("2022-07-01", 7.97), ("2022-10-01", 7.97),
                                       ("2023-01-01", 1.86)]])
    dmdic["cdx_df"] = extra.reset_index(drop=True)
    dmdic["BoMetric_df"] = pd.DataFrame([dict(dmdic["BoMetric_df"].iloc[0], source="LIVEA",
                                              date=d) for d in extra["date"]])
    out, stats = dm.merge_dead_into_dmdic(
        dmdic, {"ZZZ": _synthetic_entity()}, _registry(), as_of="2020-12-31",
        listing_grid=_grid(_YE, {"LIVEA": "2023-12-29"}))
    live_rows = out["cdx_df"][out["cdx_df"]["source"] == "LIVEA"]
    assert list(pd.to_datetime(live_rows["date"])) == [pd.Timestamp("2023-01-01")]
    assert stats["pre_listing_rows_dropped"] == 2 and stats["pre_listing_sources"] == 1


def test_a_long_run_is_not_a_pre_listing_backfill():
    """HTZ / CBL / NE: 50+ rows of one price before a re-emergence on the same ticker.  A
    prospectus carries at most 12 quarters of statements, so a longer run traded as
    something else and is acquitted."""
    q = pd.date_range("2016-01-01", periods=14, freq="QS").strftime("%Y-%m-%d").tolist()
    cdx = _pl_cdx([("HTZ", d, 26.99) for d in q[:13]] + [("HTZ", q[13], 20.0)])
    assert dm.pre_listing_rows(cdx, _grid(_YE, {"HTZ": "2021-12-31"})) == []


def test_a_dead_name_past_its_registry_ipoDate_is_never_convicted():
    """POLY: listed 1994, ticker PLT until 2019, so the grid has no POLY price before 2019.
    For a delisted name the registry ipoDate is the listing test."""
    q = ["2017-01-01", "2017-04-01", "2018-01-01", "2019-04-01"]
    cdx = _pl_cdx([("POLY", d, p) for d, p in zip(q, [31.16, 31.16, 31.16, 40.0])])
    grid = _grid(_YE, {"POLY": "2019-12-31"})
    assert sorted(dm.pre_listing_rows(cdx, grid)) == [0, 1, 2]
    assert dm.pre_listing_rows(cdx, grid, ipo_dates={"POLY": pd.Timestamp("1994-01-20")}) == []


def test_pit_universe_live_side_drops_instrument_lines_from_an_old_panel():
    dmdic = _mini_dmdic()
    dmdic["Tickers_df"] = pd.DataFrame({"symbol": ["LIVEA", "HBANM"],
                                        "name": ["Live A Inc.", "Huntington Bancshares"],
                                        "exchangeShortName": ["NYSE", "NASDAQ"]})
    dmdic["cdx_df"] = pd.concat([dmdic["cdx_df"], dmdic["cdx_df"].assign(source="HBANM")],
                                ignore_index=True)
    assert dm.pit_universe(dmdic, _registry(), as_of="2020-12-31",
                           exchange_filter=dm.ALL_EXCHANGES).count("HBANM") == 0
