"""
Stage-2 point-in-time reproduction (OFFLINE) -- the validation-gate engine.

Reproduces the filter's TWO-STAGE shortlist as-of a historical date D, using
ONLY the saved pickle (no network):
  Stage-1  BoScore  -> top-100 pool   (reuses calcScore.simpleScore_fromDict)
  Stage-2  AggScore -> top-20         (reproduces the metric loop offline, then
           reuses production's EXACT normalizeAndDropNA / weighting / getAggScore)

FIDELITY CHOICES (baked in per the fresh-context pre-mortem):
  * AggScore is a CROSS-SECTIONAL Z-NORMALISED weighted sum over the ~100-name
    pool -- means/stds computed over the pool present at D (postBoRank.py:603),
    THEN weighted (:530-532), THEN summed (getAggScore :620-623). We reuse the
    production functions verbatim so this is exact.
  * The metric loop (postBoRank.py:172-441) is reproduced offline. The only two
    metrics that need live APIs are handled thus:
        - DcfToPrice (w=0.35): DROPPED (no PIT DCF; BoDCF.py is broken). The
          column is simply absent -> not weighted, not summed. Recorded.
        - CycleHeat beta: fixed at 1.0 (production's own API-failure fallback,
          postBoRank.py:419-427).
  * Full-history-as-of-D median (getAves2 over date<=D) + SYNTHETIC price for
    SCORING -- faithful to what the filter itself computes (R5).
  * Column names match production's weight_series keys exactly (the postBm/postNew
    dict keys) so weight_series.get(col,1) never silently defaults (:531).

This module imports the repo's own createDicts / calcScore / postBoRank. Importing
postBoRank pulls in `requests`/`matplotlib` but we NEVER call its API paths.
"""

import sys
import os

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import createDicts as cdic
import calcScore as csf
import postBoRank as pbr
import stage2_metrics as sm
import reporting_period as rp

NA1_EXCHANGES = ["NYSE", "NASDAQ", "TSX"]
DROP_METRICS = ["DcfToPrice"]  # not reconstructable PIT offline

#  Escape hatch for the coverage guard below.  Comma-separated metric names, e.g.
#  ALLOW_OFFLINE_ALL_NAN_METRICS=interestCoverage.  It exists for the one legitimate
#  case -- a pool so thin or so specialised that a metric is genuinely uncomputable for
#  EVERY member (a handful of debt-free names makes `interestCoverage` all-NaN by its own
#  refusal rule, not by a bug).  Same posture as ALLOW_MERGE_CONTENT_MISMATCH: the run
#  proceeds only on a DECLARED, visible override, never silently.
_ALLOW_ALL_NAN_ENV = "ALLOW_OFFLINE_ALL_NAN_METRICS"


def _assert_offline_metric_coverage(out, assigned):
    """REFUSE a metric frame that silently leaves a live-path column empty.

    THIS IS THE CHECK WHOSE ABSENCE LET `interestCoverage` SIT UNDETECTED (N-8).  The
    rule was already written, three lines above the loop -- "A column the live path fills
    and this one leaves all-NaN is a divergence whether or not it currently scores" -- and
    nothing enforced it, so `interestCoverage` (w = 0.0588, 5.9% of the general vector,
    12% NaN live) and `navPerShareGrowth` were 100% NaN in EVERY offline arm ever run.
    Weight is deliberately NOT consulted: a 0-weight column that the live path fills is
    still a divergence, and "it scores 0 today" is exactly the reasoning that hid this.

    Two failure modes, because they are distinguishable and only one is data-dependent:

      (1) NEVER ASSIGNED -- the loop has no `setv` for a column the weight vector
          declares.  Structural, deterministic, independent of the data: this is what
          fires the moment a metric is added to the live scorer (hence to getPostDict,
          hence to `cols`) and not to this loop.  It cannot false-positive.

      (2) ASSIGNED BUT 100% NaN across the pool -- computed, yet every name refused.  On
          a real ~100-name pool that is a broken input column, not a coincidence.  It CAN
          false-positive on a thin/specialised pool, which is what the env override is for.
    """
    if out.empty:
        return
    expected = [c for c in out.columns if c != "source" and c not in DROP_METRICS]
    allowed = {m.strip() for m in os.environ.get(_ALLOW_ALL_NAN_ENV, "").split(",")
               if m.strip()}

    never = [c for c in expected if c not in assigned and c not in allowed]
    if never:
        raise RuntimeError(
            "stage2_pit: the offline Stage-2 metric loop NEVER ASSIGNS %d column(s) that "
            "the live scorer fills: %r.  They are declared in createDicts.getPostDict (so "
            "they carry a weight and are summed into AggScore) and are NOT listed in "
            "stage2_pit.DROP_METRICS, so every offline reproduction would score them as "
            "100%% missing -- silently dead weight in the vector and +1 to every name's "
            "n_missing.  Either compute the metric here in lockstep with its live call "
            "site in postBoRank._compute_ticker_metrics, or add it to DROP_METRICS with "
            "the reason it cannot be reconstructed offline." % (len(never), never))

    all_nan = [c for c in expected
               if c in assigned and c not in allowed
               and pd.to_numeric(out[c], errors="coerce").isna().all()]
    if all_nan:
        raise RuntimeError(
            "stage2_pit: %d Stage-2 column(s) came out 100%% NaN over the whole %d-name "
            "pool: %r.  They ARE computed here, so this is an input/data failure rather "
            "than a missing call -- the metric contributes nothing to AggScore and adds 1 "
            "to every name's n_missing, which is the same silent contamination as a "
            "missing call site.  Fix the input, add the metric to DROP_METRICS, or -- if "
            "this pool genuinely cannot support it -- re-run with %s=%s."
            % (len(all_nan), len(out), all_nan, _ALLOW_ALL_NAN_ENV, ",".join(all_nan)))


def na1_symbols(tickers_df):
    return set(tickers_df.loc[
        tickers_df["exchangeShortName"].isin(NA1_EXCHANGES), "symbol"])


def _sort_newest_first(df):
    """Production relies on newest-first ingestion order for .head(nq); enforce it.

    `date` is snapped to a quarter start, so two reports of one company can share it (177 names
    on the 2026-08-31 panel, SNA for one).  `periodEndDate` then puts the newer one first; a
    frame without that column (BoMetric) keeps its stored order inside a tie.

    THE BACKTEST ONLY.  The live path (postBoRank's and calcScore's own sorts) orders by `date`
    alone; on the 2026-12-15 panel no company has two rows on one date."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if "periodEndDate" not in d.columns:
        return d.sort_values(["source", "date"], ascending=[True, False])
    return (d.assign(_pe=pd.to_datetime(d["periodEndDate"], errors="coerce"))
            .sort_values(["source", "date", "_pe"], ascending=[True, False, False])
            .drop(columns="_pe"))


# --------------------------------------------------------------------------- #
#  PUBLICATION-DATE AVAILABILITY -- the ONE as-of rule for every backtest slice #
# --------------------------------------------------------------------------- #
#  THE LOOK-AHEAD THIS CLOSES (2026-12-16).  `date` in cdx/BoMetric is the quarter START
#  (periodEndDate - date: median 90 days on the 2026-08-31 panel), and every PIT slice kept
#  `date <= D`.  So the quarter ENDING at the anchor -- filed one to three months later --
#  was scored as if known on the anchor day.  Measured on the pool name-anchors with a real
#  filing date, the newest row used was filed AFTER the anchor in 87.8% of cases (85-90%
#  per anchor; MRVI 2022-Q4, filed 2023-02-28, scored at 2022-12-30).  At the 2022-12-30
#  and 2023-12-29 anchors the newest row's period had not even ENDED (period end Dec 31).
#
#  THE RULE.  A row is usable at D only if it was public by D:
#      available = fillingDate          when it is real, i.e. strictly AFTER periodEndDate;
#                = periodEndDate + lag  otherwise (missing, or a placeholder on/before the
#                                       period end -- 73.8% of rows on the 08-31 panel; 17%
#                                       on US names, 92-100% on every other venue; every
#                                       delisted-name row, whose filing date is a lag-0
#                                       placeholder by construction).
#  THE LAG, from the observed REAL filing lags (fillingDate - periodEndDate > 0, 08-31
#  panel): quarterly n=66,870, p50 38 / p90 62 / p95 79 / p99 135 days -- almost all US
#  10-Q/10-K filers, the fastest population there is, so the conservative choice sits above
#  p95: 90 days.  Semiannual n=607 only, p50 71 / p75 123 (the tail beyond is the annual
#  totals split in two, not a filing lag): 120 days, which is also the EU annual-report
#  deadline (a semiannual row's period end is a fiscal year end half the time).  Unknown
#  cadence takes the longer lag.
#  periodEndDate missing -> the row's `date` + 91 days stands in for it.
#  LIVE IS UNTOUCHED: the live run scores everything fetched, which is correct for today.
AVAILABILITY_LAG_DAYS = {"quarterly": 90, "semiannual": 120}
AVAILABILITY_LAG_DEFAULT = 120
AVAILABLE_DATE_COLUMN = "availableDate"


def available_date(cdx):
    """Series aligned to `cdx`: the date each row became public (see the rule above)."""
    date = pd.to_datetime(cdx["date"], errors="coerce")
    pe = (pd.to_datetime(cdx["periodEndDate"], errors="coerce")
          if "periodEndDate" in cdx.columns else pd.Series(pd.NaT, index=cdx.index))
    pe = pe.fillna(date + pd.Timedelta(days=91))
    fd = (pd.to_datetime(cdx["fillingDate"], errors="coerce")
          if "fillingDate" in cdx.columns else pd.Series(pd.NaT, index=cdx.index))
    freq = (cdx["reportingFrequency"].astype(str) if "reportingFrequency" in cdx.columns
            else pd.Series("", index=cdx.index))
    lag = freq.map(AVAILABILITY_LAG_DAYS).fillna(AVAILABILITY_LAG_DEFAULT).astype(int)
    fallback = pe + pd.to_timedelta(lag, unit="D")
    return fd.where(fd > pe, fallback)


def slice_available(bm, cdx, D):
    """(bm_pit, cdx_pit) -- the rows of BOTH frames that were public at D.

    THE ONE FUNCTION every backtest slice goes through.  BoMetric rows carry no filing
    fields, so each takes the availability of its cdx row, matched on (source, date); a
    (source, date) with several cdx rows takes the LATEST of them (conservative), and a
    BoMetric row with no cdx row is dropped -- it cannot be shown to have been public.
    `bm` may be None (callers that only need cdx).  Inputs are not modified.
    """
    D = pd.Timestamp(D)
    c = cdx.copy()
    c["date"] = pd.to_datetime(c["date"], errors="coerce")
    avail = (pd.to_datetime(c[AVAILABLE_DATE_COLUMN], errors="coerce")
             if AVAILABLE_DATE_COLUMN in c.columns else available_date(c))
    cdx_pit = c[(avail <= D).values]
    if bm is None:
        return None, cdx_pit
    keymax = (pd.DataFrame({"_s": c["source"].astype(str).values,
                            "_d": c["date"].values, "_a": avail.values})
              .groupby(["_s", "_d"], as_index=False)["_a"].max())
    b = bm.copy()
    b["date"] = pd.to_datetime(b["date"], errors="coerce")
    k = pd.DataFrame({"_s": b["source"].astype(str).values, "_d": b["date"].values})
    ba = k.merge(keymax, on=["_s", "_d"], how="left")["_a"]
    return b[(ba <= D).fillna(False).values], cdx_pit


def _stage2_metric_loop_offline(bstop, cdxtop, nq=16, reasons=None):
    """Offline reproduction of postBoScoreRanking's per-ticker metric loop
    (postBoRank.py:98-441), minus DcfToPrice, with beta=1.0 for CycleHeat.

    `reasons`: optional dict, filled {(source, column): reason} for the unusual-earnings pair
    exactly as the live loop fills `nan_reasons` ('' = computed) -- delta review D-2.

    Returns postScoreMetric_df with columns = getPostDict keys (minus dropped)
    + 'source', matching production column names exactly.
    """
    postBm, postNew = cdic.getPostDict()
    cols = ["source"] + list(postBm.keys()) + list(postNew.keys())
    cols = [c for c in cols if c not in DROP_METRICS]
    out = pd.DataFrame(columns=cols)
    out["source"] = bstop["source"].values

    cdxtop = cdxtop.copy()
    # pool-level marketCap quartile code (stage2_metrics.add_mcap_quants)
    cdxtop["mcapQuants"] = sm.add_mcap_quants(cdxtop)
    # PER-SOURCE REPORTING FREQUENCY -- LOCKSTEP with postBoRank.postBoScoreRanking
    # (review H4, 2026-07-25).  Without this the PIT reproduction inherited the new
    # DEFAULTS (Altman full-year sums, Graham EPS_ttm) but NOT the rpy branching, so it
    # was a HYBRID: neither the old nor the new scorer, and non-comparable to live for
    # the 14.4% of names that report semi-annually -- on the very path that produces the
    # charter PRIMARY >=60% beat-rate criterion.
    freq_map = rp.frequency_by_source(cdxtop)

    #  Every column this loop actually writes.  Read by _assert_offline_metric_coverage
    #  to tell "no call site" (structural) from "computed but all refused" (data).
    assigned = set()

    for ticker in bstop["source"]:
        tempcdx = cdxtop.loc[cdxtop["source"] == ticker]
        if tempcdx.empty:
            continue
        _rpy = rp.rows_per_year(freq_map, ticker)
        tempfcf = tempcdx.freeCashFlow
        tempshares = tempcdx.weightedAverageShsOut
        tempmcapQuants = tempcdx.mcapQuants.iloc[0]

        def setv(col, val):
            assigned.add(col)
            out.loc[out["source"] == ticker, col] = val

        # ---- postBmRankingDict metrics ----
        for key1 in postBm:
            setv(key1, sm.postbm_metric(key1, postBm[key1]["eqMet"], tempcdx, nq,
                                        rpy=_rpy))

        # ---- postNewRankingDict metrics (shared with production via stage2_metrics) ----
        #  `tempcdx=` -- the NAME-level calendar-gap test (nan_policy) needs the dates, and
        #  this is a SCORING path, so it must be in lockstep with production's call site.
        setv("freeCashFlowYield", sm.free_cash_flow_yield(tempfcf, tempcdx.marketCap,
                                                         nq, rpy=_rpy, tempcdx=tempcdx))
        setv("freeCashFlowPerShareGrowth",
             sm.free_cash_flow_per_share_growth(tempfcf, tempshares, nq, rpy=_rpy,
                                                tempcdx=tempcdx))
        # DcfToPrice: DROPPED offline (no point-in-time DCF; weight 0 in the live vector)
        setv("marketCapRevQuants", tempmcapQuants)
        setv("tbVpRatio", sm.tbv_p_ratio(tempcdx, nq, rpy=_rpy))
        setv("BoScore", float(bstop.loc[bstop["source"] == ticker, "score"].iloc[0]))
        # EPStoEPSmean: baseline window = stage2_metrics.EPS_MEAN_BASE_NQ (28 quarters), NOT
        # the ambient `nq` (16) -- see the note at the live site (postBoRank). Passing rpy
        # keeps the offline baseline in LOCKSTEP with live for semi-annual filers; omitting
        # it would give the offline path an unscaled 28-row (14-year) baseline for them.
        setv("EPStoEPSmean", sm.eps_to_eps_mean(tempcdx, rpy=_rpy))
        setv("priceGrowth", sm.price_growth(tempcdx, nq, rpy=_rpy))
        setv("Altman-Z", sm.altman_z(tempcdx, rpy=_rpy))
        setv("Piotroski", sm.piotroski(tempcdx, rpy=_rpy))
        # LOCKSTEP with the live scorer (E-2, 2026-08-04): the two Piotroski components
        # extracted as standalone FIN-1 metrics.  They are w = 0.000 in the general vector,
        # so omitting them here would be score-neutral for the general PIT reproduction --
        # and that is exactly the reasoning that let past divergences hide.  A column the
        # live path fills and this one leaves all-NaN is a divergence whether or not it
        # currently scores.
        setv("shareCountChange", sm.share_count_change(tempcdx, rpy=_rpy))
        setv("longTermDebtChange", sm.long_term_debt_change(tempcdx, rpy=_rpy))
        # LOCKSTEP with postBoRank._compute_ticker_metrics (N-8, 2026-08-13).  Both
        # were missing here from the day they were added live (2026-08-06), so they were
        # 100% NaN offline while live runs them at 12% / 3% NaN -- and `interestCoverage`
        # carries w = 0.0588, i.e. 5.9% of the general vector, so EVERY offline arm built
        # on this loop scored with that share of the weight vector dead and n_missing
        # inflated by 2 for every name.  Both legs of each are in `cdx_df`
        # (operatingIncome / interestExpense / bookValuePerShare), so neither needs an
        # approximation: same shared function, same nq, same rpy as the live call.
        setv("interestCoverage", sm.interest_coverage(tempcdx, nq, rpy=_rpy))
        setv("navPerShareGrowth", sm.nav_per_share_growth(tempcdx, nq, rpy=_rpy))
        # CycleHeat: the SAME shared function the live scorer uses.  Its canonical
        # EPS prep (stage2_metrics.prepare_eps_series) collapses duplicate-dated
        # (restated) quarters to the last-ingested figure, so the live and offline
        # paths now agree by construction -- including on the previously-divergent
        # ILMN-type restatement names.
        # rpy passed for LOCKSTEP with live postBoRank (fix 2026-07-30): the window is
        # frequency-scaled, so omitting it here would silently re-introduce the
        # 2x-calendar-span divergence for semi-annual filers in the offline path.
        setv("CycleHeat", sm.cycleheat(tempcdx, rpy=_rpy))
        # LOCKSTEP with postBoRank._compute_ticker_metrics (2026-12-16): the unusual-earnings
        # pair, same shared functions.  `tempcdx` here holds only the rows public at the anchor
        # (slice_available), so the trailing year and the short-history fill are both
        # point-in-time without the metric itself filtering anything.
        #  RAW vs SCORED (delta review D-2): the same helper as the live loop -- the scoring
        #  value (fill when unmeasurable) goes into this frame; the reason is threaded out.
        for _ue_col in sm.UE_SCORING_FILL_COLUMNS:
            _ue_v, _ue_raw, _ue_why = sm.ue_metric_for_scoring(_ue_col, tempcdx)
            setv(_ue_col, _ue_v)
            if reasons is not None:
                reasons[(ticker, _ue_col)] = _ue_why

    #  Enforce the rule stated in the comment block above rather than trusting it.
    _assert_offline_metric_coverage(out, assigned)
    return out


def reproduce_pit_top(dmdic, D, na1_only=True, nq_stage1=8, nq_stage2=16,
                      topn_stage1=100, topn_final=20, cycleheat_beta=1.0,
                      boscore_noise=0.0, price_noise_frac=0.0, rng=None,
                      universe_override=None, weight_override=None,
                      dedup_issuers=True, apply_stage1_veto=False,
                      apply_flag_filter=None, general_order=None):
    """Full PIT reproduction as-of date D. Returns a result dict.

    Controlled-noise hooks (for the churn diagnostic, both default OFF):
      boscore_noise   : std of Gaussian added to each BoScore before the top-100
                        cut -> isolates the QUANTIZATION / pool-boundary-flip
                        channel (Stage-1 -> pool membership).
      price_noise_frac: multiplicative Gaussian noise on the NEWEST quarter's
                        synthetic price & marketCap per name -> isolates the
                        Stage-2 price-metric channel (pool held fixed).

    universe_override : optional iterable of `source` values defining the as-of-D
                        universe.  DEFAULT None -> exactly today's behaviour
                        (na1_symbols(Tickers_df) when na1_only).  When supplied (the
                        SURVIVORSHIP-CLEAN path: dead names merged in via
                        dead_merge.merge_dead_into_dmdic, universe from its
                        `pit_universe`), it REPLACES the na1 filter so dead-but-
                        alive-at-D names are scored.  The live path (override=None)
                        is bit-for-bit unchanged.

    weight_override   : optional {metric_name: weight} dict merged over the default
                        getPostDict weight vector (mirrors postBoRank.py:107-108's
                        cohort-weight hook).  DEFAULT None -> default weights, live
                        path bit-for-bit unchanged.  Used by the scoring-comparison
                        grid to run an equal-weight variant (all metric weights = 1).

    apply_stage1_veto : run the Stage-1 SOLVENCY VETO between Stage-1 and Stage-2, the way
                        production does (`postBo.py`).  **THIS PATH NEVER DID.**  Nothing under
                        `baseline_tools/` referenced `stage1_veto` at all, so every PIT number
                        this project has produced -- beat-rate, loss diagnostics, depth x
                        horizon grid, the four-cell measurement -- graded a filter WITHOUT the
                        CEO gates.  A backtest that never runs the gates cannot show what a
                        gate does: the veto could be tightened or loosened and every number
                        would be identical.

                        DEFAULT False, DELIBERATELY, and this is a judgement rather than
                        timidity.  `reproduce_pit_top` has many callers -- the tuner,
                        `skill_baseline`, `validate_gate`, `tune_run` -- and
                        `tune_run.validate_finish` ABORTS the tuner when its cached fast
                        finish() diverges from this function ("cached finish() diverges from
                        reproduce_pit_top -- not faithful").  The fast path does NOT veto, so
                        flipping this default ON would abort the tuner on any panel where the
                        veto can actually run -- precisely when the CEO is about to retune
                        weights and gates.  So the default keeps every existing caller
                        BIT-FOR-BIT unchanged, and the BACKTEST path turns it on explicitly
                        (`depth_horizon_grid.rank_all_anchors(stage1_veto=True)`), which is the
                        instrument that is supposed to judge gates.  Whether the tuner and
                        `skill_baseline` should also veto is a real question, and an open one
                        -- it is NOT answered by this parameter defaulting False.

                        POINT-IN-TIME BY CONSTRUCTION.  The veto is handed `bm_pit`/`cdx_pit`,
                        which are already public-by-D (`slice_available`), so `stage1_veto._evaluate` -- which
                        simply sorts newest-first and takes `head(WINDOW_ROWS)` of whatever it
                        is given -- can only ever see the eight newest rows AVAILABLE AT D, the
                        same rows Stage-1 scored from.  It has no independent data source and no
                        as-of parameter of its own, so PIT-safety is entirely a property of the
                        frame passed in.  Handing it `bm`/`cdx` (all dates) instead would be the
                        `dollarvol_floor` look-ahead again -- a present-day fact applied to a
                        historical pool -- which is why `test_stage1_veto_pit` pins BOTH that
                        the call site passes the PIT frames AND that a planted future row cannot
                        change a verdict.

                        BEFORE the head(topn_stage1) cut, matching production: `postBo.py`
                        vetoes `general_scores` at its line 567 and cuts `head(100)` at 686, so
                        an ejected name lets the next name PROMOTE into the pool rather than
                        leaving a hole.

    dedup_issuers     : collapse same-issuer lines in the ranked pool, keeping the
                        HIGHEST-RANKED line per issuer, BEFORE the head(topn_final)
                        cut (CEO standing principle: no duplicate issuers in the
                        emitted top-N -- the TFPM/TFPM.TO case).  Reuses
                        carveOut.dedup_ranked (same issuer-fingerprint as the carve).
                        DEFAULT True.  It shapes ONLY the emitted `top20`; the returned
                        `pool_after_norm` is the UNDEDUPED full pool (so the tune's
                        validate_finish / bit-for-bit anchor is unaffected).  Set False
                        to reproduce the pre-dedup top-N.  The pre-dedup top-N is always
                        returned as `top20_predupe`, and the dropped lines as
                        `issuer_dupes_dropped`, for the slot-change audit.

    apply_flag_filter : the production FLAG FILTER (`flag_filter`, CEO 2026-12-21) on the
                        Stage-1 top-N, AFTER the cut, NO refill.  DEFAULT None = follow the
                        production basis: ON iff `apply_stage1_veto` and
                        `flag_filter.ENABLED`, so the un-vetoed legacy path stays bit-for-bit
                        unchanged.  When it runs, the result also carries `flag_filter`
                        (the report) and `stage2_pool` (the survivors); `stage1_top100` stays
                        the pre-filter cut.  NOT mirrored: the CSV and the log line (a
                        backtest writes no run evidence).  A filter that cannot measure
                        RAISES here (`flag_filter.FlagFilterError`) rather than degrading.
                        CONDITION DIFFERS FROM PRODUCTION (review L4): postBo filters
                        whenever `flag_filter.ENABLED`, even if its veto was off or raised;
                        this path filters only on the vetoed basis.  They agree on the
                        shipped configuration (both switches ON).  Vetoed callers
                        (`depth_horizon_grid`, `skill_baseline` with the veto) now get
                        filtered numbers, stamped FLAG-FILTERED in `basis` (review L5).

    general_order : the production LIST ORDER (`list_order`, 2026-12-22), one of its three
                        settings.  DEFAULT None = follow the production basis, exactly like
                        `apply_flag_filter`: `list_order.GENERAL_ORDER` on the vetoed path,
                        AggScore on the un-vetoed legacy path, which stays bit-for-bit
                        unchanged.  When it is not OLD_FILTER3, `postRank`, `pool_after_norm`,
                        `top20_predupe` and `top20` are all in that order, `basis` names it, and
                        `aggscore_order` keeps Stage-2's own order.  The stage-1 score used is
                        the one that made the cut, `boscore_noise` included; the new filter 3
                        reads `cdx_pit`, so only rows public at D.
    """
    D = pd.Timestamp(D)
    if rng is None:
        rng = np.random.default_rng(0)
    bm = dmdic["BoMetric_df"].copy()
    cdx = dmdic["cdx_df"].copy()
    bm["date"] = pd.to_datetime(bm["date"], errors="coerce")
    cdx["date"] = pd.to_datetime(cdx["date"], errors="coerce")

    universe = None
    if universe_override is not None:
        # SURVIVORSHIP-CLEAN path: membership already resolved (live survivors + dead
        # entities alive_as_of D) upstream; do NOT apply the na1 survivor filter, which
        # would drop the dead names we just merged in.
        universe = set(universe_override)
        bm = bm[bm["source"].isin(universe)]
        cdx = cdx[cdx["source"].isin(universe)]
    elif na1_only:
        universe = na1_symbols(dmdic["Tickers_df"])
        bm = bm[bm["source"].isin(universe)]
        cdx = cdx[cdx["source"].isin(universe)]

    #  Publicly available at D -- not merely period-started by D (see slice_available).
    _bm_av, _cdx_av = slice_available(bm, cdx, D)
    bm_pit = _sort_newest_first(_bm_av)
    cdx_pit = _sort_newest_first(_cdx_av)
    if bm_pit.empty:
        return None

    # optional: jitter the newest-quarter price/marketCap (daily-input channel)
    if price_noise_frac > 0:
        idx_newest = cdx_pit.groupby("source", sort=False).head(1).index
        for col in ("price", "marketCap"):
            if col in cdx_pit.columns:
                mult = 1.0 + rng.normal(0.0, price_noise_frac, size=len(idx_newest))
                cdx_pit.loc[idx_newest, col] = cdx_pit.loc[idx_newest, col].values * mult

    # ---- Stage-1: BoScore (production function, offline) ----
    meandic = csf.getAves2(bm_pit)
    bmav, bmda = meandic["BoMetric_ave"], meandic["BoMetric_dateAve"]
    # LOCKSTEP with live postBo: Stage-1 frequency comes from cdx (the `period` carrier),
    # never from BoMetric_df (review S3).
    BoScore_df = csf.simpleScore_fromDict(bm_pit, bmav, bmda, nq_stage1,
                                         freq_map=rp.frequency_by_source(cdx_pit))
    if boscore_noise > 0:
        BoScore_df = BoScore_df.copy()
        BoScore_df["score"] = (BoScore_df["score"].astype(float)
                               + rng.normal(0.0, boscore_noise, size=len(BoScore_df)))
    BoScore_df = BoScore_df.sort_values("score", ascending=False)

    #  ---- STAGE-1 SOLVENCY VETO -- the gate production applies and this path did not ----
    #  BEFORE the head() cut, so an ejection PROMOTES the next name (production order).
    #  `bm_pit`/`cdx_pit` are the `date <= D` frames, which is what makes this PIT-safe;
    #  see the `apply_stage1_veto` note in the docstring.
    veto_report = None
    basis = "un-vetoed"
    if apply_stage1_veto:
        import stage1_veto as sv
        #  `cdx_df` is for the AD-HOC BUCKET ONLY and reaches no verdict (production passes it
        #  for the same reason).  No `penalty_book`: the soft penalty bucket lowers Stage-2
        #  scores and is a SEPARATE production behaviour this path still does not reproduce --
        #  a KNOWN remaining divergence, recorded rather than silently skipped.
        BoScore_df, veto_report = sv.apply_veto(
            BoScore_df, bm_pit, pool_label="general", cdx_df=cdx_pit)
        if not veto_report.get("enabled"):
            basis = "un-vetoed (veto disabled)"
        elif not veto_report.get("applies"):
            #  A panel that predates the veto columns DECLINES rather than gating.  "declined"
            #  and "found nothing to eject" are completely different statements and must never
            #  print as the same number.
            miss = veto_report.get("missing_columns") or []
            basis = ("un-vetoed (veto DECLINED: panel missing %s)" % ", ".join(miss)
                     if miss else "un-vetoed (veto not applicable to this pool)")
        else:
            basis = "VETOED (stage-1 solvency gate applied, %d ejected)" % (
                veto_report.get("n_ejected", 0))

    BoS_top = BoScore_df.head(topn_stage1).reset_index(drop=True)
    stage1_top = BoS_top["source"].tolist()

    #  ---- THE FLAG FILTER -- production order: AFTER the head() cut, NO refill ----
    #  Mirrors postBo (CEO, 2026-12-21).  Tied to the PRODUCTION-BASIS switch: it runs only on
    #  the vetoed path (`apply_stage1_veto=True`), so every legacy un-vetoed reproduction and
    #  its bit-for-bit anchors are untouched, and `flag_filter.ENABLED = False` turns it off
    #  here exactly as it does in production.  `apply_flag_filter` overrides either way.
    #  `bm_pit`/`cdx_pit` are the `date <= D` frames, so the thin-history count and the cover
    #  are as-of D.  `stage1_top100` below stays the PRE-filter cut (what Stage-1 chose);
    #  `stage2_pool` is what Stage-2 scored.
    import flag_filter as ffl
    if apply_flag_filter is None:
        apply_flag_filter = bool(apply_stage1_veto and ffl.ENABLED)
    flag_filter_report = None
    if apply_flag_filter:
        BoS_top, flag_filter_report = ffl.apply(BoS_top, bm_pit, cdx_pit, pool_label="general",
                                                verbose=False)
        BoS_top = BoS_top.reset_index(drop=True)
        basis = "%s; FLAG-FILTERED (%d dropped, no refill)" % (
            basis, flag_filter_report["n_dropped"])

    # ---- Stage-2: AggScore over the pool ----
    cdxtop = cdx_pit[cdx_pit["source"].isin(BoS_top["source"])].reset_index(drop=True)
    psm = _stage2_metric_loop_offline(BoS_top, cdxtop, nq=nq_stage2)

    # reuse production normalization + weighting + aggregation (exact)
    psm_norm, outliers = pbr.normalizeAndDropNA(psm)
    postBm, postNew = cdic.getPostDict()
    weight_series = {**{k: postBm[k]["w"] for k in postBm},
                     **{k: postNew[k]["w"] for k in postNew}}
    # Optional weight override (mirrors postBoRank.py:107-108's cohort-weight hook).
    # weight_override=None leaves the default vector -> the live path is bit-identical.
    if weight_override:
        weight_series = {**weight_series, **weight_override}
    weighted = psm_norm.drop("source", axis=1)
    for col in weighted.columns:
        weighted[col] = psm_norm[col].values * weight_series.get(col, 1)
    psmdf_norm = pd.concat(
        [psm_norm[psm_norm.columns.difference(weighted.columns)], weighted], axis=1)
    postRank = pbr.getAggScore(psmdf_norm)

    #  ---- THE PUBLISHED ORDER -- production position: after AggScore, before the dedup ----
    import list_order as lo
    if general_order is None and not apply_stage1_veto:
        general_order = lo.OLD_FILTER3
    general_order = lo.setting(general_order)
    aggscore_order = None
    if general_order != lo.OLD_FILTER3:
        aggscore_order = postRank["source"].tolist()
        ref = (lo.build_reference(BoScore_df, BoS_top["source"].tolist(), cdx_pit)
               if general_order == lo.NEW_FILTER3 else ())
        postRank = lo.publish(postRank, lo.stage1_scores(BoS_top), general_order, *ref)
        basis = "%s; %s" % (basis, "NEW FILTER-3 ORDER" if lo.order_of(postRank) == lo.NEW_FILTER3
                            else "STAGE-1 ORDER" + (" (FALLBACK: new filter 3 failed)"
                                                    if lo.fallback_reason(postRank) else ""))

    ranked_sources = postRank["source"].tolist()
    top20_predupe = ranked_sources[:topn_final]
    dedup_dropped = []
    if dedup_issuers:
        # Reuse the carve-out's issuer-fingerprint grouping; keep the highest-ranked
        # line per issuer BEFORE the head cut (CEO: no duplicate issuers in the top-N).
        # Use the UNIVERSE-filtered FULL cdx (all dates), NOT the date<=D slice: issuer
        # identity is a STRUCTURAL fact, and the fingerprint keys on EXACT shares +
        # near-equal fundamentals. A PIT slice breaks it on trivial reporting drift --
        # e.g. buy2022 TFPM vs TFPM.TO have identical revenue/NI/TA but shares differing
        # by 0.001% (1,563 of 155.8M) as-of-2022, escaping every edge; on full history
        # the share counts match exactly and edge C catches the dual-listing. This is
        # NOT return-inflating lookahead: it only collapses same-issuer lines to one
        # slot, never touches a score or a return.
        import carveOut as _co
        tdf = dmdic.get("Tickers_df")
        _cols = getattr(tdf, "columns", [])
        names = (dict(zip(tdf["symbol"], tdf["name"]))
                 if tdf is not None and "symbol" in _cols and "name" in _cols else {})
        deduped, dedup_dropped = _co.dedup_ranked(ranked_sources, cdx, names)
    else:
        deduped = ranked_sources
    top20 = deduped[:topn_final]
    out = {
        "date": str(D.date()),
        "na1_only": na1_only,
        "cycleheat_beta": cycleheat_beta,
        "dropped_metrics": DROP_METRICS,
        "stage1_top100": stage1_top,
        "pool_after_norm": postRank["source"].tolist(),   # UNDEDUPED (validate_finish anchor)
        "top20": top20,
        "top20_predupe": top20_predupe,
        "issuer_dupes_dropped": dedup_dropped,
        "postRank": postRank,
        "universe_size": (len(universe) if universe else cdx["source"].nunique()),
        #  WHICH BASIS THIS RESULT IS ON.  Every historical figure this project has published
        #  was un-vetoed, so a number carrying no basis is ambiguous and a vetoed number
        #  compared against an un-vetoed one is simply wrong.  Stamped here, at the source.
        "basis": basis,
        "stage1_veto": veto_report,
    }
    if flag_filter_report is not None:
        #  Only when the filter ran, so an unfiltered result dict is unchanged.
        out["flag_filter"] = flag_filter_report
        out["stage2_pool"] = BoS_top["source"].tolist()
    if aggscore_order is not None:
        #  Only when AggScore did not set the order, for the same reason.
        out["aggscore_order"] = aggscore_order
    return out


def prepare_pit(dmdic, D, na1_only=True):
    """PIT-filtered, newest-first bm/cdx frames as-of D (the slow-agnostic prep)."""
    D = pd.Timestamp(D)
    bm = dmdic["BoMetric_df"].copy()
    cdx = dmdic["cdx_df"].copy()
    bm["date"] = pd.to_datetime(bm["date"], errors="coerce")
    cdx["date"] = pd.to_datetime(cdx["date"], errors="coerce")
    if na1_only:
        u = na1_symbols(dmdic["Tickers_df"])
        bm = bm[bm["source"].isin(u)]
        cdx = cdx[cdx["source"].isin(u)]
    _bm_av, _cdx_av = slice_available(bm, cdx, D)
    return _sort_newest_first(_bm_av), _sort_newest_first(_cdx_av)


def stage1_boscore(bm_pit, nq_stage1=8, cdx_pit=None):
    """Stage-1 BoScore over the full PIT universe (the EXPENSIVE step; cache it).

    cdx_pit: pass it so Stage-1 reads the `period`-derived frequency map, in LOCKSTEP
    with live postBo (review S3).  Omitting it falls back to cadence on bm_pit, which is
    the pre-2026-07-26 behaviour and is flagged rather than silent."""
    meandic = csf.getAves2(bm_pit)
    if cdx_pit is None:
        print("stage1_boscore: no cdx_pit passed -- Stage-1 frequency falls back to "
              "BoMetric cadence, NOT the authoritative `period` field (review S3).",
              flush=True)
    bs = csf.simpleScore_fromDict(bm_pit, meandic["BoMetric_ave"],
                                  meandic["BoMetric_dateAve"], nq_stage1,
                                  freq_map=(rp.frequency_by_source(cdx_pit)
                                            if cdx_pit is not None else None))
    return bs.sort_values("score", ascending=False).reset_index(drop=True)


def stage2_top(BoScore_df, cdx_pit, nq_stage2=16, topn_stage1=100, topn_final=20,
               boscore_noise=0.0, price_noise_frac=0.0, rng=None):
    """Cheap Stage-2 from a cached Stage-1 BoScore (+ optional noise channels)."""
    if rng is None:
        rng = np.random.default_rng(0)
    bs = BoScore_df
    if boscore_noise > 0:
        bs = bs.copy()
        bs["score"] = bs["score"].astype(float) + rng.normal(0.0, boscore_noise, len(bs))
        bs = bs.sort_values("score", ascending=False)
    BoS_top = bs.head(topn_stage1).reset_index(drop=True)

    cdxtop = cdx_pit[cdx_pit["source"].isin(BoS_top["source"])].reset_index(drop=True)
    if price_noise_frac > 0:
        idx_newest = cdxtop.groupby("source", sort=False).head(1).index
        for col in ("price", "marketCap"):
            if col in cdxtop.columns:
                mult = 1.0 + rng.normal(0.0, price_noise_frac, size=len(idx_newest))
                cdxtop.loc[idx_newest, col] = cdxtop.loc[idx_newest, col].values * mult

    psm = _stage2_metric_loop_offline(BoS_top, cdxtop, nq=nq_stage2)
    psm_norm, _ = pbr.normalizeAndDropNA(psm)
    postBm, postNew = cdic.getPostDict()
    ws = {**{k: postBm[k]["w"] for k in postBm}, **{k: postNew[k]["w"] for k in postNew}}
    w = psm_norm.drop("source", axis=1)
    for col in w.columns:
        w[col] = psm_norm[col].values * ws.get(col, 1)
    psmdf = pd.concat([psm_norm[psm_norm.columns.difference(w.columns)], w], axis=1)
    return pbr.getAggScore(psmdf).head(topn_final)["source"].tolist()


def overlap_report(repro_top20, real_top20, universe_present):
    """Overlap of repro vs real top-20, with survivorship ceiling."""
    rset, realset = set(repro_top20), set(real_top20)
    inter = rset & realset
    present = [s for s in real_top20 if s in universe_present]
    ceiling = len(present)
    return {
        "overlap_n": len(inter),
        "overlap_pct": 100.0 * len(inter) / len(real_top20),
        "ceiling_n": ceiling,
        "ceiling_pct": 100.0 * ceiling / len(real_top20),
        "overlap_vs_ceiling_pct": (100.0 * len(inter) / ceiling) if ceiling else float("nan"),
        "matched": sorted(inter),
        "missed_present": sorted([s for s in present if s not in rset]),
        "missed_absent": sorted([s for s in real_top20 if s not in universe_present]),
        "extra": sorted([s for s in repro_top20 if s not in realset]),
    }
