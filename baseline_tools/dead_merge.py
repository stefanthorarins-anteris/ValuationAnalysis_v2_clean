"""
Dead-name MERGE into the scored universe  (survivorship-clean scoring, OFFLINE).

PURPOSE
-------
The scoring pickle (`Boresults_dic-...`) is SURVIVOR-ONLY: its `cdx_df` /
`BoMetric_df` contain only names still traded at the snapshot date, so a name that
delisted before the snapshot can never enter the PIT top-20 -- survivorship bias on
the project's core axis.  The delisted-fundamentals pickle (`dead_fundamentals_*.pickle`,
7,194 entities) carries the raw FMP statement frames (km/fr/inc/bs/cf) for those dead
names.  This module transforms each dead entity's raw frames into the SAME
`cdx_df` / `BoMetric_df` schema the scorer consumes -- reusing the PRODUCTION transform
(getData_fmp.fillPreReqdf + calcMetrics + createDicts dicts, AND the production
fixAfterGetData/forceNumOnDf inf-scrub) so dead names are scored apples-to-apples with
survivors -- and unions them into the scoring frames under survivorship-safe
point-in-time (PIT) membership (universe_pit.build_universe / entity_id.alive_as_of).

NO network I/O.  Pure function of the two pickles + the delisted registry CSV.

LOOKAHEAD POLICY (CEO-SETTLED: symmetric, option A)
---------------------------------------------------
A PIT score as-of D must use only statements available at D.  The LIVE frames carry no
fillingDate/acceptedDate; the dead pickle's fillingDate is a lag-0 placeholder
(`filing_date_source == 'fixed_lag'` for all 7,194 entities).  The SETTLED decision is
the SYMMETRIC one: dead rows are stamped to the quarter START by the SAME production
`utils.setDatesToQuarterly` as live, and the scorer slices BOTH cohorts by the SAME
`date <= D` cut (stage2_pit.reproduce_pit_top).  There is therefore NO per-cohort
availability switch in this module -- that would be inert decorative machinery implying
a guarantee it does not deliver.  If delisted_ingest ever emits REAL dead filing dates,
the asymmetry MUST be re-litigated explicitly (do not silently start using them here).
SUPERSEDED IN PART (2026-12-16): the backtest no longer cuts on `date <= D`.  Every PIT slice
goes through `stage2_pit.slice_available`: a row counts at D only once PUBLIC -- its real
fillingDate, or periodEndDate + 90 days (quarterly) / 120 days (semiannual) when the filing
date is a placeholder.  Every dead row takes the lag branch, since its filing date is lag-0.

WHAT IS DECIDED HERE
--------------------
  * JOIN KEY = entity_id (registry `entity_id`; == bare symbol except recycled
    tickers).  Dead rows enter with source = entity_id.
  * PIT MEMBERSHIP = universe_pit.build_universe(as_of=D, registry) -- a dead name is
    in the as-of-D universe only if alive_as_of D (ipoDate<=D<delistedDate).
  * EXCHANGE SCOPE = the merged universe is exchange-matched to the na1_only baseline:
    {NA1 live survivors} UNION {NA1 dead-but-alive-at-D}, nothing else, so a top-20
    delta reflects SURVIVORSHIP alone, not universe expansion (see pit_universe).
  * COLLISION handling: 273 dead entity_ids also appear as LIVE sources (names that
    delisted 2025-26, still in the Jan-2026 survivor snapshot -- SAME entity, not
    recycled tickers).  Default `collision='prefer_live'` skips the dead copy.
  * INF PARITY: dead frames go through gdg.fixAfterGetData (=> forceNumOnDf, inf->NaN,
    getData_gen.py:317) BEFORE the concat, exactly as every live row does, so a
    zero-denominator inf in a distressed dead name cannot corrupt the Stage-1 pool
    median (getAves2 does not scrub inf, calcScore.py:137).

DRIFT NOTE (for the reviewer): the per-entity build loop below is a faithful replica
of getData_fmp.get_fundamentals_fmp:53-146 (the ONLY duplication -- all arithmetic
still lives in calcMetrics/createDicts/getData_gen, called here).  It is duplicated
rather than extracted because getData_fmp.py is imported by a file under concurrent
edit; a follow-up could extract getData_fmp `_build_entity_frames` and have both
call it.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import calcMetrics as cm
import reporting_period as rp
import createDicts as cdic
import getData_gen as gdg
import utils as utils
import entity_id as eid
import nan_policy as npol
import universe_pit as up

# NA1 exchange set -- the na1_only scoring baseline (stage2_pit.NA1_EXCHANGES).
# Duplicated as a module constant to avoid importing stage2_pit (which pulls in
# postBoRank -> requests/matplotlib) at merge-module import time; kept in lockstep.
NA1_EXCHANGES = ("NYSE", "NASDAQ", "TSX")

#  SENTINEL for "no exchange restriction at all".
#
#  `exchange_filter=None` already means NA1 (NYSE/NASDAQ/TSX) and that default must not
#  move, so "all exchanges" needed a value of its own.  Without it the PIT backtest could
#  only ever be pointed at an exchange list someone typed out by hand, which is how it came
#  to be silently NA1-only while the shipped filter scores KOSPI, KOSDAQ, LSE, XETRA, PAR,
#  STO, OSL and BRU -- the backtest was measuring a different universe from the one being
#  ranked, and nothing in the signature said so.
ALL_EXCHANGES = "__ALL_EXCHANGES__"


# --------------------------------------------------------------------------- #
#  Per-entity transform  (replica of get_fundamentals_fmp:53-146, offline)    #
# --------------------------------------------------------------------------- #
_ID_COLS = ("date", "symbol")


def _floatify(df):
    """Coerce every non-identifier column to numeric float -- matching the LIVE frames'
    representation.  Live statement frames arrive float-typed; the dead pickle stores
    raw FMP frames whose numeric columns can be int64 OR object-with-python-ints (e.g.
    priceEarningsToGrowthRatio carries an exact 0 as int64 for PMA/MSW and as an object
    0 for CDIX).  production calcMetrics.calc_special computes 1/priceEarningsToGrowthRatio
    BEFORE np.where masks it; on an int/object 0 pandas takes a Python scalar path and
    raises ZeroDivisionError, whereas float 0.0 yields inf and IS masked.  Coercing to
    float (int 0 -> 0.0, object 0 -> 0.0) reproduces the live path exactly.  This is a
    DTYPE fix applied BEFORE the calc -- deliberately distinct from (and in addition to)
    the forceNumOnDf inf->NaN scrub applied AFTER concat.  `date`/`symbol` are preserved
    (date is the cross-statement join key in fillPreReqdf); other string columns
    (cik/period/link/...) are not consumed by the transform and coerce harmlessly.
    """
    d = df.copy()
    for c in d.columns:
        if c in _ID_COLS:
            continue
        # to_numeric alone PRESERVES int64 for a pure-integer column; force float64 so
        # int 0 -> 0.0 (the numpy inf path), matching live exactly.
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("float64")
    return d


def _build_entity_frames(entity, source, cdx_cols, bm_cols, sanity_sink=None):
    """Transform one dead entity's raw statements into (cdx_row_df, bm_row_df).

    entity : the dead-pickle value dict with 'km','fr','inc','bs','cf' DataFrames.
    source : the entity_id to stamp as `source` (join key).
    Mirrors the production per-ticker body EXACTLY (initTempMets -> fillPreReqdf ->
    calc loop -> tail(rpy) trim), calling the real calcMetrics/createDicts functions.
    Returns (None, None) if the price gate (checkIfValidFS) fails, as production does.
    NOTE: the inf->NaN scrub (fixAfterGetData/forceNumOnDf) is applied ONCE on the
    concatenated frames in dead_to_scoring_frames, exactly as production applies it
    once at the end of the ingest loop (getData_fmp.py:146).
    """
    km, fr, inc, bs, cf = entity["km"], entity["fr"], entity["inc"], entity["bs"], entity["cf"]
    if any(not isinstance(x, pd.DataFrame) or x.empty for x in (km, fr, inc, bs, cf)):
        return None, None
    # DTYPE fix (int 0 -> 0.0) BEFORE the calc, so the whole transform behaves exactly
    # like the live float path -- see _floatify.
    km, fr, inc, bs, cf = (_floatify(x) for x in (km, fr, inc, bs, cf))

    (preReq_dict, _calc, BoMetric_base_dict, BoMetric_mean_dict,
     BoMetric_diff_dict, BoMetric_unity_dict, BoMetric_special_dict) = cdic.getDicts()

    # initTempMets(BoMetric_df.columns, cdx_df.columns, bs['date'], source)
    tempMetric_df = pd.DataFrame(columns=bm_cols)
    tempfund = pd.DataFrame(columns=cdx_cols)
    tempfund["date"] = bs["date"].values
    tempfund["source"] = source
    tempMetric_df["date"] = bs["date"].values
    tempMetric_df["source"] = source

    try:
        import getData_fmp as gdf
        tempfund, _hcy = gdf.fillPreReqdf(tempfund, preReq_dict, bs, inc, cf, km, fr)
    except Exception:
        return None, None
    tempMetric_df = utils.setDatesToQuarterly(tempMetric_df)
    _rpy_t = rp.rows_per_year(
        tempfund[rp.FREQ_COLUMN].iloc[0] if rp.FREQ_COLUMN in tempfund.columns
        else rp.UNKNOWN)
    #  LOCKSTEP with the live ingest (getData_fmp.get_fundamentals_fmp): two fiscal quarters
    #  snapped onto one date are resolved the same way, on both frames.
    tempfund, _rs, _dr = gdf.resolve_quarter_collisions(tempfund)
    if _rs or _dr:
        tempMetric_df = tempMetric_df.loc[tempfund.index].reset_index(drop=True)
        tempMetric_df['date'] = tempfund['date'].values
        tempfund = tempfund.reset_index(drop=True)
        if _dr:
            tempfund = gdf.stamp_graham_and_epsTTM(tempfund, _rpy_t)

    if not gdg.checkIfValidFS(tempfund):
        return None, None

    #  ---- INPUT SANITY, THE LIVE HOOK, ON THE DEAD SIDE TOO (2026-12-16) ------------------
    #  This replica skipped it, so no dead name EVER went through the checks a live name gets
    #  at fetch.  ATRI (Atrion) ranked #1 of the PIT pool at end-2018, end-2020 and end-2021
    #  on a vendor units error: FMP's marketCap for it is 1/100 of the real figure 2001-04 to
    #  2007-04, alternates 1/100 and 1/1000 to 2009-01, and is 1/1000 on every row from
    #  2009-04 to delisting (marketCap / equity 0.002-0.007 against a live-panel median near
    #  2), so its earnings yield read 6-9 against a pool median near 0.014.  The live
    #  price-scale FLOOR (marketCap / equity < 0.02, row-local, no median needed) refuses every
    #  ATRI row from 2009-04 on -- all of them inside every backtest window.
    #  Same call, same place, same order as live: the entity's WHOLE history is in hand here,
    #  so the share-count witness reads its own full-history median exactly as the fetch does.
    #  FULLY GUARDED, as live is: a sanity check must cost the check, never the entity.
    try:
        tempfund, _rep = npol.refuse_impossible_cells(tempfund, verbose=False)
        if sanity_sink is not None and len(_rep):
            sanity_sink.append(_rep)
        tempfund, _drep = gdf.restamp_derived_after_refusal(tempfund)
        if sanity_sink is not None and len(_drep):
            sanity_sink.append(_drep)
    except Exception as _sane_err:
        print('WARNING [dead_merge]: input-sanity check did not run for %s (%s: %s) -- its RAW '
              'vendor values are used unmodified.' % (source, type(_sane_err).__name__,
                                                     _sane_err), flush=True)

    # LOCKSTEP with the live ingest (review H4, 2026-07-25): the Stage-1 metric loop USED
    # to be a hand-copy of getData_fmp's, which is why it had to carry the SAME per-source
    # rows-per-year branching and the SAME Stage-1 flow-scale correction -- and why it had
    # silently NOT carried them (the dead-merged panel was a HYBRID, non-comparable to live
    # for every semi-annual name).  The copy is GONE as of 2026-07-27: it calls the live
    # function.  Lockstep is now structural, not maintained by hand.
    # READ the one classification stamped by the live fillPreReqdf (review item 9) --
    # never re-derive it from the already-SNAPPED date column.
    _rpy = rp.rows_per_year(
        tempfund[rp.FREQ_COLUMN].iloc[0] if rp.FREQ_COLUMN in tempfund.columns
        else rp.UNKNOWN)
    #  `n=n` (fsMAnumber) dropped 2026-08-14 with the smoothing it fed -- calcMetrics.calc_diff.
    tempMetric_df_trimmed = gdf.build_bometric_rows(
        tempfund, tempMetric_df, _rpy,
        dicts=(BoMetric_base_dict, BoMetric_mean_dict, BoMetric_unity_dict,
               BoMetric_diff_dict, BoMetric_special_dict))
    return tempfund, tempMetric_df_trimmed


_ENV_FALSEY = {"", "0", "false", "no", "off", "none", "null"}


def _env_truthy(name):
    """Is env var `name` set to something that MEANS yes?

    THE FOOTGUN THIS FIXES (audit C2, 2026-07-31).  The merge-mismatch override was gated on
    `if not os.environ.get(NAME)`, which is a PRESENCE test, not a truth test.  So
    `ALLOW_MERGE_CONTENT_MISMATCH=0`, `=false` and `=no` all ACTIVATED the override -- the
    operator typing the value that means "no" got the known-invalid basis they were explicitly
    trying to refuse, on a hard gate whose entire job is to stop a wrongly-scored panel from
    being returned.  Only an ABSENT or explicitly-falsey value now disables the gate.
    """
    v = os.environ.get(name)
    if v is None:
        return False
    return str(v).strip().lower() not in _ENV_FALSEY


# --------------------------------------------------------------------------- #
#  Registry + universe helpers                                                #
# --------------------------------------------------------------------------- #
def load_registry(path):
    """Load the delisted registry CSV (entity_id, symbol, ipoDate, delistedDate,
    exchange, ...).  Dates coerced to Timestamp."""
    reg = pd.read_csv(path)
    for c in ("ipoDate", "delistedDate"):
        if c in reg.columns:
            reg[c] = pd.to_datetime(reg[c], errors="coerce")
    return reg


def _live_na1(dmdic, exch):
    """Live survivors restricted to the `exch` exchange set, exactly as the na1_only
    scoring baseline does (Tickers_df.exchangeShortName in exch), intersected with the
    actual cdx sources so the set is scoring-meaningful.

    `exch is None` means NO restriction -- every live source, whatever it is listed on.  It
    is spelled as None here rather than as the ALL_EXCHANGES sentinel because this helper is
    private and its caller has already resolved the sentinel; keeping the sentinel in one
    place stops it leaking into the row-level predicates.
    """
    tk = dmdic["Tickers_df"]
    cdx_sources = set(dmdic["cdx_df"]["source"].dropna().unique())
    #  THE LIVE SIDE GETS THE SAME SHARE-CLASS RULE AS THE DEAD SIDE (2026-12-16).  A saved
    #  panel's Tickers_df was filtered by whatever rule ran at ITS fetch, so a backtest on the
    #  2026-08-31 panel still scored 16 instrument lines today's rule removes (HBANM,
    #  CHSCM/N/O/P, OZKAP, TCBIO, SPAC units/warrants, BTSGU).  Re-applied here so the PIT
    #  universe does not depend on the panel's fetch date.
    tk = _drop_non_common_live(tk)
    if exch is None:
        return set(tk["symbol"].dropna()) & cdx_sources
    live_syms = set(tk.loc[tk["exchangeShortName"].isin(exch), "symbol"])
    return live_syms & cdx_sources


def _drop_non_common_live(tk):
    """Tickers_df minus the lines `getData_gen.non_common_reasons` marks as not common."""
    if tk is None or not len(tk) or "symbol" not in tk.columns:
        return tk
    cols = [c for c in ("symbol", "name", "exchangeShortName") if c in tk.columns]
    reason = gdg.non_common_reasons(tk[cols].reset_index(drop=True))
    return tk[(reason == "").values]


#  {as_of: {category: [ids]}} from the last tradable-at-anchor filter, for callers that report.
TRADABLE_REPORTS = {}


def pit_universe(dmdic, registry, as_of, exchange_filter=None, tradable=True):
    """As-of-D universe, EXCHANGE-MATCHED to the na1_only baseline:

        {live survivors on `exch`}  UNION  {dead-registry entities on `exch` alive@D}

    `exchange_filter` defaults to the NA1 set (NYSE/NASDAQ/TSX) so the merged run scores
    the SAME exchange scope as the baseline -- the top-20 delta then isolates
    survivorship, not universe expansion.  The SAME `exch` set is applied to BOTH the
    live survivors (via Tickers_df) and the dead names (via build_universe's
    exchange_filter), closing the two-variables-at-once confound.

    THREE FORMS, and the default is deliberately unchanged:
        None            -> NA1 (NYSE/NASDAQ/TSX).  What every existing caller gets.
        ALL_EXCHANGES   -> no restriction on either side; the universe actually scored.
        <iterable>      -> exactly those exchangeShortName values, both sides.

    WHY ALL_EXCHANGES MATTERS.  `depth_horizon_grid.rank_all_anchors` and
    `skill_baseline.window_sets` both called this with no override, so the whole PIT
    backtest ran NYSE/NASDAQ/TSX-only and never saw KOSPI, KOSDAQ, LSE, XETRA, PAR, STO,
    OSL or BRU -- venues the deployed filter ranks and picks from.  A backtest scoped
    narrower than the thing it grades is not a conservative choice, it is a different
    experiment.

    as_of=None returns the live survivors on the requested scope unchanged (live
    invariant)."""
    if exchange_filter is None:
        exch = set(NA1_EXCHANGES)
    elif isinstance(exchange_filter, str) and exchange_filter == ALL_EXCHANGES:
        #  isinstance-guarded, because a bare `== ALL_EXCHANGES` against a numpy array or a
        #  pandas Index returns an ELEMENTWISE array and `elif` on it raises
        #  "truth value of an array is ambiguous" -- a crash instead of a filter.
        exch = None
    else:
        exch = set(exchange_filter)
    live = _live_na1(dmdic, exch)
    if as_of is None:
        return sorted(live)
    # Dead side: registry entities alive@D on `exch`.  Empty live_symbols -> the union
    # inside build_universe adds nothing from live; the exchange_filter is applied to
    # the registry rows (which DO carry `exchange`).  `exch is None` is build_universe's
    # own "no filter" spelling, so the sentinel resolves consistently on both sides.
    dead = set(up.build_universe([], registry=registry, as_of=as_of,
                                 exchange_filter=exch))
    members = sorted(live | dead)
    if not tradable:
        return members
    #  TRADABLE AT THE ANCHOR (owner ruling 2026-12-16; `tradable_at_anchor`).  A name with no
    #  real traded price at D -- where the price data covers its venue at D -- could not have
    #  been bought and is not in the as-of-D universe (SKHY at end-2018: a US line first traded
    #  2026, scored on back-filled Korean history).  Real companies with a data hole are KEPT
    #  and named; every removal is counted per anchor.  `tradable=False` restores the old set.
    import tradable_at_anchor as ta
    sym_of = {}
    if registry is not None and "entity_id" in registry.columns:
        sym_of = dict(zip(registry["entity_id"].astype(str), registry["symbol"].astype(str)))
    kept, rep = ta.shared(registry, dmdic.get("Tickers_df")).filter(members, as_of,
                                           sym_of=lambda e: sym_of.get(str(e), str(e)))
    TRADABLE_REPORTS[str(pd.Timestamp(as_of).date())] = rep
    print(ta.report_line(str(pd.Timestamp(as_of).date()), rep), flush=True)
    return kept


# --------------------------------------------------------------------------- #
#  Pre-listing rows: statements dated before the name ever traded             #
# --------------------------------------------------------------------------- #
#  THE CASE (2026-12-16).  TORO (Toro Corp., spun out of Castor Maritime, first traded March
#  2023) carries price 7.97 and marketCap 75,404,241.73 IDENTICAL on its five oldest rows
#  (2021-Q4 .. 2022-Q4): a reference price stamped BACKWARDS over quarters it did not trade.
#  Read as a market price it made TORO the #1 PIT pick at end-2022, a date at which it was not
#  a listed security, and its pre-listing rows sat in the end-2023 scoring window too.
#
#  WHY THE RULE NEEDS TWO WITNESSES, AND NOT JUST THE REPEATED PRICE.  A leading run of one
#  repeated price is NOT a listing signature on this vendor: on the 2026-08-31 live panel 1,352
#  of 4,941 sources start with one, PPL on 78 of its 80 rows (50.89 from 2006 to 2025 while
#  the real grid prints 20.66 .. 30.96), and on the dead side NLSN, POLY, TRTN carry the same
#  shape over years they demonstrably traded.  Ejecting on the run alone removed ~50 NA1 dead
#  names per anchor, mostly -60% to -99% losers -- the survivorship channel.  And grid silence
#  is weak on its own too (renamed / re-emerged tickers have late grid history), so long runs
#  and dead names past their registry ipoDate are acquitted (see `pre_listing_rows`).  A row is
#  convicted only when the REAL price grid also says the name did not trade: the grid covered
#  the symbol's venue on a date at or after the row and BEFORE the symbol's first grid price,
#  and found nothing.
#  Grid presence acquits; grid absence alone convicts nobody (a symbol the grid never priced
#  -- Korea is 0% covered at year-ends -- is never convicted).
#
#  WHAT HAPPENS TO A CONVICTED ROW: it is DROPPED from the merged cdx_df and BoMetric_df, for
#  both cohorts.  Not blanked: the Stage-1 metrics are precomputed in BoMetric_df, so blanking
#  cdx would leave the pre-listing price in every Stage-1 ratio.  Dropping the rows makes "not
#  in the universe before it listed" structural -- at an as-of date with no surviving row the
#  name has nothing to score -- and keeps pre-listing quarters out of later windows.
#  RESIDUAL, stated: the first real row's Stage-1 *diff* metrics were computed against the
#  dropped row before it, so one quarter of growth readings still leans on a pre-listing row.
LISTING_GRID_CSVS = (
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "price_data", "real_prices.csv"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "price_data",
                 "real_prices_2025.csv"),
)
#  `derived_prices.REPEATED_PRICE_REL_TOL`: chosen there off a measured plateau (1e-12 .. 1e-9
#  flag the same rows; past 1e-6 it eats real moves).  Same number, same reason.
PLACEHOLDER_PRICE_REL_TOL = 1e-9
PLACEHOLDER_PRICE_MIN_RUN = 2
#  THE LONGEST RUN THAT CAN BE A PRE-LISTING BACKFILL.  A registration statement (S-1 / F-1 /
#  prospectus) carries at most three years of audited statements, i.e. 12 quarters; a run
#  longer than that is a security that DID trade under another identity -- post-bankruptcy
#  re-emergences on the same ticker (HTZ 57 rows, CBL 54, NE 58), relistings (MXCT on AIM,
#  DOFG.OL), renames the grid keys on the new ticker -- and the grid's silence there means
#  "no history under this symbol", not "did not trade".  Measured on the 08-31 live panel +
#  dead build: of 439 live convicted sources, 61 had runs over 12; TORO is 5, HAFN 10.
PRE_LISTING_MAX_RUN = 12


#  A grid date is evidence about a symbol only if the grid actually COVERED that symbol's venue
#  on that date: coverage is lumpy (Stockholm 0 / 0 / 725 / 0 / 910 priced symbols at the
#  2018..2022 year-ends, XETRA 9 / 22 / 2,415 / 22 / 2,437, Korea likewise), so "the grid
#  looked and found nothing" means nothing on a date it barely looked at that venue.  Covered
#  = at least this share of the venue's best-covered date.  On the first count, before this
#  guard, 117 live Stockholm names were convicted on dates the grid never covered Stockholm.
LISTING_GRID_MIN_VENUE_COVERAGE = 0.5


def _grid_venue(symbol):
    """Exchange suffix of a symbol ('BBL-A.TO' -> 'TO'); bare US symbols -> 'US'."""
    s = str(symbol)
    return s.rsplit(".", 1)[1] if "." in s else "US"


def load_listing_grid(paths=LISTING_GRID_CSVS):
    """(covered_dates, first_priced) from the real year-end price grid, or None if absent.

    covered_dates : {venue: sorted datetime64 array of the dates the grid COVERED that venue}
                    (see `LISTING_GRID_MIN_VENUE_COVERAGE`).
    first_priced  : {symbol: first date_requested with a positive adjClose}.
    """
    frames = []
    for p in paths or ():
        if p and os.path.exists(p):
            frames.append(pd.read_csv(p, usecols=["date_requested", "symbol", "adjClose"]))
    if not frames:
        return None
    g = pd.concat(frames, ignore_index=True)
    g["date_requested"] = pd.to_datetime(g["date_requested"], errors="coerce")
    pos = g[(pd.to_numeric(g["adjClose"], errors="coerce") > 0)
            & g["date_requested"].notna()].copy()
    pos["symbol"] = pos["symbol"].astype(str)
    first = pos.groupby("symbol")["date_requested"].min().to_dict()
    pos["venue"] = pos["symbol"].map(_grid_venue)
    n = pos.groupby(["venue", "date_requested"])["symbol"].nunique()
    covered = {}
    for venue, sub in n.groupby(level=0):
        sub = sub.droplevel(0)
        keep = sub[sub >= LISTING_GRID_MIN_VENUE_COVERAGE * sub.max()].index
        covered[venue] = np.array(sorted(keep), dtype="datetime64[ns]")
    return covered, first


def leading_price_runs(cdx):
    """{source: [row labels]} -- each source's LEADING run of one repeated price.

    The run starts at the source's OLDEST priced row and takes every following row whose
    price equals it within `PLACEHOLDER_PRICE_REL_TOL`; at least `PLACEHOLDER_PRICE_MIN_RUN`
    rows, head included (in every observed case the head is itself the stamped price).
    Order-free: rows are date-sorted per source here.
    """
    if cdx is None or not len(cdx) or "price" not in cdx.columns:
        return {}
    price = pd.to_numeric(cdx["price"], errors="coerce")
    dates = pd.to_datetime(cdx["date"], errors="coerce")
    ok = (price > 0) & dates.notna()
    sub = pd.DataFrame({"source": cdx["source"].astype(str), "date": dates,
                        "price": price})[ok]
    out = {}
    for src, g in sub.sort_values(["source", "date"], kind="stable").groupby("source",
                                                                              sort=False):
        if len(g) < PLACEHOLDER_PRICE_MIN_RUN:
            continue
        p = g["price"].values
        same = np.abs(p / p[0] - 1.0) <= PLACEHOLDER_PRICE_REL_TOL
        n = len(same) if same.all() else int(np.argmin(same))
        if n >= PLACEHOLDER_PRICE_MIN_RUN:
            out[src] = list(g.index[:n])
    return out


def pre_listing_rows(cdx, grid, ipo_dates=None, max_run=PRE_LISTING_MAX_RUN):
    """Row labels of `cdx` that are PRE-LISTING by both witnesses (see the block above).

    A row is convicted when it sits in its source's leading repeated-price run AND the real
    grid COVERED the symbol's venue on some date g with  row date <= g < first grid price of
    that symbol.  A symbol the grid never priced is never convicted.  `grid` is
    `load_listing_grid()`'s output.

    Two acquittals, both measured (2026-12-16 review):
      * a run longer than `max_run` rows is not a pre-listing backfill (see the constant);
      * `ipo_dates` {source: listing date} -- for DELISTED names the registry's ipoDate is the
        listing test (`entity_id.alive_as_of` already applies it), so a row dated on or after
        it is never convicted.  Without this POLY (Plantronics, listed 1994, ticker PLT until
        2019, so the grid has no POLY price before 2019) lost 73 rows and left the universe;
        68 of the 69 dead sources the grid alone convicted had runs ending after ipoDate.
    """
    if grid is None:
        return []
    covered, first = grid
    runs = leading_price_runs(cdx)
    if not runs:
        return []
    dates = pd.to_datetime(cdx["date"], errors="coerce")
    out = []
    ipo_dates = ipo_dates or {}
    for src, rows in runs.items():
        f = first.get(src)
        cov = covered.get(_grid_venue(src))
        if f is None or cov is None or not len(cov) or len(rows) > max_run:
            continue
        f = np.datetime64(pd.Timestamp(f), "ns")
        ipo = ipo_dates.get(src)
        ipo = None if ipo is None or pd.isna(ipo) else pd.Timestamp(ipo)
        for r in rows:
            if ipo is not None and dates.loc[r] >= ipo:
                continue
            d = np.datetime64(dates.loc[r], "ns")
            if bool(((cov >= d) & (cov < f)).any()):
                out.append(r)
    return out


def drop_pre_listing_rows(cdx, bm, grid, verbose=False, ipo_dates=None):
    """(cdx, bm, dropped) -- remove the pre-listing rows from BOTH frames.

    BoMetric rows are matched on (source, date).  `dropped` is a frame [source, date, price]
    of what went, for the merge stats and for anyone who wants to argue with a row.
    """
    rows = pre_listing_rows(cdx, grid, ipo_dates=ipo_dates)
    if not rows:
        return cdx, bm, pd.DataFrame(columns=["source", "date", "price"])
    gone = cdx.loc[rows, ["source", "date", "price"]].copy()
    gone["date"] = pd.to_datetime(gone["date"], errors="coerce")
    keys = set(zip(gone["source"].astype(str), gone["date"]))
    cdx2 = cdx.drop(index=rows)
    bdates = pd.to_datetime(bm["date"], errors="coerce")
    bkill = [k in keys for k in zip(bm["source"].astype(str), bdates)]
    bm2 = bm[~np.asarray(bkill, dtype=bool)]
    if verbose:
        print("dead_merge: PRE-LISTING rows dropped: %d cdx / %d BoMetric row(s) over %d "
              "source(s) (leading repeated price AND no real grid price yet), e.g. %s"
              % (len(rows), int(np.sum(bkill)), gone["source"].nunique(),
                 sorted(gone["source"].unique())[:12]), flush=True)
    return cdx2, bm2, gone


def resolve_exchange_filter(spec):
    """Parse a CLI / config exchange scope into what `pit_universe` wants.

    None / '' / 'na1'  -> None          (the NA1 default; nothing changes)
    'all'              -> ALL_EXCHANGES (no restriction)
    'NYSE,NASDAQ,LSE'  -> ('NYSE', 'NASDAQ', 'LSE')

    One parser, so a CLI flag, a `configdic` key and a test all mean the same thing by the
    same string.  Case-insensitive on the two keywords only -- exchangeShortName values are
    passed through verbatim, because they are vendor data and guessing their case is how a
    filter silently matches nothing.
    """
    if spec is None:
        return None
    if not isinstance(spec, str):
        return tuple(spec)
    s = spec.strip()
    if not s or s.lower() == "na1":
        return None
    if s.lower() == "all":
        return ALL_EXCHANGES
    parts = tuple(x.strip() for x in s.split(",") if x.strip())
    if not parts:
        return None
    return parts


# --------------------------------------------------------------------------- #
#  The merge                                                                  #
# --------------------------------------------------------------------------- #
def _resolve_registry_row(reg_by_sym, sym):
    """Return (entity_id, in_registry, ambiguous) for a dead symbol.

    Recycled/duplicate symbols can have >1 registry row; pick DETERMINISTICALLY the
    most-recent delistedDate (matching the 'most-recent occupant keeps the bare symbol'
    convention, entity_id.py) and flag the ambiguity so it is never silent."""
    if reg_by_sym is None or sym not in reg_by_sym.index:
        return sym, False, False
    row = reg_by_sym.loc[sym]
    ambiguous = False
    if isinstance(row, pd.DataFrame):
        ambiguous = True
        if "delistedDate" in row.columns:
            row = row.sort_values("delistedDate").iloc[-1]
        else:
            row = row.iloc[0]
    ent = row.get("entity_id", sym)
    return (ent if isinstance(ent, str) and ent else sym), True, ambiguous


def dead_to_scoring_frames(dead, registry, cdx_cols, bm_cols,
                           entities=None, live_sources=None,
                           collision="prefer_live", verbose=False, sanity_report_out=None):
    """Build (cdx_dead, bm_dead) -- dead-name rows in cdx_df / BoMetric_df schema,
    inf-scrubbed to live parity via gdg.fixAfterGetData.

    dead        : the dead-fundamentals pickle dict {symbol -> entity dict}.
    registry    : delisted-registry DataFrame (for entity_id join + collision test).
    cdx_cols/bm_cols : the live-frame columns (schema template).
    entities    : optional iterable of dead symbols to build (default: all).
    live_sources: set of live `source` values (for collision detection).
    sanity_report_out : optional list; the dead side's input-sanity refusal report (live
                  `inputSanityRefusals` schema) is appended to it.  A list, not `.attrs`: a
                  DataFrame in `.attrs` is compared by every later pd.concat and can raise.
    collision   : 'prefer_live' (skip dead copy of a source already live) |
                  'keep_both' (append with a '_dead' suffix on the entity_id) |
                  'prefer_dead' (append bare -- NOT recommended; can double-count).
    Returns (cdx_dead, bm_dead); build stats attached to .attrs['build_stats'].
    """
    reg_by_sym = registry.set_index("symbol") if "symbol" in registry.columns else None
    live_sources = set(live_sources or set())
    syms = list(entities) if entities is not None else list(dead.keys())

    cdx_parts, bm_parts, sanity_parts = [], [], []
    built = skipped_collision = gate_fail = not_in_registry = ambiguous_registry = 0
    for sym in syms:
        entity = dead.get(sym)
        if entity is None:
            continue
        entity_id, in_reg, ambiguous = _resolve_registry_row(reg_by_sym, sym)
        if not in_reg:
            not_in_registry += 1
        if ambiguous:
            ambiguous_registry += 1

        source = entity_id
        if entity_id in live_sources:
            if collision == "prefer_live":
                skipped_collision += 1
                continue
            if collision == "keep_both":
                source = f"{entity_id}_dead"
            # prefer_dead -> keep bare source (may double-count; caller warned)

        _sink = []
        cdx_row, bm_row = _build_entity_frames(entity, source, cdx_cols, bm_cols,
                                               sanity_sink=_sink)
        if cdx_row is None:
            gate_fail += 1
            continue
        sanity_parts.extend(_sink)
        cdx_parts.append(cdx_row)
        bm_parts.append(bm_row)
        built += 1

    cdx_dead = (pd.concat(cdx_parts, ignore_index=True)
                if cdx_parts else pd.DataFrame(columns=cdx_cols))
    bm_dead = (pd.concat(bm_parts, ignore_index=True)
               if bm_parts else pd.DataFrame(columns=bm_cols))

    # CONFORM TO THE LIVE SCHEMA EXACTLY (ship-gate, 2026-07-27).  `cdx_cols`/`bm_cols` are
    # the schema TEMPLATE this function's contract promises to reproduce, but the frames are
    # built by calling the LIVE fillPreReqdf, which now stamps derived columns the template
    # may not have (`reportingFrequency`, `periodEndDate`, `grahamUndefinedReason`).  Without
    # reindexing, a merge against an OLDER live panel produced a frame with columns present
    # on the dead rows and absent on the live ones -- precisely the generation-mixing the
    # merge-content gate below refuses.  Reindex, and REPORT the difference rather than
    # silently dropping it, so a genuinely new live column shows up as a schema drift signal.
    _extra_cdx = [c for c in cdx_dead.columns if c not in cdx_cols]
    _extra_bm = [c for c in bm_dead.columns if c not in bm_cols]
    if _extra_cdx or _extra_bm:
        print('dead_merge: conforming dead frames to the live schema -- dropping columns the '
              'live template does not have (cdx: %s ; bm: %s). If the LIVE panel is current '
              'these should be empty; a non-empty list means the panel predates the live '
              'ingest.' % (_extra_cdx, _extra_bm), flush=True)
    cdx_dead = cdx_dead.reindex(columns=cdx_cols)
    bm_dead = bm_dead.reindex(columns=bm_cols)

    # INF->NaN parity with the live pipeline: run BOTH frames through the SAME
    # post-ingest fixup production applies once (getData_fmp.py:146).  Guards the
    # Stage-1 pool median against a zero-denominator inf in a distressed dead name.
    if not cdx_dead.empty or not bm_dead.empty:
        bm_dead, cdx_dead = gdg.fixAfterGetData(bm_dead, cdx_dead)

    sanity = (pd.concat(sanity_parts, ignore_index=True) if sanity_parts
              else pd.DataFrame([], columns=npol._SANITY_REPORT_COLS))
    stats = {"requested": len(syms), "built": built,
             "skipped_collision": skipped_collision, "gate_fail": gate_fail,
             "not_in_registry": not_in_registry,
             "ambiguous_registry": ambiguous_registry,
             "sanity_refused_cells": int(len(sanity)),
             "sanity_refused_sources": int(sanity["source"].nunique()) if len(sanity) else 0}
    cdx_dead.attrs["build_stats"] = stats
    bm_dead.attrs["build_stats"] = stats
    if sanity_report_out is not None:
        sanity_report_out.append(sanity)
    if verbose:
        print("dead_to_scoring_frames:", stats, flush=True)
    return cdx_dead, bm_dead


def merge_dead_into_dmdic(dmdic, dead, registry, as_of=None,
                          collision="prefer_live", exchange_filter=None,
                          entities=None, verbose=False, listing_grid="default"):
    """Return a NEW dmdic whose cdx_df / BoMetric_df include the dead names, plus the
    exchange-matched as-of-D PIT union universe.

    as_of=None -> returns dmdic UNCHANGED (live invariant): no dead names, exactly the
    survivor-only behaviour of today.  Only a real D triggers the merge.

    exchange_filter -> exchange scope for BOTH cohorts (default NA1 = baseline match).

    listing_grid -> the real price grid used to convict PRE-LISTING rows ('default' = the
    repo's price_data CSVs via `load_listing_grid`; None = skip the check, loudly).

    Returns (new_dmdic, stats).  new_dmdic adds:
        'pit_universe'     : sorted entity_ids in the as-of-D universe (exchange-matched)
        'dead_merge_stats' : build + universe stats (incl. residual-survivorship drops)
    Live keys are shallow-copied; cdx_df / BoMetric_df are replaced with unioned copies.
    """
    if as_of is None:
        return dmdic, {"merged": False, "reason": "as_of=None (live invariant)"}

    cdx_cols = list(dmdic["cdx_df"].columns)
    bm_cols = list(dmdic["BoMetric_df"].columns)
    live_sources = set(dmdic["cdx_df"]["source"].dropna().unique())

    _sanity = []
    cdx_dead, bm_dead = dead_to_scoring_frames(
        dead, registry, cdx_cols, bm_cols, entities=entities,
        live_sources=live_sources, collision=collision, verbose=verbose,
        sanity_report_out=_sanity)

    universe = pit_universe(dmdic, registry, as_of, exchange_filter=exchange_filter)

    # M-3: dead-pickle entities ABSENT from the registry cannot get PIT membership
    # (no delistedDate -> excluded from the universe) -> residual survivorship.  Count
    # and surface LOUDLY; never a silent drop.
    reg_syms = set(registry["symbol"]) if "symbol" in registry.columns else set()
    considered = set(entities) if entities is not None else set(dead.keys())
    dropped_no_registry = sorted(considered - reg_syms)

    new = dict(dmdic)  # shallow copy of the container
    new["cdx_df"] = pd.concat([dmdic["cdx_df"], cdx_dead], ignore_index=True)
    new["BoMetric_df"] = pd.concat([dmdic["BoMetric_df"], bm_dead], ignore_index=True)
    #  PRE-LISTING ROWS OUT, both cohorts (see `drop_pre_listing_rows`).  TORO is a LIVE name,
    #  so this runs on the merged frames, not on the dead build.
    if listing_grid == "default":
        listing_grid = load_listing_grid()
    if listing_grid is None:
        print("WARNING [dead_merge]: no real price grid found -- the PRE-LISTING row check "
              "did not run; a name's statements from before it listed can still score.",
              flush=True)
        pre_listing = pd.DataFrame(columns=["source", "date", "price"])
    else:
        #  Dead names: the registry ipoDate is their listing test (see pre_listing_rows).
        _dead_ids = set(cdx_dead["source"].dropna().astype(str)) if len(cdx_dead) else set()
        _ipo = ({} if not {"ipoDate", "entity_id"} <= set(registry.columns) else
                {e: d for e, d in zip(registry["entity_id"].astype(str),
                                      pd.to_datetime(registry["ipoDate"], errors="coerce"))
                 if e in _dead_ids})
        new["cdx_df"], new["BoMetric_df"], pre_listing = drop_pre_listing_rows(
            new["cdx_df"], new["BoMetric_df"], listing_grid, verbose=True, ipo_dates=_ipo)
        new["cdx_df"] = new["cdx_df"].reset_index(drop=True)
        new["BoMetric_df"] = new["BoMetric_df"].reset_index(drop=True)

    # MERGE-CONTENT GATE (ship-gate item 2, 2026-07-27).
    # The Stage-1 schema gate checks column PRESENCE; a merge can satisfy it and still be
    # scored-but-wrong, because the dead side is built by TODAY's code and the live side by
    # whatever built the panel.  Two measured cases on a real merge:
    #   * `CFOlessEarnings` (Tier S, w=1.0) 100.00% NaN on LIVE rows and 3.60% on dead --
    #     the column exists, so presence passes, and every live name fails a top-weight
    #     criterion on missing data;
    #   * `dAssetsToLongTermLiabilities` live rows hold the OLD quantity (totalAssets/LTD)
    #     scored with the NEW Sign=-1, i.e. the sign is inverted against the data.
    # So the check has to be on CONTENT, per column, per side of the merge -- the same shape
    # as the price-basis refusal, which is why it reuses that posture: refuse by default,
    # explicit override to proceed.
    # SCOPE = the ACTUAL Stage-1 criterion columns, derived from the same criterion dicts
    # calcScore's schema gate uses -- NOT every column in the frame.  Scanning all columns
    # made the gate over-broad and its message untrue: it refused a merge on
    # `uIncomeQuality`, a criterion RETIRED on 2026-07-26 (replaced by `CFOlessEarnings`),
    # which lingers in older panels and is read by nothing.  A retired column cannot cause
    # a scoring error, so refusing on it blocks a valid merge; only a column the scorer
    # actually reads can make the merged panel scored-wrong.  (Found by
    # test_skill_baseline::test_integration_determinism_and_ordering, 2026-07-27.)
    _b, _m, _d, _u, _s = cdic.getBaseMeanDiffUnitySpecialDicts()
    _crit_cols = set(
        list(_b)
        + ['m' + k[0].upper() + k[1:] for k in _m]
        + ['d' + k[0].upper() + k[1:] for k in _d]
        + ['u' + k[0].upper() + k[1:] for k in _u]
        + list(_s))
    _live_src = set(dmdic["BoMetric_df"]["source"].dropna().unique())
    _dead_src = set(bm_dead["source"].dropna().unique()) if len(bm_dead) else set()
    _bad = []
    if _dead_src:
        _bmm = new["BoMetric_df"]
        _is_live = _bmm["source"].isin(_live_src)
        _is_dead = _bmm["source"].isin(_dead_src)
        for _c in _bmm.columns:
            if _c in ("source", "date") or _c not in _crit_cols:
                continue
            _lv = pd.to_numeric(_bmm.loc[_is_live, _c], errors="coerce")
            _dv = pd.to_numeric(_bmm.loc[_is_dead, _c], errors="coerce")
            if len(_lv) == 0 or len(_dv) == 0:
                continue
            _lnan, _dnan = _lv.isna().mean(), _dv.isna().mean()
            # "present but empty on ONE side only" == the two sides were built by
            # different generations of the metric set.
            if _lnan > 0.99 and _dnan < 0.50:
                _bad.append((_c, "live %.2f%% NaN vs dead %.2f%% NaN" % (100 * _lnan,
                                                                        100 * _dnan)))
            elif _dnan > 0.99 and _lnan < 0.50:
                _bad.append((_c, "dead %.2f%% NaN vs live %.2f%% NaN" % (100 * _dnan,
                                                                        100 * _lnan)))
    if _bad:
        _bar = "!" * 78
        _msg = chr(10).join(
            ["", _bar,
             "!!! DEAD/LIVE MERGE CONTENT MISMATCH -- THE MERGED PANEL WOULD BE SCORED WRONG.",
             "!!! %d Stage-1 column(s) are populated on ONE side of the merge only, i.e. the"
             % len(_bad),
             "!!! live panel and the dead frames were built by DIFFERENT generations of the",
             "!!! metric set. Column presence passes; the CONTENT does not:"]
            + ["!!!   %-34s %s" % (c, why) for c, why in _bad[:12]]
            + ["!!! A Tier-S w=1.0 criterion that is all-NaN on the live side fails every live",
               "!!! name on missing data. FIX: re-fetch the live panel with the current code.",
               "!!!",
               "!!! WHAT THIS CHECK DOES *NOT* CATCH (audit C3, corrected 2026-07-31). It is a",
               "!!! NaN-COVERAGE test: it compares how OFTEN a column is populated on each side",
               "!!! of the merge. It therefore CANNOT detect an INVERTED or RENAMED metric --",
               "!!! both sides are fully populated in that case, the coverage matches, and this",
               "!!! banner stays silent while the merged panel scores the OLD quantity with the",
               "!!! NEW sign. An earlier version of this text claimed exactly that catch; it",
               "!!! never had it, and a safety banner that overstates its coverage is worse than",
               "!!! no banner, because the reliance it invites is unearned. Sign/definition",
               "!!! agreement across the merge is NOT verified anywhere here -- it rests on both",
               "!!! sides having been built by the same code generation, which is what a",
               "!!! re-fetch guarantees and what this check can only partially proxy.",
               _bar, ""])
        print(_msg, file=sys.stderr, flush=True)
        print(_msg, flush=True)
        if not _env_truthy("ALLOW_MERGE_CONTENT_MISMATCH"):
            raise SystemExit(
                "REFUSING to return a dead/live merged panel whose Stage-1 columns are "
                "populated on one side only (%d column(s): %s). Re-fetch the live panel, or "
                "set ALLOW_MERGE_CONTENT_MISMATCH=1 to proceed on a known-invalid basis."
                % (len(_bad), ", ".join(c for c, _ in _bad[:6])))
        print("ALLOW_MERGE_CONTENT_MISMATCH set: PROCEEDING on a known-invalid basis.",
              flush=True)
    new["pit_universe"] = universe
    #  Kept APART from the live panel's `inputSanityRefusals`: that frame is the restore map
    #  `data_quality` reads for the live rows, and the dead rows never pass through it.
    new["deadInputSanityRefusals"] = _sanity[0] if _sanity else None

    stats = dict(cdx_dead.attrs.get("build_stats", {}))
    stats.update({
        "merged": True, "as_of": str(pd.Timestamp(as_of).date()),
        "universe_size": len(universe),
        "exchange_scope": sorted(set(NA1_EXCHANGES) if exchange_filter is None
                                 else set(exchange_filter)),
        "dead_dropped_not_in_registry": len(dropped_no_registry),
        "pre_listing_rows_dropped": int(len(pre_listing)),
        "pre_listing_sources": int(pre_listing["source"].nunique()) if len(pre_listing) else 0,
    })
    new["preListingRowsDropped"] = pre_listing
    new["dead_merge_stats"] = stats
    if stats["dead_dropped_not_in_registry"]:
        print(f"WARNING [dead_merge M-3]: {stats['dead_dropped_not_in_registry']} dead "
              f"entities absent from the registry -> excluded from the PIT universe "
              f"(residual survivorship). e.g. {dropped_no_registry[:10]}", flush=True)
    if stats.get("ambiguous_registry"):
        print(f"NOTE [dead_merge]: {stats['ambiguous_registry']} dead symbols had >1 "
              f"registry row -> resolved by most-recent delistedDate (not silent).",
              flush=True)
    if verbose:
        print("merge_dead_into_dmdic:", stats, flush=True)
    return new, stats
