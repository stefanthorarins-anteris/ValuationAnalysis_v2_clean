"""
TAKEOVER / DELISTING VALUATION -- a pick that stopped trading inside the window COUNTS.

THE RULING (owner, 2026-12-16).  A takeover is a real outcome: shareholders received cash or
shares.  Dropping such a pick from the top-N statistics -- which is what `returns_core` does
when it marks the eval leg `terminal` and `target_clauses.measured` then excludes it -- biases
the result AGAINST a value filter, whose picks are disproportionately bought out.  A failure is
a real outcome too, and the same rule must book it at its (near-zero) last traded price.

THE RULE
    A position with no price at the window end is valued at its LAST TRADING DAY's adjClose
    (split+dividend adjusted, the same basis `returns_core` uses), and the proceeds are then
    held in the benchmark (URTH) from that day to the window end:

        total = (1 + r_stock[buy -> last day]) * (1 + r_URTH[last day -> window end]) - 1

    Excess is still measured against URTH over the FULL window, exactly as today; the carry
    only says "the cash went into the index", so a name acquired early neither wins nor loses
    against the index after its last day.

    BOTH STOCK LEGS COME FROM THE SAME DAILY SERIES.  The year-end grid's buy price and a daily
    series' last price may be on different adjustment bases or different scales (ATRI's dead
    series is 1/1000 of the true tape), so dividing one by the other would book an artefact.
    The grid buy price is used only as a CROSS-CHECK, as are the grid's own 12m/24m returns.

STATUSES (the three the top-N tables count)
    STATUS_END       priced at the window end (from the grid, or -- if the grid had a gap and
                     the daily series has the window-end close -- from the series, no carry).
    STATUS_LAST_DAY  stopped trading inside the window; priced to the last day + URTH carry.
    STATUS_UNPRICED  no usable price: no daily series, the series lacks the buy leg, the last
                     day is not after the buy date, or the series is REFUSED as suspect.  The
                     reason is a column, and the candidate return (if one could be formed) is
                     kept beside it so a refused name is reviewable rather than invisible.

ACQUIRED vs FAILED.  Nothing on disk distinguishes them: `death_signature.csv` classifies all
9,277 dead names `delisted_presence_only` and the registry carries no reason.  `exit_hint` is
a PRICE-PATTERN HEURISTIC (a pinned final tape reads like a pending cash deal; a sub-$1 close
far below the buy price reads like a failure) and is labelled as such.  It never changes the
return -- both kinds are booked at their last traded price.

DATA.  `fetch_daily` pulls `v3/historical-price-full/{SYM}?from=&to=` ONE CALL PER SYMBOL,
cached under `baseline_tools/price_data/daily_history/` (git-ignored with the rest of
price_data/), so a symbol is never fetched twice -- an EMPTY answer is cached too.  Every
charged attempt is counted through `getData_gen`'s HTTP tally and appended to a ledger file
in the same folder, so the budget survives across processes.
"""

import json
import os

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
CACHE_DIR = os.path.join(_HERE, "price_data", "daily_history")
LEDGER = os.path.join(CACHE_DIR, "_fetch_ledger.json")
BASEURL = "https://financialmodelingprep.com/api/"

STATUS_END = "end"
STATUS_LAST_DAY = "last_day"
STATUS_UNPRICED = "unpriced"
STATUSES = (STATUS_END, STATUS_LAST_DAY, STATUS_UNPRICED)

#  How far before an anchor a daily close may sit and still be that anchor's price.  Same 4
#  days as `returns_core.DEFAULT_FILL_WINDOW_DAYS` (Dec-31 venue holidays reach back to the
#  preceding Friday in 3).
LEG_WINDOW_DAYS = 4

#  A gap this long between consecutive TRADED rows (zero-volume rows dropped) is FLAGGED.  The
#  series is NOT cut at the gap: measured on the 2026-12-16 fetch, most resumptions are the SAME
#  issuer -- an illiquid name trading sparsely, or a failing name moving to OTC and printing
#  lower (LILM 0.21 -> 0.05) -- so cutting at the first silence (the first version) booked a
#  stale pre-gap price that flattered failures.  Ticker REUSE shows as a level jump across the
#  gap; an UP-move of GAP_UP_X or more across a gap is refused (that is the flattering case), a
#  down-move is used and flagged -- EXCEPT a gap that starts at the registry delist date, which
#  ends the series (see REUSE_GAP_DAYS for when).
GAP_DAYS = 30
GAP_UP_X = 3.0
#  TICKER-REUSE CUT.  A gap (> GAP_DAYS) that STARTS within REUSE_NEAR_DELIST_DAYS of the
#  registry delist date ends the old issuer's series there.
#    * Over REUSE_GAP_DAYS: always cut (the original rule; MN).
#    * Shorter (review F3-4, 2026-12-19): cut too -- a cash takeover at $50 whose ticker went to
#      a $10 SPAC three months later was booked at -80% -- BUT ONLY WHERE THE UNCUT SERIES WOULD
#      HAVE BEEN VALUED.  If the uncut series is refused (the GAP_UP_X jump, a level break, ...)
#      the refusal stands (delta review D-1): MEDS resumes x25.1 after a 154-day silence, which
#      reads as a 1:25 reverse split of the SAME issuer, and cutting it booked +54% on what was
#      most likely a large loss.  So the short cut can only change a name the uncut rule VALUED.
#  KNOWN, OWNER'S CALL: a failing name delisted, dark >30 days, resuming LOWER on OTC (LILM's
#  shape) is valued at its last exchange price, not the lower OTC one.  No cached name hits it.
REUSE_GAP_DAYS = 180
REUSE_NEAR_DELIST_DAYS = 30


def _drop_stale_tail(traded, raw):
    """Where a series is ENDED at a gap, its last day must be the last REAL trade (delta review
    D-6).  Vendors pad a dead line with rows that repeat an earlier session exactly: STER's
    2024-11-14 repeats 2024-10-30's close AND volume (16.74, 865,786), right after a zero-volume
    day.  A trailing traded row is dropped (repeatedly; one row is always kept) when
      * the raw row just before it has zero/missing volume, AND
      * its (close, volume) equals the preceding TRADED row's exactly.
    Both conditions: a pinned cash-deal tape repeats its price on real, varying volume, and a
    thin name can repeat a print -- neither is stale."""
    if "volume" not in traded or "close" not in traded:
        return traded
    rv = pd.to_numeric(raw["volume"], errors="coerce")
    while len(traded) > 1:
        a, b = traded.iloc[-2], traded.iloc[-1]
        prior = rv[raw["date"] < b["date"]]
        after_dark = len(prior) and not (prior.iloc[-1] > 0)
        same = (b["close"] == a["close"]) and (b["volume"] == a["volume"])
        if not (after_dark and same):
            break
        traded = traded.iloc[:-1]
    return traded

#  Cross-check tolerances.  Both are on the GROWTH FACTOR ratio |(1+a)/(1+b) - 1|.
#  SOFT: worth a flag (adjustment-basis drift between a grid pulled one day and a series pulled
#  another moves dividend payers by a few percent).  HARD: the two sources disagree about what
#  happened -- one of them is wrong, and the series is refused.
INTERIM_SOFT = 0.10
INTERIM_HARD = 0.25

#  LEVEL BREAKS.  The failure that breaks a same-series ratio is a SCALE CHANGE between the buy
#  day and the last day: adjClose jumps by ~10x/100x/1000x in one session while the tape did
#  not move.  A one-day adjClose move of JUMP_X or more (either way) is REFUSED unless the
#  vwap moved with it (vwap one-day move >= JUMP_X / VWAP_FOLLOW), which reads as a genuine
#  move -- flagged, used.
#  vwap is a CORROBORATOR ONLY, never a test on its own: measured on the 2026-12-16 fetch, FMP's
#  vwap is on the UNADJUSTED tape for split-adjusted history (CANO, CLEU, CPTN, EAR read
#  vwap/close ~100 before a reverse split) and is junk on many final sessions (PTVE, VOXX, IKNA,
#  RPHM, BRMI.TO read ~0.25-0.33 on the last day).  A first version refused on
#  "vwap/close differs between buy and last day" and wrongly refused all nine of those.
#  ATRI's constant ~1000x vwap/close offset leaves the adjClose ratio valid; it is FLAGGED.
JUMP_X = 10.0
VWAP_FOLLOW = 3.0
#  A final print far ABOVE the preceding sessions is the flattering artefact; refused.
LAST_SPIKE_X = 3.0
SCALE_OFFSET_FLAG = 5.0      # median vwap/close beyond 5x (or below 1/5): flagged only

#  Grid buy price vs the series' own buy-day adjClose: beyond 2x is a level mismatch (flag).
LEVEL_FLAG = 2.0


# --------------------------------------------------------------------------- #
#  CACHE + FETCH                                                              #
# --------------------------------------------------------------------------- #
def _cache_path(symbol):
    safe = "".join(c if (c.isalnum() or c in ".-_") else "_" for c in symbol)
    return os.path.join(CACHE_DIR, safe + ".csv")


def is_cached(symbol):
    return os.path.exists(_cache_path(symbol))


def load_daily(symbol):
    """Cached daily series, oldest first, or None if never fetched.  An empty DataFrame means
    'fetched, the vendor had nothing' -- different from never asked."""
    p = _cache_path(symbol)
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def _ledger_read():
    if os.path.exists(LEDGER):
        with open(LEDGER) as f:
            return json.load(f)
    return {"calls": 0, "symbols": {}}


def _ledger_add(symbol, n_calls, n_rows, status):
    led = _ledger_read()
    led["calls"] = int(led.get("calls", 0)) + int(n_calls)
    led["symbols"][symbol] = {"calls": int(n_calls), "rows": int(n_rows), "status": status}
    with open(LEDGER, "w") as f:
        json.dump(led, f, indent=1)
    return led["calls"]


def calls_used():
    return int(_ledger_read().get("calls", 0))


def read_api_key(path=None):
    path = path or os.path.join(_REPO, "fmpAPIkey.txt")
    with open(path) as f:
        return f.read().strip()


KEEP_COLS = ["date", "close", "adjClose", "vwap", "volume"]


def fetch_daily(symbol, api_key, frm="2018-12-01", to="2025-12-31", budget=None):
    """One charged call for `symbol` (no retry), cached.  Returns (df, n_calls).

    Already cached -> (cached df, 0), no network.  `budget` is the cumulative ceiling across
    the ledger; at or over it the call is NOT made and (None, 0) is returned.
    """
    if is_cached(symbol):
        return load_daily(symbol), 0
    if budget is not None and calls_used() >= budget:
        return None, 0
    import getData_gen as gdg
    os.makedirs(CACHE_DIR, exist_ok=True)
    base = gdg.http_tally_snapshot()
    url = f"{BASEURL}v3/historical-price-full/{symbol}?from={frm}&to={to}&apikey={api_key}"
    js = gdg.safe_get(url, retries=1, timeout=30)
    n_calls = int(gdg.http_tally_delta(base)["calls"])
    hist = js.get("historical") if isinstance(js, dict) else (js if isinstance(js, list) else None)
    if js is None:
        #  A transport failure is NOT cached: it says nothing about the symbol.  The charged
        #  attempt still goes on the ledger.
        _ledger_add(symbol, n_calls, 0, "failed")
        return None, n_calls
    df = pd.DataFrame(hist or [])
    for c in KEEP_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[KEEP_COLS]
    df.to_csv(_cache_path(symbol), index=False)
    _ledger_add(symbol, n_calls, len(df), "ok" if len(df) else "empty")
    return load_daily(symbol), n_calls


# --------------------------------------------------------------------------- #
#  THE RULE                                                                   #
# --------------------------------------------------------------------------- #
def _asof(df, day, window_days=LEG_WINDOW_DAYS):
    """Last row with date in [day - window, day] and a positive adjClose, or None."""
    day = pd.Timestamp(day)
    lo = day - pd.Timedelta(days=window_days)
    m = (df["date"] <= day) & (df["date"] >= lo) & (pd.to_numeric(df["adjClose"], errors="coerce") > 0)
    sub = df[m]
    return None if sub.empty else sub.iloc[-1]


def _bench_asof(bench, day):
    """Benchmark level on the last date <= day (no window: the index trades every weekday)."""
    s = bench[bench.index <= pd.Timestamp(day)]
    return None if s.empty else float(s.iloc[-1])


def _growth_gap(a, b):
    return abs((1.0 + a) / (1.0 + b) - 1.0)


def _exit_hint(tail, buy_px, last_px):
    """PRICE-PATTERN HEURISTIC, not a fact.  See the module docstring."""
    if last_px < 1.0 and last_px / buy_px < 0.2:
        return "failed_likely(heuristic)"
    c = pd.to_numeric(tail["close"], errors="coerce").dropna()
    if len(c) >= 10 and c.median() > 0 and (c.max() - c.min()) / c.median() < 0.03:
        return "acquired_likely(heuristic: pinned tape)"
    return "unknown"


def value_position(series, buy_date, eval_date, bench, bench_end_date=None,
                   grid_buy_px=None, interim=None, delisted_date=None, divs=None,
                   _short_reuse_cut=True):
    """Value ONE position under the takeover rule.  Pure: no I/O.

    series        daily frame (date, close, adjClose[, vwap, volume]), any order; may be None.
    buy_date      the day the position is opened (the grid's date_actual for the buy anchor).
    eval_date     the window end.
    bench         URTH daily adjClose, pd.Series indexed by Timestamp.
    bench_end_date the day the carry ends (the grid URTH date_actual at the eval anchor);
                  defaults to eval_date.
    grid_buy_px   the grid's buy adjClose -- CROSS-CHECK ONLY, never a leg.
    interim       [(date, grid_return), ...] the grid's own measured returns from buy_date
                  (e.g. 12m/24m where 'ok') -- the series must reproduce them.
    delisted_date the registry's delistedDate: a soft consistency flag, AND the ticker-reuse
                  cut -- a silence of more than GAP_DAYS that BEGINS within
                  REUSE_NEAR_DELIST_DAYS of the registry delisting is the old issuer's end; rows
                  after it belong to whoever took the ticker next (MN: Manning & Napier,
                  acquired 2022; the symbol now belongs to a 2026 listing).  A silence of
                  REUSE_GAP_DAYS or less is cut only if the uncut series would be valued
                  (see REUSE_GAP_DAYS); the cut series ends at its last REAL trade.
    divs          the name's dividend history (load_dividends) or None.  Applied ONLY when the
                  series is unadjusted (adjClose == close everywhere): see dividend_factor.

    Returns a dict: status, reason, flags (';'-joined), buy_day, buy_px, last_day, last_px,
    r_stock, r_carry, total_return, candidate_return (set even when refused), exit_hint.
    """
    out = {"status": STATUS_UNPRICED, "reason": "", "flags": "", "buy_day": pd.NaT,
           "buy_px": np.nan, "last_day": pd.NaT, "last_px": np.nan, "r_stock": np.nan,
           "r_carry": np.nan, "total_return": np.nan, "candidate_return": np.nan,
           "exit_hint": "", "r_price": np.nan, "div_factor": 1.0, "div_note": ""}
    flags = []
    if series is None:
        out["reason"] = "no_daily_series_fetched"
        return out
    if series.empty:
        out["reason"] = "vendor_returned_no_history"
        return out
    df = series.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["adjClose"] = pd.to_numeric(df["adjClose"], errors="coerce")
    df = df.sort_values("date").reset_index(drop=True)
    buy_date, eval_date = pd.Timestamp(buy_date), pd.Timestamp(eval_date)
    bench_end_date = pd.Timestamp(bench_end_date) if bench_end_date is not None else eval_date

    b = _asof(df, buy_date)
    if b is None:
        out["reason"] = "series_has_no_buy_leg"
        return out
    out["buy_day"], out["buy_px"] = b["date"], float(b["adjClose"])

    # --- the last trading day: after the buy, on/before the window end, before any long gap
    traded = df[(df["date"] > b["date"]) & (df["date"] <= eval_date) & (df["adjClose"] > 0)]
    if "volume" in traded and traded["volume"].notna().any():
        vol = pd.to_numeric(traded["volume"], errors="coerce")
        traded = traded[(vol > 0) | vol.isna()]
    if traded.empty:
        out["reason"] = "last_trading_day_not_after_buy"
        return out
    d = traded["date"].diff().dt.days
    gaps = d[d > GAP_DAYS]
    gap_up = []
    if delisted_date is not None and len(gaps):
        dd = pd.Timestamp(delisted_date)
        for gi in gaps.index:
            k = traded.index.get_loc(gi)
            start = traded.iloc[k - 1]["date"]
            if abs((start - dd).days) > REUSE_NEAR_DELIST_DAYS:
                continue
            if d.loc[gi] <= REUSE_GAP_DAYS:
                if not _short_reuse_cut:
                    continue
                #  D-1: the short cut may only change a name the uncut rule would VALUE.
                uncut = value_position(series, buy_date, eval_date, bench, bench_end_date,
                                       grid_buy_px, interim, delisted_date, divs,
                                       _short_reuse_cut=False)
                if uncut["status"] == STATUS_UNPRICED:
                    return uncut
            flags.append("ticker_reuse_cut: dark from %s (registry delist %s) until %s; "
                         "later rows ignored" % (start.date(), dd.date(),
                                                 traded.loc[gi, "date"].date()))
            traded = _drop_stale_tail(traded.iloc[:k], df)
            if traded.iloc[-1]["date"] != start:
                flags.append("stale_tail_dropped: last real trade %s"
                             % traded.iloc[-1]["date"].date())
            d = traded["date"].diff().dt.days
            gaps = d[d > GAP_DAYS]
            break
    for gi in gaps.index:
        k = traded.index.get_loc(gi)
        before, after = traded.iloc[k - 1], traded.iloc[k]
        x = float(after["adjClose"]) / float(before["adjClose"])
        flags.append("series_gap>%dd: dark %s..%s, x%.3g across"
                     % (GAP_DAYS, before["date"].date(), after["date"].date(), x))
        if x >= GAP_UP_X:
            gap_up.append("gap_resume_level_up_%s x%.3g(ticker reuse?)" % (after["date"].date(), x))
    last = traded.iloc[-1]
    out["last_day"], out["last_px"] = last["date"], float(last["adjClose"])
    out["r_price"] = out["last_px"] / out["buy_px"] - 1.0
    if divs is not None:
        f, _n, note = dividend_factor(df, divs, b["date"], last["date"])
        out["div_factor"], out["div_note"] = f, note
    r_stock = (1.0 + out["r_price"]) * out["div_factor"] - 1.0
    out["r_stock"] = r_stock

    at_end = last["date"] >= eval_date - pd.Timedelta(days=LEG_WINDOW_DAYS)
    if at_end:
        r_carry = 0.0
    else:
        lv0, lv1 = _bench_asof(bench, last["date"]), _bench_asof(bench, bench_end_date)
        if lv0 is None or lv1 is None:
            out["reason"] = "benchmark_missing_for_carry"
            return out
        r_carry = lv1 / lv0 - 1.0
    out["r_carry"] = r_carry
    total = (1.0 + r_stock) * (1.0 + r_carry) - 1.0
    out["candidate_return"] = total
    tail = traded.tail(20)
    out["exit_hint"] = "" if at_end else _exit_hint(tail, out["buy_px"], out["last_px"])

    # --- sanity: hard refusals first
    refuse = list(gap_up)
    win = df[(df["date"] >= b["date"]) & (df["date"] <= last["date"]) & (df["adjClose"] > 0)]
    adj = win["adjClose"].astype(float).values
    vw = pd.to_numeric(win["vwap"], errors="coerce").values if "vwap" in win else np.full(len(win), np.nan)
    cl = pd.to_numeric(win["close"], errors="coerce").values if "close" in win else np.full(len(win), np.nan)
    if len(adj) > 1:
        jr = adj[1:] / adj[:-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            vr = vw[1:] / vw[:-1]
        for k in np.where((jr >= JUMP_X) | (jr <= 1.0 / JUMP_X))[0]:
            v = vr[k]
            follows = (v == v) and v > 0 and (max(v, 1 / v) >= JUMP_X / VWAP_FOLLOW) and \
                ((v > 1) == (jr[k] > 1))
            tag = "%s x%.3g" % (pd.Timestamp(win["date"].iloc[k + 1]).date(), jr[k])
            if follows:
                flags.append("one_day_move_%s(vwap follows)" % tag)
            else:
                refuse.append("level_break_%s(vwap does not follow)" % tag)
        prev = adj[-11:-1]
        if len(prev) >= 3 and adj[-1] / np.median(prev) >= LAST_SPIKE_X:
            refuse.append("last_print_spike(x%.3g vs prior 10-session median)"
                          % (adj[-1] / np.median(prev)))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = vw / cl
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    if len(ratio):
        med = float(np.median(ratio))
        if max(med, 1 / med) > SCALE_OFFSET_FLAG:
            flags.append("vwap/close median ~%.3g (vwap basis differs; adjClose ratio used)" % med)
    for (dt, g) in (interim or []):
        if g is None or g != g:
            continue
        p = _asof(df, dt)
        if p is None:
            continue
        rs = float(p["adjClose"]) / out["buy_px"] - 1.0
        gap = _growth_gap(rs, g)
        if gap > INTERIM_HARD:
            refuse.append("interim_mismatch@%s(series %.3f vs grid %.3f)" % (pd.Timestamp(dt).date(), rs, g))
        elif gap > INTERIM_SOFT:
            flags.append("interim_drift@%s(series %.3f vs grid %.3f)" % (pd.Timestamp(dt).date(), rs, g))
    if grid_buy_px is not None and grid_buy_px == grid_buy_px and grid_buy_px > 0:
        lr = out["buy_px"] / float(grid_buy_px)
        if max(lr, 1 / lr) > LEVEL_FLAG:
            flags.append("grid_vs_series_buy_level x%.3g" % lr)
    if not (out["last_px"] > 0 and np.isfinite(out["last_px"])):
        refuse.append("bad_last_price")
    if delisted_date is not None and not at_end:
        dd = pd.Timestamp(delisted_date)
        if abs((last["date"] - dd).days) > 10:
            flags.append("last_day %s vs registry delist %s" % (last["date"].date(), dd.date()))

    out["flags"] = ";".join(flags)
    if refuse:
        out["reason"] = "refused:" + ";".join(refuse)
        return out
    out["status"] = STATUS_END if at_end else STATUS_LAST_DAY
    out["total_return"] = total
    return out


# --------------------------------------------------------------------------- #
#  HARNESS HOOK (opt-in)                                                      #
# --------------------------------------------------------------------------- #
def make_resolver(prices_csvs=None, registry_csv=None, bench_symbol="URTH"):
    """A callable (ticker, buy_anchor, eval_anchor) -> value_position dict, for
    `returns_core.compute_returns(takeover=...)` or `price_source.takeover = ...`.

    OFFLINE: reads only the daily cache (never fetches); a symbol not in the cache resolves to
    'unpriced' and `compute_returns` falls through to its unchanged terminal policy.
    `prices_csvs` (the year-end grid files) supply each leg's `date_actual` so the buy day and
    the carry end match the grid's own settlement days (2020/2022 anchors resolve to 12-28 /
    12-27); without them the anchor dates are used.  `registry_csv` adds the soft
    delist-date consistency flag.
    """
    ub = load_daily(bench_symbol)
    if ub is None or ub.empty:
        raise RuntimeError("takeover resolver: no cached daily %s series in %s"
                           % (bench_symbol, CACHE_DIR))
    bench = pd.Series(ub["adjClose"].values, index=ub["date"])
    dact, gpx = {}, {}
    for pth in (prices_csvs or []):
        g = pd.read_csv(pth, usecols=["date_requested", "date_actual", "symbol", "adjClose"])
        for s, d, a, x in zip(g.symbol, g.date_requested, g.date_actual, g.adjClose):
            dact.setdefault((s, d), a)
            gpx.setdefault((s, d), x)
    reg = {}
    if registry_csv and os.path.exists(registry_csv):
        reg = pd.read_csv(registry_csv).drop_duplicates("symbol").set_index("symbol")[
            "delistedDate"].to_dict()
    anchors = sorted({d for (_s, d) in gpx})
    cache = {}

    def resolve(ticker, buy_date, eval_date):
        if ticker not in cache:
            cache[ticker] = load_daily(ticker)
        #  The grid's own interim returns (every anchor strictly inside the window where the
        #  grid priced the name) are the cross-check the series must reproduce.
        p0 = gpx.get((ticker, buy_date))
        interim = []
        if p0:
            for a in anchors:
                if str(buy_date) < a < str(eval_date) and (ticker, a) in gpx:
                    interim.append((dact.get((ticker, a), a), gpx[(ticker, a)] / p0 - 1.0))
        return value_position(cache[ticker], dact.get((ticker, buy_date), buy_date), eval_date,
                              bench, bench_end_date=dact.get((bench_symbol, eval_date), eval_date),
                              grid_buy_px=p0, interim=interim,
                              delisted_date=reg.get(ticker), divs=load_dividends(ticker))
    return resolve


# --------------------------------------------------------------------------- #
#  DIVIDENDS for series FMP never dividend-adjusted                           #
# --------------------------------------------------------------------------- #
#  MEASURED 2026-12-16: FMP's frozen series for many dead names carry adjClose == close on
#  every row (BPMP, PZN, PBFX, KL, CINR -- distribution payers), while LIVE names' adjClose is
#  dividend-adjusted (URTH's grid legs reproduce today's adjusted series to 0.0002).  So a
#  last-day return off such a series is PRICE-ONLY where a window-end return on a live name is
#  TOTAL.  `dividend_factor` closes that gap for unadjusted series only; an adjusted series
#  already carries its dividends in adjClose and gets factor 1 (adding them would double-count).
DIV_DIR = os.path.join(_HERE, "price_data", "dividends")


def _div_path(symbol):
    safe = "".join(c if (c.isalnum() or c in ".-_") else "_" for c in symbol)
    return os.path.join(DIV_DIR, safe + ".csv")


def load_dividends(symbol):
    """Cached dividends (date, adjDividend, dividend), or None if never fetched."""
    p = _div_path(symbol)
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    if len(df):
        df["date"] = pd.to_datetime(df["date"])
    return df


def fetch_dividends(symbol, api_key, budget=None):
    """One charged call (no retry), cached -- an empty answer is cached too."""
    if os.path.exists(_div_path(symbol)):
        return load_dividends(symbol), 0
    if budget is not None and calls_used() >= budget:
        return None, 0
    import getData_gen as gdg
    os.makedirs(DIV_DIR, exist_ok=True)
    base = gdg.http_tally_snapshot()
    js = gdg.safe_get(f"{BASEURL}v3/historical-price-full/stock_dividend/{symbol}?apikey={api_key}",
                      retries=1, timeout=30)
    n = int(gdg.http_tally_delta(base)["calls"])
    if js is None:
        _ledger_add("div:" + symbol, n, 0, "failed")
        return None, n
    hist = js.get("historical") if isinstance(js, dict) else (js if isinstance(js, list) else [])
    df = pd.DataFrame(hist or [])
    for c in ("date", "adjDividend", "dividend"):
        if c not in df.columns:
            df[c] = np.nan
    df = df[["date", "adjDividend", "dividend"]]
    df.to_csv(_div_path(symbol), index=False)
    _ledger_add("div:" + symbol, n, len(df), "ok" if len(df) else "empty")
    return load_dividends(symbol), n


def series_is_unadjusted(series):
    """True when adjClose == close on every row: FMP applied no dividend adjustment."""
    c = pd.to_numeric(series["close"], errors="coerce")
    a = pd.to_numeric(series["adjClose"], errors="coerce")
    ok = (c > 0) & a.notna()
    return bool(ok.any()) and bool(((a[ok] - c[ok]).abs() / c[ok]).max() < 1e-6)


def dividend_factor(series, divs, buy_day, last_day):
    """Reinvested-dividend growth factor over (buy_day, last_day] for an UNADJUSTED series:
    prod(1 + d_k / close on the session before ex-date k).  Returns (factor, n_divs, note).
    1.0 for an adjusted series, an empty history, or no ex-date in the window."""
    if series is None or series.empty or not series_is_unadjusted(series):
        return 1.0, 0, "series adjusted" if series is not None and len(series) else ""
    if divs is None:
        return 1.0, 0, "dividends not fetched"
    if not len(divs):
        return 1.0, 0, "no dividends on record"
    s = series.sort_values("date")
    d = divs[(divs["date"] > pd.Timestamp(buy_day)) & (divs["date"] <= pd.Timestamp(last_day))]
    f, n = 1.0, 0
    for dt, amt in zip(d["date"], pd.to_numeric(d["adjDividend"], errors="coerce")
                       .fillna(pd.to_numeric(d["dividend"], errors="coerce"))):
        prev = s[s["date"] < dt]
        if prev.empty or not (amt == amt) or amt <= 0:
            continue
        f *= 1.0 + float(amt) / float(prev["adjClose"].iloc[-1])
        n += 1
    return f, n, "%d dividends reinvested" % n
