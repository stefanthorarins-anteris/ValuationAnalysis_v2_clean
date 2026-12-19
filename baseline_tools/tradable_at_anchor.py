"""
TRADABLE AT THE ANCHOR -- a name enters the as-of-D backtest universe only if it really traded
at D (owner ruling 2026-12-16: "either it could not be bought -- drop it -- or we must find its
price").

THE CASE.  SKHY (SK Hynix's US line; first trade July 2026) was "picked" at end-2018, 2021 and
2022 on fundamentals back-filled from the Korean line; PLSM first traded January 2026.  The
pre-listing row drop in `dead_merge` (`pre_listing_rows`) misses both because it convicts only
a LEADING RUN OF ONE REPEATED PRICE, and their back-filled prices vary.  This module asks the
direct question instead: is there a real traded price at D?

THE TEST, per (symbol, D), first match wins:
    priced            the year-end grid prices the symbol at D (with the grid's own per-venue
                      4-day holiday fill, `returns_core.PriceSource`)            -> ELIGIBLE
    priced_successor  the issuer-continuity map names a successor line that the grid prices
                      at D (RDS-A -> SHEL: the vendor keys the history there)     -> ELIGIBLE
    traded_daily      the daily cache (`takeover_value`) shows a session with volume in
                      [D - 7 days, D]                                             -> ELIGIBLE
    venue_not_covered the grid did not cover the symbol's venue at D (Korea is ~0% covered at
                      year-ends), so absence is not evidence                      -> ELIGIBLE
    traded_no_price   no price at D, but the company demonstrably traded: the registry has it
                      listed at D (ipoDate <= D < delistedDate), or the grid priced it at an
                      EARLIER anchor.  A real company with a data hole.  KEPT, and reported by
                      name -- it is an unpriced pick, not a non-existent one      -> ELIGIBLE
    never_traded_yet  the grid's first price for the symbol (or its successor) is AFTER D, or
                      the registry ipoDate is after D                             -> DROPPED
                      LONG HISTORY: when the name's statements start more than BACKFILL_MAX
                      (3y + a quarter, the most a registration statement carries;
                      `dead_merge.PRE_LISTING_MAX_RUN`) before its first price, two different
                      things land here, and a SIBLING LINE tells them apart:
      never_traded_yet_other_line   the issuer has ANOTHER line in the universe or registry
                      (same normalised company name): a foreign issuer whose US line came
                      later (SKHY/000660.KS, ABVX/ABVX.PA, VALN/VLA.PA, DOO/DOO.TO).  This
                      line could not be bought at D                               -> DROPPED
      traded_prior_identity         no other line: a RE-EMERGENCE or relisting on the same
                      ticker (HTZ, NE, SDRL, IHRT, CBL -- the OLD equity traded at D and mostly
                      died).  KEPT as an unpriced row and named, per the ruling that real
                      companies are not dropped to make a table complete.  KNOWN COST: a true
                      IPO whose vendor history runs long and has no other line (ZIM, CAI,
                      GRDN) is kept as an unpriced row too -- visible, never silent. -> ELIGIBLE
    duplicate_of_successor  priced only through its successor AND the successor line is in
                      the same anchor's universe (ATD-B.TO beside ATD.TO): one company, one
                      line -- the old line is dropped so it is not counted twice  -> DROPPED
    no_price_ever     never priced anywhere in our data (grid, daily cache, successor) and no
                      registry listing.  Treated as not yet trading (SKHY, PLSM) and LISTED by
                      name so a real company landing here is visible              -> DROPPED

WHY THE REPEATED-PRICE ROW DROP STAYS.  This test removes a NAME at an ANCHOR.  The row drop
removes pre-listing STATEMENT ROWS from cdx/BoMetric, which matters after the name lists: the
TTM / growth windows at the first real anchor would otherwise still read the back-filled
quarters (TORO's 2021-Q4..2022-Q4 rows feed its 2023 window).  Different job; both run.
"""
import os

import numpy as np
import pandas as pd

import returns_core as rc
import issuer_continuity as icont

ELIGIBLE = ("priced", "priced_successor", "traded_daily", "venue_not_covered", "traded_no_price",
            "traded_prior_identity")
BACKFILL_MAX = pd.Timedelta(days=3 * 365 + 92)
DROPPED = ("never_traded_yet", "never_traded_yet_other_line", "no_price_ever",
           "duplicate_of_successor")
DAILY_WINDOW_DAYS = 7

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_GRID = (os.path.join(_HERE, "price_data", "real_prices.csv"),
                os.path.join(_HERE, "price_data", "real_prices_2025.csv"))
#  {symbol: first statement date}, built once from the live panel's cdx_df and the dead
#  fundamentals pickle (price_data/, git-ignored).  Absent -> the acquittal cannot fire and the
#  first-price test alone decides (stated in the report line).
DEFAULT_FIRST_FILING = os.path.join(_HERE, "price_data", "first_filing_dates.csv")
#  symbol/name of the live universe (a panel's Tickers_df), for the sibling-line test when no
#  panel is at hand (the yardstick).  The harness passes the panel's own Tickers_df instead.
DEFAULT_TICKERS = os.path.join(_HERE, "price_data", "tickers_names.csv")


def _norm_name(n):
    import re
    n = re.sub(r"[^a-z0-9 ]", " ", str(n).lower())
    n = re.sub(r"\b(inc|corp|corporation|ltd|limited|plc|sa|ag|nv|se|co|company|holdings?|group|"
               r"the|ordinary|shares?|adr|ads|american depositary|class [a-z]|common stock)\b",
               " ", n)
    return " ".join(n.split())


def sibling_symbols(tickers_df=None, registry=None):
    """Symbols whose issuer has ANOTHER exchange-listed line (same normalised company name)
    among the live tickers or the delisted registry.  OTC lines do not count as a sibling:
    a re-emerged issuer's old or grey-market line (NE / NBLWF, SDRL / SDRLF) is exactly what
    must NOT make it look like a foreign issuer with a home line."""
    frames = []
    if tickers_df is not None and len(tickers_df) and "name" in tickers_df:
        frames.append(pd.DataFrame({"symbol": tickers_df["symbol"].astype(str),
                                    "name": tickers_df["name"],
                                    "exch": tickers_df.get("exchangeShortName", "")}))
    if registry is not None and len(registry) and "companyName" in registry:
        frames.append(pd.DataFrame({"symbol": registry["symbol"].astype(str),
                                    "name": registry["companyName"],
                                    "exch": registry.get("exchange", "")}))
    if not frames:
        return set()
    f = pd.concat(frames).drop_duplicates("symbol")
    f = f[~f["exch"].astype(str).str.upper().isin(["OTC", "PNK", "OTCQX", "OTCQB", "OTCMKTS"])]
    f["k"] = f["name"].map(_norm_name)
    f = f[f["k"] != ""]
    n = f.groupby("k")["symbol"].transform("nunique")
    return set(f.loc[n > 1, "symbol"])


def _venue(symbol):
    s = str(symbol)
    return s.rsplit(".", 1)[1] if "." in s else "US"


class Eligibility:
    """Built once per run; `check(symbol, D)` per name.  Offline (grid + daily cache only)."""

    def __init__(self, grid_paths=DEFAULT_GRID, registry=None, continuity=None,
                 use_daily_cache=True, price_source=None,
                 first_filing_csv=DEFAULT_FIRST_FILING, tickers_df=None):
        paths = [p for p in (grid_paths or ()) if p and os.path.exists(p)]
        if price_source is None:
            #  NO SILENT FALLBACK (review F3-3).  Without the grid the tradable test cannot run,
            #  and quietly dropping it would change the universe -- a change of basis that
            #  looks like a normal run.  Stop, and say how to opt out on purpose.
            if not paths:
                raise FileNotFoundError(
                    "tradable_at_anchor: the year-end price grid is absent (looked for: %s). "
                    "The tradable-at-anchor universe filter needs it.  Either restore "
                    "baseline_tools/price_data/ (git-ignored, machine-local), or opt out "
                    "EXPLICITLY with dead_merge.pit_universe(..., tradable=False) -- which "
                    "measures on the pre-2026-12-16 universe and must be reported as such."
                    % ", ".join(str(p) for p in (grid_paths or ()) if p))
            price_source = rc.PriceSource(paths[0], supp_csv=paths[1:] or None)
        self.ps = price_source
        import dead_merge as dm
        grid = dm.load_listing_grid(paths)
        self.covered, self.first = grid if grid else ({}, {})
        self.anchors = list(self.ps.anchors)
        self.cmap = icont.load() if continuity is None else dict(continuity)
        self.reg = {}
        if registry is not None and len(registry):
            r = registry.copy()
            for c in ("ipoDate", "delistedDate"):
                r[c] = pd.to_datetime(r.get(c), errors="coerce")
            for row in r.drop_duplicates("symbol").itertuples(index=False):
                self.reg[str(row.symbol)] = (row.ipoDate, row.delistedDate)
        self.first_filing = {}
        if first_filing_csv and os.path.exists(first_filing_csv):
            ff = pd.read_csv(first_filing_csv)
            ff["first_filing"] = pd.to_datetime(ff["first_filing"], errors="coerce")
            self.first_filing = ff.dropna().groupby("symbol")["first_filing"].min().to_dict()
        if tickers_df is None and os.path.exists(DEFAULT_TICKERS):
            tickers_df = pd.read_csv(DEFAULT_TICKERS)
        self.siblings = sibling_symbols(tickers_df, registry)
        self.use_daily = use_daily_cache
        self._daily = {}

    def _daily_traded(self, sym, D):
        if not self.use_daily:
            return False
        if sym not in self._daily:
            try:
                import takeover_value as tv
                self._daily[sym] = tv.load_daily(sym)
            except Exception:
                self._daily[sym] = None
        d = self._daily[sym]
        if d is None or not len(d):
            return False
        lo = D - pd.Timedelta(days=DAILY_WINDOW_DAYS)
        m = (d["date"] <= D) & (d["date"] >= lo) & (pd.to_numeric(d["adjClose"], errors="coerce") > 0)
        if "volume" in d:
            m &= pd.to_numeric(d["volume"], errors="coerce").fillna(1) > 0
        return bool(m.any())

    def _daily_first(self, sym):
        d = self._daily.get(sym)
        if d is None or not len(d):
            return None
        v = d[pd.to_numeric(d.get("volume", 1), errors="coerce").fillna(1) > 0]
        return v["date"].min() if len(v) else None

    def check(self, symbol, D):
        """(eligible: bool, category: str) -- see the module docstring."""
        sym, Ds = str(symbol), str(pd.Timestamp(D).date())
        Dt = pd.Timestamp(Ds)
        succ = (self.cmap.get(sym) or {}).get("successor")
        if self.ps.price(sym, Ds) is not None:
            return True, "priced"
        if succ and self.ps.price(succ, Ds) is not None:
            return True, "priced_successor"
        if self._daily_traded(sym, Dt):
            return True, "traded_daily"
        cov = self.covered.get(_venue(sym))
        if cov is None or not len(cov) or not (cov == np.datetime64(Dt, "ns")).any():
            return True, "venue_not_covered"
        ipo, dl = self.reg.get(sym, (None, None))
        if ipo is not None and not pd.isna(ipo) and ipo > Dt:
            return False, "never_traded_yet"
        if ipo is not None and not pd.isna(ipo) and (dl is None or pd.isna(dl) or dl > Dt):
            return True, "traded_no_price"
        firsts = [f for f in (self.first.get(sym), self.first.get(succ) if succ else None,
                              self._daily_first(sym)) if f is not None]
        if firsts:
            f = min(pd.Timestamp(x) for x in firsts)
            if f < Dt:
                return True, "traded_no_price"
            ff = self.first_filing.get(sym)
            if ff is not None and ff <= Dt and (f - ff) > BACKFILL_MAX:
                if sym in self.siblings:
                    return False, "never_traded_yet_other_line"
                return True, "traded_prior_identity"
            return False, "never_traded_yet"
        return False, "no_price_ever"

    def filter(self, symbols, D, sym_of=None):
        """(kept, report).  `sym_of` maps a universe id to its price symbol (entity_id ->
        registry symbol); identity by default.  report: {category: [ids]}."""
        symbols = list(symbols)
        present = {sym_of(e) if sym_of else str(e) for e in symbols}
        kept, rep = [], {}
        for e in symbols:
            sym = sym_of(e) if sym_of else str(e)
            ok, cat = self.check(sym, D)
            if cat == "priced_successor" and (self.cmap.get(sym) or {}).get("successor") in present:
                ok, cat = False, "duplicate_of_successor"
            rep.setdefault(cat, []).append(e)
            if ok:
                kept.append(e)
        return kept, rep


def report_line(D, rep):
    """One log line per anchor: what the rule removed, split as the owner asked, plus the
    real companies it KEPT without a price (named, so they are never silent)."""
    n = {k: len(v) for k, v in rep.items()}
    return ("[tradable@%s] kept=%d  dropped: never_traded_yet=%d no_price_ever=%d %s  |  "
            "kept but UNPRICED (traded, no price at D)=%d %s  |  "
            "dropped, issuer has another line=%d %s  |  KEPT unpriced, prior identity "
            "(re-emergence/relisting)=%d %s  |  venue_not_covered=%d"
            % (D, sum(n.get(k, 0) for k in ELIGIBLE), n.get("never_traded_yet", 0),
               n.get("no_price_ever", 0), sorted(rep.get("no_price_ever", []))[:30],
               n.get("traded_no_price", 0), sorted(rep.get("traded_no_price", []))[:30],
               n.get("never_traded_yet_other_line", 0),
               sorted(rep.get("never_traded_yet_other_line", []))[:30],
               n.get("traded_prior_identity", 0), sorted(rep.get("traded_prior_identity", []))[:30],
               n.get("venue_not_covered", 0)))


_SHARED = {}


def shared(registry=None, tickers_df=None):
    """One Eligibility per process (the PriceSource build is the cost).

    Keyed on the IDENTITY of the two frames, compared with `is` against frames the cache
    itself holds -- not on `id()` alone, which a garbage-collected frame's successor can
    reuse and so be served a stale Eligibility."""
    hit = _SHARED.get("entry")
    if hit is None or hit[0] is not registry or hit[1] is not tickers_df:
        _SHARED["entry"] = (registry, tickers_df,
                            Eligibility(registry=registry, tickers_df=tickers_df))
    return _SHARED["entry"][2]
