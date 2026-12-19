"""YARDSTICK -- one measurement for ANY saved harness output (owner ruling 2026-12-16).

    py yardstick.py <rank_returns_top100 csv> <pool_returns_all csv> <out suffix>

Applies, in this order, to the saved per-pick rows (anchors 2018..2022, 36-month window):
  1. ELIGIBILITY (`tradable_at_anchor`): a row whose name did not really trade at the anchor
     is DROPPED and the top-100 is RE-RANKED within the anchor (rank = order among the rows
     that remain; the saved list holds 100 names, so a dropped name is not back-filled from
     rank 101 -- the depth shrinks and the count is printed).
  2. ISSUER CONTINUITY (`issuer_continuity`, incl. the 2026-12-16 renames): a row with no
     36m price, or no buy price, on a mapped line is measured on the successor.
  3. TAKEOVER RULE (`takeover_value.make_resolver`): a row still without a 36m price is valued
     at its last trading day, dividends added where the vendor never adjusted the series,
     proceeds carried in URTH to the window end.
  4. What is left is UNPRICED, kept in the row count and named.

Rows the grid priced at 36m keep the grid return unchanged ('end').  Statuses: end / last_day /
unpriced, counted separately in every table row.  Offline: grid + daily/dividend caches only.

Writes <dir of rank csv>/rank_returns_top100<suffix>.csv, pool_returns_all<suffix>.csv and
table<suffix>.csv, and prints the top-N table, Spearman(rank, excess) per anchor within the
top 100, #1 per anchor, and the unpriced / dropped names.
"""
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _p in (_HERE, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import returns_core as rc            # noqa: E402
import issuer_continuity as icont    # noqa: E402
import takeover_value as tv          # noqa: E402
import tradable_at_anchor as ta      # noqa: E402

NS = [1, 3, 5, 10, 15, 20, 40, 70, 100]
MAX_ANCHOR = "2022-12-31"
REGISTRY = os.environ.get("APG_DELISTED_REGISTRY", r"C:/Users/stefanthorarinsson/Documents/HomeGDrive/"
                          r"delisted_out/delisted_registry.csv")
GRID = [p for p in ta.DEFAULT_GRID if os.path.exists(p)]


class Measure:
    def __init__(self):
        self.reg = pd.read_csv(REGISTRY) if os.path.exists(REGISTRY) else None
        self.ps = rc.PriceSource(GRID[0], supp_csv=GRID[1:] or None)
        self.elig = ta.Eligibility(registry=self.reg, price_source=self.ps)
        self.cmap = icont.load()
        self.resolve = tv.make_resolver(GRID, REGISTRY if os.path.exists(REGISTRY) else None)
        self.A = rc.DEFAULT_ANCHORS

    def eligible(self, df, universe=None):
        """`universe` {(anchor, ticker)} = every name scored at the anchor (the pool file), for
        the one-company-one-line test: a line priced only through a successor that is itself in
        the universe is a duplicate and is dropped (tradable_at_anchor.filter, same rule)."""
        universe = universe if universe is not None else set(zip(df.anchor, df.ticker))
        cats = []
        for t, a in zip(df.ticker, df.anchor):
            c = self.elig.check(t, a)[1]
            if c == "priced_successor" and (a, (self.cmap.get(t) or {}).get("successor")) in universe:
                c = "duplicate_of_successor"
            cats.append(c)
        return df.assign(elig=cats, eligible=[c in ta.ELIGIBLE for c in cats])

    def price_row(self, row):
        """(status, ret_36m, source, note)."""
        st = str(row.status_36m)
        if st in ("ok", "end"):
            return "end", row.ret_36m, "grid", ""
        if st == "last_day" and row.ret_36m == row.ret_36m:
            return "last_day", row.ret_36m, "harness", ""
        a = row.anchor
        e = self.A[self.A.index(a) + 3]
        cont = icont.resolve(row.ticker, a, e, self.ps, self.cmap) if row.ticker in self.cmap else None
        if cont is not None and cont["kind"] == "continued":
            return "end", cont["total_return"], "continuity", cont["note"]
        v = self.resolve(row.ticker, a, e)
        if v["status"] in (tv.STATUS_END, tv.STATUS_LAST_DAY):
            note = "last %s r_price %.4f div x%.4f carry %.4f%s" % (
                pd.Timestamp(v["last_day"]).date(), v["r_price"], v["div_factor"], v["r_carry"],
                ("; " + v["flags"]) if v["flags"] else "")
            return v["status"], v["total_return"], "takeover", note
        why = v["reason"]
        if cont is not None:
            why = cont["note"] + "; " + why
        if st == "no_buy":
            why = "no buy price on grid; " + why
        return "unpriced", np.nan, "", why

    def apply(self, df, universe=None):
        df = self.eligible(df[df.anchor <= MAX_ANCHOR].copy(), universe)
        out = [self.price_row(r) for r in df.itertuples(index=False)]
        df["status_y"], df["ret_36m_y"], df["source_y"], df["note_y"] = zip(*out) if out else ([],) * 4
        df.loc[~df.eligible, ["status_y", "ret_36m_y"]] = ["ineligible", np.nan]
        df["ex_y"] = (df.ret_36m_y - df.bench_36m) * 100
        return df


def rerank(df):
    """Re-rank within anchor over ELIGIBLE rows, preserving the saved order."""
    df = df.copy()
    df["rank_saved"] = df["rank"]
    el = df[df.eligible].sort_values(["anchor", "rank"])
    df["rank"] = np.nan
    df.loc[el.index, "rank"] = el.groupby("anchor").cumcount() + 1
    return df


def stats(d):
    c = d[d.status_y.isin(["end", "last_day"])]
    e = c.ex_y
    return dict(n=len(c), n_end=int((d.status_y == "end").sum()),
                n_last_day=int((d.status_y == "last_day").sum()),
                n_unpriced=int((d.status_y == "unpriced").sum()),
                mean=e.mean(), mean_ex_top1=e.drop(e.idxmax()).mean() if len(e) > 1 else np.nan,
                median=e.median(), loss_pct=(c.ret_36m_y < 0).mean() * 100 if len(c) else np.nan,
                beat10_pct=(e >= 10).mean() * 100 if len(c) else np.nan)


def table(r, p):
    rr = r[r.eligible]
    t = pd.DataFrame({N: stats(rr[rr["rank"] <= N]) for N in NS}).T
    pp = p[p.eligible & p.passed_veto.astype(bool)]
    t.loc["pool(passed veto)"] = pd.Series(stats(pp))
    return t


def spearman(r):
    from scipy.stats import spearmanr
    c = r[r.eligible & r.status_y.isin(["end", "last_day"])]
    return {a: spearmanr(g["rank"], g["ex_y"]).statistic for a, g in c.groupby("anchor")}


def run(rank_csv, pool_csv, suffix, quiet=False):
    m = Measure()
    pool_raw = pd.read_csv(pool_csv)
    universe = set(zip(pool_raw.anchor, pool_raw.ticker))
    r = rerank(m.apply(pd.read_csv(rank_csv), universe))
    p = m.apply(pool_raw, universe)
    if "rank" in p:
        p = rerank(p)
    out_dir = os.path.dirname(os.path.abspath(rank_csv))
    r.to_csv(os.path.join(out_dir, "rank_returns_top100%s.csv" % suffix), index=False)
    p.to_csv(os.path.join(out_dir, "pool_returns_all%s.csv" % suffix), index=False)
    t = table(r, p)
    t.round(2).to_csv(os.path.join(out_dir, "table%s.csv" % suffix))
    sp = spearman(r)
    top1 = r[r["rank"] == 1][["anchor", "ticker", "status_y", "ret_36m_y", "bench_36m", "ex_y",
                              "source_y"]]
    if not quiet:
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
        print("=== %s  (excess vs URTH, pp; anchors 2018-2022; top-100 re-ranked after "
              "eligibility) ===" % suffix)
        print(t.round(1).to_string())
        print("\nSpearman(rank, 36m excess) within top-100, per anchor:",
              {a: round(v, 3) for a, v in sp.items()}, " mean %.3f" % np.nanmean(list(sp.values())))
        print("\n#1 per anchor:"); print(top1.round(3).to_string(index=False))
        dr = r[~r.eligible]
        print("\nDROPPED from the top-100 (did not trade at the anchor): %d" % len(dr))
        print(dr[["anchor", "rank_saved", "ticker", "elig"]].to_string(index=False))
        u = r[r.eligible & (r.status_y == "unpriced")]
        print("\nUNPRICED in the top-100 (traded, no price found): %d" % len(u))
        print(u[["anchor", "rank", "ticker", "elig", "note_y"]].to_string(index=False))
        print("\nTop-100 depth after eligibility:", r[r.eligible].groupby("anchor").size().to_dict())
    return t, sp, top1, r, p


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    run(sys.argv[1], sys.argv[2], sys.argv[3])
