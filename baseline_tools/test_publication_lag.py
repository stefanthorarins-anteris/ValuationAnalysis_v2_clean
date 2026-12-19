"""The backtest's ONE as-of rule: a row is usable at D only once it was public.

THE DEFECT (2026-12-16).  `date` is the quarter START and every PIT slice kept `date <= D`,
so the quarter ending at the anchor -- filed one to three months later -- was scored on the
anchor day.  87.8% of pool name-anchors with a real filing date used a row filed after the
anchor (MRVI 2022-Q4: period end 2022-12-31, filed 2023-02-28, scored at 2022-12-30).
OFFLINE: hand-built frames.
"""
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage2_pit as s2


def _cdx(rows):
    """rows: (source, date, periodEndDate, fillingDate, reportingFrequency)."""
    return pd.DataFrame(rows, columns=["source", "date", "periodEndDate", "fillingDate",
                                       "reportingFrequency"])


def test_MRVI_Q4_is_not_usable_at_the_anchor_but_Q3_is():
    cdx = _cdx([("MRVI", "2022-10-01", "2022-12-31", "2023-02-28", "quarterly"),
                ("MRVI", "2022-07-01", "2022-09-30", "2022-11-08", "quarterly")])
    _, pit = s2.slice_available(None, cdx, "2022-12-30")
    assert list(pit["periodEndDate"]) == ["2022-09-30"]
    _, pit = s2.slice_available(None, cdx, "2023-02-28")
    assert len(pit) == 2, "available ON its filing date"


def test_a_placeholder_filing_date_takes_the_lag():
    """fillingDate == periodEndDate is a placeholder (73.8% of the 08-31 panel), so the row
    becomes available periodEnd + 90 (quarterly) / + 120 (semiannual)."""
    cdx = _cdx([("Q", "2022-07-01", "2022-09-30", "2022-09-30", "quarterly"),
                ("H", "2022-04-01", "2022-06-30", "2022-06-30", "semiannual")])
    av = s2.available_date(cdx)
    assert list(av) == [pd.Timestamp("2022-12-29"), pd.Timestamp("2022-10-28")]


def test_a_missing_filing_date_and_an_unknown_cadence_take_the_long_lag():
    cdx = _cdx([("X", "2022-07-01", "2022-09-30", None, "")])
    assert s2.available_date(cdx).iloc[0] == pd.Timestamp("2023-01-28")


def test_a_filing_date_before_the_period_end_is_a_placeholder_too():
    cdx = _cdx([("X", "2022-07-01", "2022-09-30", "2022-08-01", "quarterly")])
    assert s2.available_date(cdx).iloc[0] == pd.Timestamp("2022-12-29")


def test_missing_period_end_falls_back_to_date_plus_a_quarter():
    cdx = _cdx([("X", "2022-07-01", None, None, "quarterly")])
    assert s2.available_date(cdx).iloc[0] == pd.Timestamp("2022-09-30") + pd.Timedelta(days=90)


def test_bometric_rows_follow_their_cdx_row_and_orphans_are_dropped():
    cdx = _cdx([("A", "2022-10-01", "2022-12-31", "2023-02-15", "quarterly"),
                ("A", "2022-07-01", "2022-09-30", "2022-11-01", "quarterly")])
    bm = pd.DataFrame({"source": ["A", "A", "B"],
                       "date": ["2022-10-01", "2022-07-01", "2022-07-01"], "m": [1, 2, 3]})
    b, c = s2.slice_available(bm, cdx, "2022-12-31")
    assert list(b["m"]) == [2] and len(c) == 1


def test_a_duplicated_source_date_takes_the_LATEST_availability():
    cdx = _cdx([("A", "2022-07-01", "2022-09-30", "2022-11-01", "quarterly"),
                ("A", "2022-07-01", "2022-09-30", "2023-03-01", "quarterly")])
    bm = pd.DataFrame({"source": ["A"], "date": ["2022-07-01"], "m": [1]})
    b, _ = s2.slice_available(bm, cdx, "2022-12-31")
    assert b.empty


def test_reproduce_pit_top_and_prepare_pit_use_the_rule():
    """Guard against a slice that bypasses the one function."""
    import inspect
    for fn in (s2.reproduce_pit_top, s2.prepare_pit):
        src = inspect.getsource(fn)
        assert "slice_available(" in src and '["date"] <= D' not in src, fn.__name__


# --------------------------------------------------------------------------- #
#  THE SWEEP (review F2-1, 2026-12-19).  The guard above covered two functions; refit,
#  model_vs_metric, real_ic, new_scorer_bench, confound_controls, decile_test and dump_psm
#  still cut on `date <= D` and nothing could see it.  This parses (AST, so comments and
#  docstrings cannot trip it) every backtest module and fails on a raw upper cut on a `date`
#  column -- `x["date"] <= D`, `x["date"] < D`, `D >= x["date"]`, or the same on a name bound
#  to `x["date"]` / `pd.to_datetime(x["date"])` in the same function.  Route a cdx/BoMetric
#  slice through `stage2_pit.slice_available` (or `available_date`; `model_vs_metric.asof`
#  for the metric panel).  A cut that is NOT on a filed-statement frame goes into EXEMPT by
#  module.function, with the reason.
# --------------------------------------------------------------------------- #
import ast
import glob

_REPO = os.path.dirname(_HERE)
#  Root modules that are backtests (the rest of the root is the live pipeline, or generic
#  helpers that are handed already-sliced frames).
ROOT_BACKTEST_MODULES = ("rolling_backtest.py", "pit_slice.py",
                         #  delta review D-5: backtest_unified is reachable from the live
                         #  entry point (`-runbacktest`); all three now slice fundamentals
                         #  through stage2_pit.slice_available.
                         "backtest_unified.py", "backtest_ols_analysis.py",
                         "diagnose_backtest.py")

#  module.function -> (reason, number of raw cuts allowed there).  The COUNT makes an
#  exemption cover exactly the cuts that were reviewed: a new cut added to an exempted
#  function changes the count and fails (delta review D-5 -- per-function was too coarse).
EXEMPT = {
    #  Daily PRICE / dividend series (takeover rule, tradability): market data, public the
    #  day it prints; there is no filing date.
    "takeover_value._asof": ("daily price series, not a filed statement", 1),
    "takeover_value.value_position": ("daily price series, not a filed statement", 4),
    "takeover_value._drop_stale_tail": ("daily price series, not a filed statement", 1),
    "takeover_value.dividend_factor": ("dividend history, not a filed statement", 2),
    "tradable_at_anchor._daily_traded": ("daily price series, not a filed statement", 1),
    #  RECONSTRUCTED-price RETURN legs: the panel's `_price` read at the row date and compared
    #  against the real grid.  A return leg, not a signal; moving it to publication dates
    #  would shift the return window, not remove a look-ahead.
    "real_ic._price_xs": ("reconstructed-price return leg (recon vs real comparison)", 1),
    "new_scorer_bench.check1": ("reconstructed-price return leg (use_real=False branch)", 2),
    "profit_timing._price_at": ("reconstructed-price return leg", 1),
    #  A data-quality audit of statement price vs grid price at the anchor; its staleness
    #  figure is measured from the row date by design.  Not scored, not a selection.
    "price_scale_audit.check_synthetic_vs_grid": ("price-scale audit, not a scored slice", 1),
    #  LEGACY root harness, imported by nothing; it is handed BoMetric only (no filing fields
    #  to apply the rule with).  A known look-ahead -- do not take a number from it.
    "rolling_backtest.latest_metrics_as_of": ("legacy unreferenced harness, BoMetric-only", 1),
    #  The root backtests' PRICE legs: the buy / eval price and the holding-period dividend
    #  window read from the cdx `price` / `dividendYield` at the row date.  Return legs on the
    #  FULL cdx, not the ranking slice (which goes through slice_available).
    "backtest_unified._get_price_from_cdx": ("buy/eval price leg, not the ranking slice", 1),
    "backtest_unified._get_dividend_yield_from_cdx": ("holding-period dividend window", 1),
    "diagnose_backtest.investigate_extreme_returns": ("buy/eval price leg of a diagnostic", 2),
}


#  DELTA REVIEW D-5 (2026-12-19): the first sweep saw only `x["date"] <= D` (and a name bound
#  to it).  It now also sees every spelling below -- each one is a shape in _SHAPES and must
#  stay caught:
#    x.date <= D                        attribute access
#    x["date"].values <= D, .to_numpy(), .dt.normalize(), np.asarray(x["date"]), aliases of any
#    x.loc[:, "date"] <= D, x.get("date") <= D
#    a < x["date"] <= D                 chained comparisons (any upper leg)
#    ~(x["date"] > D), not (...)        a NEGATED lower cut is an upper cut
#    x["date"].le(D) / .lt(D) / .between(a, D); ~x["date"].gt(D); np.less_equal(x["date"], D)
#    x.query("date <= @D")              query strings (and `date` in backticks)
#    x.set_index("date").loc[:D] / .truncate(after=D), also through a name bound to the
#                                       date-indexed frame
#    x[x.index <= D] on a frame indexed by `date`; x["date"].dt.year <= Y   (round-2 R2-3)
#  A TRIPWIRE, NOT A PROOF.  It catches the ordinary pandas spellings; a determined spelling
#  gets through (the round-2 check passed 12 more: a column named through a constant, a
#  walrus, a helper taking the series as a parameter, operator.le, .map(lambda), searchsorted,
#  `(D - x.date).dt.days >= 0`, periodEndDate cuts, ...).  The real rule is the convention:
#  every as-of slice of a filed statement goes through stage2_pit.slice_available.
#  A comparison whose date side is REDUCED first (`x["date"].max() <= D`) is a scalar test,
#  not a row cut, and is not reported.
_TRANSPARENT_ATTRS = {"values", "array", "dt"}
#  `.dt.year <= Y` cuts on the date as surely as `<= D` does (round-2 check R2-3).
_DATE_FIELDS = {"year", "quarter", "month", "day", "dayofyear", "week"}
_TRANSPARENT_METHODS = {"to_numpy", "normalize", "astype", "tz_localize", "tz_convert",
                        "floor", "ceil", "round", "copy", "fillna", "to_period",
                        "to_timestamp", "sort_values"}
_TRANSPARENT_FUNCS = {"to_datetime", "asarray", "array", "Series", "DatetimeIndex",
                      "Index", "to_numpy"}
_UPPER_METHODS = {"le", "lt"}
_LOWER_METHODS = {"ge", "gt"}
_UPPER_UFUNCS = {"less_equal", "less"}
_LOWER_UFUNCS = {"greater_equal", "greater"}
_QUERY_UPPER = __import__("re").compile(
    r"(?<![\w.])`?date`?\s*(<=|<(?!=?>))|(>=|>)\s*`?date`?(?![\w(])")


def _is_date_const(n):
    return isinstance(n, ast.Constant) and n.value == "date"


def _is_date_col(n):
    """`x["date"]`, `x.date`, `x.loc[:, "date"]`, `x.get("date")`."""
    if isinstance(n, ast.Subscript):
        s = n.slice
        return _is_date_const(s) or (isinstance(s, ast.Tuple)
                                     and any(_is_date_const(e) for e in s.elts))
    if isinstance(n, ast.Attribute):
        return n.attr == "date"
    if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "get" and n.args):
        return _is_date_const(n.args[0])
    return False


def _sets_date_index(n):
    """`x.set_index("date")` (alone or first in a list)."""
    if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "set_index" and n.args):
        return False
    a = n.args[0]
    return _is_date_const(a) or (isinstance(a, ast.List) and a.elts
                                 and _is_date_const(a.elts[0]))


def raw_date_cuts(source):
    """[(qualified function, line, text)] -- raw upper cuts on a `date` column in `source`."""
    tree = ast.parse(source)
    out = []

    def is_date(x, aliases, dix=()):
        """x evaluates to the row-wise `date` values (not a reduction of them)."""
        while True:
            if _is_date_col(x) or (isinstance(x, ast.Name) and x.id in aliases):
                return True
            if isinstance(x, ast.Attribute) and x.attr == "index" \
                    and is_date_indexed(x.value, dix):
                return True                      # x.index on a frame indexed by `date`
            if isinstance(x, ast.Attribute) and x.attr in _TRANSPARENT_ATTRS | _DATE_FIELDS:
                x = x.value
            elif isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) \
                    and x.func.attr in _TRANSPARENT_METHODS:
                x = x.func.value
            elif isinstance(x, ast.Call) and x.args and (
                    (isinstance(x.func, ast.Attribute) and x.func.attr in _TRANSPARENT_FUNCS)
                    or (isinstance(x.func, ast.Name) and x.func.id in _TRANSPARENT_FUNCS)):
                x = x.args[0]
            else:
                return False

    def is_date_indexed(x, dix):
        while True:
            if _sets_date_index(x) or (isinstance(x, ast.Name) and x.id in dix):
                return True
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) \
                    and x.func.attr in ("sort_index", "copy"):
                x = x.func.value
            else:
                return False

    def scope_nodes(scope):
        """Nodes of `scope`; at module level, not those inside a def/class (no leaking)."""
        if not isinstance(scope, ast.Module):
            return list(ast.walk(scope))
        stack, nodes = list(scope.body), []
        while stack:
            n = stack.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            nodes.append(n)
            stack.extend(ast.iter_child_nodes(n))
        return nodes

    def bind(fn_node, aliases, dix):
        aliases, dix = set(aliases), set(dix)
        nodes = scope_nodes(fn_node)
        for _ in range(3):                       # aliases of aliases
            for sub in nodes:
                if isinstance(sub, (ast.Assign, ast.AnnAssign)):
                    targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                    names = {t.id for t in targets if isinstance(t, ast.Name)}
                    if sub.value is not None and is_date(sub.value, aliases, dix):
                        aliases |= names
                    if sub.value is not None and is_date_indexed(sub.value, dix):
                        dix |= names
        return aliases, dix

    def visit(node, fname, aliases, dix, negated):
        hit = False
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            if not isinstance(node, ast.Module):
                fname = node.name if fname == "<module>" else fname + "." + node.name
            aliases, dix = bind(node, aliases, dix)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
            visit(node.operand, fname, aliases, dix, not negated)
            return
        if isinstance(node, ast.Compare):
            terms = [node.left] + list(node.comparators)
            for op, lhs, rhs in zip(node.ops, terms, terms[1:]):
                upper = ((isinstance(op, (ast.LtE, ast.Lt)) and is_date(lhs, aliases, dix))
                         or (isinstance(op, (ast.GtE, ast.Gt)) and is_date(rhs, aliases, dix)))
                lower = ((isinstance(op, (ast.GtE, ast.Gt)) and is_date(lhs, aliases, dix))
                         or (isinstance(op, (ast.LtE, ast.Lt)) and is_date(rhs, aliases, dix)))
                hit = hit or (lower if negated else upper)
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if isinstance(f, ast.Attribute) and is_date(f.value, aliases, dix):
                hit = (name == "between" or (name in _UPPER_METHODS and not negated)
                       or (name in _LOWER_METHODS and negated))
            elif name in _UPPER_UFUNCS | _LOWER_UFUNCS and len(node.args) >= 2:
                a, b = node.args[0], node.args[1]
                upper = ((name in _UPPER_UFUNCS and is_date(a, aliases, dix))
                         or (name in _LOWER_UFUNCS and is_date(b, aliases, dix)))
                lower = ((name in _LOWER_UFUNCS and is_date(a, aliases, dix))
                         or (name in _UPPER_UFUNCS and is_date(b, aliases, dix)))
                hit = lower if negated else upper
            elif name == "query" and isinstance(f, ast.Attribute):
                text = "".join(c.value for a in node.args for c in ast.walk(a)
                               if isinstance(c, ast.Constant) and isinstance(c.value, str))
                hit = bool(_QUERY_UPPER.search(text))
            elif name == "truncate" and isinstance(f, ast.Attribute) \
                    and is_date_indexed(f.value, dix):
                hit = any(k.arg == "after" for k in node.keywords) or len(node.args) >= 2
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "loc" and is_date_indexed(node.value.value, dix):
            s = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) else node.slice
            hit = isinstance(s, ast.Slice) and s.upper is not None
        if hit:
            out.append((fname, node.lineno, ast.unparse(node)))
        for ch in ast.iter_child_nodes(node):
            visit(ch, fname, aliases, dix, negated if isinstance(node, (ast.BoolOp, ast.BinOp))
                  else False)

    visit(tree, "<module>", set(), set(), False)
    return out


def _backtest_modules():
    fs = [f for f in glob.glob(os.path.join(_HERE, "*.py"))
          if not os.path.basename(f).startswith("test_")]
    return sorted(fs) + [os.path.join(_REPO, m) for m in ROOT_BACKTEST_MODULES]


_SHAPES = '''
def a(cdx, D):
    """cdx[cdx["date"] <= D] in a docstring is not a cut"""
    # cdx[cdx["date"] <= D] in a comment is not a cut
    return cdx[cdx["date"] <= D]

def b(cdx, buy):
    d = pd.to_datetime(cdx["date"], errors="coerce")
    return cdx.loc[d <= pd.Timestamp(buy)]

def c(cdx, D):
    return cdx[D >= cdx["date"]]

def fine(cdx, D):
    return cdx[cdx["availableDate"] <= D]

#  delta review D-5 -- the spellings the first sweep could not see
def attr(cdx, D):
    return cdx[cdx.date <= D]

def values(cdx, D):
    return cdx[cdx["date"].values <= np.datetime64(D)]

def values_alias(cdx, D):
    v = cdx["date"].to_numpy()
    return cdx[v < D]

def alias_of_alias(cdx, D):
    d = pd.to_datetime(cdx["date"])
    n = d.dt.normalize()
    return cdx[n <= D]

def loc_col(cdx, D):
    return cdx[cdx.loc[:, "date"] <= D]

def chained(cdx, a, D):
    return cdx[(a < cdx["date"]) & (cdx["date"] <= D)], cdx[a < cdx["date"] <= D]

def chained_only(cdx, a, D):
    return cdx[a < cdx["date"] <= D]

def inverted(cdx, D):
    return cdx[~(cdx["date"] > D)]

def method_le(cdx, D):
    return cdx[cdx["date"].le(D)]

def method_lt_lambda(cdx, D):
    return cdx.loc[lambda f: f["date"].lt(D)]

def method_between(cdx, a, D):
    return cdx[cdx["date"].between(a, D)]

def inverted_gt(cdx, D):
    return cdx[~cdx["date"].gt(D)]

def ufunc(cdx, D):
    return cdx[np.less_equal(cdx["date"], D)]

def query(cdx, D):
    return cdx.query("date <= @D")

def query_reversed(cdx, D):
    return cdx.query(f"@D >= `date` and x > 0")

def date_index(cdx, D):
    return cdx.set_index("date").sort_index().loc[:D]

def date_index_alias(cdx, D):
    s = cdx.set_index(["date", "source"])
    return s.truncate(after=D)

def index_cut(cdx, D):
    s = cdx.set_index("date").sort_index()
    return s[s.index <= D]

def dt_year(cdx, Y):
    return cdx[cdx["date"].dt.year <= Y]

def fine_other_index(cdx, D):
    return cdx[cdx.index <= D], cdx.set_index("source").index < "M"

def fine_lower(cdx, D):
    return cdx[cdx["date"] > D], cdx[cdx["date"].ge(D)], cdx.query("date > @D")

def fine_reduced(cdx, D):
    if cdx["date"].max() <= D:
        return cdx.query("availableDate <= @D and x_date < 1")
    return cdx.set_index("date").loc[D:]

def fine_timestamp_method(t, D):
    return t.date() <= D
'''

_CAUGHT = ["a", "b", "c", "attr", "values", "values_alias", "alias_of_alias", "loc_col",
           "chained", "chained", "chained_only", "inverted", "method_le", "method_lt_lambda",
           "method_between", "inverted_gt", "ufunc", "query", "query_reversed", "date_index",
           "date_index_alias", "index_cut", "dt_year"]


def test_the_sweep_sees_the_shapes_it_must_catch():
    """Not vacuous: each shape that leaked is caught (direct, aliased via to_datetime,
    reversed), and every spelling the delta review listed (attribute access, .values
    aliases, chained comparisons, query(), .le()/.between(), negation, a date index); a
    comment, a docstring, a lower cut, a reduced scalar test and a publication-date cut
    are not.  Round-2 check R2-3 added `x.index <= D` on a date-indexed frame and
    `.dt.year <= Y`.

    THE SWEEP IS A TRIPWIRE, NOT A PROOF: it sees the ordinary spellings, and a determined
    one gets through (a constant column name, a walrus, a helper parameter, operator.le,
    searchsorted, ...).  What makes a slice correct is that it goes through
    stage2_pit.slice_available; this only catches the usual way of forgetting to."""
    assert [h[0] for h in raw_date_cuts(_SHAPES)] == _CAUGHT


def _live_cuts():
    """{module.function: [(file, line, text), ...]} over every backtest module."""
    live = {}
    for path in _backtest_modules():
        mod = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as fh:
            for fn, line, text in raw_date_cuts(fh.read()):
                live.setdefault("%s.%s" % (mod, fn), []).append(
                    (os.path.basename(path), line, text))
    return live


def test_no_backtest_module_cuts_on_the_quarter_start_date():
    found = []
    for key, cuts in sorted(_live_cuts().items()):
        allowed = EXEMPT.get(key, (None, 0))[1]
        if len(cuts) != allowed:
            found += ["%s:%d %s  %s   (%d cut(s) here, %d exempt)"
                      % (f, ln, key, t, len(cuts), allowed) for f, ln, t in cuts]
    assert not found, ("raw `date <= D` cut(s) -- route through stage2_pit.slice_available "
                       "(or add to EXEMPT with a reason and the count if the frame is not a "
                       "filed statement):\n  " + "\n  ".join(found))


def test_every_exemption_still_names_a_live_cut():
    """A stale exemption would silently cover a future cut under the same name."""
    live = _live_cuts()
    assert set(EXEMPT) <= set(live), sorted(set(EXEMPT) - set(live))


def test_the_root_backtests_slice_through_the_one_rule():
    """backtest_unified (reachable from -runbacktest), backtest_ols_analysis and
    diagnose_backtest rank on slice_available, and the helper reaches stage2_pit's."""
    for m in ("backtest_unified.py", "backtest_ols_analysis.py", "diagnose_backtest.py"):
        with open(os.path.join(_REPO, m), encoding="utf-8") as fh:
            src = fh.read()
        assert "stage2_pit.slice_available(bm, cdx, D)" in src, m
    cdx = _cdx([("MRVI", "2022-10-01", "2022-12-31", "2023-02-28", "quarterly"),
                ("MRVI", "2022-07-01", "2022-09-30", "2022-11-08", "quarterly")])
    bm = pd.DataFrame({"source": ["MRVI", "MRVI"], "date": ["2022-10-01", "2022-07-01"],
                       "m": [1, 2]})
    import backtest_unified as bu
    b, c = bu._slice_available(bm, cdx, pd.Timestamp("2022-12-31"))
    assert list(b["m"]) == [2] and list(c["periodEndDate"]) == ["2022-09-30"]


def test_the_metric_panel_cuts_on_publication():
    """model_vs_metric.asof (used by the IC code, real_ic, new_scorer_bench) drops a quarter
    that started before D but was filed after it -- MRVI Q4 again."""
    import model_vs_metric as mvm
    cdx = _cdx([("MRVI", "2022-07-01", "2022-09-30", "2022-11-08", "quarterly"),
                ("MRVI", "2022-10-01", "2022-12-31", "2023-02-28", "quarterly")])
    panel = None
    for _ in range(80):              # build_panel reads many fields; supply what it asks for
        try:
            panel = mvm.build_panel(cdx)
            break
        except KeyError as e:        # groupby says "Column not found: <name>"
            cdx[str(e.args[0]).replace("Column not found: ", "")] = 1.0
    assert panel is not None
    assert list(mvm.asof(panel, "2022-12-30")["date"]) == [pd.Timestamp("2022-07-01")]
    assert len(mvm.asof(panel, "2023-02-28")) == 2
