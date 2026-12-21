"""
Year-end window mode of fetch_prices (OFFLINE; no network, ever).

Every test here replaces `requests.get` with a fake that serves canned bodies per date (or
poisons it), and replaces the sleep, so the suite is instant and cannot spend a call.  The
default-mode test runs the file AS OF 9e7a2fa (via `git show`) side by side with the current
file on the same fake HTTP, and requires the output CSV to be byte-identical.
"""
import importlib.util
import os
import subprocess
import sys
import time

import pytest
import requests

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fetch_prices as fp

KEY = "FAKEKEY-0123456789"
FILLER = fp.MIN_PAYLOAD_ROWS + 50     # a body comfortably above the floor


# --------------------------------------------------------------------------- #
#  Fake HTTP                                                                  #
# --------------------------------------------------------------------------- #
class FakeResp:
    def __init__(self, status, text="", ctype="text/csv", url=""):
        self.status_code = status
        self.text = text
        self.headers = {"Content-Type": ctype}
        self._url = url

    def json(self):
        import json
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            #  real requests puts the full URL (key included) in this message
            raise requests.HTTPError(f"{self.status_code} Client Error: for url: {self._url}")


def csv_body(date_str, rows, filler=FILLER):
    """rows: [(symbol, adjClose)] (adjClose may be None -> empty cell); padded with filler
    symbols so the body clears the payload floor."""
    lines = ["symbol,date,open,low,high,close,adjClose,volume"]
    for sym, adj in rows:
        a = "" if adj is None else str(adj)
        lines.append(f"{sym},{date_str},1,1,1,99.0,{a},100")
    for i in range(filler):
        lines.append(f"FILL{i},{date_str},1,1,1,5.0,5.0,100")
    return "\n".join(lines)


class FakeHTTP:
    """date -> FakeResp or list of FakeResp (consumed in order, last one repeats)."""

    def __init__(self, table):
        self.table = table
        self.requested = []

    def get(self, url, timeout=None):
        assert "apikey=" + KEY in url
        date_str = url.split("date=")[1].split("&")[0]
        self.requested.append(date_str)
        v = self.table.get(date_str)
        if v is None:
            return FakeResp(200, csv_body(date_str, []), url=url)
        if isinstance(v, list):
            r = v.pop(0) if len(v) > 1 else v[0]
        else:
            r = v
        r._url = url
        return r


@pytest.fixture
def http(monkeypatch):
    def install(table):
        f = FakeHTTP(table)
        monkeypatch.setattr(requests, "get", f.get)
        return f
    return install


@pytest.fixture
def no_http(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a test reached requests.get -- this suite is offline")
    monkeypatch.setattr(requests, "get", boom)


class Sleeps(list):
    def __call__(self, s):
        self.append(s)


def _read(path):
    import csv
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _run(tmp_path, years, window=4, **kw):
    out = str(tmp_path / "ye.csv")
    sleeps = Sleeps()
    res = fp.run_year_ends(KEY, years, window, None, out, sleep=sleeps,
                           log=lambda s: None, **kw)
    return res, out, sleeps


# --------------------------------------------------------------------------- #
#  The window                                                                 #
# --------------------------------------------------------------------------- #
def test_window_is_last_n_weekdays_newest_first():
    assert [d.isoformat() for d in fp.year_end_window(2018, 4)] == [
        "2018-12-31", "2018-12-28", "2018-12-27", "2018-12-26"]
    #  2023-12-31 is a Sunday: the anchor string must match returns_core.DEFAULT_ANCHORS
    assert fp.year_end_anchor(2023).isoformat() == "2023-12-29"
    assert fp.year_end_anchor(2022).isoformat() == "2022-12-30"


def test_anchors_match_the_readers_anchor_strings():
    import returns_core as rc
    assert [fp.year_end_anchor(y).isoformat() for y in range(2018, 2026)] == \
        list(rc.DEFAULT_ANCHORS)


# --------------------------------------------------------------------------- #
#  Per-symbol merge                                                           #
# --------------------------------------------------------------------------- #
def test_symbol_absent_on_dec31_is_kept_with_its_dec28_price(tmp_path, http):
    http({"2018-12-31": FakeResp(200, csv_body("2018-12-31", [("AAPL", 37.5)])),
          "2018-12-28": FakeResp(200, csv_body("2018-12-28", [("SAP.DE", 76.58),
                                                              ("AAPL", 37.0)]))})
    res, out, _ = _run(tmp_path, [2018])
    rows = {r["symbol"]: r for r in _read(out)}
    assert rows["SAP.DE"]["date_requested"] == "2018-12-31"
    assert rows["SAP.DE"]["date_actual"] == "2018-12-28"
    assert rows["SAP.DE"]["adjClose"] == "76.58"


def test_symbol_present_on_both_keeps_dec31(tmp_path, http):
    http({"2018-12-31": FakeResp(200, csv_body("2018-12-31", [("AAPL", 37.5)])),
          "2018-12-28": FakeResp(200, csv_body("2018-12-28", [("AAPL", 37.0)]))})
    res, out, _ = _run(tmp_path, [2018])
    rows = {r["symbol"]: r for r in _read(out)}
    assert (rows["AAPL"]["date_actual"], rows["AAPL"]["adjClose"]) == ("2018-12-31", "37.5")
    #  one row per (anchor, symbol)
    assert sum(1 for r in _read(out) if r["symbol"] == "AAPL") == 1


def test_an_unusable_dec31_price_falls_back_and_close_is_never_used(tmp_path, http):
    http({"2018-12-31": FakeResp(200, csv_body("2018-12-31", [("X.ST", None),
                                                              ("Y.OL", 0)])),
          "2018-12-27": FakeResp(200, csv_body("2018-12-27", [("X.ST", 72.3)]))})
    res, out, _ = _run(tmp_path, [2018])
    rows = {r["symbol"]: r for r in _read(out)}
    assert (rows["X.ST"]["date_actual"], rows["X.ST"]["adjClose"]) == ("2018-12-27", "72.3")
    assert "Y.OL" not in rows      # only `close` (99.0) was available -> not a price


def test_every_window_date_is_requested_once_and_counted(tmp_path, http):
    h = http({})
    res, out, sleeps = _run(tmp_path, [2018, 2019])
    assert h.requested == ["2018-12-31", "2018-12-28", "2018-12-27", "2018-12-26",
                           "2019-12-31", "2019-12-30", "2019-12-27", "2019-12-26"]
    assert res["calls"] == 8
    assert [s["anchor"].isoformat() for s in res["per_year"]] == ["2018-12-31", "2019-12-31"]


# --------------------------------------------------------------------------- #
#  Rate limit, errors, spacing                                                #
# --------------------------------------------------------------------------- #
def test_sleep_is_called_between_calls_and_not_before_the_first(tmp_path, http):
    http({})
    res, out, sleeps = _run(tmp_path, [2018])
    assert res["calls"] == 4
    assert len(sleeps) == 3
    assert all(s >= 11 for s in sleeps)


def test_a_429_is_retried_then_succeeds(tmp_path, http):
    h = http({"2018-12-28": [FakeResp(429, '{"Error Message": "Limit Reach"}',
                                      "application/json"),
                             FakeResp(200, csv_body("2018-12-28", [("SAP.DE", 1.5)]))]})
    res, out, sleeps = _run(tmp_path, [2018], retry_wait=60)
    assert h.requested.count("2018-12-28") == 2
    assert res["calls"] == 5
    assert 60 in sleeps                      # the retry waited the retry interval
    assert {r["symbol"] for r in _read(out)} >= {"SAP.DE"}


def test_a_persistent_429_aborts_and_writes_nothing(tmp_path, http):
    h = http({"2019-12-27": FakeResp(429, '{"Error Message": "Limit Reach"}',
                                     "application/json")})
    out = str(tmp_path / "ye.csv")
    sleeps = Sleeps()
    with pytest.raises(fp.YearEndAbort) as ei:
        #  2018 completes fully first -- its rows must NOT be written either
        fp.run_year_ends(KEY, [2018, 2019], 4, None, out, sleep=sleeps,
                         max_retries=2, log=lambda s: None)
    assert "429" in str(ei.value) and KEY not in str(ei.value)
    assert h.requested.count("2019-12-27") == 3          # 1 + 2 retries
    assert "2019-12-26" not in h.requested               # never stepped past it
    assert not os.path.exists(out)
    assert os.listdir(tmp_path) == []                    # no .partial either


@pytest.mark.parametrize("resp", [
    FakeResp(500, "oops"),
    FakeResp(200, '{"Error Message": "bad"}', "application/json"),
    FakeResp(200, "<html>not csv</html>"),
    FakeResp(200, csv_body("2018-12-31", [], filler=100)),   # short body
    FakeResp(200, ""),                                       # empty body
])
def test_any_non_usable_response_is_an_error_not_an_empty_day(tmp_path, http, resp):
    http({"2018-12-31": resp})
    out = str(tmp_path / "ye.csv")
    with pytest.raises(fp.YearEndAbort):
        fp.run_year_ends(KEY, [2018], 4, None, out, sleep=Sleeps(), max_retries=1,
                         log=lambda s: None)
    assert not os.path.exists(out)


def test_cli_abort_exits_4_and_never_prints_the_key(tmp_path, http, monkeypatch, capsys):
    def neterr(url, timeout=None):
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}")
    monkeypatch.setattr(requests, "get", neterr)
    monkeypatch.setattr(fp.time, "sleep", lambda *_: None)
    keyf = tmp_path / "k.txt"
    keyf.write_text(KEY)
    out = tmp_path / "ye.csv"
    monkeypatch.setattr(sys, "argv", ["fetch_prices.py", "--api-key-file", str(keyf),
                                      "--year-ends", "2018", "--out", str(out),
                                      "--max-retries", "1"])
    with pytest.raises(SystemExit) as ei:
        fp.main()
    assert ei.value.code == 4
    text = capsys.readouterr().out
    assert "ABORTED" in text and KEY not in text
    assert not out.exists()


# --------------------------------------------------------------------------- #
#  Output path safety, dry run, summary                                       #
# --------------------------------------------------------------------------- #
def test_existing_output_is_refused_before_any_call(tmp_path, no_http):
    out = tmp_path / "ye.csv"
    out.write_text("keep me\n")
    with pytest.raises(fp.YearEndAbort):
        fp.run_year_ends(KEY, [2018], 4, None, str(out), sleep=Sleeps(), log=lambda s: None)
    assert out.read_text() == "keep me\n"


def test_cli_refuses_existing_output_without_reading_the_key(tmp_path, no_http, monkeypatch):
    out = tmp_path / "ye.csv"
    out.write_text("keep me\n")
    monkeypatch.setattr(sys, "argv", ["fetch_prices.py", "--api-key-file",
                                      str(tmp_path / "no-such-key.txt"),
                                      "--year-ends", "2018", "--out", str(out)])
    with pytest.raises(SystemExit) as ei:
        fp.main()
    assert "REFUSING" in str(ei.value.code)
    assert out.read_text() == "keep me\n"


def test_force_replaces_an_existing_output(tmp_path, http):
    http({})
    out = tmp_path / "ye.csv"
    out.write_text("old\n")
    fp.run_year_ends(KEY, [2018], 1, None, str(out), force=True, sleep=Sleeps(),
                     log=lambda s: None)
    assert out.read_text().startswith("date_requested,date_actual,symbol,adjClose")


def test_dry_run_makes_no_call_and_reads_no_key(tmp_path, no_http, monkeypatch, capsys):
    out = tmp_path / "ye.csv"
    monkeypatch.setattr(sys, "argv", ["fetch_prices.py", "--api-key-file",
                                      str(tmp_path / "no-such-key.txt"),
                                      "--year-ends", "2018,2019,2020,2021,2022,2023,2024,2025",
                                      "--out", str(out), "--dry-run"])
    fp.main()
    text = capsys.readouterr().out
    assert "2018-12-31, 2018-12-28, 2018-12-27, 2018-12-26" in text
    assert "first time: 32" in text
    assert not out.exists()


def test_summary_reports_coverage_per_suffix(tmp_path, http, capsys):
    http({"2018-12-31": FakeResp(200, csv_body("2018-12-31", [("A.KS", 1), ("B.KQ", 1),
                                                              ("C.L", 1), ("AAPL", 1)])),
          "2018-12-28": FakeResp(200, csv_body("2018-12-28", [("D.DE", 1), ("E.ST", 1),
                                                              ("F.OL", 1), ("G.PA", 1),
                                                              ("H.TO", 1), ("I.AS", 1)]))})
    res, out, _ = _run(tmp_path, [2018])
    cov = res["per_year"][0]["coverage"]
    assert [cov[s] for s in (".KS", ".KQ", ".DE", ".ST", ".OL", ".L", ".PA", ".TO")] == \
        [1] * 8
    assert cov[""] == 1 + FILLER          # AAPL + the filler symbols
    assert res["per_year"][0]["other"] == 1
    fp.print_year_end_summary(res)
    text = capsys.readouterr().out
    assert "TOTAL API CALLS MADE: 4" in text and ".KS" in text and "no-sfx" in text


def test_year_end_flags_are_refused_in_default_mode(monkeypatch, no_http):
    monkeypatch.setattr(sys, "argv", ["fetch_prices.py", "--force"])
    with pytest.raises(SystemExit) as ei:
        fp.main()
    assert ei.value.code == 2


def test_anchor_flags_are_refused_with_year_ends(monkeypatch, no_http, tmp_path):
    monkeypatch.setattr(sys, "argv", ["fetch_prices.py", "--year-ends", "2018",
                                      "--out", str(tmp_path / "x.csv"), "--max-lookback", "2"])
    with pytest.raises(SystemExit) as ei:
        fp.main()
    assert ei.value.code == 2


# --------------------------------------------------------------------------- #
#  Default mode: unchanged against the 9e7a2fa file                           #
# --------------------------------------------------------------------------- #
BASE_COMMIT = "9e7a2fa"


def _load_base_module(tmp_path):
    try:
        src = subprocess.run(["git", "-C", _REPO, "show",
                              f"{BASE_COMMIT}:baseline_tools/fetch_prices.py"],
                             check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:   # pragma: no cover
        pytest.fail(f"cannot load fetch_prices.py at {BASE_COMMIT} for the comparison: {e}")
    p = tmp_path / "fetch_prices_base.py"
    p.write_bytes(src)
    spec = importlib.util.spec_from_file_location("fetch_prices_base", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _default_table():
    #  anchors for --buy-years 2019 --hold-months 36: 2019-12-31 and 2022-12-30.
    #  2019-12-31: rate-limited -> the default path steps back (unchanged behaviour);
    #  2022-12-30: a short body -> rejected by the floor, step back to 12-29.
    return {
        "2019-12-31": FakeResp(429, '{"Error Message": "Limit Reach"}', "application/json"),
        "2019-12-30": FakeResp(200, csv_body("2019-12-30", [("AAPL", 70.1), ("SAP.DE", None),
                                                            ("X.KS", 3)])),
        "2022-12-30": FakeResp(200, csv_body("2022-12-30", [("AAPL", 1)], filler=100)),
        "2022-12-29": FakeResp(200, csv_body("2022-12-29", [("AAPL", 129.6)])),
    }


def _run_main(mod, argv, monkeypatch, capsys, table):
    monkeypatch.setattr(requests, "get", FakeHTTP(table).get)
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    monkeypatch.setattr(sys, "argv", argv)
    code = 0
    try:
        mod.main()
    except SystemExit as e:
        code = e.code
    return code, capsys.readouterr().out


@pytest.mark.parametrize("extra", [[], ["--symbols-file", "SYMS"]])
def test_default_mode_output_is_byte_identical_to_the_base_commit(
        tmp_path, monkeypatch, capsys, extra):
    base = _load_base_module(tmp_path)
    keyf = tmp_path / "k.txt"
    keyf.write_text(KEY)
    syms = tmp_path / "syms.txt"
    syms.write_text("AAPL\nX.KS\n")
    extra = [str(syms) if a == "SYMS" else a for a in extra]
    outs = {}
    for name, mod in (("base", base), ("new", fp)):
        out = tmp_path / f"{name}.csv"
        argv = ["fetch_prices.py", "--api-key-file", str(keyf), "--buy-years", "2019",
                "--hold-months", "36", "--out", str(out)] + extra
        code, text = _run_main(mod, argv, monkeypatch, capsys, _default_table())
        outs[name] = (code, text.replace(str(out), "<OUT>"), out.read_bytes())
    assert outs["new"][2] == outs["base"][2]            # the CSV, byte for byte
    assert outs["new"][0] == outs["base"][0]            # exit code
    #  stdout: identical except that the base file PRINTED THE KEY in the 429 message;
    #  the current one masks it.  That is the one intended difference.
    assert KEY in outs["base"][1]
    assert KEY not in outs["new"][1]
    assert outs["new"][1] == fp.scrub_key(outs["base"][1], KEY)


def test_default_mode_with_no_flags_resolves_exactly_as_the_base_commit(
        tmp_path, monkeypatch, no_http, capsys):
    """The argparse defaults moved to None-then-resolve; with NO flags the run must hand
    run_bulk the same key file, anchors, lookback, filter and output path as before."""
    base = _load_base_module(tmp_path)
    seen = {}
    for name, mod in (("base", base), ("new", fp)):
        def key(path, _n=name):
            seen[_n] = {"key": path}
            return "K"

        def bulk(api_key, anchors, max_lookback, symbols_filter, out_path, _n=name):
            seen[_n].update(anchors=anchors, lookback=max_lookback,
                            filt=symbols_filter, out=out_path)
            return 0, 0, []
        monkeypatch.setattr(mod, "read_api_key", key)
        monkeypatch.setattr(mod, "run_bulk", bulk)
        monkeypatch.setattr(sys, "argv", ["fetch_prices.py"])
        mod.main()
    capsys.readouterr()
    assert seen["new"] == seen["base"]
    assert seen["new"]["out"] == "baseline_tools/price_data/real_prices.csv"
