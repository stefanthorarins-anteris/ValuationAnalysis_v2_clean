"""`sec_check`: a US company's yearly figures against its own SEC filing.  Flags only."""
import json
import os
import time

import numpy as np
import pandas as pd
import pytest

import sec_check as sc
import vendor_repairs as vr
from test_vendor_repairs import _panel

CFO = 'NetCashProvidedByUsedInOperatingActivities'
FETCH = sc.fetch
SHARES = 'WeightedAverageNumberOfSharesOutstandingBasic'
YEARS = range(2021, 2026)


def _us(source='AAA', order=-1, **cells):
    #  half a dozen years; the finished years are rows 3-6 (2025), 7-10, ...  Stored oldest first, as in a run
    return _panel(source=source, **cells).assign(reportedCurrency='USD')[::order].reset_index(drop=True)


def _sec(panel, field=vr.CFO, concept=CFO, filed=None, cik=1, **years):
    """What the SEC has where the filings equal the sums of `panel`, except `years` {'y2024': figure}."""
    end = pd.to_datetime(panel['periodEndDate'])
    frames, history = [], []
    for y in YEARS:
        x = panel.loc[end.dt.year == y, field]
        v = years.get('y%d' % y, (x.mean() if field == vr.SH else x.sum()) * vr.SIGNS.get(field, 1))
        frames.append([concept, cik, '%d-01-01' % y, '%d-12-31' % y, float(v)])
        history += [['%d-01-01' % y, '%d-12-31' % y, float(z), f] for z, f in (filed or {}).get(y, [
            (v, '%d-02-20' % (y + 1)), (v, '%d-02-20' % (y + 2))])]
    return {'companies': {'AAA': cik}, 'frames': frames, 'histories': {'%d/%s' % (cik, concept): history}}


def _flags(panel, sec, yearly=None):
    return sc.records(panel, sec, yearly)[0]


def test_one_year_off_is_flagged_in_plain_words_and_nothing_else():
    p = _us()
    assert not len(_flags(p, _sec(p)))
    f = _flags(p, _sec(p, y2024=9000.))
    assert list(f['rule']) == [vr.FILING] and list(f['period_end']) == ['2024-12'] and list(f['row']) == [7]
    assert "the company's own filing says 9k, our source says" in f['proof'].iloc[0]
    #  the row order of the panel does not matter
    q = _us(order=1)
    assert list(_flags(q, _sec(q, y2024=9000.))['row']) == [7]


def test_two_agreeing_years_are_enough_if_one_is_earlier():
    p = _us()
    s = _sec(p, y2024=9000.)
    keep = lambda *y: dict(s, frames=[x for x in s['frames'] if x[2][:4] in y])
    assert len(_flags(p, keep('2022', '2023', '2024'))) == len(_flags(p, keep('2023', '2024', '2025'))) == 1
    assert not len(_flags(p, keep('2023', '2024')))             # one year only
    p, s = _us(), _sec(p, y2023=9000.)
    assert len(_flags(p, keep('2022', '2023', '2024'))) == 1
    assert not len(_flags(p, keep('2023', '2024', '2025')))     # two years, both later


@pytest.mark.parametrize('what', ['definition', 'zeros', 'sign', 'scale', 'filing zero',
                                  'currency', 'restated', 'filed late', 'other concept', 'other year end'])
def test_no_flag_where_the_filing_does_not_prove_it(what):
    p = _us()
    total = p.loc[pd.to_datetime(p['periodEndDate']).dt.year == 2024, vr.CFO].sum()
    s = _sec(p, y2024=9000.)
    if what == 'definition':
        s = _sec(p, y2024=9000., y2023=9000., y2022=9000.)
    elif what == 'zeros':
        p = _us(**{vr.CFO: {i: 0. for i in list(range(7)) + list(range(11, 24))}})
        s = _sec(p, y2024=9000.)
    elif what in ('sign', 'scale', 'filing zero'):
        s = _sec(p, y2024={'sign': -total, 'scale': total * 1000, 'filing zero': 0.}[what])
    elif what == 'currency':
        p['reportedCurrency'] = 'CAD'
    elif what == 'restated':        # the vendor has the first version
        s = _sec(p, y2024=9000., filed={2024: [(total, '2025-02-20'), (9000., '2026-02-20')]})
    elif what == 'filed late':      # the first version was under another concept
        s = _sec(p, y2024=9000., filed={2024: [(9000., '2026-02-20')]})
    elif what == 'other concept':
        capex = -p.loc[pd.to_datetime(p['periodEndDate']).dt.year == 2024, vr.CAPEX].sum()
        s = _sec(p, vr.CAPEX, 'PaymentsToAcquirePropertyPlantAndEquipment', y2024=capex * 3)
        assert len(_flags(p, s)) == 1                           # the other concept alone stops it
        s['frames'].append(['PaymentsToAcquireProductiveAssets', 1, '2024-01-01', '2024-12-31', capex])
    elif what == 'other year end':
        s['frames'][3][2:4] = ['2023-10-01', '2024-09-30']
    assert not len(_flags(p, s))


def test_small_or_unasked_gaps_are_in_the_CSV_only():
    p = _us()
    total = p.loc[pd.to_datetime(p['periodEndDate']).dt.year == 2024, vr.CFO].sum()
    assert list(_flags(p, _sec(p, y2024=total * 1.07))['rule']) == [vr.FILING_SMALL]
    s = _sec(p, y2024=9000.)
    s['histories'] = {}
    f = _flags(p, s)
    assert list(f['rule']) == [vr.FILING_SMALL] and 'Not checked' in f['proof'].iloc[0]


def test_the_vendors_own_yearly_figure_can_agree_with_the_filing():
    p = _us()
    s = _sec(p, y2024=9000.)
    y = pd.DataFrame([{'source': 'AAA', 'date': '2024-12-31', 'reportedCurrency': 'USD', vr.CFO: 9000.}])
    assert not len(_flags(p, s, y))             # the yearly check has that gap already
    assert len(_flags(p, s, y.assign(**{vr.CFO: 700.})))


def test_share_counts_are_means_and_a_split_is_no_error():
    p = _us()
    n = p[vr.SH].iloc[0]
    assert not len(_flags(p, _sec(p, vr.SH, SHARES)))
    assert not len(_flags(p, _sec(p, vr.SH, SHARES, y2024=n / 5)))
    assert not len(_flags(p, _sec(p, vr.SH, SHARES, y2024=n * 1.1)))
    assert len(_flags(p, _sec(p, vr.SH, SHARES, y2024=n * 1.35)))


def test_companies_without_a_usable_CIK_are_left_out():
    p = pd.DataFrame({'source': list('ABCDE')})
    prof = {'A': {'cik': '0000000012'}, 'B': {'cik': '0000000000'}, 'C': {'cik': None},
            'D': {'cik': '0000000013', 'isAdr': True}}
    assert sc.companies(p, prof) == {'A': 12}


class _Answer:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        return self.body


def _server(p, y2024=9000., calls=None):
    s = _sec(p, y2024=y2024)

    def get(url):
        calls is None or calls.append(url)
        if 'companyconcept' in url:
            return _Answer({'units': {'USD': [dict(zip(('start', 'end', 'val', 'filed'), x))
                                              for x in s['histories']['1/' + CFO]]}})
        rows = [dict(zip(('cik', 'start', 'end', 'val'), x[1:])) for x in s['frames']
                if '/%s/' % x[0] in url and x[2][:4] == url[-9:-5]]
        return _Answer({'data': rows + [{'cik': 99, 'start': 'x', 'end': 'x', 'val': 1}]}) if rows else _Answer({}, 404)
    return get


def test_fetch_asks_for_the_history_of_a_flagged_line_only(monkeypatch):
    monkeypatch.setattr(sc, 'PAUSE', 0)
    p, calls = _us(), []
    s = sc.fetch(p, {'AAA': {'cik': '1'}}, get=_server(p, calls=calls))
    assert sum('companyconcept' in u for u in calls) == 1 and not s['missing']
    assert {x[1] for x in s['frames']} == {1}               # nobody else's figures are kept
    assert list(_flags(p, json.loads(json.dumps(s)))['rule']) == [vr.FILING]


def test_a_dead_SEC_is_loud_stops_soon_and_harms_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sc, 'PAUSE', 0)
    p = _us()

    def dead(answer):
        def get(url):
            calls.append(url)
            if isinstance(answer, Exception):
                raise answer
            return answer
        return get
    for answer in (OSError('no route'), _Answer({}, 403), _Answer({'message': 'no data'}), _Answer('text')):
        calls = []
        s = sc.fetch(p, {'AAA': {'cik': '1'}}, get=dead(answer))
        assert len(calls) == sc.FAILS and not s['frames'] and s['stopped'] and s['missing']
    monkeypatch.setattr(sc, 'fetch', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('dead')))
    run = {'cdx_df': p}
    sc.add(run, tmp_path / 'panel.pickle')
    assert 'THE SEC CHECK IS MISSING' in capsys.readouterr().out and list(run) == ['cdx_df']


def test_a_replay_reads_the_file_and_makes_no_call(monkeypatch, tmp_path):
    p, asked = _us(), []
    monkeypatch.setattr(vr, '_profile_map', lambda d: {})
    done = dict(_sec(p), calls=1, seconds=0, answered=[], missing=[], stopped='')
    monkeypatch.setattr(sc, 'fetch', lambda *a, **k: asked.append(1) or dict(done))
    sc.add({'cdx_df': p}, tmp_path / 'panel.pickle', ask=False)
    assert not asked
    sc.add({'cdx_df': p}, tmp_path / 'panel.pickle')
    run = {'cdx_df': p}
    sc.add(run, tmp_path / 'panel.pickle', ask=False)
    sc.add({'cdx_df': p}, tmp_path / 'panel.pickle')        # a resumed run has them too
    assert len(asked) == 1 and run[vr.SEC_KEY]['companies'] == {'AAA': 1}
    sc.add({'cdx_df': p}, tmp_path / 'panel.pickle', fresh=True)
    assert len(asked) == 2


def test_the_run_shows_the_flags_changes_no_figure_and_a_backtest_never_sees_them(monkeypatch, tmp_path):
    monkeypatch.setattr(vr, '_profile_map', lambda d: {})
    p = _us(order=1)
    sec = _sec(p, y2024=9000.)

    def go(sec=sec, **k):
        d = {'cdx_df': p, **({vr.SEC_KEY: sec} if sec else {})}
        s = vr.run(d, csv_path=str(tmp_path / 'r.csv'), **k)
        return s, d['cdx_df'], (tmp_path / 'r.csv').read_text()
    s, df, csv = go()
    assert "own filing says 9k" in vr.lines_for(s, 'AAA')[0] and 'sec_filing' in csv and 'SEC CHECK' in csv
    none, same, _ = go(None)
    pd.testing.assert_frame_equal(df, same)
    assert not vr.lines_for(none, 'AAA')
    for k in ({'as_of': '2025-06-30'}, {'profile_map': {}}):
        assert 'sec_filing' not in go(**k)[2]
    #  answers that cannot be read cost the check only
    s, df, csv = go({'frames': 5})
    assert 'SEC CHECK FAILED' in csv and 'failed' not in s
    pd.testing.assert_frame_equal(df, same)


def _asking(monkeypatch, p, get):
    monkeypatch.setattr(sc, 'PAUSE', 0)
    monkeypatch.setattr(vr, '_profile_map', lambda d: {'AAA': {'cik': '1'}})
    monkeypatch.setattr(sc, 'fetch', lambda *a, sec=None: FETCH(*a, get=get, sec=sec))


def test_a_resume_asks_only_for_what_failed_and_says_so_until_then(monkeypatch, tmp_path, capsys):
    p, path, calls = _us(), tmp_path / 'panel.pickle', []
    good = _server(p, calls=calls)
    bad = ('Revenues/USD/CY2024', 'companyconcept')
    _asking(monkeypatch, p, lambda u: _Answer({}, 500) if any(b in u for b in bad) else good(u))
    sc.add({'cdx_df': p}, path)
    assert 'INCOMPLETE: 2 calls' in capsys.readouterr().out
    run = {'cdx_df': p}
    sc.add(run, path, ask=False)                                # a replay says it too, in the log and the note
    assert 'INCOMPLETE: 2 calls' in capsys.readouterr().out
    f, note = sc.records(p, run[vr.SEC_KEY])
    assert 'INCOMPLETE: 2 calls' in note and list(f['rule']) == [vr.FILING_SMALL]
    calls.clear()
    _asking(monkeypatch, p, good)
    sc.add(run, path)
    assert len(calls) == 2 and not run[vr.SEC_KEY]['missing']
    assert list(_flags(p, run[vr.SEC_KEY])['rule']) == [vr.FILING]
    calls.clear()
    sc.add(run, path)
    assert not calls


def test_a_missing_concept_silences_its_figure():
    p = _us()
    s = _sec(p, y2024=9000.)
    assert len(_flags(p, dict(s, missing=['Revenues/2024', '1/' + CFO]))) == 1
    assert not len(_flags(p, dict(s, missing=[CFO + '/2021'])))


@pytest.mark.parametrize('text', ['{"frames": [[', '{}', '[]', '{"frames": 5}'])
def test_a_damaged_file_is_said_and_asked_again(monkeypatch, tmp_path, capsys, text):
    p, path = _us(), tmp_path / 'panel.pickle'
    (tmp_path / 'panel_sec.json').write_text(text)
    _asking(monkeypatch, p, _server(p))
    run = {'cdx_df': p}
    sc.add(run, path, ask=False)
    out = capsys.readouterr().out
    assert 'damaged' in out and 'MISSING' in out and vr.SEC_KEY not in run
    sc.add(run, path)
    assert not run[vr.SEC_KEY]['missing'] and sc._read(sc.path_of(path))


@pytest.fixture
def web(monkeypatch):
    """A real server on this machine: {'headers', 'slow'}; slow: one byte now and then, without end."""
    import http.server
    import threading
    seen = {'headers': [], 'slow': True}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen['headers'].append(dict(self.headers))
            self.send_response(200 if seen['slow'] else 404)
            self.end_headers()
            try:
                while seen['slow']:
                    self.wfile.write(b' ')
                    self.wfile.flush()
                    time.sleep(.05)
            except OSError:
                pass

        def log_message(self, *a):
            pass
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(sc, 'URL', 'http://127.0.0.1:%d/' % server.server_port)
    monkeypatch.setattr(sc, 'PAUSE', .01)
    yield seen
    seen['slow'] = False
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize('call,whole,calls', [(.3, 60, sc.FAILS), (60, 1., 1)])
def test_a_server_that_trickles_bytes_cannot_hold_the_run(monkeypatch, web, call, whole, calls):
    monkeypatch.setattr(sc, 'CALL_SECONDS', call)
    monkeypatch.setattr(sc, 'SECONDS', whole)
    t = time.monotonic()
    s = sc.fetch(_us(), {'AAA': {'cik': '1'}})
    assert time.monotonic() - t < 5 and s['calls'] == calls and s['stopped'] and s['missing']


def test_the_SEC_sees_a_generic_name_and_a_pause_before_every_call(monkeypatch, web):
    web['slow'], slept = False, []
    monkeypatch.setattr(sc.time, 'sleep', slept.append)
    s = sc.fetch(_us(), {'AAA': {'cik': '1'}})
    assert s['calls'] == len(web['headers']) == len(slept) and set(slept) == {.01}
    assert {h['User-Agent'] for h in web['headers']} == {'data-check/1.0'}
    assert {k for h in web['headers'] for k in h} <= {'Host', 'User-Agent', 'Accept-Encoding', 'Accept', 'Connection'}


def _flag(row, rule, field=vr.REV, words='x'):
    return dict.fromkeys(vr.COLUMNS, '') | {'status': vr.FLAG, 'source': 'AAA', 'row': row, 'rule': rule,
                                            'field': field, 'period_end': 'row %d' % row, 'proof': words}


def test_the_page_shows_the_newest_filing_line_whatever_else_there_is():
    many = [_flag(i, vr.SBC) for i in range(6)]
    small = [_flag(0, vr.FILING_SMALL, words='small')]
    filed = [_flag(11, vr.FILING, words='older ' + vr.FILED), _flag(7, vr.FILING, words=vr.FILED)]
    got = vr._lines(pd.DataFrame(small + many + filed))['AAA']
    assert len(got) == vr.MAX_LINES + 1 and vr.FILED in got[0] and 'row 7' in got[0] and 'more in the' in got[-1]
    assert not any('older' in x or 'small' in x for x in got)
    assert 'AAA' not in vr._lines(pd.DataFrame(small))


def test_the_profile_gives_the_CIK_and_a_run_asks_after_saving(tmp_path):
    import carveOut as co
    pd.to_pickle({'AAA': {'volAvg': 1, 'cik': '0000000012'}}, tmp_path / 'volavgdic_fmp_2026-12-15.pickle')
    assert co.profile_map_for_run(str(tmp_path), '2026-12-15')['AAA']['cik'] == '0000000012'
    src = open(os.path.join(os.path.dirname(os.path.abspath(sc.__file__)), 'Sbocker.py'), encoding='utf-8').read()
    at = [src.index(x) for x in ("utils.saveWrapper('metric'", 'configdic, fresh=True)', '\n                sec_check.add(datandmetricdic, metric_fname',
                                 "utils.loadWrapper('metric', loadmetricdic)\n            # The yearly",
                                 "sec_check.add(datandmetricdic, configdic['loadBoMetricfname'], ask=bool(configdic.get('yearly_resume')))",
                                 'gdf.sanitize_loaded_panel(')]
    assert at == sorted(at) and src.count('sec_check.add(') == 2


def test_it_reads_only_what_a_score_reads_and_says_nothing_about_us():
    assert set(sc.CONCEPTS) <= set(vr.SCORED) | {vr.SH}
    assert sc.AGENT == 'data-check/1.0' and sc.PAUSE >= .1
