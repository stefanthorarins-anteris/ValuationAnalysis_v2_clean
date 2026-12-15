"""FMP pacing, 429 handling, the rolling-window breaker and the fetch stop in getData_gen.

Offline: every request and sleep is injected.  Run with: python -m pytest test_getData_gen_pacing.py
"""
import warnings
from collections import deque

import pytest
import requests

import getData_gen as gdg

REAL_PACE = gdg._pace
URL = 'https://fmp.example/api/v3/profile/AAPL?apikey=SECRETKEY'


class _Resp:
    def __init__(self, status_code, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError('%d' % self.status_code)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """No real sleep (a missed injection fails loudly), no pacing unless a test asks for it,
    and fresh pacer and breaker state for every test."""
    def _no_real_sleep(_s):
        raise AssertionError('test reached real time.sleep')
    monkeypatch.setattr(gdg.time, 'sleep', _no_real_sleep)
    monkeypatch.setattr(gdg, '_pace', lambda sleep, clock=None: None)
    monkeypatch.setitem(gdg._PACE, 'interval', None)
    monkeypatch.setitem(gdg._PACE, 'next', 0.0)
    monkeypatch.setitem(gdg._RL, 'waits', deque())
    monkeypatch.setitem(gdg._RL, 'tripped', False)
    monkeypatch.delenv('FMP_CALLS_PER_MIN', raising=False)


# --------------------------------------------------------------------------- #
#  1. The pacer                                                               #
# --------------------------------------------------------------------------- #
def test_pacer_spaces_calls_at_the_configured_rate(monkeypatch):
    monkeypatch.setenv('FMP_CALLS_PER_MIN', '120')          # one call per 0.5s
    now = [0.0]

    def clock():
        return now[0]

    def sleep(s):
        now[0] += s

    starts = []
    for _ in range(4):
        REAL_PACE(sleep, clock=clock)
        starts.append(now[0])
    assert starts == [0.0, 0.5, 1.0, 1.5]
    now[0] += 10.0                       # idle time is not banked into a burst
    REAL_PACE(sleep, clock=clock)
    assert now[0] == 11.5


def test_default_rate_is_250_per_minute_and_is_printed_once(capsys):
    now = [0.0]
    REAL_PACE(lambda s: None, clock=lambda: now[0])
    REAL_PACE(lambda s: None, clock=lambda: now[0])
    assert gdg._PACE['interval'] == 60.0 / 250
    assert capsys.readouterr().out.count('FMP pacing: 250 calls/min') == 1


def test_each_helper_paces_before_every_request_including_retries(monkeypatch):
    paced = []
    monkeypatch.setattr(gdg, '_pace', lambda sleep, clock=None: paced.append(1))
    seq = [_Resp(429), _Resp(500), _Resp(200, payload=[{'a': 1}])]
    got = gdg.safe_json_list('http://x', _get=lambda *a, **k: seq.pop(0),
                             sleep=lambda _s: None, verbose=False)
    assert got == [{'a': 1}]
    assert len(paced) == 3, paced


def test_safe_get_paces_every_attempt(monkeypatch):
    paced = []
    monkeypatch.setattr(gdg, '_pace', lambda sleep, clock=None: paced.append(1))
    seq = [_Resp(500), _Resp(200, payload={'ok': 1})]
    assert gdg.safe_get(URL, _get=lambda *a, **k: seq.pop(0), sleep=lambda s: None) == {'ok': 1}
    assert len(paced) == 2, paced


# --------------------------------------------------------------------------- #
#  2. 429 handling and the per-call budget                                    #
# --------------------------------------------------------------------------- #
def test_429_with_retry_after_waits_that_long_then_succeeds(capsys):
    seq = [_Resp(429, headers={'Retry-After': '17'}), _Resp(200, payload=[{'a': 1}])]
    slept = []
    got = gdg.safe_json_list(URL, _get=lambda *a, **k: seq.pop(0), sleep=slept.append,
                             verbose=False)
    assert got == [{'a': 1}]
    assert slept == [17.0]
    out = capsys.readouterr().out
    assert '/api/v3/profile/AAPL' in out
    assert 'SECRETKEY' not in out and 'apikey' not in out


def test_429_with_retry_after_recovers_in_safe_get_too():
    seq = [_Resp(429, headers={'Retry-After': '3'}), _Resp(200, payload={'ok': 1})]
    slept = []
    assert gdg.safe_get(URL, _get=lambda *a, **k: seq.pop(0), sleep=slept.append) == {'ok': 1}
    assert slept == [3.0]


def test_429_without_retry_after_waits_sixty_seconds():
    seq = [_Resp(429), _Resp(200, payload=[{'a': 1}])]
    slept = []
    gdg.safe_json_list(URL, _get=lambda *a, **k: seq.pop(0), sleep=slept.append, verbose=False)
    assert slept == [60]


@pytest.mark.parametrize('raw, expect', [
    ('17', 17.0), ('0', 0.0), ('1e9', 300.0), ('inf', 60.0), ('nan', 60.0),
    ('-5', 60.0), ('garbage', 60.0), ('Wed, 21 Oct 2026 07:28:00 GMT', 60.0), (None, 60.0),
])
def test_retry_after_is_capped_and_bad_values_mean_sixty(raw, expect):
    headers = {} if raw is None else {'Retry-After': raw}
    assert gdg._retry_after_seconds(_Resp(429, headers=headers)) == expect


def test_a_huge_retry_after_sleeps_only_the_cap():
    seq = [_Resp(429, headers={'Retry-After': '1e9'}), _Resp(200, payload=[{'a': 1}])]
    slept = []
    assert gdg.safe_json_list(URL, _get=lambda *a, **k: seq.pop(0), sleep=slept.append,
                              verbose=False) == [{'a': 1}]
    assert slept == [300.0]


def test_five_429s_in_a_row_are_survived_by_the_five_retries():
    seq = [_Resp(429)] * 5 + [_Resp(200, payload=[{'a': 1}])]
    slept = []
    assert gdg.safe_json_list(URL, _get=lambda *a, **k: seq.pop(0), sleep=slept.append,
                              verbose=False) == [{'a': 1}]
    assert slept == [60] * 5


def test_six_429s_in_a_row_give_up_with_the_same_failure_semantics():
    assert gdg.RATE_LIMIT_RETRIES == 5
    calls, slept = [], []

    def _get(*_a, **_k):
        calls.append(1)
        return _Resp(429)

    base = gdg.http_tally_snapshot()
    resp = gdg.safe_http_get(URL, _get=_get, sleep=slept.append)
    assert resp.status_code == 429          # the failing Response, as before
    assert len(calls) == 6 and slept == [60] * 5
    d = gdg.http_tally_delta(base)
    assert d['calls'] == 6 and d['by_status'] == {429: 6}, d

    calls.clear()
    slept.clear()
    assert gdg.safe_json_list(URL, _get=_get, sleep=slept.append, verbose=False) == []
    assert len(calls) == 6 and slept == [60] * 5

    calls.clear()
    slept.clear()
    with pytest.warns(UserWarning, match='rate-limit retries'):
        assert gdg.safe_get(URL, _get=_get, sleep=slept.append) is None
    assert len(calls) == 6 and slept == [60] * 5


# --------------------------------------------------------------------------- #
#  3. paced_get and its callers                                               #
# --------------------------------------------------------------------------- #
def test_paced_get_paces_and_waits_on_429_then_returns_the_response(monkeypatch):
    paced = []
    monkeypatch.setattr(gdg, '_pace', lambda sleep, clock=None: paced.append(1))
    seq = [_Resp(429, headers={'Retry-After': '4'}), _Resp(200, payload=[{'a': 1}])]
    slept = []
    resp = gdg.paced_get(URL, sleep=slept.append, _get=lambda *a, **k: seq.pop(0))
    assert resp.status_code == 200 and resp.json() == [{'a': 1}]
    assert len(paced) == 2 and slept == [4.0]


def test_paced_get_returns_non_429_statuses_and_raises_exceptions_unchanged():
    calls = []

    def _get500(*a, **k):
        calls.append(1)
        return _Resp(500)

    assert gdg.paced_get(URL, sleep=lambda s: None, _get=_get500).status_code == 500
    assert len(calls) == 1, 'no retry for a non-429 status'

    def _boom(*a, **k):
        raise requests.ConnectionError('socket died')

    with pytest.raises(requests.ConnectionError):
        gdg.paced_get(URL, sleep=lambda s: None, _get=_boom)


def test_failTests_default_getter_is_paced_and_waits_on_429(monkeypatch):
    import failTests as ft
    paced, slept, calls = [], [], []
    monkeypatch.setattr(gdg, '_pace', lambda sleep, clock=None: paced.append(1))
    monkeypatch.setattr(gdg.time, 'sleep', slept.append)

    def _fake_get(url, timeout=None, **k):
        calls.append(url)
        if len(calls) == 1:
            return _Resp(429, headers={'Retry-After': '4'})
        return _Resp(200, payload=[])

    monkeypatch.setattr(requests, 'get', _fake_get)
    ft.testForAPIFaults_fmp(list(range(400, 600)), 2020, 'AAPL', 'annual', 20,
                            'https://fmp.example/api/', 'SECRETKEY')
    assert len(calls) >= 2 and len(paced) == len(calls), (len(calls), len(paced))
    assert slept == [4]


def test_bulk_csv_getter_is_paced_tallied_and_429_aware(monkeypatch):
    import delisted_ingest as di
    paced = []
    monkeypatch.setattr(gdg, '_pace', lambda sleep, clock=None: paced.append(1))
    csv_resp = _Resp(200, headers={'Content-Type': 'text/csv'})
    csv_resp.text = 'symbol,date\nAAPL,2026-01-02\n'
    seq = [_Resp(429, headers={'Retry-After': '5'}), csv_resp]
    monkeypatch.setattr(requests, 'get', lambda url, timeout=None, **k: seq.pop(0))
    slept, base = [], gdg.http_tally_snapshot()
    rows = di.safe_get_bulk_csv('https://fmp.example/api/v4/batch?apikey=SECRETKEY',
                                sleep=slept.append)
    assert rows == [{'symbol': 'AAPL', 'date': '2026-01-02'}]
    assert slept == [5.0] and len(paced) == 2
    assert gdg.http_tally_delta(base)['calls'] == 2


# --------------------------------------------------------------------------- #
#  4. The rolling-window breaker                                              #
# --------------------------------------------------------------------------- #
def test_retry_after_1_repeated_never_trips_the_breaker():
    throttled = lambda *a, **k: _Resp(429, headers={'Retry-After': '1'})
    slept = []
    for _ in range(30):
        assert gdg.safe_http_get(URL, _get=throttled, sleep=slept.append).status_code == 429
    assert gdg._RL['tripped'] is False
    assert sum(slept) == 150.0                 # 30 calls x 5 waits x 1s, far under 30 minutes


def test_a_capped_endpoint_interleaved_with_a_healthy_one_trips_within_the_budget(capsys):
    slept, capped_calls = [], []

    def _get(url, timeout=None, **k):
        if 'capped' in url:
            capped_calls.append(url)
            return _Resp(429)                  # no Retry-After: 60s per wait
        return _Resp(200, payload=[{'ok': 1}])

    healthy_ok = 0
    with gdg.raise_on_breaker(), pytest.raises(gdg.FMPRateLimitStop):
        for _ in range(20):
            gdg.safe_json_list('https://fmp.example/api/capped', _get=_get,
                               sleep=slept.append, verbose=False)
            healthy_ok += gdg.safe_json_list('https://fmp.example/api/healthy', _get=_get,
                                             sleep=slept.append, verbose=False) == [{'ok': 1}]
    assert gdg._RL['tripped'] is True
    assert healthy_ok == 6, 'the healthy endpoint worked until the capped one used up the budget'
    assert sum(slept) == gdg.BREAKER_WAIT == 1800
    assert len(capped_calls) == 6 * (1 + gdg.RATE_LIMIT_RETRIES) + 1
    out = capsys.readouterr().out
    assert out.count(gdg.BREAKER_MESSAGE) == 1


def test_the_window_is_rolling_so_old_waits_stop_counting():
    now = [0.0]
    slept = []
    for _ in range(5):                         # 1500s of waiting at t=0
        assert gdg._rl_may_retry(_Resp(429, headers={'Retry-After': '300'}), URL,
                                 slept.append, 0, clock=lambda: now[0])
    now[0] = 3601.0                            # more than an hour later
    assert gdg._rl_may_retry(_Resp(429, headers={'Retry-After': '300'}), URL,
                             slept.append, 0, clock=lambda: now[0])
    assert gdg._RL['tripped'] is False


def _trip_the_breaker(_get):
    gdg._RL['tripped'] = True


def test_inside_the_fetch_loop_a_tripped_breaker_raises_and_sends_nothing():
    calls = []

    def _get(*a, **k):
        calls.append(1)
        return _Resp(429)

    _trip_the_breaker(_get)
    base = gdg.http_tally_snapshot()
    with gdg.raise_on_breaker():
        for fn in (lambda: gdg.paced_get(URL, _get=_get, sleep=lambda s: None),
                   lambda: gdg.safe_http_get(URL, _get=_get, sleep=lambda s: None),
                   lambda: gdg.safe_get(URL, _get=_get, sleep=lambda s: None)):
            with pytest.raises(gdg.FMPRateLimitStop):
                fn()
    assert calls == [], 'a tripped breaker sends nothing'
    d = gdg.http_tally_delta(base)
    assert d['calls'] == 0 and d['by_status'] == {'breaker': 3}, d


def test_outside_the_fetch_loop_a_tripped_breaker_returns_failure_values_and_never_raises():
    calls = []

    def _get(*a, **k):
        calls.append(1)
        return _Resp(200, payload=[{'a': 1}])

    _trip_the_breaker(_get)
    base = gdg.http_tally_snapshot()
    # the deliverables path: safe_json_list, safe_get, paced_get and safe_http_get all return failures
    assert gdg.safe_json_list(URL, _get=_get, sleep=lambda s: None, verbose=False) == []
    assert gdg.safe_get(URL, _get=_get, sleep=lambda s: None) is None
    assert gdg.paced_get(URL, _get=_get, sleep=lambda s: None).status_code == 429
    assert gdg.safe_http_get(URL, _get=_get, sleep=lambda s: None).status_code == 429
    assert calls == []
    d = gdg.http_tally_delta(base)
    assert d['calls'] == 0 and d['by_status'] == {'breaker': 4}, d


def test_a_trip_during_deliverables_lets_the_run_finish_and_write_its_files(tmp_path, monkeypatch):
    # A trip that happens outside the fetch loop: the stage gets failure values and returns.
    throttled = lambda *a, **k: _Resp(429)            # 60s per wait
    for _ in range(7):                                 # the 7th call exhausts the 30-minute budget
        assert gdg.safe_json_list(URL, _get=throttled, sleep=lambda s: None, verbose=False) == []
    assert gdg._RL['tripped'] is True
    out = tmp_path / 'deliverable.csv'
    rows = gdg.safe_json_list(URL, _get=throttled, sleep=lambda s: None, verbose=False)
    out.write_text('rows,%d\n' % len(rows))           # the stage writes its file
    assert out.read_text() == 'rows,0\n'


def test_a_429_wait_moves_the_shared_pacer_so_other_callers_wait():
    now = [100.0]
    gdg._rl_may_retry(_Resp(429, headers={'Retry-After': '30'}), URL, lambda s: None, 0,
                      clock=lambda: now[0])
    assert gdg._PACE['next'] == 130.0
    slept = []
    REAL_PACE(slept.append, clock=lambda: now[0])
    assert slept == [30.0]


def test_the_fundamentals_gate_counts_breaker_blocks_as_throttling():
    from deliverables import _quota_suspected
    assert _quota_suspected([{'shortfall': 1}], {'by_status': {'breaker': 2}}) is True
    assert _quota_suspected([{'shortfall': 1}], {'by_status': {200: 4}}) is False


# --------------------------------------------------------------------------- #
#  5. Apikey redaction                                                        #
# --------------------------------------------------------------------------- #
def test_apikey_is_redacted_from_reraised_exceptions_and_failed_responses():
    sentinel = object()

    def _boom(*a, **k):
        raise requests.ConnectionError(
            'Max retries exceeded with url: /api/v3/profile/AAPL?apikey=SECRETKEY',
            request=sentinel)

    with pytest.raises(requests.ConnectionError) as ei:
        gdg.paced_get(URL, sleep=lambda s: None, _get=_boom)
    assert 'SECRETKEY' not in str(ei.value) and 'apikey=***' in str(ei.value)
    assert ei.value.request is sentinel, 'the re-raised exception keeps its attributes'
    r = gdg.safe_http_get(URL, retries=1, _get=_boom, sleep=lambda s: None)
    assert 'SECRETKEY' not in r.text and 'apikey=***' in r.text


def test_apikey_is_redacted_from_every_warning_and_print(capsys):
    def _boom(*a, **k):
        raise requests.ConnectionError('Max retries exceeded with url: %s' % URL)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        gdg.safe_get(URL, retries=2, _get=_boom, sleep=lambda s: None)
        gdg.safe_http_get(URL, retries=2, _get=_boom, sleep=lambda s: None)
        gdg.safe_json_list(URL, verbose=True, _get=lambda *a, **k: _Resp(500),
                           sleep=lambda s: None)
    joined = '\n'.join([str(x.message) for x in w] + [capsys.readouterr().out])
    assert 'Failed to GET' in joined
    assert 'SECRETKEY' not in joined, joined
    assert 'apikey=***' in joined


# --------------------------------------------------------------------------- #
#  6. The fetch stops at the blocked ticker, and the resume index says so     #
# --------------------------------------------------------------------------- #
def _fetch_inputs(n):
    import pandas as pd
    tick = pd.DataFrame({'symbol': ['T%d' % i for i in range(n)],
                         'exchangeShortName': ['NASDAQ'] * n})
    return tick, pd.DataFrame(), pd.DataFrame()


def test_a_trip_at_ticker_k_stops_the_fetch_and_the_resume_index_points_at_k(monkeypatch):
    import getData_fmp as gf
    tick, cdx, bom = _fetch_inputs(5)
    calls = []

    def _fake_fetch(ticker, period, limit, baseurl, api_key, compyear, tf, lf, df, ef, **k):
        calls.append(ticker)
        if ticker == 'T3':                     # the breaker trips on this ticker
            raise gdg.FMPRateLimitStop(gdg.BREAKER_MESSAGE)
        return (-37707, -1, -1, -1, -1, tf, lf, df, ef)   # empty: skipped, not processed

    monkeypatch.setattr(gf, 'getFsData_fmp', _fake_fetch)
    out = gf.get_fundamentals_fmp(tick, cdx, bom, 'https://fmp.example/api/', 'KEY', 2020,
                                  -1, 2, 'quarter', 44)   # resume from position 2
    assert calls == ['T2', 'T3'], calls      # T4 never reached
    assert 'ticker 4 of 5' in out['rate_limit_stop'], out['rate_limit_stop']
    assert 'no deliverables were built from a partial universe' in out['rate_limit_stop']
    assert out['cind'] == 3, 'resume at T3, the blocked ticker, not at the end of the list'


def test_stop_on_rate_limit_writes_the_resume_index_and_exits_non_zero(tmp_path):
    import utils
    fn = str(tmp_path / 'lastIndexOfRead_x.txt')
    assert utils.stop_on_rate_limit(fn, {'cind': 5, 'rate_limit_stop': None}) is None
    assert not (tmp_path / 'lastIndexOfRead_x.txt').exists()
    rc = utils.stop_on_rate_limit(fn, {'cind': 3, 'rate_limit_stop': gdg.BREAKER_MESSAGE})
    assert rc == 3
    assert open(fn).read() == '3'


def test_the_fetch_skips_a_tripped_ticker_only_once_the_loop_is_entered(monkeypatch):
    # guard: a non-empty fetch that is blocked is not counted as processed
    import getData_fmp as gf
    tick, cdx, bom = _fetch_inputs(2)

    def _fake(ticker, *a, **k):
        raise gdg.FMPRateLimitStop(gdg.BREAKER_MESSAGE)

    monkeypatch.setattr(gf, 'getFsData_fmp', _fake)
    out = gf.get_fundamentals_fmp(tick, cdx, bom, 'https://fmp.example/api/', 'KEY', 2020,
                                  -1, 0, 'quarter', 44)
    assert out['cind'] == 0
