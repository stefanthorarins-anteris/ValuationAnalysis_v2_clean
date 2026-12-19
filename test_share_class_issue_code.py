"""The share-class rule's two 2026-12-16 additions: rule D (the US fifth-letter issue code)
and the `truncated-coupon` name pattern -- and the commons they must never catch.

WHY.  Three non-common lines reached PIT backtest lists through the delisted registry:
GAINM (Gladstone Investment preferred; FMP gives it the issuer's name verbatim), OXSQZ (an
Oxford Square baby bond; FMP truncates the name to "... - 6", cutting off the `%`) and FAGNX
(a Fidelity mutual-fund class; the registry has no `type` column, so the live
`type == 'stock'` gate never ran).  Rule C could not see them because the four-letter
sibling common is LIVE and so absent from the registry.  The live list had the same hole:
16 lines in the 2026-08-31 scored universe (HBANM, CHSCM/N/O/P, OZKAP, TCBIO, SPAC units and
warrants, BTSGU) are newly removed.

OFFLINE.  Hand-built frames; the names are real FMP strings.
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import getData_gen as gdg
import universe_pit as up


def _kept(rows):
    df = pd.DataFrame(rows, columns=['symbol', 'name', 'exchangeShortName'])
    return set(gdg.filter_non_common_instruments(df, verbose=False, log_csv=False)['symbol'])


def test_the_three_backtest_leaks_are_removed_from_the_registry_side():
    reg = pd.DataFrame({
        'symbol': ['GAINM', 'OXSQZ', 'FAGNX', 'ATRI'],
        'companyName': ['Gladstone Investment Corporation', 'Oxford Square Capital Corp. - 6',
                        'Fidelity Advisor Energy Fund Class M', 'Atrion Corporation'],
        'exchange': ['NASDAQ'] * 4,
        'ipoDate': ['2016-09-26', '2019-04-04', '1987-12-29', '1980-03-18'],
        'delistedDate': ['2021-09-30', '2025-09-19', '2025-12-31', '2024-08-20']})
    reg['entity_id'] = reg['symbol']
    nc = up.non_common_registry_symbols(reg)
    assert nc == {'GAINM': 'us-issue-code:M', 'OXSQZ': 'name:truncated-coupon',
                  'FAGNX': 'us-issue-code:X'}
    assert set(up.build_universe([], registry=reg, as_of='2019-12-31')) == {'ATRI'}


@pytest.mark.parametrize('sym,name', [
    ('GOOGL', 'Alphabet Inc.'),                       # L: share class AND notes -> not coded
    ('LSXMK', 'The Liberty SiriusXM Group'),          # K: non-voting class
    ('DISCA', 'Warner Bros. Discovery, Inc.'),        # A
    ('UHALB', 'U-Haul Holding Company'),              # B
    ('GSTCQ', 'Gastar Exploration Inc.'),             # Q: a common in bankruptcy
    ('TOROV', 'Toro Corp. Common Stock Ex-distribution When Issued'),   # V: when-issued
    ('AAPL', 'Apple Inc.'),                           # four letters: rule D never looks
])
def test_rule_D_never_touches_share_class_or_common_variant_codes(sym, name):
    assert _kept([(sym, name, 'NASDAQ')]) == {sym}


@pytest.mark.parametrize('sym,name', [
    ('LKCRU', 'Lake Area Corn Processors, LLC'),      # LLC membership units: the equity
    ('GGROU', 'Golden Growers Cooperative'),
    ('UCASU', 'UC Asset, LP'),
])
def test_rule_D_is_scoped_to_listed_venues_because_OTC_units_are_equity(sym, name):
    assert _kept([(sym, name, 'OTC')]) == {sym}


def test_rule_D_needs_an_exchange_and_does_nothing_without_one():
    df = pd.DataFrame({'symbol': ['GAINM'], 'name': ['Gladstone Investment Corporation']})
    assert list(gdg.non_common_reasons(df)) == ['']


@pytest.mark.parametrize('sym,code', [
    ('AVGOP', 'P'), ('HBANM', 'M'), ('CHSCN', 'N'), ('TCBIO', 'O'), ('OXSQG', 'G'),
    ('NEWTH', 'H'), ('FITBI', 'I'), ('EOSER', 'R'), ('ACKIT', 'T'), ('GIXXU', 'U'),
    ('BZAIW', 'W'), ('VFIAX', 'X'), ('CHKEZ', 'Z')])
def test_rule_D_codes_on_nasdaq(sym, code):
    df = pd.DataFrame({'symbol': [sym], 'name': ['Issuer Inc.'], 'exchangeShortName': ['NASDAQ']})
    assert list(gdg.non_common_reasons(df)) == ['us-issue-code:' + code]


@pytest.mark.parametrize('name', ['Oxford Square Capital Corp. - 6',
                                  'B. Riley Financial, Inc. - 6.75',
                                  'Great Elm Capital Corp. - 8.125',
                                  'First Internet Bancorp - Fixed-',
                                  'Conifer Holdings, Inc. - Senior'])
def test_truncated_coupon_names_are_instruments(name):
    assert gdg._non_common_name_tag(name) == 'truncated-coupon'


@pytest.mark.parametrize('name', ['3M Company', 'Hotel 101 Global Holdings Corp.',
                                  'Brookdale Senior Living Inc.', 'Senior plc',
                                  'Compagnie des Alpes - Class A', 'Tile Shop Holdings - 2025'])
def test_truncated_coupon_does_not_catch_trade_names(name):
    tag = gdg._non_common_name_tag(name)
    assert tag != 'truncated-coupon', name
