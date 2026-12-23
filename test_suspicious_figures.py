"""Tests for the SUSPICIOUS-FIGURES detector (suspicious_figures, CEO 2026-12-22; revised after
the cold review of the same day).

Pinned: the four verified cases from the 12-15 panel as fixtures (192080.KS gross profit =
revenue, UHS cost-of-revenue reclassification in the NEWEST row, KCC.OL positive capex whose
free cash flow agrees with it, NEXN's 308M interest row); a clean company (MSFT) with no finding;
ONE FIRING AND ONE NON-FIRING CASE PER RULE (review M3); newest-row coverage and input order;
the tightenings (financials per rule, half-yearly annualisation, materiality, the company's own
convention, regime vs single-period breaks, the isolated-period rule for debt and interest, the
adjacent-period debt for interest); no culprit named without proof; the readers map against the
live registries; the CSV, the sector note, the switch, the loud failure; the deck line and its
cap; and that it changes nothing -- the panel is untouched and postBo only stores the summary.
"""
import ast
import os

import numpy as np
import pandas as pd
import pytest

import suspicious_figures as sf

_HERE = os.path.dirname(os.path.abspath(__file__))
_SECTORS = {'__nobody__': 'Technology'}   # a non-empty map, nobody financial
_COLS = {'rev': 'revenue', 'cost': 'costOfRevenue', 'gp': 'grossProfit',
         'cfo': 'netCashProvidedByOperatingActivities', 'capex': 'capitalExpenditure',
         'fcf': 'freeCashFlow', 'ie': 'interestExpense', 'debt': 'totalDebt', 'ni': 'netIncome',
         'nips': 'netIncomePerShare', 'sh': 'weightedAverageShsOut',
         'da': 'depreciationAndAmortization', 'sga': 'sellingGeneralAndAdministrativeExpenses',
         'ta': 'totalAssets'}
_DATES = ['2026-07-01', '2026-04-01', '2026-01-01', '2025-10-01', '2025-07-01', '2025-04-01',
          '2025-01-01', '2024-10-01']

#  The newest 8 rows of each name on the 2026-12-15 panel (6 significant figures), newest first.
_REAL = {
    '192080.KS': {
        'rev': [195413000000.0, 210629000000.0, 204987000000.0, 199818000000.0, 186154000000.0, 171946000000.0, 161980000000.0, 155798000000.0],
        'cost': [62775400000.0, 71152200000.0, 71742500000.0, 71414300000.0, 74496200000.0, 67867100000.0, 0.0, 64174700000.0],
        'gp': [132637000000.0, 139477000000.0, 133245000000.0, 128404000000.0, 186154000000.0, 171946000000.0, 96087500000.0, 91623200000.0],
        'cfo': [39580200000.0, 58201200000.0, 73433700000.0, 74631800000.0, 58100000000.0, 37549300000.0, 66653100000.0, 72987200000.0],
        'capex': [-777324000.0, -206230000.0, -87433000.0, -47008000.0, -478078000.0, -78769000.0, -190717000.0, -1103650000.0],
        'fcf': [38802900000.0, 57994900000.0, 73346300000.0, 74584700000.0, 57621900000.0, 37470600000.0, 66462400000.0, 71883500000.0],
        'ie': [375312000.0, 453472000.0, 427478000.0, 421744000.0, 442184000.0, 415777000.0, 382441000.0, 429474000.0],
        'debt': [16674400000.0, 18741800000.0, 20528900000.0, 21925800000.0, 23303300000.0, 22847700000.0, 24877600000.0, 25753000000.0],
        'ni': [7687290000.0, 48620100000.0, 56514600000.0, 32537500000.0, 41748700000.0, 22735500000.0, 34232800000.0, 61140100000.0],
        'nips': [171.48, 2502.06, 2930.69, 1103.6, 2130.04, 1139.97, 1726.06, 3083.83],
        'sh': [44829000.0, 19432000.0, 19283700.0, 29483000.0, 19600000.0, 19944000.0, 19833000.0, 19826000.0],
        'da': [6414280000.0, 6799450000.0, 6602640000.0, 6597620000.0, 7195810000.0, 4261840000.0, 3074900000.0, 3018120000.0],
        'sga': [91496500000.0, 98723200000.0, 99832400000.0, 101292000000.0, 90517900000.0, 117628000000.0, 107226000000.0, 66106500000.0],
        'ta': [1866670000000.0, 2070580000000.0, 2000440000000.0, 1847860000000.0, 1773760000000.0, 1670810000000.0, 1744960000000.0, 1646280000000.0],
    },
    'UHS': {
        'rev': [4733350000.0, 4638010000.0, 4495180000.0, 4486050000.0, 4495240000.0, 4283820000.0, 4099720000.0, 4113720000.0],
        'cost': [4278900000.0, 423257000.0, 426543000.0, 422760000.0, 414583000.0, 418785000.0, 402881000.0, 405900000.0],
        'gp': [454449000.0, 4214760000.0, 4068640000.0, 4063290000.0, 4080660000.0, 3865030000.0, 3696840000.0, 3707820000.0],
        'cfo': [636556000.0, 443303000.0, 401628000.0, 574693000.0, 380678000.0, 548978000.0, 360048000.0, 658437000.0],
        'capex': [-214942000.0, -227633000.0, -217157000.0, -281220000.0, -247568000.0, -266014000.0, -239026000.0, -245945000.0],
        'fcf': [421614000.0, 215670000.0, 184471000.0, 293473000.0, 133110000.0, 282964000.0, 121022000.0, 412492000.0],
        'ie': [56277000.0, 39912000.0, 35973000.0, 42464000.0, 37372000.0, 34461000.0, 40463000.0, 40113000.0],
        'debt': [6176320000.0, 5262180000.0, 5125820000.0, 5507220000.0, 5110920000.0, 5008000000.0, 5094130000.0, 4955430000.0],
        'ni': [308684000.0, 358447000.0, 348682000.0, 445941000.0, 372957000.0, 353218000.0, 316680000.0, 332397000.0],
        'nips': [5.25017, 6.00998, 5.70945, 7.01375, 5.79522, 5.4885, 4.87425, 5.06726],
        'sh': [58795000.0, 59642000.0, 61071000.0, 63581000.0, 64356000.0, 64356000.0, 64970000.0, 65597000.0],
        'da': [174845000.0, 167338000.0, 155426000.0, 163334000.0, 155060000.0, 152004000.0, 148345000.0, 146781000.0],
        'sga': [0.0, 2140310000.0, 2126420000.0, 2085520000.0, 2109190000.0, 2050190000.0, 1987920000.0, 1945650000.0],
        'ta': [17185800000.0, 15935500000.0, 15681100000.0, 15957100000.0, 15343900000.0, 14985600000.0, 14875400000.0, 14469700000.0],
    },
    'KCC.OL': {
        'rev': [94631000.0, 74865000.0, 72298800.0, 63731000.0, 65461000.0, 56159000.0, 54094000.0, 58566000.0],
        'cost': [48294000.0, 38135200.0, 37351100.0, 35473000.0, 34658000.0, 31473000.0, 32462000.0, 29904000.0],
        'gp': [46337000.0, 36729800.0, 34947700.0, 28258000.0, 30803000.0, 24686000.0, 21632000.0, 28662000.0],
        'cfo': [35550000.0, 32635900.0, 18183100.0, 21190000.0, 24812000.0, 19995000.0, 13597000.0, 32989000.0],
        'capex': [-37907000.0, -49436300.0, -38597100.0, 29296000.0, -19551200.0, -21469000.0, -16698000.0, -7853000.0],
        'fcf': [-2357000.0, -16800500.0, -20414000.0, 50486000.0, 5263000.0, -1474000.0, -3101000.0, 25136000.0],
        'ie': [4879000.0, 5408420.0, 3545710.0, 2965000.0, 3750000.0, 3286000.0, 3462000.0, 3963000.0],
        'debt': [372150000.0, 346726000.0, 345661000.0, 269362000.0, 253740000.0, 252381000.0, 239556000.0, 224939000.0],
        'ni': [23597000.0, 19906000.0, 15546500.0, 10361000.0, 12210000.0, 6723000.0, 4304000.0, 8615000.0],
        'nips': [0.397806, 0.335582, 0.262209, 0.174751, 0.205936, 0.113392, 0.0723809, 0.14251],
        'sh': [59317900.0, 59317900.0, 59290500.0, 59290200.0, 59290200.0, 59290200.0, 59463200.0, 60451900.0],
        'da': [12085000.0, 11967000.0, 10250400.0, 9018000.0, 8806000.0, 8681000.0, 8373000.0, 7805000.0],
        'sga': [1270000.0, 16825800.0, 1183000.0, 3888000.0, 15150000.0, 1152000.0, 1034000.0, 1200000.0],
        'ta': [798032000.0, 763341000.0, 748270000.0, 665337000.0, 645164000.0, 629571000.0, 605221000.0, 612216000.0],
    },
    'NEXN': {
        'rev': [102934000.0, 100518000.0, 86842000.0, 100711000.0, 94791000.0, 90948000.0, 78330000.0, 112284000.0],
        'cost': [17576000.0, 36544000.0, 16433000.0, 15461000.0, 16262000.0, 12057000.0, 11199000.0, 17068000.0],
        'gp': [85358000.0, 63974000.0, 70409000.0, 85250000.0, 78529000.0, 78891000.0, 67131000.0, 95216000.0],
        'cfo': [46126000.0, 61280000.0, -21049000.0, 41094700.0, 38881100.0, 17356000.0, 19275000.0, 52620900.0],
        'capex': [-2241000.0, -15329000.0, -3249000.0, -3099880.0, -4686380.0, -2768000.0, -2274000.0, -3886210.0],
        'fcf': [43885000.0, 45951000.0, -24298000.0, 37994800.0, 34194800.0, 14588000.0, 17001000.0, 48734700.0],
        'ie': [584000.0, 308000000.0, 1075000.0, 364000.0, 554000.0, 572000.0, 710000.0, 1104000.0],
        'debt': [39252000.0, 36734000.0, 29750000.0, 31931000.0, 31843000.0, 31648000.0, 34045000.0, 37197000.0],
        'ni': [10431000.0, 3640000.0, -5315000.0, 10536000.0, 4208000.0, 8666000.0, 1633000.0, 24854000.0],
        'nips': [0.18, 0.0599997, -0.09, 0.187193, 0.0729822, 0.139774, 0.0257502, 0.360256],
        'sh': [57950000.0, 60667000.0, 59055600.0, 56284100.0, 57657900.0, 62000000.0, 63417000.0, 68989800.0],
        'da': [17375000.0, 17751000.0, 16316000.0, 16256000.0, 16080000.0, 15521000.0, 15267000.0, 14621000.0],
        'sga': [41146000.0, None, 43906000.0, 48110000.0, 40411000.0, 39701000.0, 35651000.0, 40920000.0],
        'ta': [819908000.0, 787334000.0, 739351000.0, 756073000.0, 747734000.0, 740874000.0, 751641000.0, 840513000.0],
    },
    'MSFT': {
        'rev': [92279000000.0, 90007000000.0, 82886000000.0, 81273000000.0, 77673000000.0, 76441000000.0, 70066000000.0, 69632000000.0],
        'cost': [29720000000.0, 29525000000.0, 26828000000.0, 25978000000.0, 24043000000.0, 24014000000.0, 21919000000.0, 21799000000.0],
        'gp': [62559000000.0, 60482000000.0, 56058000000.0, 55295000000.0, 53630000000.0, 52427000000.0, 48147000000.0, 47833000000.0],
        'cfo': [58000000000.0, 55441000000.0, 46679000000.0, 35758000000.0, 45057000000.0, 42647000000.0, 37044000000.0, 22291000000.0],
        'capex': [-39367000000.0, -35802000000.0, -30876000000.0, -29876000000.0, -19394000000.0, -17079000000.0, -16745000000.0, -15804000000.0],
        'fcf': [18633000000.0, 19639000000.0, 15803000000.0, 5882000000.0, 25663000000.0, 25568000000.0, 20299000000.0, 6487000000.0],
        'ie': [870000000.0, 839000000.0, 778000000.0, 736000000.0, 698000000.0, 615000000.0, 594000000.0, 594000000.0],
        'debt': [133931000000.0, 128808000000.0, 125432000000.0, 123278000000.0, 120375000000.0, 112184000000.0, 105019000000.0, 102909000000.0],
        'ni': [36629000000.0, 35766000000.0, 31778000000.0, 38458000000.0, 27747000000.0, 27233000000.0, 25824000000.0, 24108000000.0],
        'nips': [4.93253, 4.81438, 4.27929, 5.17535, 3.73295, 3.66429, 3.47377, 3.2425],
        'sh': [7426000000.0, 7429000000.0, 7426000000.0, 7431000000.0, 7433000000.0, 7432000000.0, 7434000000.0, 7435000000.0],
        'da': [11744000000.0, 11022000000.0, 10167000000.0, 9198000000.0, 13061000000.0, 11203000000.0, 8740000000.0, 6827000000.0],
        'sga': [7597000000.0, 9882000000.0, 8745000000.0, 8516000000.0, 7523000000.0, 9275000000.0, 7949000000.0, 8263000000.0],
        'ta': [779403000000.0, 758376000000.0, 694228000000.0, 665302000000.0, 636351000000.0, 619003000000.0, 562624000000.0, 533898000000.0],
    },
}



def _frame(name, edit=None, source=None, freq='quarterly', dates=None):
    d = {_COLS[k]: [np.nan if x is None else x for x in v] for k, v in _REAL[name].items()}
    df = pd.DataFrame(d)
    df.insert(0, 'date', pd.to_datetime(dates or _DATES))
    df.insert(0, 'source', source or name)
    df['eps'] = df['netIncomePerShare']
    df['reportingFrequency'] = freq
    if edit:
        edit(df)
    return df


def _scan(df, **kw):
    kw.setdefault('sector_map', _SECTORS)
    return sf.scan(df, **kw)


def _at(h, rule, period):
    return h[(h['rule'] == rule) & (h['date'].map(sf._period) == period)]


def _rules(df, **kw):
    return set(_scan(df, **kw)['rule'])


def _msft(edit, **kw):
    return _scan(_frame('MSFT', edit, **kw))


_FIN = lambda name: {name: 'Financial Services'}


# ================================================================ the four verified cases
def test_192080_gross_profit_equals_revenue_and_the_zero_cost_row():
    h = _scan(_frame('192080.KS'))
    for p in ('2025-04', '2025-07'):
        r = _at(h, 'gp_equals_revenue', p)
        assert len(r) == 1 and r['rule_class'].iat[0] == sf.CLASS_CONTRADICTION
    assert _at(h, 'gp_equals_revenue', '2025-04')['plain'].iat[0] == (
        'gross profit equals revenue in the period to 2025-06 although cost of revenue is 39% of revenue')
    z = _at(h, 'gp_mismatch', '2025-01')
    assert len(z) == 1 and bool(z['deck'].iat[0])            # every gp_mismatch reaches the deck
    assert 'do not add up' in z['plain'].iat[0] and 'odd' not in z['plain'].iat[0]
    r = _at(h, 'gp_equals_revenue', '2025-04').iloc[0]
    assert 'mGrossProfitMargin' in r['stage1_readers'] and 'dGrossProfitToAssets' in r['stage1_readers']
    assert 'grossProfitMargin' in r['stage2_readers'] and 'Beneish' in r['other_readers']


def test_uhs_cost_reclassification_in_the_newest_row_is_a_break_that_says_what_moved():
    h = _scan(_frame('UHS'))
    r = h[h['rule'] == 'break_cost_ratio']
    assert len(r) == 1 and int(r['row'].iat[0]) == 0 and bool(r['newest_row'].iat[0])
    assert r['rule_class'].iat[0] == sf.CLASS_BREAK
    p = r['plain'].iat[0]
    assert 'may be real' in p and '90%' in p and 'revenue 1.1x' in p and 'cost of revenue 10.' in p
    assert 'mGrossProfitMargin' in r['stage1_readers'].iat[0]


def test_the_multiple_wording_never_reads_one_over_one():
    assert sf._times(0.9) == '0.9x' and sf._times(0.2) == '1/5 of' and sf._times(3.74) == '3.7x'


def test_a_fallen_cost_line_reads_to_the_end():
    def fallen(df):
        df['costOfRevenue'] *= 2                     # about 62% of revenue in every period
        df.loc[3, 'costOfRevenue'] *= 0.1            # and 6% in one
        df['grossProfit'] = df['revenue'] - df['costOfRevenue']
    r = _at(_msft(fallen), 'break_cost_ratio', '2025-10')
    assert len(r) == 1 and '1/' in r['plain'].iat[0]
    assert r['plain'].iat[0].count('its usual level') == 2 and ' of)' not in r['plain'].iat[0]


def test_positive_capex_equal_to_minus_operating_cash_flow_is_called_filled_in():
    def filled(df):
        df.loc[3, 'netCashProvidedByOperatingActivities'] = -5e9
        df.loc[3, 'capitalExpenditure'] = 5e9
        df.loc[3, 'freeCashFlow'] = 0.0
    p = _at(_msft(filled), 'capex_positive', '2025-10')['plain']
    assert len(p) == 1 and 'looks filled in' in p.iat[0] and 'true-up' not in p.iat[0]


def test_kcc_positive_capex_is_one_break_and_its_agreeing_fcf_is_not_a_contradiction():
    h = _scan(_frame('KCC.OL'))
    cx = _at(h, 'capex_positive', '2025-10')
    assert len(cx) == 1 and cx['rule_class'].iat[0] == sf.CLASS_BREAK
    assert cx['value'].iat[0] == pytest.approx(29.296e6) and np.isnan(cx['implied'].iat[0])
    assert 'may be real' in cx['plain'].iat[0]
    assert not len(_at(h, 'fcf_mismatch', '2025-10'))     # 21.19M + 29.3M = 50.5M: they agree
    assert 'capex_sign' not in set(h['rule'])


def test_nexn_interest_row_against_its_debt():
    h = _scan(_frame('NEXN'))
    r = _at(h, 'interest_vs_debt', '2026-04')
    assert len(r) == 1 and 'interestExpense' == r['field'].iat[0]
    assert r['measure'].iat[0] == pytest.approx(308e6 / 39.252e6, rel=1e-3)   # largest adjacent
    assert np.isnan(r['implied'].iat[0])
    assert 'uInterestCoverage' in r['stage1_readers'].iat[0]
    assert 'flag filter interest cover' in r['other_readers'].iat[0]
    assert not len(_at(h, 'break_interestExpense', '2026-04'))


def test_a_clean_company_has_no_finding():
    assert len(_scan(_frame('MSFT'))) == 0


# ================================================================ one firing / one not, per rule
def test_gp_equals_revenue_fires_and_not_when_cost_is_immaterial():
    def fire(df):
        df.loc[3, 'grossProfit'] = df.loc[3, 'revenue']
    def quiet(df):
        df.loc[3, 'costOfRevenue'] = 0.01 * df.loc[3, 'revenue']
        df.loc[3, 'grossProfit'] = df.loc[3, 'revenue']
    assert len(_at(_msft(fire), 'gp_equals_revenue', '2025-10')) == 1
    assert 'gp_equals_revenue' not in set(_msft(quiet)['rule'])


def test_gp_above_revenue_fires_names_a_negative_cost_and_not_when_immaterial():
    def fire(df):
        df.loc[3, 'grossProfit'] = 1.3 * df.loc[3, 'revenue']
    def negcost(df):
        df.loc[3, 'costOfRevenue'] = -0.3 * df.loc[3, 'revenue']
        df.loc[3, 'grossProfit'] = df.loc[3, 'revenue'] - df.loc[3, 'costOfRevenue']
    def quiet(df):
        df.loc[3, 'grossProfit'] = 1.02 * df.loc[3, 'revenue']
    r = _at(_msft(fire), 'gp_above_revenue', '2025-10')
    assert len(r) == 1 and 'negative' not in r['plain'].iat[0]
    n = _at(_msft(negcost), 'gp_above_revenue', '2025-10')
    assert len(n) == 1 and 'because cost of revenue is reported negative' in n['plain'].iat[0]
    assert np.isnan(n['implied'].iat[0])                     # the flagged value is not "implied"
    assert 'gp_above_revenue' not in set(_msft(quiet)['rule'])


def test_gp_mismatch_fires_without_naming_a_culprit_and_not_when_the_gap_is_everywhere():
    def fire(df):
        df.loc[3, 'grossProfit'] -= 0.2 * df.loc[3, 'revenue']
    def everywhere(df):
        df['grossProfit'] = df['revenue'] - df['costOfRevenue'] * 0.6
    r = _at(_msft(fire), 'gp_mismatch', '2025-10')
    assert len(r) == 1 and r['field'].iat[0] == sf.F_GP and bool(r['deck'].iat[0])
    assert 'looks like' not in r['plain'].iat[0]
    assert 'gp_mismatch' not in set(_msft(everywhere)['rule'])
    assert (_scan(_frame('MSFT', everywhere), steps=())['rule'] == 'gp_mismatch').sum() == 8


def test_both_zero_is_a_gap_not_a_contradiction_and_not_when_always_zero():
    def fire(df):
        df.loc[2, ['grossProfit', 'costOfRevenue']] = 0.0
    def always(df):
        df['grossProfit'] = 0.0
        df['costOfRevenue'] = 0.0
    h = _msft(fire)
    r = _at(h, 'gp_cost_zero', '2026-01')
    assert len(r) == 1 and r['rule_class'].iat[0] == sf.CLASS_GAP
    assert 'both reported as zero' in r['plain'].iat[0]
    assert not (h['rule_class'] == sf.CLASS_CONTRADICTION).any()
    assert 'gp_cost_zero' not in set(_msft(always)['rule'])


def test_fcf_mismatch_fires_and_not_on_an_immaterial_gap():
    def fire(df):
        df.loc[3, 'freeCashFlow'] += 0.2 * df.loc[3, 'revenue']
    def quiet(df):
        df.loc[3, 'freeCashFlow'] += 0.01 * df.loc[3, 'revenue']
    r = _at(_msft(fire), 'fcf_mismatch', '2025-10')
    assert len(r) == 1 and 'do not add up' in r['plain'].iat[0]
    assert 'fcf_mismatch' not in set(_msft(quiet)['rule'])


def test_fcf_with_a_positive_capex_is_checked_against_cfo_plus_capex():
    def agrees(df):
        df.loc[3, 'capitalExpenditure'] = 5e9
        df.loc[3, 'freeCashFlow'] = df.loc[3, 'netCashProvidedByOperatingActivities'] + 5e9
    def disagrees(df):
        df.loc[3, 'capitalExpenditure'] = 5e9
        df.loc[3, 'freeCashFlow'] = df.loc[3, 'netCashProvidedByOperatingActivities'] - 5e9
    assert 'fcf_mismatch' not in set(_msft(agrees)['rule'])
    assert len(_at(_msft(disagrees), 'fcf_mismatch', '2025-10')) == 1


def test_capex_positive_fires_more_than_once_and_not_against_the_companys_own_convention():
    def two(df):
        for k in (1, 4):
            df.loc[k, 'capitalExpenditure'] = abs(df.loc[k, 'capitalExpenditure'])
            df.loc[k, 'freeCashFlow'] = (df.loc[k, 'netCashProvidedByOperatingActivities']
                                         + df.loc[k, 'capitalExpenditure'])
    def always(df):
        df['capitalExpenditure'] = df['capitalExpenditure'].abs()
        df['freeCashFlow'] = df['netCashProvidedByOperatingActivities'] + df['capitalExpenditure']
    h = _msft(two)
    assert set(h.loc[h['rule'] == 'capex_positive', 'row']) == {1, 4}
    assert set(h['rule']) == {'capex_positive'}
    assert 'capex_positive' not in set(_msft(always)['rule'])


def test_interest_vs_debt_uses_the_adjacent_debt_the_usual_interest_and_skips_financials():
    def repaid(df):            # debt paid down at period end: the previous period's debt counts
        df.loc[3, 'interestExpense'] = 3e9
        df.loc[3, 'totalDebt'] = 1e9
        df.loc[4, 'totalDebt'] = 200e9
    def always_high(df):       # high against debt every period: not "3x its usual interest"
        df['totalDebt'] = 1e9
        df['interestExpense'] = 2e9
    def spike(df):
        df.loc[3, 'interestExpense'] = 60e9
    assert len(_at(_msft(spike), 'interest_vs_debt', '2025-10')) == 1
    assert 'interest_vs_debt' not in set(_msft(repaid)['rule'])
    assert 'interest_vs_debt' not in set(_msft(always_high)['rule'])
    assert 'interest_vs_debt' not in _rules(_frame('MSFT', spike), sector_map=_FIN('MSFT'))


def test_eps_fires_without_naming_a_culprit_and_not_on_a_constant_offset():
    def fire(df):
        df.loc[3, 'weightedAverageShsOut'] *= 10
    def offset(df):            # an ADR-style ratio in every period is the vendor's convention
        df['weightedAverageShsOut'] *= 10
    r = _at(_msft(fire), 'eps_vs_net_income', '2025-10')
    assert len(r) == 1 and r['field'].iat[0] == sf.F_EPS
    assert 'do not agree' in r['plain'].iat[0] and 'odd' not in r['plain'].iat[0]
    assert 'eps_vs_net_income' not in set(_msft(offset)['rule'])


def test_eps_falls_back_to_the_statement_eps_and_says_so_in_the_field():
    def fire(df):
        df['netIncomePerShare'] = np.nan
        df.loc[3, 'weightedAverageShsOut'] *= 10
    r = _at(_msft(fire), 'eps_vs_net_income', '2025-10')
    assert len(r) == 1 and r['field'].iat[0] == sf.F_EPS_STMT


def _spike(field, k=4, f=10.0):
    def e(df):
        df.loc[k, field] = df.loc[k, field] * f
    return e


def test_share_count_break_fires_on_a_spike_and_not_on_a_small_move():
    assert len(_at(_msft(_spike('weightedAverageShsOut')), 'break_weightedAverageShsOut',
                   '2025-07')) == 1
    assert 'break_weightedAverageShsOut' not in set(_msft(_spike('weightedAverageShsOut',
                                                                 f=2.0))['rule'])


def test_da_break_fires_on_a_spike_and_not_on_a_two_level_series():
    def regime(df):
        df['depreciationAndAmortization'] = [60e9] * 4 + [6e9] * 4
    assert len(_at(_msft(_spike('depreciationAndAmortization')),
                   'break_depreciationAndAmortization', '2025-07')) == 1
    assert 'break_depreciationAndAmortization' not in set(_msft(regime)['rule'])


def test_sga_break_fires_but_stays_off_the_deck():
    h = _msft(_spike('sellingGeneralAndAdministrativeExpenses'))
    r = _at(h, 'break_sellingGeneralAndAdministrativeExpenses', '2025-07')
    assert len(r) == 1 and not r['scored'].iat[0] and not r['deck'].iat[0]
    assert 'Beneish' in r['other_readers'].iat[0]
    assert 'break_sellingGeneralAndAdministrativeExpenses' not in set(
        _msft(_spike('sellingGeneralAndAdministrativeExpenses', f=1.5))['rule'])


def test_revenue_break_fires_says_negative_and_skips_financials():
    def spike(df):
        df.loc[4, 'revenue'] *= 10
        df.loc[4, 'grossProfit'] = df.loc[4, 'revenue'] - df.loc[4, 'costOfRevenue']
    def negative(df):
        df.loc[4, 'revenue'] = -0.1 * df.loc[4, 'revenue']
    assert len(_at(_msft(spike), 'break_revenue', '2025-07')) == 1
    assert 'break_revenue' not in _rules(_frame('MSFT', spike), sector_map=_FIN('MSFT'))
    n = _at(_msft(negative), 'break_revenue', '2025-07')
    assert len(n) == 1 and 'is negative' in n['plain'].iat[0]


def test_interest_break_only_as_an_isolated_period():
    def mid(df):
        df.loc[3, 'interestExpense'] = 8 * df.loc[3, 'interestExpense']
        df.loc[3, 'totalDebt'] = 1e12                       # so interest_vs_debt is quiet
    def edge(df):
        df.loc[0, 'interestExpense'] = 8 * df.loc[0, 'interestExpense']
        df.loc[0, 'totalDebt'] = 1e12
    assert len(_at(_msft(mid), 'break_interestExpense', '2025-10')) == 1
    assert 'break_interestExpense' not in set(_msft(edge)['rule'])


def test_debt_counts_only_as_an_isolated_period_never_at_the_window_edge():
    def edge(df):
        df.loc[0, 'totalDebt'] = df.loc[0, 'totalDebt'] * 10
    def mid(df):
        df.loc[3, 'totalDebt'] = df.loc[3, 'totalDebt'] * 10
    assert not (_msft(edge)['rule'] == 'break_totalDebt').any()
    h = _msft(mid)
    assert len(_at(h, 'break_totalDebt', '2025-10')) == 1
    assert not h['deck'].any()                          # demoted: CSV only


def test_cost_ratio_break_skips_financials():
    assert 'break_cost_ratio' not in _rules(_frame('UHS'), sector_map=_FIN('UHS'))


def test_financials_skip_the_gross_profit_rules_but_not_free_cash_flow():
    def fcf(df):
        df.loc[3, 'freeCashFlow'] += 0.2 * df.loc[3, 'revenue']
    fin = {'192080.KS': 'Financial Services', 'MSFT': 'Financial Services'}
    h = _scan(pd.concat([_frame('192080.KS'), _frame('MSFT', fcf)]), sector_map=fin)
    assert not h['rule'].str.startswith('gp_').any()
    assert len(_at(h, 'fcf_mismatch', '2025-10')) == 1
    assert h['financial'].all()


# ================================================================ coverage, order, tightenings
def test_the_newest_row_is_checked():
    def edit(df):
        df.loc[0, 'grossProfit'] = df.loc[0, 'revenue']
        df.loc[0, 'capitalExpenditure'] = abs(df.loc[0, 'capitalExpenditure'])
        df.loc[0, 'freeCashFlow'] += 0.3 * df.loc[0, 'revenue']
    h = _msft(edit)
    got = set(h.loc[h['row'] == 0, 'rule'])
    assert {'gp_equals_revenue', 'capex_positive', 'fcf_mismatch'} <= got
    assert h['newest_row'].all()


def test_input_order_does_not_matter_and_older_rows_are_outside_the_window():
    df = _frame('KCC.OL')
    older = _frame('MSFT', source='KCC.OL',
                   dates=[str(d.date()) for d in pd.date_range('2022-01-01', periods=8,
                                                               freq='-3MS')])
    older['grossProfit'] = older['revenue']           # would fire, but is not in the window
    full = pd.concat([df, older], ignore_index=True)
    a = _scan(full)
    b = _scan(full.iloc[::-1].reset_index(drop=True))
    cols = ['source', 'date', 'rule', 'field', 'value']
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert not (a['rule'] == 'gp_equals_revenue').any()


def test_scan_does_not_touch_the_panel():
    df = _frame('192080.KS')
    before = df.copy(deep=True)
    _scan(df)
    sf.run(df, csv_path=os.devnull, sector_map=_SECTORS, verbose=False)
    pd.testing.assert_frame_equal(df, before)


def test_half_yearly_interest_is_annualised_with_its_own_rows_per_year():
    def edit(df):
        df['totalDebt'] = 100e9                         # MSFT-sized, so it is material
        df['interestExpense'] = [40e9] + [5e9] * 7      # 40% of debt in one period
    semi = _frame('MSFT', edit, freq='semiannual',
                  dates=[str(d.date()) for d in pd.date_range('2026-06-30', periods=8,
                                                              freq='-6ME')])
    quar = _frame('MSFT', edit, source='Q')
    h = _scan(pd.concat([semi, quar]))
    hit = set(h.loc[h['rule'] == 'interest_vs_debt', 'source'])
    assert hit == {'Q'}                 # 4 x 40% = 160% a year; 2 x 40% = 80% is not implausible


# ================================================================ readers map
def _base(name):
    return name.split(' (via')[0]


def test_every_listed_reader_exists_in_the_live_registries():
    import createDicts as cdic
    import stage2_metrics as s2
    d = cdic.getDicts()
    crit = set(d[2]) | set(d[6])
    crit |= {'m' + k[0].upper() + k[1:] for k in d[3]}
    crit |= {'d' + k[0].upper() + k[1:] for k in d[4]}
    crit |= {'u' + k[0].upper() + k[1:] for k in d[5]}
    for field, (st1, st2, _o) in sf.FIELD_READERS.items():
        for c in st1:
            assert _base(c) in crit, (field, c)
        for m in st2:
            assert _base(m) in s2.STAGE2_METRIC_SPEC, (field, m)


def test_every_rule_field_has_a_readers_entry():
    df = pd.concat([_frame(n) for n in _REAL])
    h = _scan(df, steps=())
    for f in set(h['field']):
        for part in f.split(';'):
            assert part.strip() in sf.FIELD_READERS, f


def test_every_line_names_the_month_the_period_ENDED_and_the_csv_keeps_its_date(tmp_path):
    def rows(df):
        p = str(tmp_path / 'a.csv')
        s = sf.run(df, csv_path=p, sector_map=_SECTORS, verbose=False)
        return s, pd.read_csv(p, dtype=str).query("status == 'FINDING'")
    df = pd.concat([_frame(n) for n in _REAL], ignore_index=True)
    _, f = rows(df)                                      # no period ends: the quarter's last month
    q = {'01': '03', '04': '06', '07': '09', '10': '12'}
    assert (f['period_end'] == f['date'].map(lambda d: d[:5] + q[d[5:]])).all() and len(f) > 5
    df['periodEndDate'] = pd.to_datetime(df['date']) + pd.DateOffset(months=1)
    s, f = rows(df)                                      # stated period ends win
    for d, e, text in zip(f['date'], f['period_end'], f['plain']):
        assert pd.Period(e, 'M') == pd.Period(d, 'M') + 1
        assert 'in the period to ' + e in text and 'in ' + d not in text, text
    assert all('the period to ' in l or l.startswith('and ') for v in s['lines'].values() for l in v)


# ================================================================ outputs, switch, failure
def test_run_writes_one_csv_for_every_company_and_a_run_row(tmp_path):
    p = str(tmp_path / 'SuspiciousFigures_2026-12-15.csv')
    df = pd.concat([_frame(n) for n in _REAL])
    s = sf.run(df, csv_path=p, sector_map=_SECTORS, verbose=False)
    out = pd.read_csv(p)
    assert list(out.columns) == list(sf.CSV_COLUMNS)
    assert set(out.loc[out['status'] == 'FINDING', 'source']) == {'192080.KS', 'UHS', 'KCC.OL',
                                                                   'NEXN'}
    assert (out['status'] == 'RUN').sum() == 1
    assert s['n_companies'] == 5 and s['n_flagged'] == 4 and s['csv'] == p
    assert 'MSFT' not in s['lines']
    assert s['lines']['192080.KS'][0].startswith('gross profit equals revenue')


def test_the_no_sector_map_note_and_the_unknown_sector_note(tmp_path):
    p = str(tmp_path / 'a.csv')
    s = sf.run(_frame('192080.KS'), csv_path=p, sector_map={'x': 'Technology'}, verbose=False)
    run = pd.read_csv(p).query("status == 'RUN'")['note'].iat[0]
    assert '1 of 1 companies have no usable sector' in run and s['sector_note'] in run
    assert not pd.read_csv(p).query("status == 'FINDING'")['sector_known'].any()
    import carveOut
    orig = carveOut._load_sector_map
    try:
        carveOut._load_sector_map = lambda *a, **k: {}
        q = str(tmp_path / 'b.csv')
        s2 = sf.run(_frame('192080.KS'), csv_path=q, sector_map=None, verbose=False)
    finally:
        carveOut._load_sector_map = orig
    assert 'NO SECTOR MAP' in pd.read_csv(q).query("status == 'RUN'")['note'].iat[0]
    assert not s2['sector_map_available'] and 'NO SECTOR MAP' in s2['sector_note']


def test_the_deck_line_cap_and_where_the_rest_are():
    def many(df):
        for k in (1, 3, 5, 7):
            df.loc[k, 'grossProfit'] = df.loc[k, 'revenue']
        df.loc[2, 'freeCashFlow'] += 0.3 * df.loc[2, 'revenue']
    h = _msft(many)
    assert h['deck'].sum() == 5
    lines = sf.lines_by_source(h)['MSFT']
    assert len(lines) == sf.MAX_LINES_PER_NAME + 1
    assert lines[-1] == 'and 2 more in the SuspiciousFigures CSV'
    nocsv = sf.lines_by_source(h, csv_written=False)['MSFT']
    assert 'could not be written' in nocsv[-1]


def test_the_summary_lines_do_not_point_to_a_csv_that_was_not_written(tmp_path):
    def many(df):
        for k in (1, 3, 5, 7):
            df.loc[k, 'grossProfit'] = df.loc[k, 'revenue']
    bad = str(tmp_path / 'no' / 'such' / 'dir.csv')
    s = sf.run(_frame('MSFT', many), csv_path=bad, sector_map=_SECTORS, verbose=False)
    assert s['csv'] is None and 'could not be written' in s['lines']['MSFT'][-1]
    ok = sf.run(_frame('MSFT', many), csv_path=str(tmp_path / 'ok.csv'), sector_map=_SECTORS,
                verbose=False)
    assert ok['lines']['MSFT'][-1] == 'and 1 more in the SuspiciousFigures CSV'


def test_switch_off_checks_nothing_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, 'ENABLED', False)
    p = tmp_path / 'x.csv'
    assert sf.run(_frame('UHS'), csv_path=str(p), verbose=False) is None
    assert not p.exists()


def test_default_is_on():
    assert sf.ENABLED is True


def test_a_failure_is_loud_and_never_raises(tmp_path, capsys):
    p = str(tmp_path / 'f.csv')
    s = sf.run(pd.DataFrame({'date': ['2026-01-01']}), csv_path=p, verbose=False)
    assert 'failed' in s and 'KeyError' in s['failed']
    assert pd.read_csv(p)['status'].tolist() == ['DETECTOR_FAILED']
    assert 'SUSPICIOUS-FIGURES DETECTOR FAILED' in capsys.readouterr().out


def test_an_unwritable_csv_is_said_on_the_deck(tmp_path):
    s = sf.run(_frame('192080.KS'), csv_path=str(tmp_path / 'no' / 'such' / 'dir.csv'),
               sector_map=_SECTORS, verbose=False)
    assert s['csv'] is None
    import generate_presentation as gp
    html = gp.suspicious_figures_warning(s, '192080.KS')
    assert 'could not be written' in html and 'All findings are in' not in html


def test_one_log_line(tmp_path, capsys):
    sf.run(_frame('NEXN'), csv_path=str(tmp_path / 'c.csv'), sector_map=_SECTORS)
    out = [l for l in capsys.readouterr().out.splitlines() if l.startswith('SUSPICIOUS')]
    assert len(out) == 1 and 'report only, nothing changed' in out[0]


def test_unscored_and_demoted_findings_stay_off_the_deck():
    h = _scan(_frame('KCC.OL'))
    sga = h[h['rule'] == 'break_sellingGeneralAndAdministrativeExpenses']
    assert len(sga) and not sga['scored'].any() and not sga['deck'].any()
    lines = sf.lines_by_source(h)['KCC.OL']
    assert not any('SG&A' in l for l in lines)
    assert any(l.startswith('capital spending is reported positive') for l in lines)


# ================================================================ the deck
def test_deck_line_and_failure_banner():
    import generate_presentation as gp
    s = {'enabled': True, 'csv': 'x.csv',
         'lines': {'UHS': ['cost of revenue is 90% of revenue in the period to 2026-09']}}
    html = gp.suspicious_figures_warning(s, 'UHS')
    assert 'Check this figure: cost of revenue is 90% of revenue in the period to 2026-09' in html
    assert 'All findings are in' in html
    s['lines']['UHS'].append('and 2 more in the SuspiciousFigures CSV')
    html = gp.suspicious_figures_warning(s, 'UHS')
    assert '<div>and 2 more in the SuspiciousFigures CSV</div>' in html
    assert html.count('Check this figure: ') == 1
    assert gp.suspicious_figures_warning(s, 'MSFT') == ''
    assert gp.suspicious_figures_warning(None, 'UHS') == ''
    assert gp.suspicious_figures_banner(s) == ''
    assert 'DID NOT RUN' in gp.suspicious_figures_banner({'enabled': True, 'failed': 'x'})


# ================================================================ nothing changes
def test_postbo_only_stores_the_summary_and_changes_no_frame():
    src = open(os.path.join(_HERE, 'postBo.py'), encoding='utf-8').read()
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == 'postBoWrapper')
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)
             and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
             and n.value.func.attr == 'run'
             and getattr(n.value.func.value, 'id', '') == '_sfg']
    assert len(calls) == 1
    tgt = calls[0].targets
    assert len(tgt) == 1 and isinstance(tgt[0], ast.Name) and tgt[0].id == '_suspicious_summary'
    uses = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == '_suspicious_summary'
            and isinstance(n.ctx, ast.Load)]
    stores = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Subscript) and getattr(t.value, 'id', '') == 'resdic'
                      for t in n.targets)
              and getattr(n.value, 'id', '') == '_suspicious_summary']
    assert len(stores) == 1
    assert len(uses) == 3       # the failure message, the `is not None` test, the store
    #  the vendor's panel, from before `vendor_repairs` corrected it
    i_run = src.index('_sfg.run(_vendor_cdx)')
    assert src.index('general_scores.head(100)') < i_run < src.index('_ffl.run_general(')


def test_the_glob_is_in_both_evidence_lists():
    import conftest
    assert 'SuspiciousFigures_*.csv' in conftest._EVIDENCE_GLOBS
    assert "'SuspiciousFigures_*.csv'" in open(os.path.join(_HERE, 'Sbocker.py'),
                                               encoding='utf-8').read()
