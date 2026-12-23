"""THE COMPANY'S OWN FILING (CEO, 2026-12-23): US companies' yearly figures against the SEC.  FLAGS
ONLY.  No figure, score, rank or list moves; a run without the SEC data is exactly as before.

The yearly check of `vendor_repairs` trusts the vendor's yearly figure.  Where that is wrong as well,
only the filing shows it.  The SEC gives, free, one figure per company for one concept and year in
one answer (a "frame"), and one company's whole history of one concept, with every filed version.

THE RULE (`compare`).  A concept often means something else than the vendor's figure, so it is used
only where it is shown to be the same.  A year is flagged where
  * the SEC figure for the same period end (10 days, a year of 350-380 days) is over 5% away from the
    four quarters after the repairs, and from the vendor's yearly figure where the run has one;
  * no other concept of that figure agrees with the vendor for that year;
  * the SAME concept agrees within 1% in at least 2 other years (not zeros), one of them earlier, and
    in more years than it does not: the definition is the same.  Those years end on the same day of the year;
  * the filing does not say zero (such a payment is mostly under another concept), and it is not only
    the sign, or the scale (30x), or for share counts a stock split;
  * the concept was filed for that year at the time, all versions filed since agree, and none is the
    vendor's figure: otherwise the company restated the year.  Asked only where the gap matters (`big`).
Only the last 5 years, the longest history a score reads.  The page shows a flag where the gap is over
5% of the company's size (share count: 25% off), as in the yearly check; the others are CSV only.

FETCH.  After the quarterly panel and the yearly statements are saved; `<panel>_sec.json` beside the
panel holds the answers and the calls without one.  A replay reads that file and makes no call;
`-yearly_resume` asks for what is missing.  Any failure is loud, and the run goes on.  Nothing about us is sent: the User-Agent is a generic word.
"""
import json
import os
import threading
import time

import numpy as np
import pandas as pd

import suspicious_figures as sf
import vendor_repairs as vr

URL = 'https://data.sec.gov/api/xbrl/'
AGENT = 'data-check/1.0'
PAUSE = 0.15                        # seconds between calls; the SEC allows 10 calls a second
FAILS, SECONDS = 5, 900             # failures in a row, or seconds for all calls, that stop the fetch
CALL_SECONDS = 60                   # one call, to its last byte
SHARES = vr.SH                      # the share count the scores read; compared as the year's mean
#  vendor figure -> its concepts.  Only figures a score or filter reads (`vendor_repairs.SCORED`).
CONCEPTS = {
    vr.REV: ('RevenueFromContractWithCustomerExcludingAssessedTax', 'Revenues',
             'RevenueFromContractWithCustomerIncludingAssessedTax'),
    vr.GP: ('GrossProfit',),
    vr.OPI: ('OperatingIncomeLoss',),
    vr.EBT: ('IncomeLossFromContinuingOperationsBeforeIncomeTaxes' + x for x in (
        'ExtraordinaryItemsNoncontrollingInterest', 'MinorityInterestAndIncomeLossFromEquityMethodInvestments')),
    vr.NI: ('NetIncomeLoss', 'ProfitLoss', 'NetIncomeLossAvailableToCommonStockholdersBasic'),
    vr.INT: ('InterestExpense', 'InterestExpenseNonoperating', 'InterestExpenseDebt'),
    vr.DA: ('DepreciationDepletionAndAmortization', 'DepreciationAndAmortization',
            'DepreciationAmortizationAndAccretionNet'),
    vr.CFO: ('NetCashProvidedByUsedInOperatingActivities',),
    vr.CAPEX: ('PaymentsToAcquirePropertyPlantAndEquipment', 'PaymentsToAcquireProductiveAssets'),
    vr.DIV: ('PaymentsOfDividends', 'PaymentsOfDividendsCommonStock'),
    vr.BUY: ('PaymentsForRepurchaseOfCommonStock',),
    vr.ISSUED: ('ProceedsFromIssuanceOfCommonStock',),
    SHARES: ('WeightedAverageNumberOfSharesOutstandingBasic',)}
CONCEPTS = {f: tuple(x) for f, x in CONCEPTS.items()}
AGREES, OFF = 0.01, 0.05            # the same figure / clearly another one
AGREES_SHARES, OFF_SHARES = 0.02, 0.25      # a mean of quarters is not quite the year's own mean
OTHER_YEARS = 2                     # years in which the concept must agree (follows from 'more than it differs')
YEAR_DAYS = (350, 380)
MORE_YEARS = 3                      # fetched beside the last 5, to show that the concept is the same
IN_TIME = 200                       # days after the year end by which the first version was filed


def path_of(panel_path):
    return os.path.splitext(str(panel_path))[0] + '_sec.json' if panel_path else None


def companies(cdx, profile_map):
    """{ticker: CIK}.  Not depositary receipts, and not a CIK the vendor zeroed.  A CIK shared by share
    classes stays: the other years show whether the figures are the same company's."""
    out = {}
    for t in cdx['source'].unique():
        p = profile_map.get(t) or {}
        cik = str(p.get('cik') or '').strip()
        if cik.isdigit() and int(cik) and not p.get('isAdr'):
            out[t] = int(cik)
    return out


def _years(cdx, ciks, yearly):
    """Long table: company, figure, year end, the vendor's four quarters and its yearly figure."""
    d = cdx[cdx['source'].isin(ciks)].assign(end=lambda x: pd.to_datetime(x['periodEndDate'], errors='coerce'))
    d = d.dropna(subset=['end']).sort_values(['source', 'end'], kind='stable').reset_index(drop=True)
    g = d.groupby('source')
    ok = (d['end'] - g['end'].shift(3)).dt.days.between(255, 295)
    for k in range(4):
        ok &= g['reportedCurrency'].shift(k) == 'USD'
    age = g.cumcount(ascending=False)
    out = []
    for f in CONCEPTS:
        x = pd.to_numeric(d[f], errors='coerce')
        total = sum(x.groupby(d['source']).shift(k) for k in range(4)) * vr.SIGNS.get(f, 1)
        out.append(pd.DataFrame({'source': d['source'], 'field': f, 'end': d['end'], 'age': age,
                                 'ours': total / 4 if f == SHARES else total})[ok])
    out = pd.concat(out).dropna(subset=['ours'])
    out['ours'] += 0.0                  # no '-0'
    out['cik'], out['yearly'] = out['source'].map(ciks), np.nan
    if yearly is not None and len(yearly):
        y = yearly[yearly['source'].isin(ciks) & (yearly['reportedCurrency'] == 'USD')]
        y = y.melt(['source', 'date'], [f for f in CONCEPTS if f in y.columns], 'field', 'y')
        y['y'] = pd.to_numeric(y['y'], errors='coerce') * y['field'].map(vr.SIGNS).fillna(1)
        y['m'] = pd.to_datetime(y['date'], errors='coerce').dt.to_period('M')
        y = y.drop_duplicates(['source', 'field', 'm']).set_index(['source', 'field', 'm'])['y']
        out['yearly'] = y.reindex(pd.MultiIndex.from_arrays(
            [out['source'], out['field'], out['end'].dt.to_period('M')])).to_numpy()
    return out


def _size(cdx):
    """A year of each company's size, as the yearly check has it (`vendor_repairs._size`)."""
    x = cdx.assign(end=pd.to_datetime(cdx['periodEndDate'], errors='coerce')).sort_values(
        'end', ascending=False, kind='stable').groupby('source').head(sf.WINDOW_ROWS)
    usual = lambda f: pd.to_numeric(x[f], errors='coerce').abs().replace(0, np.nan).groupby(x['source']).median()
    return 4 * pd.concat([usual(vr.REV), sf.ASSET_SCALE * usual(vr.TA)], axis=1).max(axis=1)


def _off(ours, sec):
    return (ours - sec).abs() / sec.abs().where(sec != 0, ours.abs().where(ours != 0, 1))


def compare(cdx, sec, yearly=None):
    """(years compared per figure, the flagged years); `cdx` is the panel after the repairs.
    Column `big`: it matters.  `versions`: what the company filed for the year, if asked."""
    frames = pd.DataFrame(sec['frames'], columns=['concept', 'cik', 'start', 'end', 'sec'])
    #  An answer is missing for one concept of a figure: another concept might explain a gap, so no flag.
    #  (The history of one company, 'cik/concept', is no frame.)
    missing = {x.split('/')[0] for x in sec.get('missing', ())}
    unsure = [c for x in CONCEPTS.values() if missing & set(x) for c in x]
    frames = frames[~frames['concept'].isin(unsure)]
    frames['sec_end'] = pd.to_datetime(frames.pop('end'))
    frames = frames[(frames['sec_end'] - pd.to_datetime(frames.pop('start'))).dt.days.between(*YEAR_DAYS)]
    field = {c: f for f, x in CONCEPTS.items() for c in x}
    x = _years(cdx, sec['companies'], yearly).merge(
        frames.assign(field=frames['concept'].map(field)), on=['cik', 'field'])
    x = x[(x['end'] - x['sec_end']).abs().dt.days <= vr.SAME_END]
    x = x.drop_duplicates(['source', 'concept', 'sec_end']).reset_index(drop=True)
    shares = x['field'] == SHARES
    x['off'] = np.fmin(_off(x['ours'], x['sec']), _off(x['yearly'], x['sec']))
    x['agrees'] = x['off'] <= np.where(shares, AGREES_SHARES, AGREES)
    shown = x['agrees'] & (x['sec'] != 0)       # two zeros do not show what a concept means
    line = [x['source'], x['concept']]
    x['same'] = shown.groupby(line).transform('sum')
    differs = (~x['agrees']).groupby(line).transform('sum')
    first = x['end'].where(shown).groupby(line).transform('min')
    ratio = (x['ours'] / x['sec'].where(x['sec'] != 0)).abs()
    big_ratio = np.maximum(ratio, 1 / ratio.where(ratio != 0))
    odd = (x['ours'] + x['sec']).abs() <= AGREES * x['sec'].abs()       # the sign only, or two zeros
    odd |= x['sec'] == 0
    odd |= big_ratio > vr.SCALE
    odd |= shares & (big_ratio > 1.4) & ((big_ratio * 2 - (big_ratio * 2).round()).abs() < .06 * big_ratio)
    x['settled'] = x.groupby(['source', 'field', 'sec_end'])['agrees'].transform('any')
    day = x['sec_end'].dt.dayofyear
    usual = day.where(shown).groupby(line).transform('median')
    odd |= ((day - usual).abs() + 182) % 365 - 182 > vr.SAME_END
    flags = x[~x['settled'] & ~odd & (x['off'] > np.where(shares, OFF_SHARES, OFF)) & (x['same'] >= OTHER_YEARS)
              & (x['same'] > differs) & (first < x['end'])
              & (x['age'] < 4 * vr.YEARS)]
    flags = flags.sort_values('same', ascending=False, kind='stable')
    flags = flags.drop_duplicates(['source', 'field', 'sec_end']).copy()
    gap = (flags['ours'] - flags['sec']).abs()
    flags['big'] = (flags['field'] == SHARES) | (gap > sf.MATERIAL_SHARE * flags['source'].map(_size(cdx)))
    flags['versions'] = [_versions(sec, r) for r in flags.itertuples()]
    restated = [v is not None and (not v or max(v) - min(v) > AGREES * max(map(abs, v)) or any(
        abs(o - s) <= AGREES * abs(s) for s in v for o in (r.ours, r.yearly)))
        for v, r in zip(flags['versions'], flags.itertuples())]
    counts = x.drop_duplicates(['source', 'field', 'sec_end']).groupby('field').size().to_dict()
    return counts, flags[~np.array(restated, dtype=bool)].sort_values(['source', 'field', 'sec_end'])


def _versions(sec, r):
    """Every figure the company filed for the flagged year ([] if none in time), or None: not asked for."""
    rows = sec['histories'].get('%d/%s' % (r.cik, r.concept))
    if rows is None:
        return None
    got = [(filed, v) for start, end, v, filed in rows if end == str(r.sec_end)[:10]
           and vr._between((pd.Timestamp(end) - pd.Timestamp(start)).days, *YEAR_DAYS)]
    in_time = got and (pd.Timestamp(min(got)[0]) - r.sec_end).days <= IN_TIME
    return [v for _, v in got] if in_time else []


def records(cdx, sec, yearly=None):
    """(FLAG records for `vendor_repairs`, the log line)."""
    counts, flags = compare(cdx, sec, yearly)
    big = flags['big'] & flags['versions'].notna()
    index = {k: i for i, k in enumerate(zip(cdx['source'], cdx['periodEndDate'].astype(str).str[:10]))}
    out = []
    for r, matters in zip(flags.itertuples(), big):
        i = index[(r.source, str(r.end)[:10])]
        out.append({
            'status': vr.FLAG, 'source': r.source, 'period_end': str(r.end)[:7], 'date': str(cdx['date'].iloc[i])[:10],
            'row': int(r.age), 'rule': vr.FILING if matters else vr.FILING_SMALL, 'field': r.field,
            'vendor_value': r.ours, 'value_used': np.nan, 'kind': '', 'also_moved': '',
            'proof': ('%s, year to %s: ' + vr.FILED + ' %s, our source says %s (%s; they agree in %d other years)%s') % (vr.WORDS[r.field], str(r.sec_end)[:10], vr._amt(r.sec), vr._amt(r.ours),
                                         'mean of its quarters' if r.field == SHARES else 'sum of its quarters', r.same,
                                         '' if r.versions is not None else '. Not checked: whether the company restated it')})
    note = ('SEC CHECK: %d yearly figures of %d US companies compared with their filings; %d flags that matter at '
            '%d companies, %d more in the CSV only. No figure was changed.%s' % (
                sum(counts.values()), len(sec['companies']), big.sum(), flags.loc[big, 'source'].nunique(), (~big).sum(),
                ' INCOMPLETE: %d calls have no answer.' % len(sec['missing']) if sec.get('missing') else ''))
    return pd.DataFrame(out, columns=vr.COLUMNS), note


def _within(seconds, work):
    """work(), given up after `seconds` whatever it hangs on: a time-out of `requests` covers one wait
    for data, not a server that sends a byte now and then."""
    out = []

    def run():
        try:
            out.append((work(), None))
        except Exception as e:
            out.append((None, e))
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(max(0, seconds))
    if not out:
        raise TimeoutError('no complete answer in %.0f seconds' % seconds)
    if out[0][1] is not None:
        raise out[0][1]
    return out[0][0]


def fetch(cdx, profile_map, yearly=None, get=None, sec=None):
    """The SEC answers for the companies of `cdx` (the vendor's panel).  `sec`: earlier answers; what they
    hold is not asked again.  sec['missing'] names every call without an answer, sec['stopped'] why the
    fetch was cut short (after that nothing more is asked).  `SECONDS` is the limit for all calls."""
    if get is None:
        import requests
        session = requests.Session()
        session.headers['User-Agent'] = AGENT

        def get(url):
            return session.get(url, timeout=30)
    start, calls, in_a_row = time.monotonic(), 0, 0
    ciks = companies(cdx, profile_map)
    if not ciks:
        raise RuntimeError('no company has a CIK in the saved profiles')
    wanted = set(ciks.values())
    sec = {'frames': [], 'histories': {}, 'answered': [], **(sec or {}), 'companies': ciks, 'missing': [], 'stopped': ''}

    def ask(name, what, read):
        """read(answer), or None.  An answer that cannot be read is a failed call."""
        nonlocal calls, in_a_row
        for _ in range(2):
            left = SECONDS - (time.monotonic() - start)
            if not sec['stopped'] and (in_a_row >= FAILS or left <= PAUSE):
                sec['stopped'] = '%d calls failed in a row' % FAILS if in_a_row >= FAILS else 'the time limit'
            if sec['stopped']:
                break
            time.sleep(PAUSE)
            calls += 1

            def work():
                r = get(URL + what)
                if r.status_code == 404:                # nobody uses the concept that year
                    return []
                if r.status_code != 200:
                    raise OSError('status %s' % r.status_code)
                return read(r.json())
            try:
                got = _within(min(CALL_SECONDS, left), work)
                in_a_row = 0
                return got
            except Exception:
                in_a_row += 1
        sec['missing'].append(name)
        return None
    ends = pd.to_datetime(cdx.loc[cdx['source'].isin(ciks), 'periodEndDate'], errors='coerce')
    for field, concepts in CONCEPTS.items():
        for concept in concepts:
            for year in range(ends.max().year - vr.YEARS - MORE_YEARS + 1, ends.max().year + 1):
                name = '%s/%d' % (concept, year)
                if name in sec['answered']:
                    continue
                got = ask(name, 'frames/us-gaap/%s/%s/CY%d.json' % (concept, 'shares' if field == SHARES else 'USD', year),
                          lambda a: [[concept, x['cik'], x['start'], x['end'], x['val']]
                                     for x in a['data'] if x['cik'] in wanted])
                if got is not None:
                    sec['frames'] += got
                    sec['answered'].append(name)
    if sec['frames']:
        flags = compare(vr.repair_panel(cdx, profile_map=profile_map, yearly=yearly)[0], sec, yearly)[1]
        for cik, concept in flags.loc[flags['big'], ['cik', 'concept']].drop_duplicates().itertuples(index=False):
            name = '%d/%s' % (cik, concept)
            if name not in sec['histories']:
                got = ask(name, 'companyconcept/CIK%010d/us-gaap/%s.json' % (cik, concept),
                          lambda a: [[x['start'], x['end'], x['val'], x['filed']]
                                     for unit in a['units'].values() for x in unit if 'start' in x])
                if got is not None:
                    sec['histories'][name] = got
    sec['calls'], sec['seconds'] = calls, round(time.monotonic() - start)
    return sec


def _read(path):
    """The saved answers, or None with a loud line where the file is damaged."""
    try:
        with open(path, encoding='utf-8') as f:
            sec = json.load(f)
        kinds = {'frames': list, 'answered': list, 'missing': list, 'histories': dict, 'companies': dict}
        if all(isinstance(sec[k], t) for k, t in kinds.items()) and sec['frames']:
            return sec
    except (OSError, ValueError, KeyError, TypeError):
        pass
    print('!!! SEC CHECK: the answers file is damaged and not used: %s' % path, flush=True)
    return None


def add(dmdic, panel_path, ask=True, fresh=False):
    """Put the SEC answers into the run's dictionary: from the file beside the panel, and (`ask`) from the
    SEC what that file does not hold.  `fresh`: a new panel, so a file of an earlier one with this name is
    dropped.  NEVER RAISES, except for Ctrl-C."""
    path = path_of(panel_path)
    try:
        if path and fresh and os.path.exists(path):
            os.remove(path)
        there = bool(path and os.path.exists(path))
        sec = _read(path) if there else None
        if ask and (sec is None or sec['missing']):
            print('SEC CHECK: asking data.sec.gov for the yearly figures of US companies (some minutes, %d at most).'
                  % (SECONDS / 60), flush=True)
            sec = fetch(dmdic['cdx_df'], vr._profile_map(dmdic), dmdic.get(vr.YEARLY_KEY), sec=sec)
            print('SEC CHECK: %d companies, %d calls, %d seconds.' % (
                len(sec['companies']), sec['calls'], sec['seconds']), flush=True)
            if not sec['frames']:
                raise RuntimeError(sec['stopped'] or 'no answer holds a figure')
            if path:
                with open(path + '.tmp', 'w', encoding='utf-8', newline='\n') as f:
                    json.dump(sec, f)
                os.replace(path + '.tmp', path)
        elif sec:
            print('SEC CHECK: saved answers read, no call made.', flush=True)
        elif there:
            raise RuntimeError('-yearly_resume asks the SEC again')
        if sec:
            dmdic[vr.SEC_KEY] = sec
            if sec['missing']:
                print('!!! THE SEC CHECK IS INCOMPLETE: %d calls have no answer%s. -yearly_resume asks for those only.' % (
                    len(sec['missing']), ' (stopped: %s)' % sec['stopped'] if sec['stopped'] else ''), flush=True)
    except Exception as e:
        print('%s\n!!! THE SEC CHECK IS MISSING (%s: %s). Nothing else is affected; the run goes on.\n%s'
              % ('!' * 78, type(e).__name__, str(e)[:200], '!' * 78), flush=True)
