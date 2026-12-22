"""THE FLAG FILTER -- drop red-flagged names from the GENERAL Stage-1 top-100 (CEO, 2026-12-21).

WHAT IT DOES.  After the Stage-1 head(100) cut and before Stage-2 scores the pool, every name in
the general top-100 is checked for two red flags.  A name carrying EITHER is dropped:

  thin history        -- fewer than `stage1_veto.WINDOW_ROWS` (8) rows in the Stage-1 panel: the
                         veto's own short-panel condition.  The loader sets aside the oldest year
                         of statements before Stage-1, so in calendar terms this is FEWER THAN 3
                         YEARS OF QUARTERLY REPORTS, or FEWER THAN 5 YEARS OF HALF-YEARLY REPORTS.
                         Measured (red-flags README section 7): it holds within quarterly filers
                         and within half-yearly filers, and no calendar-years rule beats it.
  low interest cover  -- the MEDIAN of the last year's single-period covers (operating income /
                         interest expense, one per period over the newest rows-per-year rows)
                         below `INTEREST_COVER_MIN` (2.7).  With THREE OR MORE computable
                         periods a median survives one absurd quarter in either direction
                         (NEXN's 308M interest row; NAVER's 301bn spike) without a new threshold.
                         With TWO it is their MEAN, and with one it is that period: every
                         half-yearly filer, and a quarterly filer with only 2 of 4 computable,
                         has NO such protection (re-review R2) -- one bad period can decide.  `interest_coverage` below is THE definition;
                         the deck's
                         `compute_interest_coverage` calls it, so the number that drops a name
                         and the number its page prints are one number.

NO REFILL.  The pool Stage-2 scores is the SURVIVORS (fewer than 100); Stage-2 normalises over
them.  The backtest that chose this rule (light-cut arm L1i, 2026-12-21) was run that way.

NOT ASSESSED IS NOT FIRED.  A period's cover is computable only when both figures are present and
its interest expense is > 0 (the pipeline's `interest_expense_positive` ruling: zero or negative
interest expense is a sign artefact or net interest income, never an adverse reading).  The name is
assessed only when at least half of the last year's periods are computable, and at least 2 of them
for a quarterly filer (2 of 4; 1 of 2 for a half-yearly filer); otherwise it is not assessed and
cannot be dropped.  A loss-making period gives a NEGATIVE cover and counts as such.
Financials (bank / insurer / REIT, by the SAME sector map the category split uses) are never
fired on cover; if no sector map is available, the cover rule drops NOBODY and every output says
so.

WARNING ONLY -- THE DATA GAP.  Rows in the veto window where the interest-coverage flag could not
be computed (interest expense missing, zero or negative) while the SAME row reports positive total
debt -- the veto's own `CHECK_REFUSED_ROWS` count for `uInterestCoverage` -- are shown per name in
the CSV and the deck.  They never drop a name.

FAILURE IS LOUD.  If the filter cannot run (a panel without the veto's column, a missing
statement column, an error inside the veto's evaluator), `run_general` returns the UNFILTERED pool
with a `failed` report, writes a FILTER_FAILED row to the CSV, and the deck says the filter did not
run.  It never reports a filter that did not run as one that "dropped nobody".

SCOPE.  The general list only.  The cohorts (REIT, Mining, Financial, EnergyShipping) are not
touched.  `ENABLED = False` leaves the pool untouched: nothing is computed, no CSV is written,
nothing is added to the result.
"""
import os

import numpy as np
import pandas as pd

#  THE SWITCH.  One constant, read at call time (not at import) so a test or a replay can flip it.
ENABLED = True

#  THE COVER THRESHOLD (median of the last year's periods).  The thin-history threshold is NOT restated here: it IS
#  `stage1_veto.WINDOW_ROWS`, read by `min_rows()`.
INTEREST_COVER_MIN = 2.7

REASON_THIN = 'thin_history'
REASON_LOW_COVER = 'low_interest_cover'

#  The veto flag whose refused rows are the data-gap warning.
GAP_FLAG = 'uInterestCoverage'
COVER_COLUMNS = ('operatingIncome', 'interestExpense')

DROP_CSV = 'FlagFilterDrops_%s.csv'
CSV_COLUMNS = ('status', 'pool', 'source', 'stage1_rank', 'reasons', 'reasons_plain',
               'stage1_rows', 'reports_available', 'reporting_frequency', 'years_of_history',
               'interest_cover_median', 'period_covers', 'periods_computable', 'financial',
               'data_gap_rows', 'warning', 'note')

#  The deck's and the CSV's short name for the cover basis -- ONE string, used everywhere.
COVER_BASIS = 'last-year median'
MIN_COMPUTABLE_QUARTERLY = 2

_FREQ_WORD = {'quarterly': 'quarterly', 'semiannual': 'half-yearly'}


class FlagFilterError(RuntimeError):
    """The filter could not run.  Callers take the loud FILTER FAILED path."""


def min_rows():
    """The thin-history threshold: the veto's own window length (Stage-1 rows)."""
    import stage1_veto as sv
    return int(sv.WINDOW_ROWS)


def years_needed(rpy):
    """The thin-history threshold in calendar years for a filer with `rpy` rows a year: the
    veto's 8 Stage-1 rows plus the one year the loader sets aside (3 quarterly, 5 half-yearly)."""
    rpy = int(rpy)
    return (min_rows() + rpy) / float(rpy)


# --------------------------------------------------------------------------- #
#  THE INTEREST-COVER DEFINITION (shared with the deck)                       #
# --------------------------------------------------------------------------- #
def period_covers(df, rpy):
    """The single-period covers over the newest `rpy` rows of a NEWEST-FIRST frame, newest first:
    operating income / interest expense, NaN where either figure is missing or the interest
    expense is <= 0 (not computable -- never an adverse reading).  A short frame yields fewer
    than `rpy` entries."""
    if df is None or not len(df) or any(c not in df.columns for c in COVER_COLUMNS):
        return []
    sub = df[list(COVER_COLUMNS)].apply(pd.to_numeric, errors='coerce').head(int(rpy))
    out = []
    for oi, ie in zip(sub['operatingIncome'], sub['interestExpense']):
        out.append(oi / ie if (np.isfinite(oi) and np.isfinite(ie) and ie > 0) else np.nan)
    return out


def min_computable(rpy):
    """Periods that must be computable for the name to be assessed: at least half of a year's
    periods, and at least 2 for a quarterly filer (2 of 4; 1 of 2 half-yearly)."""
    rpy = int(rpy)
    need = int(np.ceil(rpy / 2.0))
    return max(need, MIN_COMPUTABLE_QUARTERLY) if rpy >= 4 else need


def interest_coverage(df, rpy):
    """INTEREST COVER, LAST-YEAR MEDIAN: the median of the single-period covers over the newest
    `rpy` rows of a NEWEST-FIRST frame (`period_covers`).  THE ONE DEFINITION -- the deck's
    `compute_interest_coverage` delegates here.

    NaN (not assessed) when fewer than `min_computable(rpy)` periods are computable.  A
    loss-making period's negative cover counts in the median."""
    covers = [c for c in period_covers(df, rpy) if np.isfinite(c)]
    if len(covers) < min_computable(rpy):
        return np.nan
    return float(np.median(covers))


def _newest_first(g):
    if 'date' in g.columns:
        g = g.copy()
        g['date'] = pd.to_datetime(g['date'], errors='coerce')
        g = g.sort_values('date', ascending=False)
    return g


def _sector_map(sector_map):
    """(map, available).  The DEFAULT is `carveOut._load_sector_map()` -- the map the category
    split itself uses, resolved the same way -- so the filter and the carve cannot classify
    against two different files.  Never raises; an empty or unreadable map is `available=False`,
    and then the cover rule drops nobody."""
    if sector_map is None:
        try:
            import carveOut as _co
            sector_map = _co._load_sector_map()
        except Exception:
            sector_map = {}
    sector_map = dict(sector_map or {})
    return sector_map, bool(sector_map)


def _is_financial(sector):
    import forensicFlags as ff
    return bool(ff._classify_financial(sector)[0])


# --------------------------------------------------------------------------- #
#  EVALUATION                                                                 #
# --------------------------------------------------------------------------- #
def evaluate(sources, bm_df, cdx_df, sector_map=None):
    """One row per source, in the order given (= Stage-1 rank order): the measured values and
    which reasons fired.  Drops nothing.  RAISES `FlagFilterError` when it cannot measure."""
    import stage1_veto as sv
    import reporting_period as rp
    sources = list(sources)
    want = set(sources)
    n_min = min_rows()

    #  CAN WE MEASURE AT ALL?  Said in plain words, because the caller prints it as the reason
    #  the filter did not run.
    if bm_df is None or 'source' not in getattr(bm_df, 'columns', []):
        raise FlagFilterError('the Stage-1 panel has no source column')
    if GAP_FLAG not in bm_df.columns:
        raise FlagFilterError(
            'the Stage-1 panel has no %r column -- it was built before that metric existed, so '
            'the veto window cannot be read; re-fetch the panel or run with the filter off'
            % GAP_FLAG)
    if cdx_df is None or 'source' not in getattr(cdx_df, 'columns', []):
        raise FlagFilterError('no statements panel (cdx_df) was passed')
    _miss = [c for c in COVER_COLUMNS if c not in cdx_df.columns]
    if _miss:
        raise FlagFilterError('the statements panel has no %s column, so interest cover cannot '
                              'be measured for anyone' % ' / '.join(_miss))

    bm_sub = bm_df[bm_df['source'].isin(want)]
    cdx_sub = cdx_df[cdx_df['source'].isin(want)]

    #  THIN HISTORY: the true Stage-1 row count per source (NOT capped at the window).  It is the
    #  veto's short-panel condition (`len(head(WINDOW_ROWS)) < WINDOW_ROWS`) read directly.
    n_stage1 = bm_sub.groupby('source').size().to_dict()

    #  THE DATA GAP: the veto's own refused-row count for the coverage flag.  NOT caught -- an
    #  error in the veto's evaluator is a filter failure, taken loudly by the caller.
    try:
        _f, _a, gaps = sv._evaluate(bm_sub, {GAP_FLAG: sv.FLAGS[GAP_FLAG]}, cdx_df=cdx_sub)
        gap_measured = GAP_FLAG not in (gaps.pop(sv._UNCORROBORATED_KEY, None) or [])
        _refused = sv.CHECK_REFUSED_ROWS
    except Exception as e:
        raise FlagFilterError('the Stage-1 veto evaluator failed (%s: %s)'
                              % (type(e).__name__, e)) from e

    by_src = {s: _newest_first(g) for s, g in cdx_sub.groupby('source', sort=False)}
    freq_map = rp.frequency_by_source(cdx_sub) if len(cdx_sub) else {}
    smap, map_available = _sector_map(sector_map)

    out = []
    for rank, s in enumerate(sources, 1):
        rows = n_stage1.get(s)
        cdx_s = by_src.get(s)
        rpy = int(rp.rows_per_year(freq_map, s))
        f = freq_map.get(s, rp.UNKNOWN)
        freq = _FREQ_WORD.get(f, 'unknown (treated as quarterly)')
        n_rep = int(len(cdx_s)) if cdx_s is not None else 0
        pcov = period_covers(cdx_s, rpy)
        cover = interest_coverage(cdx_s, rpy)
        fin = bool(map_available and s in smap and _is_financial(smap[s]))
        thin = bool(rows is not None and rows < n_min)
        low = bool(map_available and (not fin) and np.isfinite(cover)
                   and cover < INTEREST_COVER_MIN)
        gap_rows = (int(round(sum(p for c, _r, p in gaps.get(s, ()) if c == _refused)))
                    if gap_measured and rows is not None else np.nan)
        reasons = [r for r, on in ((REASON_THIN, thin), (REASON_LOW_COVER, low)) if on]
        out.append({'source': s, 'stage1_rank': rank,
                    'stage1_rows': (int(rows) if rows is not None else np.nan),
                    'reports_available': n_rep, 'rows_per_year': rpy,
                    'reporting_frequency': freq,
                    'years_of_history': (n_rep / float(rpy)) if n_rep else 0.0,
                    'interest_cover': cover,
                    'period_covers': pcov,
                    'periods_computable': int(sum(1 for c in pcov if np.isfinite(c))),
                    'financial': fin, 'thin': thin, 'low_cover': low,
                    'data_gap_rows': gap_rows, 'drop': bool(reasons), 'reasons': reasons})
    meta = {'gap_measured': bool(gap_measured), 'cover_rule_applied': bool(map_available),
            'n_not_in_stage1_panel': int(sum(1 for s in sources if s not in n_stage1))}
    cols = ['source', 'stage1_rank', 'stage1_rows', 'reports_available', 'rows_per_year',
            'reporting_frequency', 'years_of_history', 'interest_cover', 'period_covers',
            'periods_computable', 'financial', 'thin', 'low_cover', 'data_gap_rows', 'drop',
            'reasons']
    return pd.DataFrame(out, columns=cols), meta


def reasons_plain(row):
    """The reasons in plain words, for the CSV and the deck -- with the name's real numbers."""
    words = []
    if REASON_THIN in row['reasons']:
        #  An unknown filing frequency is read as quarterly; say that once, in plain words
        #  (re-review R3: the frequency label was spliced into the sentence twice, garbled).
        freq = str(row['reporting_frequency'])
        if freq.startswith('unknown'):
            have, need = 'reports of unknown frequency (treated as quarterly)', 'quarterly reports'
        else:
            have, need = '%s reports' % freq, '%s reports' % freq
        words.append(
            'thin history: %d %s, %.1f years (the filter needs %g years of %s)'
            % (int(row['reports_available']), have,
               row['years_of_history'], years_needed(row['rows_per_year']), need))
    if REASON_LOW_COVER in row['reasons']:
        unit = 'quarters' if int(row['rows_per_year']) >= 4 else 'periods'
        words.append('operating income covers interest a median %.1fx over the last year\'s %s '
                     '(%s), below %.1fx'
                     % (row['interest_cover'], unit, _fmt_covers(row['period_covers']),
                        INTEREST_COVER_MIN))
    return '; '.join(words)


def _fmt_covers(covers):
    """'6.4x, 1.7x, n/a, 1.1x' -- newest first; n/a = not computable."""
    return ', '.join(('%.1fx' % c) if np.isfinite(c) else 'n/a' for c in covers)


def warning_plain(row):
    """The data-gap warning in plain words, '' when there is none."""
    n = row['data_gap_rows']
    if not (n == n) or n <= 0:
        return ''
    m = row['stage1_rows']
    window = int(min(m, min_rows())) if m == m else min_rows()
    return ('interest expense missing, zero or negative while the company carries debt, in %d '
            'of the %d most recent reporting periods checked' % (int(n), window))


def apply(top_df, bm_df, cdx_df, pool_label='general', sector_map=None, verbose=True):
    """(kept, report).  `top_df` is the Stage-1 top-N in rank order (needs `source`); `kept` is
    the same frame with the flagged rows removed, order and index unchanged -- NO REFILL.
    Callers check `ENABLED` first; this function always filters.  RAISES `FlagFilterError`."""
    table, meta = evaluate(list(top_df['source']), bm_df, cdx_df, sector_map=sector_map)
    table['reasons_plain'] = [reasons_plain(r) for _i, r in table.iterrows()]
    table['warning'] = [warning_plain(r) for _i, r in table.iterrows()]
    drop = set(table.loc[table['drop'], 'source'])
    kept = top_df[~top_df['source'].isin(drop)]
    n_thin = int((table['thin'] & ~table['low_cover']).sum())
    n_cover = int((table['low_cover'] & ~table['thin']).sum())
    n_both = int((table['thin'] & table['low_cover']).sum())
    report = {
        'enabled': True, 'pool': pool_label,
        'min_rows': min_rows(), 'interest_cover_min': INTEREST_COVER_MIN,
        'n_in': len(top_df), 'n_dropped': len(drop), 'n_out': len(kept),
        'by_reason': {'thin_history_only': n_thin, 'low_interest_cover_only': n_cover,
                      'both': n_both},
        'dropped': [r['source'] for _i, r in table.iterrows() if r['drop']],
        'warnings': {r['source']: r['warning'] for _i, r in table.iterrows() if r['warning']},
        'table': table,
        **meta,
    }
    report['status_notes'] = status_notes(report)
    if verbose:
        print('FLAG FILTER [%s]: %d -> %d names; dropped %d (thin history -- under 3 years of '
              'quarterly or 5 years of half-yearly reports -- only %d; interest cover (%s) '
              '< %.1f only %d; both %d); data-gap warnings on %d name(s). No refill.%s'
              % (pool_label, report['n_in'], report['n_out'], report['n_dropped'], n_thin,
                 COVER_BASIS, INTEREST_COVER_MIN, n_cover, n_both, len(report['warnings']),
                 ''.join(' ' + n for n in report['status_notes'])),
              flush=True)
    return kept, report


def status_notes(report):
    """Plain-words statements of anything the filter did NOT do this run ([] when complete)."""
    notes = []
    if not report.get('cover_rule_applied', True):
        notes.append('INTEREST-COVER RULE NOT APPLIED: no sector map was available, so '
                     'financials could not be told apart -- only thin history was checked.')
    if not report.get('gap_measured', True):
        notes.append('DATA-GAP WARNINGS NOT MEASURED: the statements panel has no totalDebt, '
                     'so a missing interest expense could not be checked against debt.')
    if report.get('n_not_in_stage1_panel'):
        notes.append('%d name(s) had no Stage-1 panel rows; thin history was not assessed '
                     'for them.' % report['n_not_in_stage1_panel'])
    return notes


def _evidence_dir():
    try:
        import transfer_utils as _tu
        return _tu.EVIDENCE_DIR
    except Exception:
        return '.'


def _csv_path(path, run_date):
    if path is not None:
        return path
    stamp = run_date or pd.Timestamp.today().strftime('%Y-%m-%d')
    return os.path.join(_evidence_dir(), DROP_CSV % stamp)


def write_drop_csv(report, path=None, run_date=None):
    """The dated record: one DROPPED row per dropped name, one KEPT_WARNING row per kept name
    with a data gap, and one RUN row saying what ran.  Written at the evidence dir beside
    `Stage1VetoEjections_<date>.csv`.  Returns the path, or None.  Never raises."""
    try:
        path = _csv_path(path, run_date)
        table = report['table']
        pool = report.get('pool', 'general')
        rows = []
        for _i, r in table.iterrows():
            if not (r['drop'] or r['warning']):
                continue
            rows.append({'status': 'DROPPED' if r['drop'] else 'KEPT_WARNING', 'pool': pool,
                         'source': r['source'], 'stage1_rank': int(r['stage1_rank']),
                         'reasons': ', '.join(r['reasons']),
                         'reasons_plain': r['reasons_plain'],
                         'stage1_rows': r['stage1_rows'],
                         'reports_available': r['reports_available'],
                         'reporting_frequency': r['reporting_frequency'],
                         'years_of_history': round(float(r['years_of_history']), 2),
                         'interest_cover_median': r['interest_cover'],
                         'period_covers': _fmt_covers(r['period_covers']),
                         'periods_computable': r['periods_computable'],
                         'financial': bool(r['financial']),
                         'data_gap_rows': r['data_gap_rows'],
                         'warning': r['warning'], 'note': ''})
        notes = report.get('status_notes') or []
        rows.append({'status': 'APPLIED_PARTLY' if notes else 'APPLIED', 'pool': pool,
                     'source': '',
                     'note': ('filter ran: dropped %d of %d name(s) that made the stage-1 cut. %s'
                              % (report.get('n_dropped', 0), report.get('n_in', 0),
                                 ' '.join(notes))).strip()})
        pd.DataFrame(rows, columns=list(CSV_COLUMNS)).to_csv(path, index=False)
        return path
    except Exception as _e:
        print('WARNING: could not write the flag-filter CSV (%s: %s)'
              % (type(_e).__name__, _e), flush=True)
        return None


def write_failure_csv(reason, pool='general', path=None, run_date=None):
    """The record of a filter that did NOT run.  Never raises."""
    try:
        path = _csv_path(path, run_date)
        pd.DataFrame([{'status': 'FILTER_FAILED', 'pool': pool, 'source': '',
                       'note': 'the flag filter did NOT run; the general list was scored '
                               'UNFILTERED. Reason: %s' % reason}],
                     columns=list(CSV_COLUMNS)).to_csv(path, index=False)
        return path
    except Exception as _e:
        print('WARNING: could not write the flag-filter CSV (%s: %s)'
              % (type(_e).__name__, _e), flush=True)
        return None


def summary_for_resdic(report):
    """The report as plain data for the saved result (no DataFrame), for the deck."""
    table = report['table']
    rec = []
    for _i, r in table.iterrows():
        if r['drop'] or r['warning']:
            rec.append({'source': r['source'], 'stage1_rank': int(r['stage1_rank']),
                        'dropped': bool(r['drop']), 'reasons': list(r['reasons']),
                        'reasons_plain': r['reasons_plain'], 'warning': r['warning'],
                        'stage1_rows': r['stage1_rows'],
                        'reports_available': r['reports_available'],
                        'reporting_frequency': r['reporting_frequency'],
                        'years_of_history': r['years_of_history'],
                        'interest_cover': r['interest_cover'],
                        'period_covers': list(r['period_covers']),
                        'data_gap_rows': r['data_gap_rows']})
    return {k: v for k, v in report.items() if k != 'table'} | {'names': rec}


def run_general(top_df, bm_df, cdx_df, pool_label='general', run_date=None, csv_path=None,
                verbose=True):
    """THE PRODUCTION ENTRY POINT (postBo).  (pool, summary).

    OFF   -> (top_df itself, None): nothing computed, nothing written, nothing added.
    ON    -> (survivors, summary); the CSV is written.
    FAIL  -> (top_df UNFILTERED, {'enabled': True, 'failed': reason}); a FILTER_FAILED CSV row
             and a loud line.  The filtered pool is only handed back once EVERYTHING succeeded,
             so a late failure can never leave a filtered pool reported as unfiltered."""
    if not ENABLED:
        if verbose:
            print('FLAG FILTER: OFF (flag_filter.ENABLED = False) -- the general top-100 is '
                  'scored unfiltered.', flush=True)
        return top_df, None
    try:
        kept, rep = apply(top_df, bm_df, cdx_df, pool_label=pool_label, verbose=verbose)
        summary = summary_for_resdic(rep)
    except Exception as e:
        reason = '%s: %s' % (type(e).__name__, e)
        path = write_failure_csv(reason, pool=pool_label, path=csv_path, run_date=run_date)
        print('WARNING: FLAG FILTER FAILED (%s) -- the general top-100 is scored UNFILTERED '
              'this run; record -> %s' % (reason, path or '<not written>'), flush=True)
        return top_df, {'enabled': True, 'failed': reason, 'csv': path}
    path = write_drop_csv(rep, path=csv_path, run_date=run_date)
    summary['csv'] = path
    if verbose:
        print('FLAG FILTER: dropped names and data-gap warnings -> %s'
              % (path or '<not written>'), flush=True)
    return kept, summary
