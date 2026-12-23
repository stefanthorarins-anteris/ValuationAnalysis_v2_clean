import pandas as pd
import requests
import calcMetrics as cm
import json
from tqdm import tqdm
import numpy as np
import warnings
import sys
import traceback
import createDicts as cdic
import getData_gen as gdg
import failTests as ft
import utils as utils
import reporting_period as rp
import nan_policy as npol
import os
import transfer_utils as _tu   # EVIDENCE_DIR: where the run's evidence CSVs are written
from datetime import datetime


def _bar_print(msg):
    """`print()` replacement for ANYTHING emitted while a tqdm bar is live.

    A bare `print()` writes its newline straight to the console while tqdm is
    mid-render with '\\r': the bar's own line is never cleared, so a fragment of
    it is stranded on screen and the bar restarts one line down.  Every
    per-ticker guard that fires shreds the display a little more, and the
    foreign listings in the wider universes (Korea / Paris / Amsterdam /
    Toronto / LSE IOB) produce far more malformed statement shapes -- i.e. far
    more guard hits -- than the old US-heavy default, which is why a defect that
    has been latent since the guard was added is only now unmissable.

    `tqdm.write` clears every live bar, emits the line, then redraws them.  It
    is a no-op wrapper around a plain write when no bar exists, so this is safe
    on the offline/dead-path callers too.

    PRESENTATION ONLY: same text, same stream (stdout), same flush semantics as
    the `print(..., flush=True)` calls it replaces.  tqdm's bar itself goes to
    stderr, and `tqdm.write` clears stderr-backed bars for a stdout write, so
    the two stay coordinated the way the interleaved console needs.
    """
    tqdm.write(msg, file=sys.stdout)
    sys.stdout.flush()


def get_fundamentals_fmp(Tickers_df, cdx_df, BoMetric_df, baseurl,
                         api_key,compyear, nrTaT=-1, startindex=0,period='quarter',limit=44):
    #  `n` (fsMAnumber) REMOVED FROM THIS SIGNATURE (CEO, 2026-08-14) along with the smoothing
    #  it fed -- see calcMetrics.calc_diff.  IT SAT IN THE MIDDLE OF A POSITIONAL CALL:
    #  Sbocker passes compyear / fsMAnumber / nrTaT / startindex / period / nrperiods by
    #  POSITION, so this deletion shifts four arguments and that call site moves with it.
    #  Removing the parameter rather than leaving it as an ignored default is what makes a
    #  stale caller a TypeError instead of a silent off-by-one that would hand `nrTaT` the old
    #  smoothing width.
    print('Fetching financial data from FMP and calculating relevant metrics.')
    if not isinstance(Tickers_df, pd.DataFrame):
        raise Exception('provide a DataFrame')
    if period == 'quarter' and limit < 16:
        raise Exception('Number of periods, if periods are quarters, must be larger than 16')
    tickersfailed = []
    lenfail = []
    datefail = []
    pricefail = []
    pricefailESN = []
    # tickers whose per-ticker PARSE/COMPUTE step raised (see the guard in the loop).
    # First-class completeness artifact, same as the other fail buckets.
    parsefail = []
    # POSITIONAL-FALLBACK VISIBILITY (audit A6/B5, added 2026-07-31).
    # _align_statements_by_date falls back to the OLD positional cross-statement assignment for
    # the WHOLE ticker if ANY of the 5 statements has an unusable or duplicate date.  That
    # fallback path is precisely the period MISPAIRING the date-join was built to prevent, and
    # it is where the old fetch-killer lived.  Duplicate raw dates are REAL on this data
    # (stage2_metrics.prepare_eps_series exists for exactly that; 282 sources on the 07-17 panel
    # carry colliding snapped quarters) and the probability rises with 80 rows.
    # `used_join` was returned but ONLY used to branch -- no counter, no log line -- so the
    # incidence of the risky path was unobservable.  Tonight it becomes a printed number.
    joinfallback = []
    emptyfail = []
    malformedfail = []   # the subset of emptyfail whose HTTP-200 body was malformed, not empty
    hasCurrentYear = []
    # REPORTING-FREQUENCY CONFLICTS, accumulated across every ticker (fix, 2026-07-31).
    # A first-class completeness artifact like the fail buckets above: it is the run's only
    # evidence about whether the two independent frequency signals ever disagree, and until
    # this existed the answer was unobservable rather than zero.
    freq_conflicts = []
    # INPUT-SANITY REFUSALS (nan_policy section 5), accumulated per ticker.  Same reasoning
    # as freq_conflicts above: a refusal that is invisible is indistinguishable from a name
    # that never had the data, and the whole point of an ABSTENTION is that it is a different
    # statement from a low score.  Written to the run's evidence CSV below.
    sanity_refusals = []
    #  {ticker: (median, count)} of the share-count WITNESS as the fetch saw it -- on the whole
    #  history, before `data_quality` prunes it.  Saved with the panel so a replay reads the
    #  same witness (nan_policy.SHARE_COUNT_WITNESS_STATS_KEY).
    witness_stats = {}
    quarter_collisions = []   # (ticker, rows re-snapped, rows dropped) -- resolve_quarter_collisions
    cntr = 0
    Tickers_df = Tickers_df.iloc[startindex: ,:]
    # BAR TOTAL, TAKEN FROM THE FRAME THE LOOP ACTUALLY ITERATES (2026-08-06).
    # It used to be computed from the PRE-slice frame, one line above the slice, in three
    # branches that each re-derived the post-slice length by hand (`len(Tickers_df)-startindex`).
    # Those agreed with the real iteration count on every branch reachable today -- but only
    # by arithmetic that has to be re-proved every time the slice moves, and they disagreed
    # on two off-nominal inputs: `-nrTaT 0` (total 0 while the `nrTaT > 0` break never fires,
    # so the loop runs the WHOLE universe against a zero total) and a resume `startindex`
    # past the end (a NEGATIVE total).  Measuring the sliced frame directly makes the total
    # correct by construction on all three branches instead of by argument.
    # Display only: `total` is read by nothing but the bar.
    _bar_total = len(Tickers_df) if nrTaT <= 0 else min(nrTaT, len(Tickers_df))
    # A 4-hour bar is the only thing the operator sees mid-run, so it carries the run's
    # health, not just a count.  Every number in the postfix is `len()` of a list the loop
    # ALREADY maintains and ALREADY prints in the post-run summary -- nothing is computed
    # for display -- so the live view and the final report cannot disagree.
    # smoothing=0.02 -> near-global average rate: per-ticker cost varies by ~an order of
    # magnitude (5 HTTP calls, retries, backoff), and tqdm's default 0.3 makes the ETA on a
    # 3k-ticker run swing wildly. ASCII only: a 4-hour run must not die on a console codepage.
    #  disable=None -- auto-disable off a TTY; see the note at calcScore's Stage-1 bar.
    #  The 12h fetch's own progress is separately recorded by `run_logging` events, so the
    #  log keeps a machine-readable trace of it either way.
    pbar = tqdm(total=_bar_total, desc='FMP fundamentals', unit='ticker', disable=None,
                smoothing=0.02, dynamic_ncols=True,
                bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} '
                           '[{elapsed}<{remaining}, {rate_fmt}] {postfix}')
    preReq_dict, BoMetric_Calc_dict, BoMetric_base_dict, BoMetric_mean_dict, BoMetric_diff_dict, \
        BoMetric_unity_dict, BoMetric_special_dict = cdic.getDicts()
    for row in Tickers_df.itertuples():
        cntr = cntr + 1
        ticker = row.symbol

        try:
            with gdg.raise_on_breaker():   # only the fetch loop stops the run on a trip
                km, fr, inc, bs, cf, tickersfailed, lenfail, datefail, emptyfail = getFsData_fmp(ticker, period, limit,baseurl,
                                                                                                 api_key, compyear, tickersfailed,
                                                                                                 lenfail, datefail,emptyfail,
                                                                                                 malformedfail=malformedfail)
        except gdg.FMPRateLimitStop:
            # Sustained FMP throttling: stop the fetch now.  The blocked ticker was not
            # fetched, so the resume index is its own position (1-based in the message).
            # The caller (Sbocker) exits on this result and scores nothing, so the summary
            # below is skipped.
            _total = startindex + len(Tickers_df)
            return {'BoMetric_df': BoMetric_df, 'cdx_df': cdx_df,
                    'tickersfailed': tickersfailed, 'lenfail': lenfail, 'pricefail': pricefail,
                    'datefail': datefail, 'emptyfail': emptyfail, 'parsefail': parsefail,
                    'cind': startindex + cntr - 1,
                    'rate_limit_stop': gdg.BREAKER_STOP_FMT % (startindex + cntr, _total),
                    'hasCurrentYear': hasCurrentYear, 'freqConflicts': freq_conflicts,
                    'joinFallback': joinfallback, 'inputSanityRefusals': None,
                    'quarterCollisions': quarter_collisions,
                    'panel_fetch_date': datetime.today().strftime('%Y-%m-%d')}
        if not (isinstance(km, int) and km == -37707):
            # PER-TICKER GUARD (review B1, 2026-07-26).  One malformed ticker must cost
            # THAT TICKER, not the whole ~12-hour fetch.  This loop body had no
            # try/except while Sbocker re-raises, so any exception in it -- the price
            # length ValueError that prompted this, a ragged statement, an unexpected
            # dtype -- killed the run outright.  failTests was hardened against exactly
            # this class of loss ("one unlucky throttled ticker must cost that ticker,
            # not the run") and the caller that invokes it was left unguarded.
            # The ticker is recorded in tickersfailed/parsefail so it shows up in the
            # run's completeness counters instead of vanishing.
            try:
                tempfund, tempMetric_df = initTempMets(BoMetric_df.columns, cdx_df.columns,
                                                                                       bs['date'], ticker)

                tempfund, hcy = fillPreReqdf(tempfund, preReq_dict, bs, inc, cf, km, fr,
                                             conflicts=freq_conflicts,
                                             fallbacks=joinfallback)
                # READ the one classification stamped by fillPreReqdf (review item 9).
                # It must NOT re-classify: by this point tempfund['date'] has been SNAPPED
                # to quarter-starts, which can turn a semi-annual cadence into a
                # quarterly-looking one, and this site and the Graham site would then
                # disagree for the SAME ticker.
                _rpy_t = rp.rows_per_year(
                    tempfund[rp.FREQ_COLUMN].iloc[0]
                    if rp.FREQ_COLUMN in tempfund.columns else rp.UNKNOWN)
                tempMetric_df = utils.setDatesToQuarterly(tempMetric_df)
                #  Two fiscal quarters snapped onto one date (see resolve_quarter_collisions).
                #  Same rows and dates on both frames, and the TTM fields re-derived if a row
                #  went.  The sanitize_loaded_panel hook applies the same rule on a replay.
                tempfund, _rs, _dr = resolve_quarter_collisions(tempfund)
                if _rs or _dr:
                    quarter_collisions.append((ticker, _rs, _dr))
                    tempMetric_df = tempMetric_df.loc[tempfund.index].reset_index(drop=True)
                    tempMetric_df['date'] = tempfund['date'].values
                    tempfund = tempfund.reset_index(drop=True)
                    if _dr:
                        tempfund = stamp_graham_and_epsTTM(tempfund, _rpy_t)
                if hcy == 1:
                    hasCurrentYear.append(ticker)

                if not gdg.checkIfValidFS(tempfund):
                    tickersfailed.append(ticker)
                    pricefail.append(ticker)
                    pricefailESN.append(row.exchangeShortName)
                else:
                    #  ---- INPUT SANITY: ABSTAIN ON CONTRADICTORY VENDOR CELLS ----------
                    #  (CEO ruling 2026-08-14; rules in nan_policy section 5.)  THIS IS THE
                    #  ONLY PLACE THE HOOK BELONGS.  `tempfund` is both the frame
                    #  `build_bometric_rows` computes every Stage-1 metric from AND the frame
                    #  that becomes `cdx_df` a dozen lines below, so refusing a cell HERE
                    #  protects every metric that reads it -- Stage-1, Stage-2, the Beneish
                    #  and Montier forensics -- from one call site.  Hooking it downstream on
                    #  the assembled `cdx_df` would leave the Stage-1 columns already
                    #  computed off the corrupt value, which is the "we noticed it in one
                    #  metric so we fixed it in that metric" failure this replaces.
                    #
                    #  It is also the only place the SPIKE rule has what it needs: `tempfund`
                    #  is one ticker's whole history, so a period can be compared with its
                    #  own neighbours without a groupby.
                    #
                    #  FULLY GUARDED.  A sanity check must never cost a 12-hour fetch: on any
                    #  failure the ticker keeps its raw values and the run continues, loudly.
                    try:
                        witness_stats[ticker] = npol.share_count_witness_stats(tempfund)
                        tempfund, _sanity_rep = npol.refuse_impossible_cells(
                            tempfund, verbose=False)
                        #  THE PRIMARY REPORT IS BANKED FIRST (review F-3, 2026-09-07).  It used
                        #  to be appended AFTER the re-stamp, so a raise inside the re-stamp
                        #  would land in the `except` below with the frame ALREADY BLANKED --
                        #  `tempfund` is rebound by the line above -- and the report DROPPED.
                        #  That combination is the worst one available: `data_quality`'s restore
                        #  map never sees the refused values, so checks 3/5/6 skip on exactly the
                        #  rows most likely to be corrupt and a prefix deletion silently does not
                        #  happen, while the warning printed below says the RAW values are in use.
                        #  Unreachable today only because `fillPreReqdf` runs the same derivation
                        #  unguarded a few lines earlier, so anything that could raise here has
                        #  already raised; that is an accident of call order, not a defence.
                        #  (The earlier comment here claimed the re-stamp had to be INSIDE this
                        #  `try` to avoid a half-corrected frame.  That was wrong: the blanking is
                        #  already committed either way, so the only thing the ordering decides is
                        #  whether the report survives.)
                        if len(_sanity_rep):
                            sanity_refusals.append(_sanity_rep)
                        #  ---- RE-DERIVE WHAT THE REFUSAL JUST DISOWNED (Q-92) -------------
                        #  `price`, `epsTTM` and `grahamNumber` were stamped by `fillPreReqdf`,
                        #  which runs BEFORE this hook, so a derived cell computed from a raw
                        #  cell the pass has just blanked would otherwise keep a finite value
                        #  and every consumer of it would read a number the pipeline has
                        #  already judged corrupt.  MEASURED on the 2026-08-11 and 2026-08-13
                        #  CUR3K panels: 35 rows each where `bookValuePerShare` is refused and
                        #  `grahamNumber` stays finite with `grahamUndefinedReason` reading ''
                        #  -- i.e. "Graham is defined" -- which is false.  `price` measures 0
                        #  on all five panels checked, because it is itself in
                        #  `PRICE_SCALE_REFUSE`; the re-derivation makes that a STRUCTURAL
                        #  property instead of a coincidence of one rule's refuse tuple.
                        #  IT STAYS INSIDE THIS `try` so a raise costs the TICKER and not the
                        #  12-hour fetch -- but the primary report is already banked above, so a
                        #  raise here now loses only the DERIVED blanks, and those cells keep
                        #  their (stale) values rather than going NaN unrecorded.
                        tempfund, _derived_rep = restamp_derived_after_refusal(tempfund)
                        #  Appended to the SAME report the primary refusals go to, so
                        #  `nan_policy.refusal_restore_map` -- and therefore `data_quality`
                        #  PASS 1 -- sees the pre-refusal value of a re-derived blank.  Without
                        #  it a blanked `price` would silently suppress a prefix deletion.
                        if len(_derived_rep):
                            sanity_refusals.append(_derived_rep)
                    except Exception as _sane_err:
                        _bar_print('WARNING: input-sanity check did not run for %s (%s: %s)'
                                   ' -- its RAW vendor values are used unmodified.'
                                   % (ticker, type(_sane_err).__name__, _sane_err))
                    tempMetric_df_trimmed = build_bometric_rows(
                        tempfund, tempMetric_df, _rpy_t,
                        dicts=(BoMetric_base_dict, BoMetric_mean_dict,
                               BoMetric_unity_dict, BoMetric_diff_dict,
                               BoMetric_special_dict))

                    # align schemas (preserve all columns) before concatenation to avoid losing columns
                    cols_union = BoMetric_df.columns.union(tempMetric_df_trimmed.columns)
                    BoMetric_df = BoMetric_df.reindex(columns=cols_union)
                    tempMetric_df_trimmed = tempMetric_df_trimmed.reindex(columns=cols_union)
                    # perform concat while suppressing the specific FutureWarning about
                    # concatenation with empty / all-NA entries (make this local only)
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            category=FutureWarning,
                            message="The behavior of DataFrame concatenation with empty or all-NA entries is deprecated"
                        )
                        BoMetric_df = pd.concat([BoMetric_df, tempMetric_df_trimmed], ignore_index=True)
                    # align schemas for cdx as well
                    cols_union_cdx = cdx_df.columns.union(tempfund.columns)
                    cdx_df = cdx_df.reindex(columns=cols_union_cdx)
                    tempfund = tempfund.reindex(columns=cols_union_cdx)
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            category=FutureWarning,
                            message="The behavior of DataFrame concatenation with empty or all-NA entries is deprecated"
                        )
                        cdx_df = pd.concat([cdx_df, tempfund], ignore_index=True)
            except Exception as _tick_err:
                tickersfailed.append(ticker)
                parsefail.append(ticker)
                _bar_print("PARSE-FAIL %s: %s: %s -- ticker SKIPPED, run continues."
                           % (ticker, type(_tick_err).__name__, _tick_err))
                # Same traceback, same stream, routed through the bar-safe writer: a
                # multi-line `traceback.print_exc` is the single worst thing to emit into a
                # live '\r' render.  format_exc() is the exact text print_exc() would have
                # written; the trailing newline is stripped because tqdm.write adds one.
                _bar_print(traceback.format_exc().rstrip('\n'))

        if nrTaT > 0 and cntr == nrTaT:
            break
        elif len(tickersfailed) > (cntr + 1)*20:
            break
        # LIVE HEALTH, not just a count.  refresh=False -> no extra redraw; the update on the
        # next line renders it. All values are len() of the run's own fail buckets:
        #   fail  = tickersfailed  (every skip, the number the run is judged on)
        #   empty / len / date     = the three getFsData_fmp gate buckets
        #   parse = parsefail      (the per-ticker guard -- the one that climbs on foreign
        #                           listings, and the reason to kill a run early)
        #   posfb = joinfallback   (positional cross-statement fallback = mispairing risk)
        #   freq  = freq_conflicts (reporting-frequency disagreements)
        pbar.set_postfix_str(
            'fail=%d (empty %d, len %d, date %d, parse %d) posfb=%d freq=%d'
            % (len(tickersfailed), len(emptyfail), len(lenfail), len(datefail),
               len(parsefail), len(joinfallback), len(freq_conflicts)),
            refresh=False)
        pbar.update(n=1)
    pbar.close()

    #BoMetric_df = utils.setDatesToQuarterly(BoMetric_df)
    BoMetric_df, cdx_df = gdg.fixAfterGetData(BoMetric_df, cdx_df)

    # Materialize a USD market-cap column from the just-captured reportedCurrency, so the
    # saved cdx_df is self-describing for market-cap banding (carveOut.MCAP_BANDS). This
    # is the SAME shared FX path the band selection / grading use, so nothing can drift.
    # Guarded + best-effort: never blocks the fetch. No-op (all-NaN) on data lacking
    # reportedCurrency -- consumers then read every name as unknown-mcap (never misbanded).
    try:
        import carveOut as _co
        cdx_df['marketCap_usd'] = _co.marketcap_usd_series(cdx_df).values
    except Exception as _e:
        print(f'WARNING: marketCap_usd materialization skipped ({type(_e).__name__}: {_e})')

    if parsefail:
        print('PARSE-FAIL SUMMARY: %d ticker(s) skipped by the per-ticker guard: %s'
              % (len(parsefail), ', '.join(map(str, parsefail))), flush=True)
    # POSITIONAL-FALLBACK SUMMARY (audit A6/B5).  Printed BESIDE the parse-fail summary and,
    # like the frequency-conflict check, printed even when the count is ZERO -- an unobserved
    # rate and a zero rate are different facts, and the whole point of this counter is that
    # the rate was never measured.  A ticker on this list had its 5 statements assigned by
    # ROW POSITION, so a ragged statement mispairs periods across statements and corrupts
    # every cross-statement ratio for that name.  Expect the rate to RISE with `-nrperiods 80`.
    _n_tick = int(cdx_df['source'].nunique()) if 'source' in cdx_df.columns else 0
    print('CROSS-STATEMENT DATE-JOIN: positional fallback used for %d of %d ticker(s) (%.2f%%)'
          '%s'
          % (len(joinfallback), _n_tick,
             100.0 * len(joinfallback) / max(1, _n_tick),
             ('; first 40: %s%s' % (', '.join(map(str, joinfallback[:40])),
                                    ' ... (+%d more)' % (len(joinfallback) - 40)
                                    if len(joinfallback) > 40 else ''))
             if joinfallback else ' -- every ticker used the date join.'), flush=True)
    # THE REPORTING-FREQUENCY CONFLICT REPORT, emitted by the FETCH itself.
    # The banner + CSV are also emitted later by postBo's universe-wide read (which now
    # decodes the stamped column), but this one fires even if the ranking stage is run
    # separately or never gets there -- and it is the run's only chance to report a conflict
    # detected on the RAW, un-snapped dates.  Guarded: a diagnostic must never cost the fetch.
    try:
        rp.log_conflicts(freq_conflicts, verbose=True,
                         n_examined=int(cdx_df['source'].nunique())
                         if 'source' in cdx_df.columns else None,
                         detected_via='raw period-end dates + `period` at ingest',
                         label='FETCH')
    except Exception as _e:
        print('WARNING: frequency-conflict summary skipped (%s: %s)'
              % (type(_e).__name__, _e), flush=True)
    # GRAHAM-UNDEFINED INCIDENCE (ruling Q1.3).  Printed every run so the Tier-S w=1.0
    # gate's NaN population is a measured number rather than a surprise in review.
    try:
        if 'grahamUndefinedReason' in cdx_df.columns:
            _gr = cdx_df['grahamUndefinedReason'].fillna('')
            _tot = len(_gr)
            _und = int((_gr != '').sum())
            print('GRAHAM UNDEFINED: %d of %d rows (%.1f%%) score the Tier-S '
                  'grahamNumberToPrice criterion as a FAIL because the value is undefined; '
                  'by reason: %s'
                  % (_und, _tot, 100.0 * _und / max(1, _tot),
                     _gr[_gr != ''].value_counts().to_dict()), flush=True)
    except Exception as _e:
        print('WARNING: graham-undefined summary skipped (%s)' % _e, flush=True)
    # INPUT-SANITY SUMMARY (nan_policy section 5).  Printed EVEN AT ZERO, for the reason the
    # frequency-conflict banner is: an unobserved rate and a zero rate are different facts.
    # The CSV names every refused cell -- source, date, relation, the ratio that fired and
    # the ORIGINAL value -- so a refusal can be argued with rather than merely trusted.
    _sanity_df = pd.DataFrame([], columns=npol._SANITY_REPORT_COLS)
    try:
        if sanity_refusals:
            _sanity_df = pd.concat(sanity_refusals, ignore_index=True)
        print('INPUT SANITY: %d cell(s) refused across %d of %d ticker(s) (%.3f%%) because '
              'the vendor numbers contradict each other; those metrics ABSTAIN, no row and '
              'no source is removed.%s'
              % (len(_sanity_df),
                 int(_sanity_df['source'].nunique()) if len(_sanity_df) else 0,
                 _n_tick, 100.0 * (int(_sanity_df['source'].nunique()) if len(_sanity_df)
                                   else 0) / max(1, _n_tick),
                 ('  By relation: %s' % _sanity_df['relation'].value_counts().to_dict())
                 if len(_sanity_df) else ''), flush=True)
        if len(_sanity_df):
            _sfn = os.path.join(
                _tu.EVIDENCE_DIR,
                'InputSanityRefusals_%s.csv' % datetime.today().strftime('%Y-%m-%d'))
            _sanity_df.to_csv(_sfn, index=False)
            print('    evidence written to %r' % _sfn, flush=True)
    except Exception as _e:
        print('WARNING: input-sanity summary skipped (%s: %s) -- the REFUSALS still applied; '
              'this run simply has no written record of them.' % (type(_e).__name__, _e),
              flush=True)
    print('QUARTER COLLISIONS: %d ticker(s) had two fiscal quarters on one snapped date; '
          '%d row(s) re-snapped to the nearest quarter, %d dropped (latest filing kept).'
          % (len(quarter_collisions), sum(c[1] for c in quarter_collisions),
             sum(c[2] for c in quarter_collisions)), flush=True)
    # RESUME INDEX, ABSOLUTE (fix 2026-12-15).  `cntr` counts only this run's tickers, so on a
    # resumed run it used to be relative to the slice.  Now it is the position in the full
    # universe of the first ticker NOT processed.  (A rate-limit stop returns earlier, above.)
    resume_at = startindex + cntr
    resfunddic = {'BoMetric_df':BoMetric_df,
                  'cdx_df': cdx_df, 'tickersfailed': tickersfailed, 'lenfail': lenfail, 'pricefail': pricefail,
                  'datefail': datefail, 'emptyfail': emptyfail, 'parsefail': parsefail,
                  'malformedfail': malformedfail,
                  'cind': resume_at, 'rate_limit_stop': None, 'hasCurrentYear': hasCurrentYear,
                  'freqConflicts': freq_conflicts, 'joinFallback': joinfallback,
                  'inputSanityRefusals': _sanity_df,
                  npol.SHARE_COUNT_WITNESS_STATS_KEY: witness_stats,
                  'quarterCollisions': quarter_collisions,
                  'panel_fetch_date': datetime.today().strftime('%Y-%m-%d')}
    return resfunddic

#  THE YEARLY STATEMENTS (Stefan, 2026-12-23).  The vendor cuts running yearly totals into quarters
#  and fails; its yearly figures are the check (`vendor_repairs`, rule year_total).  Two calls per
#  company, AFTER the quarterly panel has been SAVED (`add_yearly_statements`, called by Sbocker):
#    * every answer is written to `<panel>_yearly.jsonl` as it arrives, so a crash or Ctrl-C loses
#      nothing and `-yearly_resume` asks only for what is missing;
#    * companies come in a fixed mixed order, so that one market's failures are never in a row;
#    * a statement that is dead or slow, or refused for one market, is skipped there only;
#    * the whole pass has a time limit, and it stops well before the shared rate-limit breaker trips
#      (the deliverable stages need it closed).  The run then goes on with what arrived.
YEARLY_CALLS = (('inc', 'income-statement'), ('cf', 'cash-flow-statement'))
YEARLY_SECONDS = 0.8                # a call, measured on the 2026-08-31 fetch
YEARLY_LIMIT = 1.5                  # the pass may take this many times what it should ...
YEARLY_LIMIT_LEAST = 600            # ... and at least this many seconds
YEARLY_WAITED = 600                 # seconds waited on 429s within the breaker's window; a call adds 300 at most
YEARLY_CELL_ROW = 10                # failures in a row of one statement in one market: skipped there
YEARLY_DEAD_ROW = 30                # ... of one statement in all markets, refusals counted: skipped
YEARLY_LAST, YEARLY_LAST_FAILS = 100, 25    # time-outs and errors among the last calls of a statement
YEARLY_SLOW = 3.0                   # seconds a call over the last 100: skipped
YEARLY_ALL_EMPTY = 200              # companies answered, none with a row: the vendor has nothing


def _yearly_kept(body):
    """Only the compared figures, dates and currency of a raw answer, as numbers or text."""
    import vendor_repairs as vr
    figures = vr.YEAR_FIELDS + (vr.FCF,)
    out = []
    for r in body:
        if isinstance(r, dict) and isinstance(r.get('date'), str):
            row = {f: r[f] for f in ('date', 'period', 'reportedCurrency', 'fillingDate', 'acceptedDate')
                   if isinstance(r.get(f), str)}
            row.update({f: r[f] for f in figures if isinstance(r.get(f), (int, float))
                        and not isinstance(r[f], bool) and np.isfinite(r[f])})
            out.append(row)
    return out


def _yearly_rows(ticker, inc, cf):
    """One company's yearly rows from the two answers: the figures `vendor_repairs` compares, each from
    the statement the quarterly panel takes it from, with currency and filing dates."""
    import vendor_repairs as vr
    take = cdic.getDicts()[0]
    frames = []
    for key, body in (('inc', inc), ('cf', cf)):
        df = pd.DataFrame(_yearly_kept(body or []))
        if not len(df):
            continue
        if 'period' in df.columns:
            df = df[df['period'].astype(str).str.upper().isin(['FY', 'ANNUAL'])]
        wanted = [f for f in vr.YEAR_FIELDS + (vr.FCF,) if f in take[key] and f in df.columns]
        about = [f for f in ('reportedCurrency', 'fillingDate', 'acceptedDate') if f in df.columns]
        frames.append(df[['date'] + about + wanted].drop_duplicates('date').set_index('date'))
    if not frames:
        return pd.DataFrame()
    out = frames[0]
    for df in frames[1:]:
        out = out.join(df, how='outer', rsuffix='_cf')
        for f in ('reportedCurrency', 'fillingDate', 'acceptedDate'):
            if f + '_cf' in out.columns:
                out[f] = out[f].fillna(out.pop(f + '_cf'))
    out = out.reset_index()
    out.insert(0, 'source', ticker)
    return out


def yearly_path(panel_path):
    """The file beside a saved panel that collects its yearly answers."""
    return os.path.splitext(str(panel_path))[0] + '_yearly.jsonl'


def read_yearly_answers(path):
    """{(company, 'inc' or 'cf'): [rows]} from that file; a line cut off by a crash is passed over."""
    got = {}
    if path and os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for line in f:
                try:
                    x = json.loads(line)
                    got[(x['source'], x['statement'])] = x['rows']
                except (ValueError, KeyError, TypeError):
                    continue
    return got


def yearly_frame(answers):
    """One frame of yearly rows from the answers, companies in the order they came."""
    out = []
    for ticker in dict.fromkeys(s for s, _ in answers):
        try:
            rows = _yearly_rows(ticker, answers.get((ticker, 'inc')), answers.get((ticker, 'cf')))
        except Exception:
            rows = ()               # that company gets the quarterly rules only
        if len(rows):
            out.append(rows)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


class _YearlyHealth:
    """What the calls of the pass say about each statement, and about each statement in each market."""

    def __init__(self):
        self.last = {k: [] for k, _ in YEARLY_CALLS}        # [(market, failed, seconds)], refusals left out
        self.in_a_row = {}
        self.skip, self.failed = {}, {}

    def skipped(self, key, market):
        return key in self.skip or (key, market) in self.skip

    def record(self, key, market, failed, refused, seconds):
        cell, last = (key, market), self.last[key]
        for k in (key, cell):
            self.in_a_row[k] = self.in_a_row.get(k, 0) + 1 if failed else 0
        if failed:
            self.failed[cell] = self.failed.get(cell, 0) + 1
        if not refused:
            last.append((market, failed, seconds))
            del last[:-YEARLY_LAST]
        if self.in_a_row[cell] >= YEARLY_CELL_ROW:
            self.skip[cell] = '%d calls in a row failed' % self.in_a_row[cell]
            last[:] = [x for x in last if x[0] != market]
        if self.in_a_row[key] >= YEARLY_DEAD_ROW:
            self.skip[key] = '%d calls in a row failed' % self.in_a_row[key]
        elif sum(x[1] for x in last) > YEARLY_LAST_FAILS:
            self.skip[key] = '%d of the last %d calls failed' % (sum(x[1] for x in last), len(last))
        elif len(last) == YEARLY_LAST and sum(x[2] for x in last) > YEARLY_SLOW * YEARLY_LAST:
            self.skip[key] = 'it answers too slowly'


def fetch_yearly_statements(symbols, limit, baseurl, api_key, http_get=None, path=None):
    """(yearly rows of `symbols`, info).  `limit`: the quarters asked for; one year more than they
    cover is fetched.  `path`: the answers file; what it holds is not asked for again.  info['finished']
    is False when any answer is missing, so that a resume asks for it; the reasons are in
    info['stopped'], info['skipped'] and info['failed'].  Raises only KeyboardInterrupt, with every answer in `path`."""
    import hashlib
    import vendor_repairs as vr
    if http_get is None:
        def http_get(url):
            return gdg.safe_http_get(url, retries=1, rate_limit_retries=1)
    clock = gdg.time.monotonic
    names, years = dict(YEARLY_CALLS), -(-int(limit) // 4) + 1
    symbols = sorted(dict.fromkeys(symbols), key=lambda s: hashlib.md5(str(s).encode()).hexdigest())
    answers = {k: v for k, v in read_yearly_answers(path).items() if k[0] in set(symbols)}
    todo = [(s, k) for s in symbols for k, _ in YEARLY_CALLS if (s, k) not in answers]
    allowed = max(YEARLY_LIMIT_LEAST, YEARLY_LIMIT * YEARLY_SECONDS * len(todo))
    print('YEARLY STATEMENTS: %d companies, %d calls to make (%d answers already saved), %d years each; about '
          '%.1f h, stopped after %.1f h at the latest.' % (
              len(symbols), len(todo), len(answers), years, YEARLY_SECONDS * len(todo) / 3600,
              allowed / 3600), flush=True)
    health, calls, stopped, start = _YearlyHealth(), 0, None, clock()
    pbar = tqdm(total=len(todo), desc='FMP yearly', unit='call', disable=None, smoothing=0.02,
                dynamic_ncols=True)
    out_file = None
    try:
        if path:
            #  a line cut off by a crash must not swallow the next one
            cut = os.path.exists(path) and os.path.getsize(path) > 0
            out_file = open(path, 'a', encoding='utf-8', newline='\n')
            if cut:
                out_file.write('\n')
        again = []                  # one more try, at the end, for calls that failed by themselves
        for queue in (todo, again):
            for ticker, key in list(queue):
                market = vr._market(ticker)
                if health.skipped(key, market):
                    continue
                if clock() - start > allowed:
                    stopped = 'the time limit of %.1f h' % (allowed / 3600)
                elif gdg.rate_limit_waited() > YEARLY_WAITED:
                    stopped = 'the vendor is limiting calls'
                elif len(answers) >= 2 * YEARLY_ALL_EMPTY and not any(answers.values()):
                    stopped = 'every answer so far was empty'
                if stopped:
                    break
                calls += 1
                t, waited, status, data = clock(), gdg.rate_limit_waited(), None, None
                try:
                    resp = http_get('%sv3/%s/%s?period=annual&limit=%d&apikey=%s'
                                    % (baseurl, names[key], ticker, years, api_key))
                    status = resp.status_code
                    data = resp.json() if status == 200 else None
                    data = _yearly_kept(data) if isinstance(data, list) else None
                except Exception:   # never printed: the text may hold the URL
                    data = None
                seconds = clock() - t - max(0, gdg.rate_limit_waited() - waited)
                refused = status is not None and 400 <= status < 500 and status != 429
                health.record(key, market, data is None, refused, seconds)
                if data is not None:
                    answers[(ticker, key)] = data
                    if out_file:
                        out_file.write(json.dumps({'source': ticker, 'statement': key, 'rows': data}) + '\n')
                        out_file.flush()
                elif queue is todo and not refused:
                    again.append((ticker, key))
                pbar.set_postfix_str('failed=%d' % sum(health.failed.values()), refresh=False)
                pbar.update(n=1)
            if stopped:
                break
    except Exception as e:
        stopped = 'an error (%s)' % type(e).__name__
    finally:
        pbar.close()
        if out_file:
            out_file.close()
    out = yearly_frame(answers)
    missing = {}                    # {statement: {market: companies without an answer}}
    for s in symbols:
        for key, name in YEARLY_CALLS:
            if (s, key) not in answers:
                m = missing.setdefault(name, {})
                m[vr._market(s)] = m.get(vr._market(s), 0) + 1
    skipped = {('%s, %s' % (names[k[0]], k[1]) if isinstance(k, tuple) else names[k]): why
               for k, why in health.skip.items()}
    info = {'companies': int(out['source'].nunique()) if len(out) else 0, 'asked': len(symbols),
            'calls': calls, 'seconds': clock() - start, 'missing': missing, 'skipped': skipped,
            'failed': {'%s, %s' % (names[k], m): n for (k, m), n in sorted(health.failed.items())},
            'stopped': stopped, 'finished': not stopped and not skipped and not missing}
    print('YEARLY STATEMENTS: %d of %d companies have yearly rows (%d calls, %.0f minutes). Failed calls: %s.'
          % (info['companies'], len(symbols), calls, info['seconds'] / 60,
             '; '.join('%s: %d' % x for x in info['failed'].items()) or 'none'), flush=True)
    if missing:
        print('%s\n!!! YEARLY STATEMENTS ARE MISSING%s\n!!! No answer for: %s.\n!!! Those companies get the '
              'quarterly rules only; the run goes on.\n%s' % (
                  '!' * 78, ': stopped by ' + stopped if stopped else '',
                  '; '.join('%s %s' % (n, ', '.join('%s %d' % x for x in m.items())) for n, m in missing.items()),
                  ''.join('!!! Skipped: %s (%s).\n' % x for x in skipped.items()) + '!' * 78), flush=True)
    return out, info


def add_yearly_statements(dmdic, panel_path, configdic, fetch=True, fresh=False):
    """Give a SAVED panel its yearly statements (`vendor_repairs.YEARLY_KEY`, 'yearly_fetch').
    fetch=False (an ordinary replay): only what the file beside the panel holds, no call.  `fresh`: a
    new quarterly fetch, so an answers file of an earlier panel with this name is dropped first.  After
    a fetch the panel file is replaced by one with the yearly rows in it."""
    import vendor_repairs as vr
    path = yearly_path(panel_path) if panel_path else None
    if not fetch:
        if vr.YEARLY_KEY not in dmdic:
            answers = read_yearly_answers(path)
            if answers:
                dmdic[vr.YEARLY_KEY] = yearly_frame(answers)
                print('YEARLY STATEMENTS: %d saved answers read, no call made. If the fetch was cut short, add '
                      '-yearly_resume to get the rest.' % len(answers), flush=True)
        return
    if not fresh and (dmdic.get('yearly_fetch') or {}).get('finished'):
        print('YEARLY STATEMENTS: this panel already has all of them, nothing to fetch.', flush=True)
        return
    resume = ('py -3.13 Sbocker.py -loadbometric 1 -bometricfilename "%s" -yearly_resume' % panel_path
              if panel_path else None)
    if path and fresh and os.path.exists(path):
        os.remove(path)
    if resume:
        print('The quarterly panel is saved. If the run stops during the yearly statements, go on with (plus '
              'the options of this run):\n    ' + resume, flush=True)
    else:
        print('WARNING: the panel is not being saved (-savebometric 0), so a stop during the yearly '
              'statements loses it.', flush=True)
    try:
        dmdic[vr.YEARLY_KEY], dmdic['yearly_fetch'] = fetch_yearly_statements(
            dmdic['cdx_df']['source'].unique(), dmdic.get('nrperiods') or configdic['nrperiods'],  # the panel's own
            configdic['baseurl'],
            configdic['api_key'], path=path)
    except KeyboardInterrupt:
        if resume:
            print('\nSTOPPED during the yearly statements; nothing is lost. Go on with:\n    ' + resume, flush=True)
        raise
    if panel_path:
        try:
            pd.to_pickle(dmdic, str(panel_path) + '.tmp', compression=None)
            os.replace(str(panel_path) + '.tmp', panel_path)
        except Exception as e:
            print('WARNING: the yearly rows could not be added to the panel file (%s); they are in %s.'
                  % (type(e).__name__, path), flush=True)


def _align_statements_by_date(bs, inc, cf, km, fr):
    """R-E cross-statement date-join (design R-E, getData_fmp.py:48).

    The old fillPreReqdf assigned bs/inc/cf/km/fr columns by RangeIndex POSITION.
    Deep history makes ragged statement lengths (a missing/extra quarter in one
    statement) more likely, and positional assignment then MISPAIRS periods across
    statements, corrupting every cross-statement ratio.  This re-aligns each
    statement to the balance-sheet reference dates by ACTUAL date.

    IDENTITY GUARANTEE (bit-for-bit, behaviour-preserving on the common case): when
    every statement carries the SAME, duplicate-free, identically-ordered date
    vector as bs -- which is the well-formed case for essentially all tickers at the
    current 24-quarter depth -- reindexing to bs['date'] returns each row in the same
    position as the old positional code, so tempfund is byte-identical.  The join
    only DIFFERS when statements are ragged (the bug it fixes).

    SAFETY FALLBACK: if any statement (incl. bs) has duplicate or unusable dates,
    date alignment is ambiguous -> fall back to the original POSITIONAL behaviour for
    that ticker (never worse than today, and the row count is never changed).

    Returns (aligned_dict, used_date_join: bool).  aligned_dict maps
    'bs'/'inc'/'cf'/'km'/'fr' -> a frame reindexed to bs['date'] (or the raw frame on
    fallback).
    """
    stmts = {'bs': bs, 'inc': inc, 'cf': cf, 'km': km, 'fr': fr}
    ref_dates = pd.to_datetime(bs['date'], errors='coerce')
    # unusable if bs dates are non-unique or all-NaT -> positional fallback
    if ref_dates.isna().all() or ref_dates.duplicated().any():
        return stmts, False
    aligned = {}
    for name, sdf in stmts.items():
        if 'date' not in sdf.columns:
            return stmts, False
        s = sdf.copy()
        s_dates = pd.to_datetime(s['date'], errors='coerce')
        if s_dates.duplicated().any():
            # ambiguous mapping for this statement -> positional fallback (whole ticker)
            return stmts, False
        s.index = s_dates
        aligned[name] = s.reindex(ref_dates)
    return aligned, True


def fillPreReqdf(tempfund,preReq_dict,bs,inc,cf,km,fr,conflicts=None,fallbacks=None):
    """`conflicts`: optional list, forwarded to stamp_frequency_and_graham so the run can
    accumulate every reporting-frequency conflict across tickers (see FREQ_CONFLICT_COLUMN).

    `fallbacks`: optional list.  This ticker's source is appended when the cross-statement
    DATE JOIN could not be used and the old POSITIONAL assignment was taken instead (audit
    A6/B5).  That path is the period mispairing the join exists to prevent, so its incidence
    must be a counted number rather than an invisible branch.

    Both default to None = collect nothing, so the offline dead_merge caller is unchanged."""
    hcybool = False
    aligned, used_join = _align_statements_by_date(bs, inc, cf, km, fr)
    if fallbacks is not None and not used_join:
        _src = (str(tempfund['source'].iloc[0])
                if 'source' in getattr(tempfund, 'columns', []) and len(tempfund) else '?')
        fallbacks.append(_src)
    for key1 in preReq_dict:
        for i in preReq_dict[key1]:
            if key1 == 'bs':
                tempfund[i] = aligned['bs'][i].values if used_join else bs[i]
            elif key1 == 'inc':
                tempfund[i] = aligned['inc'][i].values if used_join else inc[i]
            elif key1 == 'cf':
                tempfund[i] = aligned['cf'][i].values if used_join else cf[i]
            elif key1 == 'km':
                tempfund[i] = aligned['km'][i].values if used_join else km[i]
            elif key1 == 'fr':
                tempfund[i] = aligned['fr'][i].values if used_join else fr[i]
            else:
                #tempfund['shares'] = inc['revenue'] / km['revenuePerShare']
                # PRICE = marketCap / weightedAverageShsOut  (audit C-2 fix, 2026-07-19).
                #
                # It used to be derived as quarterly-PE * quarterly-EPS:
                #   fr['priceEarningsRatio'] * (inc['netIncome'] / inc['weightedAverageShsOut'])
                # but FMP's QUARTERLY priceEarningsRatio is ANNUALISED -- and the basis is an
                # ANNUALISED SINGLE QUARTER, `price / (4 * eps_quarter)`, NOT a trailing sum.
                # (An earlier version of this comment said "price / TTM-ish EPS": the x4 it
                # proved is real, the TTM reading of it was wrong.  Established arithmetically
                # on nine deliberately-seasonal quarters -- implied earnings pin to 4.00 x
                # NI_quarter within 0.7% on all nine, while the TTM ratio swings 0.63-1.51.
                # `priceEarningsRatio` and `peRatio` are bit-identical in the response, so this
                # settles both.  See calcMetrics._peg_growth_defined, which depends on the same
                # finding.)  The EPS factor here is a SINGLE quarter, so the product came out at
                # ~1/4 of the real share price.  Proven on the 2026-07-17 panel:
                # marketCap / (price * shares) had median 3.99992 and 69% of all 176,193
                # usable rows inside +-1% of exactly 4.0.
                #
                # The damage was NOT the uniform scale (z-scored metrics are invariant to
                # it) but the Stage-1 Tier-S UNITY test grahamNumber/price > 1, which is
                # scale-SENSITIVE: on the same panel it passed 70.6% of rows on the divided
                # price vs 13.4% on marketCap/shares -- a weight-1.0 criterion that had
                # degenerated into "almost everyone passes".
                #
                # marketCap and weightedAverageShsOut are both already fetched, are in the
                # company's own reporting currency (so the ratio is currency-consistent) and
                # are both as-of the statement period end (verified: 24 distinct marketCap
                # values per source, no lookahead), which is exactly the as-of convention
                # every price-based metric here assumes.
                #
                # +-inf (shares == 0) is normalised to NaN: an undefined price must read as
                # MISSING to checkIfValidFS, which runs on tempfund before forceNumOnDf's
                # inf->NaN sweep.
                #
                # LENGTH SAFETY (review B1, 2026-07-26 -- this crashed the fetch).  On the
                # POSITIONAL-FALLBACK path km/inc are the raw frames, so `km[..] / inc[..]`
                # is an INDEX-ALIGNED Series over the UNION of their indices.  Assigning
                # `.values` from that into a column of len(bs) raises
                #   ValueError: Length of values (7) does not match length of index (6)
                # whenever a statement is longer than the balance sheet -- i.e. exactly the
                # ragged-length case `_align_statements_by_date` exists for, on exactly the
                # path it falls back to.  Both triggers are documented as real in this file
                # (282 sources carry duplicate raw quarters).  The pre-fix line was a plain
                # Series assignment and could not raise; the item-1 price fix turned it into
                # a length assignment.  Reindex onto tempfund's own index instead: aligned
                # by position on the fallback (RangeIndex), correct on the join path, and it
                # yields NaN rather than an exception where a statement is short.
                #  DERIVED BELOW, FROM THE FRAME, NOT HERE FROM `km`/`inc` (Q-92).  See
                #  `stamp_price` for the whole argument and the bit-identity measurement.  The
                #  key is kept in `preReq_dict` because the dict is the schema, and the branch
                #  is kept as an explicit no-op rather than deleted so that a reader of the
                #  dict does not go looking for a missing assignment.
                pass

    #  ORDER, MADE EXPLICIT (Q-92).  `price` is derived from `tempfund`'s OWN `marketCap` and
    #  `weightedAverageShsOut`, so it has to run AFTER the loop that fills them.  It used to be
    #  computed inside the loop's `other` branch from `km`/`inc` directly, which worked only
    #  because `preReq_dict` happens to list `other` last -- an implicit dependency on dict
    #  insertion order for a load-bearing derivation.
    tempfund = stamp_price(tempfund)
    tempfund = stamp_frequency_and_graham(tempfund, conflicts=conflicts)

    # Keep the RAW fiscal period-end date BEFORE setDatesToQuarterly overwrites `date`
    # with a quarter-start stamp (audit H-2 fix, 2026-07-19).  `date` is deliberately left
    # exactly as it is -- every downstream consumer (the cross-statement date join, the
    # forensic YoY shifts, CycleHeat's restatement tie-break, data_quality's row matching)
    # keys off the quarterly stamp -- so this is ADDITIVE.  The quarter stamp is lossy in
    # the two ways that matter: 52/53-week fiscal drift collapses two different period ends
    # onto ONE quarter (282 sources carry duplicate quarters), and a fiscal year that does
    # not align to calendar quarters cannot be recovered from it afterwards.
    tempfund['periodEndDate'] = tempfund['date'].values
    tempfund = utils.setDatesToQuarterly(tempfund)
    if tempfund['date'].iloc[0].year == datetime.today().year:
        hcybool = True

    return tempfund, hcybool


def build_bometric_rows(tempfund, tempMetric_df, rpy, dicts=None, trim=True):
    """Build ONE source's Stage-1 BoMetric rows from its cdx-schema frame.

    THE `n` (fsMAnumber) PARAMETER IS GONE (CEO, 2026-08-14).  It was forwarded to
    `calcMetrics.calc_diff` (a `rolling(scale_window(n, rpy)).mean()` that is the IDENTITY at
    the production value of 1) and to `calcMetrics.calc_special` (which never read it).  Both
    are deleted; see `calc_diff`'s docstring for the bit-identity proof on the 2026-08-13
    panel.  Removed rather than defaulted, so the four offline callers cannot keep passing a
    smoothing width that no longer exists and believe it applied.

    EXTRACTED from get_fundamentals_fmp's per-ticker body (2026-07-27) with NO
    behavioural change.  It was previously replicated in
    baseline_tools/dead_merge._build_entity_frames -- a duplication that module's own
    docstring names as its standing drift risk and explicitly proposes extracting.
    The offline panel-upgrade path needed the same loop a THIRD time, which made the
    extraction the cheaper option.  dead_merge and panel_upgrade now both call this.

    CONTRACT:
      * `tempfund` is NEWEST-FIRST (raw FMP statement order) with a positional index:
        `calc_diff`'s shift(-1) is "one period OLDER" and its rolling mean runs on the
        reversed series, and the tail() trim below drops the OLDEST rows.  Feeding an
        oldest-first frame silently inverts every diff metric.
      * `rpy` is THIS source's rows-per-year, read from the ONE classification stamped
        by fillPreReqdf (never re-derived from snapped dates -- review item 9).
      * `tempMetric_df` is the pre-initialised destination frame (initTempMets output,
        already date-snapped), carrying `date` + `source`.

    Returns the TRIMMED frame (oldest `rpy` rows dropped).
    """
    if dicts is None:
        (_preReq, _calc, BoMetric_base_dict, BoMetric_mean_dict, BoMetric_diff_dict,
         BoMetric_unity_dict, BoMetric_special_dict) = cdic.getDicts()
    else:
        (BoMetric_base_dict, BoMetric_mean_dict, BoMetric_unity_dict,
         BoMetric_diff_dict, BoMetric_special_dict) = dicts

    tempdf = pd.DataFrame()
    tempdf['date'] = tempfund['date']
    # need to lag denominator for Assets, Investment and such [determined before t]

    ratioOpCalcDicts = {**BoMetric_base_dict, **BoMetric_mean_dict, **BoMetric_unity_dict, **BoMetric_diff_dict}
    for key in ratioOpCalcDicts:
        restr = key
        strUp = ratioOpCalcDicts[key]['Upper']
        strDn = ratioOpCalcDicts[key]['Lower']
        # FLOW-SCALE CORRECTION (specialist annualization ruling, 2026-07-25).
        # A semi-annual row's flow covers 6 months, so any flow/stock or
        # stock/flow Stage-1 ratio reads ~2x (or ~0.5x) purely from the
        # reporting convention.  reporting_period decides which keys are
        # affected, which LEG the flow is on, and whether the test's threshold
        # is absolute (true annualisation) or scale-free (per-quarter basis).
        # Factor is exactly 1.0 for every unaffected key and for quarterly
        # names on the scale-free keys -> no-op.
        # Applied inside `_form_values` below, once per FORM (the ratio itself is now built
        # per form too -- see the I-5 note there).
        _ff = rp.stage1_flow_factor(key, rpy)
        # DOMAIN GUARD (sign-inversion fix, 2026-08-04).  A ratio whose adverse quantity is
        # in the DENOMINATOR inverts sign instead of failing, and where the ratio cannot be
        # rewritten in yield form the out-of-domain rows are refused here.  Declared per
        # metric in createDicts (`Guard`), predicate in calcMetrics.STAGE1_DOMAIN_GUARDS.
        #
        # THE GUARD IS APPLIED PER *FORM*, NOT ONCE FOR THE KEY, and that is a correctness
        # requirement rather than tidiness.  `ratioOpCalcDicts` above is a MERGED dict, so a key
        # living in two dicts (bookToPrice in mean+diff, currentRatio in unity+diff,
        # grossProfitMargin in mean+diff, returnOnAssets in base+diff) collapses to ONE entry --
        # the LAST one wins.  Reading the guard from the merged entry would therefore force the
        # SAME domain on a LEVEL test and a CHANGE test, and those genuinely differ:
        # `mBookToPrice` on negative equity is a real, correctly-FAILING observation that must
        # stay in the pool median, while `dBookToPrice` on negative equity is UNDEFINED (both
        # legs of equity/marketCap invert, so a rising market cap drives the diff positive and
        # a company getting MORE expensive passes a cheapness test).  Each form now reads its
        # OWN dict's `Guard`.
        #
        # THE RATIO ITSELF IS STILL BUILT FROM THE MERGED ENTRY -- deliberately unchanged.
        # `returnOnAssets` declares `netIncome/totalAssets` in the base dict but the merged
        # entry supplies FMP's `returnOnAssets` field, so the base column has ALWAYS been the
        # FMP field.  Measured near-equivalent on the panel (median ratio 1.0000, 97.3% of
        # 175,699 rows within 1%, 99.7% sign agreement), i.e. a SPEC-vs-CODE defect rather than
        # a scoring one -- but fixing it would change the basis of a Tier-S w=1.0 criterion, so
        # it is REPORTED and pinned (test_sign_conventions.test_shared_keys_...), not quietly
        # corrected here.  Guards are per-form; Upper/Lower are not. Do not "finish the job"
        # without a ruling.
        #
        # POSITION IS LOAD-BEARING: AFTER the flow factor, and BEFORE the diff -- calc_diff must
        # never difference ACROSS a refused row, and because NaN propagates through the
        # subtraction, a per-ROW level guard automatically makes the diff two-sided (NaN
        # whenever EITHER period is inadmissible), which is the honest reading.
        # BOUNDARY IMPUTATION runs AFTER the guard and is its mirror image (nan-policy.md
        # ADDENDUM A, 2026-08-05).  A guard REFUSES rows whose value is perverse; a boundary
        # FILLS rows whose value is undefined because an input was ADVERSE, with the metric's
        # own analytic limit at that input's domain edge.  Declared per FORM for the same reason
        # the guard is -- the merged `ratioOpCalcDicts` collapses a key that lives in two dicts,
        # so a level test and a change test must each read their own entry.
        # Order: guard first, then boundary -- and the boundary is now told WHICH ROWS THE GUARD
        # ADMITTED rather than being trusted to leave them alone (review finding, 2026-08-05).
        # BOTH mechanisms express refusal as NaN, so "the boundary only fills rows that are still
        # NaN" does not protect a guard-refused row -- it is precisely what would REFILL one. The
        # ordering the old comment here relied on caused the problem it claimed to prevent. Not
        # live today (no criterion declares both keys), closed before the first one does.
        def _guarded(values, spec):
            g = spec.get('Guard')
            adm = None if g is None else cm.STAGE1_DOMAIN_GUARDS[g](tempfund)
            out = values if g is None else cm.apply_domain_guard(tempfund, values, g)
            b = spec.get('Boundary')
            return out if b is None else cm.apply_boundary_imputation(tempfund, out, b,
                                                                     admissible=adm)

        # UPPER/LOWER ARE NOW READ PER *FORM*, LIKE THE GUARD (issue I-5, 2026-08-05).
        #
        # WHAT THIS FIXES, AND IT IS ONE CRITERION.  `ratioOpCalcDicts` above is a MERGED dict,
        # so a key living in two dicts collapses to ONE entry and the LAST one wins (diff).  Four
        # keys are shared -- `bookToPrice` (mean+diff), `currentRatio` (unity+diff),
        # `grossProfitMargin` (mean+diff) and `returnOnAssets` (base+diff) -- and for the first
        # THREE both forms declare the SAME Upper/Lower, so reading per-form is BIT-IDENTICAL
        # for them.  `returnOnAssets` is the exception and the reason for this change: its BASE
        # entry declares `netIncome / totalAssets` while its DIFF entry names FMP's own
        # `returnOnAssets` field, so the merge silently handed the Tier-S w = 1.0 BASE column the
        # VENDOR FIELD and the declared expression was never computed.  The defect was reported
        # in the 2026-08-04 sign-inversion pass and left in place pending a ruling; the CEO's
        # ruling (2026-08-05) is the standing one -- "compute things we can rather than using the
        # FMP" -- so the base column is now what it declares.
        # MEASURED IMPACT: the two agree closely (median ratio 1.0000, 97.3% of 175,699 rows
        # within 1%), and the sign -- which is all a `> 0` base test reads -- flips on ~26 of
        # 175,827 rows (0.015%).  So this barely moves a score, and that is the point: the change
        # is that the criterion computes what it says, not that the output improves.
        # THE DIFF FORM IS UNCHANGED and still reads the vendor field, by declaration.
        def _form_values(spec):
            """This FORM's ratio: its own Upper/Lower, the key's flow factor, then guard."""
            v = cm.calc_simpleRatio(tempfund, spec['Upper'], spec['Lower'])
            if _ff != 1.0:
                v = [(x * _ff) if x is not None else x for x in v]
            return _guarded(v, spec)

        if key in BoMetric_base_dict:
            tempMetric_df[restr] = _form_values(BoMetric_base_dict[key])
        if key in BoMetric_mean_dict:
            mrestr = "m" + restr[0].upper() + restr[1:]
            tempMetric_df[mrestr] = _form_values(BoMetric_mean_dict[key])
        if key in BoMetric_unity_dict:
            urestr = "u" + restr[0].upper() + restr[1:]
            tempMetric_df[urestr] = _form_values(BoMetric_unity_dict[key])
        if key in BoMetric_diff_dict:
            tempdf['forDiff'] = _form_values(BoMetric_diff_dict[key])
            tf = cm.calc_diff(tempdf, 'forDiff', rpy=rpy)
            drestr = "d" + restr[0].upper() + restr[1:]
            tempMetric_df[drestr] = tf

    for key1 in BoMetric_special_dict.keys():
        # `Guard` is forwarded rather than applied here: the special criteria are formulas, not
        # Upper/Lower ratios, so they never enter the loop above.  Same declaration, same
        # predicate registry -- one place to read a criterion's domain.
        tf = cm.calc_special(tempfund, key1, rpy=rpy,
                             guard=BoMetric_special_dict[key1].get('Guard'))
        tempMetric_df[key1] = tf

    #  THE VETO CHANNEL (CEO, 2026-08-07) -- computed and carried, NEVER scored.
    #  READ FROM `cdic.getVetoDict()` AND NOT FROM `dicts`, deliberately.  `dicts` is the packed
    #  SCORING 5-tuple the offline callers (dead_merge, panel_upgrade, nan_policy_report, the
    #  sign-convention tests) hand in; threading the veto dict through it would (a) change that
    #  tuple's arity at four call sites and (b) put the veto dict one unpack slot away from
    #  `BoMetric_special_dict`, which is exactly the confusion this channel exists to prevent.
    #  Reading it here means EVERY path that builds a panel builds the same veto columns, so a
    #  panel's schema never depends on which caller made it.
    #  Same `Guard` registry as the scoring criteria: the admissibility gate lives in the COLUMN,
    #  so an inadmissible row reaches `stage1_veto` as NaN and no flag condition can invert.
    for key2, _vspec in cdic.getVetoDict().items():
        #  AN ABSENT RAW INPUT OMITS THE COLUMN; IT DOES NOT PRODUCE AN ALL-NaN ONE.
        #  `ebitda` / `cashAndCashEquivalents` are capture-only additions from 2026-08-05, so the
        #  OFFLINE rebuild paths (panel_upgrade, dead_merge) can legitimately be handed a saved
        #  `cdx_df` that predates them.  Emitting NaN there would make the column PRESENT, so
        #  `stage1_veto.missing_columns` would find nothing missing, the cohort would report
        #  `applies=True`, every flag would abstain and the pool would come back with ZERO
        #  EJECTIONS -- a veto that could not run, presenting as one that found the cohort clean.
        #  Dropping it instead trips `_STALE_PANEL_NOT_APPLICABLE`, which declines that pool by
        #  name and says RE-FETCH.  See `calcMetrics._VETO_INPUTS`.
        if cm.veto_missing_inputs(tempfund, key2):
            if key2 in tempMetric_df.columns:
                tempMetric_df = tempMetric_df.drop(columns=[key2])
            continue
        tempMetric_df[key2] = cm.calc_veto(tempfund, key2, rpy=rpy,
                                           guard=_vspec.get('Guard'))

    # Drop the OLDEST rows whose YoY/diff windows have no counterpart:
    # `rpy` of them, not a fixed 4 (a semi-annual filer would otherwise
    # lose two full years of history).  Row-based site NOT on the audit's
    # list -- found in the 2026-07-25 sweep.
    if not trim:      # the replay hook, which decides the trim itself (sanitize_loaded_panel)
        return tempMetric_df
    return tempMetric_df.drop(tempMetric_df.tail(rpy).index)


#  THE DERIVED FIELDS, AND WHY THEY ARE THEIR OWN FUNCTIONS (Q-92).
#  `price`, `epsTTM` and `grahamNumber` are computed from RAW statement cells that
#  `nan_policy.refuse_impossible_cells` can refuse -- and that pass runs AFTER them, in
#  `get_fundamentals_fmp`'s loop.  So each derivation has to be callable a SECOND time, on the
#  blanked frame, and each one therefore reads the FRAME rather than the statement frames it was
#  first built from.  `restamp_derived_after_refusal` is that second call.
#
#  RE-DERIVATION RATHER THAN A DEPENDENCY TABLE: `epsTTM`'s numerator is a rolling `rpy`-row
#  sum, so one refused `netIncome` makes the metric undefined on `rpy` rows, not one.  Running
#  the same code again is correct for any dependency shape and keeps one definition of each
#  formula.  See the Q-92 block in `nan_policy` beside `record_derived_refusals`.
DERIVED_FROM_REFUSABLE = ('price', 'epsTTM', 'grahamNumber')


def stamp_price(tempfund):
    """`price` = marketCap / weightedAverageShsOut, from the frame's own columns.

    PRICE = marketCap / weightedAverageShsOut  (audit C-2 fix, 2026-07-19).

    It used to be derived as quarterly-PE * quarterly-EPS:
      fr['priceEarningsRatio'] * (inc['netIncome'] / inc['weightedAverageShsOut'])
    but FMP's QUARTERLY priceEarningsRatio is ANNUALISED -- and the basis is an ANNUALISED
    SINGLE QUARTER, `price / (4 * eps_quarter)`, NOT a trailing sum.  (An earlier version of
    this comment said "price / TTM-ish EPS": the x4 it proved is real, the TTM reading of it
    was wrong.  Established arithmetically on nine deliberately-seasonal quarters -- implied
    earnings pin to 4.00 x NI_quarter within 0.7% on all nine, while the TTM ratio swings
    0.63-1.51.  `priceEarningsRatio` and `peRatio` are bit-identical in the response, so this
    settles both.  See calcMetrics._peg_growth_defined, which depends on the same finding.)
    The EPS factor there is a SINGLE quarter, so the product came out at ~1/4 of the real share
    price.  Proven on the 2026-07-17 panel: marketCap / (price * shares) had median 3.99992 and
    69% of all 176,193 usable rows inside +-1% of exactly 4.0.

    The damage was NOT the uniform scale (z-scored metrics are invariant to it) but the Stage-1
    Tier-S UNITY test grahamNumber/price > 1, which is scale-SENSITIVE: on the same panel it
    passed 70.6% of rows on the divided price vs 13.4% on marketCap/shares -- a weight-1.0
    criterion that had degenerated into "almost everyone passes".

    marketCap and weightedAverageShsOut are both already fetched, are in the company's own
    reporting currency (so the ratio is currency-consistent) and are both as-of the statement
    period end (verified: 24 distinct marketCap values per source, no lookahead), which is
    exactly the as-of convention every price-based metric here assumes.

    +-inf (shares == 0) is normalised to NaN: an undefined price must read as MISSING to
    checkIfValidFS, which runs on tempfund before forceNumOnDf's inf->NaN sweep.

    IT READS `tempfund`, NOT `km`/`inc`, AND THAT IS THE Q-92 CHANGE.  The previous form divided
    the two ALIGNED statement frames and had to carry its own length-safety reindex for the
    positional-fallback path (a `ValueError: Length of values (7) does not match length of index
    (6)` that killed a fetch once).  Both of those inputs are ALREADY on the frame, put there by
    the same `preReq_dict` loop and by the same alignment, so dividing the frame's own columns
    is the same arithmetic with the length problem structurally absent -- and, critically, it is
    a form that can be RUN AGAIN after `refuse_impossible_cells` has blanked a cell.
    BIT-IDENTITY MEASURED, not assumed: on the two current-generation saved panels the shipped
    `price` column equals `marketCap / weightedAverageShsOut` EXACTLY (not approximately) on
    every computable row -- 60,754 of 60,754 on CUR3K 2026-08-11 and 60,853 of 60,853 on CUR3K
    2026-08-13 -- with zero rows where one is NaN and the other is not.  The three NA1_EU1
    panels do NOT satisfy it (517 of 211,504 on 2026-01-08), and that is the expected answer,
    not a counter-example: they predate the 2026-07-19 fix and carry the old PE x EPS price.
    `test_input_sanity` pins the identity on a fixture.
    """
    mcap = pd.to_numeric(tempfund.get('marketCap'), errors='coerce')
    shares = pd.to_numeric(tempfund.get('weightedAverageShsOut'), errors='coerce')
    if mcap is None or shares is None:
        return tempfund
    tempfund['price'] = (mcap / shares).replace([np.inf, -np.inf], np.nan)
    return tempfund


def stamp_graham_and_epsTTM(tempfund, rpy):
    """`grahamNumber`, `epsTTM` and `grahamUndefinedReason` for one source, at `rpy` rows/year.

    EXTRACTED from `stamp_frequency_and_graham` (Q-92, 2026-09-07) with NO behavioural change,
    so the derivation can be run a SECOND time on a frame `refuse_impossible_cells` has blanked.
    It already read only frame columns (`netIncome`, `weightedAverageShsOut`,
    `bookValuePerShare`), which is what makes the extraction free.  `rpy` is passed in rather
    than re-derived because the frequency classification is decided in exactly one place; the
    post-refusal caller reads the verdict this module stamped.

    CONTRACT (unchanged): `tempfund` is NEWEST-FIRST, the raw FMP statement order, which the
    TTM rolling sum depends on.
    """
    _ni = pd.to_numeric(tempfund.get('netIncome'), errors='coerce')
    _sh = pd.to_numeric(tempfund.get('weightedAverageShsOut'), errors='coerce')
    _bvps = pd.to_numeric(tempfund.get('bookValuePerShare'), errors='coerce')
    # tempfund is NEWEST-FIRST here (raw FMP order), so a forward-looking rolling sum on
    # the reversed series gives each row the sum of ITSELF plus the (rpy-1) older rows.
    _pair = pd.concat([_ni, _sh], axis=1)
    _pair = _pair.where(_pair.notna().all(axis=1))       # aligned rows only
    _ni_ttm = _pair.iloc[::-1, 0].rolling(int(rpy)).sum().iloc[::-1]
    _eps_ttm = _ni_ttm / _sh
    _graham = np.sqrt(22.5 * _eps_ttm.where(_eps_ttm > 0)
                      * _bvps.where(_bvps > 0))
    tempfund['grahamNumber'] = _graham.replace([np.inf, -np.inf], np.nan).values
    # EXPOSE the TTM EPS this function already computed (additive, 2026-07-29).  It is the
    # canonical trailing-year EPS on this panel -- rpy-aware, one consistent share basis, and
    # the SAME basis as `price` (marketCap/weightedAverageShsOut) -- so any consumer needing a
    # trailing P/E must use THIS rather than re-deriving it.  The pick-log's entry valuation is
    # the first such consumer; without this it would have had to duplicate the convention, and
    # a second definition of trailing EPS is exactly how two parts of this pipeline end up
    # disagreeing about the same company.  FMP's own `earningsYield` is NOT a substitute: it is
    # computed against FMP's price, not the corrected one.
    tempfund['epsTTM'] = _eps_ttm.replace([np.inf, -np.inf], np.nan).values
    # WHY each undefined Graham row is undefined (ruling Q1.3, 2026-07-26).  Graham stays a
    # NaN -> Stage-1 FAIL, but the fail now carries a REASON, per row, so the deferred CEO
    # question -- should that Tier-S w=1.0 slot be cheapness, or the
    # profitability AND asset-backing AND cheapness conjunction it actually is? -- is
    # answerable from run incidence instead of by argument.  Order matters: missing inputs
    # are reported as missing, not mislabelled as negative.
    #
    # AND A REFUSED INPUT IS A MISSING INPUT (Q-92).  When this runs the SECOND time, on the
    # frame `refuse_impossible_cells` has blanked, a row whose `bookValuePerShare` was refused
    # comes out `graham_missing_inputs` -- which is the truthful reading: the cell is absent
    # because the pass disowned it.  `graham_missing_inputs` is deliberately NOT in
    # `nan_policy.GRAHAM_ADVERSE_REASONS`, so the row abstains at the column median instead of
    # taking the adverse boundary of 0.0.  That is the CEO's abstain ruling applied to its own
    # downstream label; before this the same row read '' -- "Graham is defined" -- which was
    # false on 35 rows of each 2026-08 CUR3K panel and on 171-279 rows of the NA1_EU1 panels.
    _reason = pd.Series('', index=tempfund.index, dtype=object)
    _defined = _graham.notna()
    #  ---- PRECEDENCE, AND F-1 IS WHY IT IS THIS PRECEDENCE (review, 2026-09-07) -----------
    #  *** A REFUSED BOOK VALUE DOES NOT ERASE A NEGATIVE EPS.  The first version of this block
    #  tested `_refused` FIRST and unconditionally, on the reasoning that "on a row whose book
    #  value the pass has disowned there is no number to be adverse ABOUT".  THAT WAS WRONG, and
    #  wrong in the direction that rewards a loss-maker.  `bookValuePerShare` is the ONLY Graham
    #  input any producer refuses; `epsTTM` is built from `netIncome` / `weightedAverageShsOut`,
    #  which nothing in `nan_policy` refuses.  So on a refused row `_eps_ttm` is still a FINITE,
    #  MEASURED, NEVER-REFUSED number -- and when it is <= 0 that is an established adverse fact
    #  about the company that our own abstention on a different cell cannot unmake. ***
    #
    #  WHAT IT COST, and every flipped row was the wrong case.  `nan_policy.graham_adverse_mask`
    #  feeds `window_verdict`'s `boundary_ok`, which decides what an ALL-NaN Stage-2 window
    #  RESOLVES TO: adverse -> `BOUNDARY_LIMIT['grahamNumberToPrice'] = 0.0`, the metric FLOOR
    #  and below every observed name; not adverse -> the column MEDIAN.  So relabelling moved a
    #  loss-maker from the floor to neutral.  ("The ratio is NaN either way because `price` is
    #  refused too" is true PER ROW and beside the point -- the boundary is what the NaN
    #  resolves to.)  Stage 1 is unaffected; Stage 2 is the ranking surface.
    #  MEASURED under the SHIPPED armed configuration (2026-08-29 CUR6K / 2026-08-11 CUR3K):
    #      rows losing an adverse label     371 / 97 sources     44 / 21 sources
    #      of those, `negative_eps`              100%                 100%
    #      of those, `negative_bv`                 0                    0
    #      of those, `epsTTM` finite and <= 0    100%                 100%
    #      of those, `epsTTM` itself refused        0                    0
    #  Disarmed the same measurement gives 228 / 46 and 22 / 10, so ARMING THE BAND RAISED THIS
    #  EXPOSURE 1.6x in rows and 2.1x in sources -- the two changes compound, which is exactly
    #  the kind of interaction a per-item review does not see.  (An independent review measured
    #  383 / 100 on the same panel; the small difference is harness row-ordering, and every
    #  qualitative fact above is identical in both.)
    #
    #  THE ORDER BELOW IS NARROWER THAN "TEST `_neg_eps` FIRST", DELIBERATELY.  Hoisting
    #  `_neg_eps` above `_missing` as well would relabel an UNREFUSED row with a finite negative
    #  EPS and an absent `bookValuePerShare` from `graham_missing_inputs` to
    #  `graham_undefined_negative_eps` -- imposing the 0.0 floor on a VENDOR GAP, which is a
    #  fresh punishment of exactly the kind the CEO ruled out.  So `_missing` keeps its
    #  precedence on rows the pass did NOT touch, and only the refusal yields.  Net effect: the
    #  pre-refusal stamp is BIT-IDENTICAL to its pre-Q-92 behaviour (asserted by
    #  `test_input_sanity.test_the_reason_precedence_is_UNCHANGED_on_a_frame_with_no_refusals`).
    #
    #  On the FIRST call -- `stamp_frequency_and_graham`, before the refusal pass -- no frame
    #  carries the stamp, so `refused_fields_mask` is all-False, `_refused_input` is empty and
    #  every limb reduces to its pre-Q-92 form.
    _refused_input = pd.Series(False, index=tempfund.index)
    for _f in npol.GRAHAM_INPUT_FIELDS:
        _refused_input = _refused_input | npol.refused_fields_mask(tempfund, _f).fillna(False)
    #  `_missing` excludes the refused rows so that OUR abstention is never filed under the
    #  VENDOR's gaps -- but it keeps its precedence everywhere else, which is what makes this
    #  change inert on an unrefused frame.
    _missing = (~_defined) & (~_refused_input) & (_eps_ttm.isna() | _bvps.isna())
    #  the established, never-refused adverse fact -- it beats the refusal
    _neg_eps = (~_defined) & (~_missing) & _eps_ttm.notna() & (_eps_ttm <= 0)
    _refused = (~_defined) & (~_missing) & (~_neg_eps) & _refused_input
    _neg_bv = ((~_defined) & (~_missing) & (~_neg_eps) & (~_refused) & (_bvps <= 0))
    _reason[_missing.fillna(False).values] = 'graham_missing_inputs'
    _reason[_neg_eps.fillna(False).values] = 'graham_undefined_negative_eps'
    _reason[_refused.fillna(False).values] = npol.GRAHAM_REASON_INPUT_REFUSED
    _reason[_neg_bv.fillna(False).values] = 'graham_undefined_negative_bv'
    tempfund['grahamUndefinedReason'] = _reason.values
    return tempfund


def restamp_derived_after_refusal(tempfund, source_col='source', date_col='date'):
    """Re-derive every field computed from a refusable raw cell.  Returns (frame, extra report).

    CALLED IMMEDIATELY AFTER `nan_policy.refuse_impossible_cells`, and the two must stay
    adjacent: everything between them would be reading a derived value the pass has disowned.

    The returned frame carries the re-derived values and the `sanityRefusedFields` stamp for any
    derived cell that went NaN; the returned report is those cells in the pass's own report
    shape, for the caller to concatenate.  Recording them there is not bookkeeping -- it is what
    keeps `nan_policy.refusal_restore_map` able to hand `data_quality` PASS 1 the pre-refusal
    value, without which a blanked `price` SUPPRESSES a prefix deletion that would otherwise
    have happened.

    `rpy` is READ from the frame's own frequency stamp rather than re-classified.  Re-running
    `rp.classify_source` here would be a second classification of one source -- the defect
    `stamp_frequency_and_graham`'s "THE ONE CLASSIFICATION" note exists to prevent -- and it
    would additionally be WRONG, because by this point `utils.setDatesToQuarterly` has snapped
    the dates and a semi-annual filer can look quarterly once snapped.
    """
    if tempfund is None or not len(tempfund):
        return tempfund, pd.DataFrame([], columns=npol._SANITY_REPORT_COLS)
    _pre = tempfund[[c for c in DERIVED_FROM_REFUSABLE if c in tempfund.columns]].copy()
    _freq = (tempfund[rp.FREQ_COLUMN].iloc[0]
             if rp.FREQ_COLUMN in tempfund.columns and len(tempfund) else rp.UNKNOWN)
    tempfund = stamp_price(tempfund)
    tempfund = stamp_graham_and_epsTTM(tempfund, rp.rows_per_year(_freq))
    extra = npol.record_derived_refusals(tempfund, _pre, DERIVED_FROM_REFUSABLE,
                                         source_col=source_col, date_col=date_col)
    return tempfund, extra


def _nearest_quarter_start(period_end):
    """Start of the calendar quarter whose END is nearest each period-end date.  A 52/53-week
    quarter ending 2023-10-01 belongs to Jul-Sep (2023-07-01), not Oct-Dec."""
    pe = pd.DatetimeIndex(pd.to_datetime(period_end, errors='coerce'))
    q = pd.PeriodIndex(pe, freq='Q')
    prev_end = (q - 1).to_timestamp(how='end').normalize()
    cur_end = q.to_timestamp(how='end').normalize()
    use_prev = np.asarray((pe - prev_end).days) < np.asarray((cur_end - pe).days)
    return pd.DatetimeIndex(np.where(use_prev, (q - 1).to_timestamp(), q.to_timestamp()))


def resolve_quarter_collisions(tempfund, date_col='date', pe_col='periodEndDate'):
    """Make one source's snapped quarter dates unique.  Returns (frame, n_resnapped, n_dropped).

    `utils.setDatesToQuarterly` FLOORS the period end, so a fiscal quarter ending a few days into
    the next calendar quarter lands on the same date as the real next quarter and leaves a hole
    before it (ENS: 2023-10-01 twice, 2023-04-01 missing).  These are two DIFFERENT quarters, so
    dropping one is wrong: measured on the 2026-09-01 CUR6K panel (177 colliding sources), keep-
    latest-filed raised the calendar-gap refusals from 30 to 46 while re-snapping cut them to 1.
    RULE: only a source that collides is re-snapped, to the quarter whose end is nearest its
    `periodEndDate` (non-colliding sources keep their dates); a collision that survives that is
    collapsed to the row with the latest `fillingDate`, then `periodEndDate`, then frame order.
    Kept rows keep their index and are re-ordered by the new date in the frame's own direction
    (newest-first at fetch, ascending on a saved panel).  Idempotent: no collision, no change.
    """
    if tempfund is None or date_col not in tempfund.columns or len(tempfund) < 2:
        return tempfund, 0, 0
    if not pd.to_datetime(tempfund[date_col], errors='coerce').duplicated().any():
        return tempfund, 0, 0
    if pe_col not in tempfund.columns:      # nothing to re-snap from; dropping a twin is worse
        return tempfund, 0, 0
    out = tempfund.copy()
    n_dropped = 0
    #  1. A RESTATED duplicate (same period end, filed twice) keeps its latest filing first.
    _pe = pd.to_datetime(out[pe_col], errors='coerce')
    if (_pe.notna() & _pe.duplicated(keep=False)).any():
        kept = pd.Series(True, index=out.index)
        sub = out[_pe.notna()]
        kept.loc[sub.index] = _latest_filing_mask(sub, _pe[_pe.notna()], pe_col)
        kept = kept.values
        n_dropped += int((~kept).sum())
        out = out[kept]
    old = pd.to_datetime(out[date_col], errors='coerce')
    if not old.duplicated().any():
        return out, 0, n_dropped
    #  2. Re-date to the nearest quarter end, but never INVENT a collision (two rows sharing a
    #  new date must already have shared their old one -- a mid-quarter filer can otherwise map
    #  two real quarters onto one date): rows in an invented collision keep their old date,
    #  until none is left.  Adopted only if it then REDUCES the collisions.
    n_resnapped = 0
    new = pd.Series(_nearest_quarter_start(out[pe_col]), index=out.index)
    new = new.where(new.notna(), old)
    for _ in range(len(out)):
        _g = pd.DataFrame({'n': new, 'o': old})
        _bad = _g.groupby('n')['o'].transform('nunique') > 1
        if not _bad.any():
            break
        new = new.where(~(_bad & (new != old)), old)
    if new.duplicated().sum() < old.duplicated().sum():
        n_resnapped = int((new != old).sum())
        out[date_col] = new.values
        _pe = pd.to_datetime(out[pe_col], errors='coerce')
        _asc = bool(old.iloc[0] <= old.iloc[-1])
        out = out.iloc[np.lexsort((_pe.values, new.values))[::1 if _asc else -1]]
    #  3. Whatever still collides keeps its latest filing.
    dates = pd.to_datetime(out[date_col], errors='coerce')
    if dates.duplicated().any():
        kept = _latest_filing_mask(out, dates, pe_col)
        n_dropped += int((~kept).sum())
        out = out[kept]
    return out, n_resnapped, n_dropped


def _latest_filing_mask(frame, by, pe_col):
    """True on the row to keep per value of `by`: latest `fillingDate`, then period end, then
    frame order."""
    key = pd.DataFrame({
        'd': pd.Series(by, index=frame.index).values,
        'f': (pd.to_datetime(frame['fillingDate'], errors='coerce').values
              if 'fillingDate' in frame.columns else pd.NaT),
        'p': (pd.to_datetime(frame[pe_col], errors='coerce').values
              if pe_col in frame.columns else pd.NaT),
        'o': np.arange(len(frame))}, index=frame.index)
    keep = (key.sort_values(['d', 'f', 'p', 'o'], na_position='first', kind='mergesort')
               .drop_duplicates('d', keep='last').index)
    return frame.index.isin(keep)


_DROPPED = object()
#  the per-ROW raw inputs of each derived field (stamp_price / stamp_graham_and_epsTTM)
_DERIVED_INPUTS = {'price': ('marketCap', 'weightedAverageShsOut'),
                   'epsTTM': ('netIncome', 'weightedAverageShsOut'),
                   'grahamNumber': ('netIncome', 'weightedAverageShsOut', 'bookValuePerShare'),
                   'grahamUndefinedReason': ('netIncome', 'weightedAverageShsOut',
                                             'bookValuePerShare')}


def _keep_saved_stage1_rows(full, saved, n_buildable, n_dropped, refused_dates=()):
    """The rebuilt Stage-1 rows of one source, with EXACTLY as many rows as the saved Stage-1.

    `full` is the untrimmed rebuild (newest-first, one row per cdx row).  The fetch trimmed the
    oldest `rpy` rows of the UNPRUNED history; a saved frame was pruned afterwards, so a fresh
    trim would cut a further year (08-11: 001230.KS 9 -> 5 rows).  Rows the rebuild can compute
    (`n_buildable`, the newest) come from the rebuild; any older row the saved Stage-1 had is
    kept with its SAVED values (its windows reached into the pruned history), matched from the
    oldest end, under the rebuilt date.  `n_dropped` collision rows are subtracted.
    """
    if saved is None or not len(saved):
        return full.head(max(0, n_buildable))
    k = max(0, min(len(full), len(saved) - int(n_dropped)))
    out = full.head(k).copy()
    n_old = k - max(0, n_buildable)
    if n_old > 0:
        cols = [c for c in out.columns if c in saved.columns and c not in ('date', 'source')]
        _pos = [out.columns.get_loc(c) for c in cols]
        out.iloc[k - n_old:, _pos] = saved.iloc[len(saved) - n_old:][cols].values
        #  STRICT: a kept saved row whose date carries a NEW refusal cannot keep values computed
        #  from the refused cell, and the criterion -> field mapping is not one-to-one, so the
        #  whole row's metrics go NaN (the row and its date stay).
        if len(refused_dates):
            _old = out.index[k - n_old:]
            _hit = _old[pd.to_datetime(out.loc[_old, 'date']).isin(pd.to_datetime(
                pd.Series(list(refused_dates))))]
            out.loc[_hit, cols] = np.nan
    return out


def _restamp_like_fetch(pre, post, rpy, row_dropped):
    """The derived re-stamp on a SAVED source, adopting only what the fetch would change.

    A saved frame is data-quality-pruned, so its oldest rpy-1 rows have lost the history their
    TTM sum was taken over at fetch; re-deriving there blanks epsTTM/grahamNumber the fetch
    kept.  So: re-derive on the pre-refusal frame (`base`) and the refused one (`post`), take
    `post` only where the refusal moved it, and keep the saved value elsewhere.  After a
    collision drop the fetch re-derives the TTM fields, so `base` is taken on rows whose window
    is complete in this frame.  Both frames NEWEST-FIRST, same rows.  Returns (frame, report).
    """
    cols = [c for c in DERIVED_FROM_REFUSABLE + ('grahamUndefinedReason',) if c in post.columns]
    saved = pre[cols].copy()
    base, _ = restamp_derived_after_refusal(pre.copy())
    new, _ = restamp_derived_after_refusal(post.copy())
    ref = saved.copy()
    if row_dropped:
        full = np.arange(len(pre)) < len(pre) - (int(rpy) - 1)
        ref.loc[full, cols] = base.loc[full, cols].values
    out = post.copy()
    #  a row whose OWN input to `c` was just refused follows the re-derivation even where the
    #  pruned window already left `base` NaN (otherwise the saved value would survive)
    def _hit(fields):
        m = pd.Series(False, index=post.index)
        for f in fields:
            m |= (npol.refused_fields_mask(post, f).fillna(False).astype(bool)
                  & ~npol.refused_fields_mask(pre, f).fillna(False).astype(bool))
        return m
    for c in cols:
        a, b = base[c], new[c]
        moved = (~((a == b) | (a.isna() & b.isna()))
                 | (_hit(_DERIVED_INPUTS.get(c, ())) & b.isna()))
        out[c] = ref[c].where(~moved, b)
    #  recorded against the REFUSED frame, as the fetch does, so a cell the primary pass already
    #  refused (e.g. `price`) is not reported twice
    extra = npol.record_derived_refusals(out, post[cols], DERIVED_FROM_REFUSABLE)
    return out, extra


def _splice_rebuilt_stage1(bm, new_bm, touched):
    """`bm` with each touched source's rows replaced by its rebuilt rows.  UNTOUCHED ROWS KEEP
    THEIR INDEX LABELS AND POSITIONS (fix 2026-12-15): the old splice concatenated with
    `ignore_index` and then `reset_index`, so every untouched Stage-1 row was relabelled.

    A rebuilt source with the SAME row count as before (the normal case:
    `_keep_saved_stage1_rows` keeps the saved count) is written IN PLACE, onto its old labels.
    One whose count changed (a dropped quarter collision) keeps its old labels for as many
    rows as it still has and takes fresh labels past the frame's maximum for any extra; the
    source block then sits where the source first appeared, as before.
    """
    rebuilt = gdg.forceNumOnDf(pd.concat(new_bm, ignore_index=True))
    bm = bm.copy()
    if not bm.index.is_unique:
        bm = bm.reset_index(drop=True)
    pieces, in_place = [], True
    _next = (int(bm.index.max()) + 1 if len(bm) and pd.api.types.is_integer_dtype(bm.index)
             else len(bm))
    for src, r in rebuilt.groupby('source', sort=False):
        old_idx = bm.index[bm['source'] == src]
        r = r.reindex(columns=bm.columns)
        if len(r) == len(old_idx):
            r.index = old_idx
        else:
            in_place = False
            extra = max(0, len(r) - len(old_idx))
            r.index = list(old_idx[:len(r)]) + list(range(_next, _next + extra))
            _next += extra
        pieces.append(r)
    #  A TOUCHED SOURCE WHOSE REBUILD IS EMPTY (review F2: `_keep_saved_stage1_rows` returns 0
    #  rows when its collision drops eat every Stage-1 row) is absent from `rebuilt`, so the
    #  in-place branch would keep its STALE saved rows.  Such a splice is not in place: the
    #  general branch below drops every touched source's saved rows, as the old code did.
    if set(touched) - set(rebuilt['source'] if len(rebuilt) else []):
        in_place = False
    if in_place:
        #  Same labels, same positions: drop the old rows, concat the rebuilt ones (dtypes unify
        #  exactly as the old concat did), and put every row back where it was.
        _idx = [i for r in pieces for i in r.index]
        return pd.concat([bm.drop(index=_idx)] + pieces).reindex(bm.index)
    order = {s: i for i, s in enumerate(pd.unique(bm['source']))}
    pos = pd.Series(np.arange(len(bm)), index=bm.index)
    out = pd.concat([bm[~bm['source'].isin(touched)]] + pieces)
    #  Sort by (source's first appearance, then original position; new rows last in-source).
    _p = pos.reindex(out.index).fillna(len(bm)).values
    _o = out['source'].map(order).fillna(len(order)).values
    return out.iloc[np.lexsort((_p, _o))]


def sanitize_loaded_panel(dmdic, verbose=True):
    """Apply the fetch-time ingest hygiene to a SAVED panel (the `-loadbometric` path).

    A replay used to score the saved frames as they were, so rules added since the panel's
    fetch never ran on it (the 2026-10-05 replay of 09-01 printed no INPUT SANITY line; this
    hook refuses 1,125 cells over 89 sources on that panel, derived `grahamNumber` included).
    Same order as the fetch: quarter collisions, then `refuse_impossible_cells`, then the
    derived re-stamp (`_restamp_like_fetch`).  Every source this changes has its Stage-1 rows
    REBUILT from the corrected frame with `build_bometric_rows`, so Stage-1 and Stage-2 read the
    same cells, keeping the saved row count (`_keep_saved_stage1_rows`: the frame is
    data-quality-pruned, so a fresh trim would cut a further year).  Untouched sources are left
    bit-identical.  New refusals are APPENDED to `inputSanityRefusals` (the restore map
    `data_quality` reads); fetch-time entries of re-dated sources are re-keyed to the new dates.
    Idempotent: a second call changes nothing.  Returns (dmdic, touched sources); the caller
    must recompute the Stage-1 baselines (`getAves2`) when the set is non-empty.
    """
    cdx = dmdic.get('cdx_df')
    bm = dmdic.get('BoMetric_df')
    if cdx is None or not len(cdx) or 'source' not in cdx.columns:
        return dmdic, set()
    if not cdx.index.is_unique:
        cdx = cdx.reset_index(drop=True)
    pos = pd.Series(np.arange(len(cdx)), index=cdx.index)
    prior = dmdic.get('inputSanityRefusals')
    prior = (prior.copy() if isinstance(prior, pd.DataFrame)
             else pd.DataFrame([], columns=npol._SANITY_REPORT_COLS))
    _norm = npol._normalise_refusal_date

    #  1. QUARTER COLLISIONS (saved frame is ASCENDING per source; row order is irrelevant here)
    coll_src = set(cdx.loc[cdx.duplicated(['source', 'date'], keep=False), 'source'])
    replaced, rekey, dropped, n_rs, n_dr = {}, {}, {}, 0, 0
    for src in coll_src:
        g = cdx[cdx['source'] == src]
        g2, rs, dr = resolve_quarter_collisions(g)
        if not (rs or dr):
            continue
        n_rs, n_dr = n_rs + rs, n_dr + dr
        if dr:
            dropped[src] = dr
        occ, m = {}, {}
        for i, d in zip(g.index, g['date']):
            k = (_norm(d), occ.get(_norm(d), 0))
            occ[_norm(d)] = k[1] + 1
            m[k] = _norm(g2.at[i, 'date']) if i in g2.index else _DROPPED
        rekey[src] = m
        replaced[src] = g2
        pos.loc[g2.index] = np.sort(pos.loc[g2.index].values)   # keep g2's new row order
    if replaced:
        cdx = pd.concat([cdx[~cdx['source'].isin(replaced)]] + list(replaced.values()))
        cdx = cdx.iloc[np.argsort(pos.loc[cdx.index].values, kind='stable')]
    if rekey and len(prior):
        _keep, _dates = [], []
        _occ = (pd.to_numeric(prior['occ'], errors='coerce').fillna(0) if 'occ' in prior.columns
                else pd.Series(0, index=prior.index))
        for s, d, o in zip(prior['source'].astype(str), prior['date'], _occ):
            nd = (rekey[s].get((_norm(d), int(o)), _norm(d)) if s in rekey else _norm(d))
            _keep.append(nd is not _DROPPED)
            _dates.append(nd)
        prior = prior.assign(date=_dates)[_keep]
        prior.loc[prior['source'].isin(rekey), 'occ'] = 0

    #  2. REFUSAL on the whole panel (idempotent: an already-refused cell cannot fire again)
    #  THE SHARE-COUNT WITNESS IS THE FETCH'S, NOT THE PRUNED PANEL'S (fix 2026-12-15).  At
    #  fetch the price-scale witness measured each row against the ticker's median over its
    #  WHOLE history; `data_quality` has since deleted a prefix of some histories, so the
    #  median re-derived here differs and the replay refused cells the fetch accepted (MTVA 8
    #  dates, PTAL.L 2017-10-01 on the 12-15 panel).  Three cases:
    #    * the panel carries the fetch's medians -> use them (panels fetched after this fix);
    #    * it does not, but it PROVES the witness ran at fetch (the refusal report has the
    #      `level` column, added with the armed band on 2026-09-07) -> skip the witnessed band
    #      only; the fetch already applied it on the full history, and the floor still runs;
    #    * neither (older panels) -> the rule postdates the fetch, so run it in full: strict.
    #  Read from the RAW saved report, not from `prior`: `prior` defaults to an empty frame
    #  built from today's columns (which include `level`), so a panel with no report -- or a
    #  None one -- would otherwise "prove" the witness ran and skip it.
    _wstats = dmdic.get(npol.SHARE_COUNT_WITNESS_STATS_KEY)
    _raw_rep = dmdic.get('inputSanityRefusals')
    _witness_ran = ((isinstance(_raw_rep, pd.DataFrame) and 'level' in _raw_rep.columns)
                    or npol.SANITY_REFUSAL_LEVEL_COLUMN in cdx.columns)
    _w_kw = ({'witness_stats': _wstats} if _wstats
             else {'witness_available': not _witness_ran})
    cdx_pre = cdx
    cdx, rep = npol.refuse_impossible_cells(cdx, verbose=False, **_w_kw)
    refused_src = set(rep['source'].astype(str)) if len(rep) else set()
    touched = set(replaced) | refused_src

    #  3. DERIVED RE-STAMP and STAGE-1 REBUILD, touched sources only, NEWEST-FIRST
    reps = [rep] if len(rep) else []
    new_cdx, new_bm = [], []
    if touched:
        dd = cdic.getDicts()
        packed = (dd[2], dd[3], dd[5], dd[4], dd[6])
        bm_cols = list(bm.columns) if bm is not None else list(
            utils.initBoMetric_fromDict()['BoMetric_df'].columns)
        for src, g in cdx[cdx['source'].isin(touched)].iloc[::-1].groupby('source', sort=False):
            tf = g.reset_index(drop=True)
            _rpy = rp.rows_per_year(tf[rp.FREQ_COLUMN].iloc[0]
                                    if rp.FREQ_COLUMN in tf.columns else rp.UNKNOWN)
            if src in refused_src or src in dropped:
                tf, extra = _restamp_like_fetch(cdx_pre.loc[g.index].reset_index(drop=True),
                                                tf, _rpy, src in dropped)
                if len(extra):
                    reps.append(extra)
            new_cdx.append(tf.iloc[::-1].set_index(g.index[::-1]))
            tmp = pd.DataFrame(columns=bm_cols)
            tmp['date'] = tf['date'].values
            tmp['source'] = src
            full = build_bometric_rows(tf, tmp, _rpy, dicts=packed, trim=False)
            _rd = {d for r in reps if len(r)
                   for d in r.loc[r['source'].astype(str) == src, 'date']}
            new_bm.append(_keep_saved_stage1_rows(
                full, bm[bm['source'] == src] if bm is not None else None,
                len(tf) - int(_rpy), dropped.get(src, 0), refused_dates=_rd))
        cdx = pd.concat([cdx[~cdx['source'].isin(touched)]] + new_cdx)
        cdx = cdx.iloc[np.argsort(pos.loc[cdx.index].values, kind='stable')]
        if bm is not None:
            bm = _splice_rebuilt_stage1(bm, new_bm, touched)
    new_rep = (pd.concat(reps, ignore_index=True) if reps
               else pd.DataFrame([], columns=npol._SANITY_REPORT_COLS))
    out = dict(dmdic)
    out['cdx_df'] = cdx
    if bm is not None:
        out['BoMetric_df'] = bm
    out['inputSanityRefusals'] = (pd.concat([prior, new_rep], ignore_index=True)
                                  if len(new_rep) else prior)
    if verbose:
        print('INPUT SANITY (load path): %d cell(s) newly refused across %d source(s); '
              'QUARTER COLLISIONS: %d source(s), %d row(s) re-snapped, %d dropped; Stage-1 '
              'rows rebuilt for %d source(s).'
              % (len(new_rep), int(new_rep['source'].nunique()) if len(new_rep) else 0,
                 len(replaced), n_rs, n_dr, len(touched)), flush=True)
    return out, touched


def stamp_frequency_and_graham(tempfund, conflicts=None):
    """Stamp `reportingFrequency` and the in-pipeline `grahamNumber` (+ undefined reason).

    `conflicts`: optional list.  Any period-vs-cadence disagreement found for THIS source is
    appended (source, by_period, by_cadence) so the fetch can report a run-level total, and is
    ALSO stamped into the frame (rp.FREQ_CONFLICT_COLUMN) so it survives to the saved panel.
    Defaults to None = collect nothing, which is what the offline callers
    (panel_upgrade / dead_merge) want and keeps their behaviour unchanged.

    EXTRACTED from fillPreReqdf (2026-07-27) with NO behavioural change, so the OFFLINE
    panel-upgrade path (baseline_tools/panel_upgrade.py, which rebuilds Stage-1 from a
    SAVED cdx_df rather than from raw statements) executes THIS function rather than a
    replica of it.  The dead-merge module already had to replicate the Stage-1 metric loop
    and that replication is the module's own stated drift risk; this is the same class of
    risk and it is avoidable here, so it is avoided.

    CONTRACT (unchanged from the in-line version):
      * `tempfund` is NEWEST-FIRST -- the raw FMP statement order.  Both the TTM rolling
        sum and `date`-cadence classification depend on it.
      * `tempfund['date']` still holds RAW period-end dates at the live call site
        (setDatesToQuarterly runs AFTER).  The offline caller can only offer SNAPPED
        dates, which is a documented approximation, not a different code path.
      * index must be positional/aligned with the frame's own rows (the live frame is
        freshly built, so RangeIndex).
    Returns the same frame, mutated in place and returned for call-site clarity.
    """
    # GRAHAM NUMBER, computed in-pipeline (review H2 fix, 2026-07-25).
    #
    # FMP's quarterly `grahamNumber` is sqrt(22.5 * EPS_QUARTERLY * BVPS), i.e. HALF the
    # published sqrt(22.5 * EPS_ANNUAL * BVPS) -- proven on the 2026-07-17 panel:
    #   median( FMP graham / sqrt(22.5 * netIncomePerShare_q * bookValuePerShare) )
    #     = 1.0000 with 79.5% of 110,264 rows inside 1%, versus 0.5000 against the
    #     4x-EPS (annualised) form.
    # With `price` fixed to the real share price, the weight-1.0 Tier-S UNITY test
    # `grahamNumber/price > 1` therefore went from 2x too LOOSE (70.6% pass on the old
    # divided price) to 2x too STRICT (13.4%); calibrated is ~42-43%.  Rescaling FMP's
    # field would work numerically, but computing the number outright is the honest fix
    # and removes the dependency on an undocumented FMP convention that could change.
    #
    # EPS_ttm = netIncome_ttm / weightedAverageShsOut(current row), NOT the sum of four
    # quarterly netIncomePerShare values: each quarter's per-share figure uses its OWN
    # share count, so summing them mixes share bases, whereas one TTM earnings total over
    # the current share count is a single consistent basis -- and it is the SAME basis as
    # `price` (marketCap/weightedAverageShsOut) that this ratio is compared against.
    #
    # TTM sums are taken over the SAME set of rows for both inputs (the ttm_aligned_sums
    # convention): a row's TTM is NaN unless all 4 of its trailing quarters are present,
    # so a gap yields "not computable" rather than a 3-quarter sum masquerading as a year.
    #
    # Graham is UNDEFINED for negative earnings or negative book value (the sqrt has no
    # real root and the screen is a value floor for profitable, asset-backed firms), so
    # EPS_ttm <= 0 or BVPS <= 0 -> NaN.  NaN, not 0: Stage-1 scores NaN as a FAIL of this
    # criterion, which is the correct reading of "no Graham floor exists here"; a 0 would
    # be a real computed value that happens to fail.
    #
    # SEMI-ANNUAL -- RESOLVED (2026-07-25): the trailing window is `rpy` rows, so an
    # H1/H2 filer sums its 2 rows for a true 12-month EPS instead of 4 rows / 24 months.
    # THIS TICKER's reporting frequency, decided at ingest.  `period` is authoritative
    # and is present from this fetch onward (fix 14); the date-cadence fallback covers
    # a frame without it.  A semi-annual filer's 2 rows already span 12 months, so its
    # EPS_ttm must sum 2 rows, not 4 -- summing 4 built a 24-month 'annual' EPS and
    # inflated its Graham number by ~sqrt(2), which is exactly the N1 over-pass.
    # ============ THE ONE CLASSIFICATION (review item 9, 2026-07-26) ============
    # Decided HERE and nowhere else, because this is the earliest point where both best
    # signals exist: tempfund['date'] still holds the RAW period-end dates
    # (utils.setDatesToQuarterly has not run yet -- it is further down this function) and
    # `period` is the authoritative fiscal label straight off the income statement.
    #
    # It is STAMPED INTO THE FRAME (rp.FREQ_COLUMN) so every downstream consumer READS this
    # verdict instead of deriving its own: Stage-1, Stage-2, the forensics, the moat,
    # reviewReference and the PIT reproduction all go through rp.frequency_by_source, which
    # prefers this column.  Three sites used to decide independently and two of them could
    # DISAGREE -- snapping moves a period end by up to ~92 days, so a semi-annual filer can
    # look quarterly once snapped (282 sources carry colliding snapped quarters).
    #
    # AND IT IS THE ONE PLACE THE CONFLICT WATCHDOG CAN SEE ANYTHING (fix, 2026-07-31).  This
    # call used to pass neither `conflicts` nor `source`, so rp.classify_source had nowhere to
    # record a period-vs-cadence disagreement -- and the universe-wide banner site (postBo)
    # cannot detect one either, because frequency_by_source short-circuits on the stored
    # verdict this very line writes.  Net effect: the module's self-described "STANDING GUARD"
    # reported zero because NOTHING LOOKED, not because there was nothing to find.  This is
    # the earliest and only point holding BOTH raw signals, so it is where the check belongs.
    # The verdict is stamped beside the frequency so it survives the pickle to postBo.
    _src_t = (str(tempfund['source'].iloc[0])
              if 'source' in tempfund.columns and len(tempfund) else None)
    _conf_t = []
    _freq_t = rp.classify_source(
        dates=tempfund['date'] if 'date' in tempfund.columns else None,
        period_values=(list(tempfund['period']) if 'period' in tempfund.columns
                       else None),
        conflicts=_conf_t, source=_src_t)
    tempfund[rp.FREQ_COLUMN] = _freq_t
    tempfund[rp.FREQ_CONFLICT_COLUMN] = rp.encode_conflict(_conf_t)
    if conflicts is not None:
        conflicts.extend(_conf_t)
    #  THE GRAHAM / epsTTM DERIVATION LIVES IN `stamp_graham_and_epsTTM` (Q-92), because it has
    #  to be runnable a SECOND time after `nan_policy.refuse_impossible_cells` blanks one of its
    #  inputs.  Extracted with no behavioural change; the classification above stays here,
    #  because it must happen exactly once and only this call site holds both raw signals.
    return stamp_graham_and_epsTTM(tempfund, rp.rows_per_year(_freq_t))

def getFsData_fmp(ticker, period, limit, baseurl, api_key,compyear, tickersfailed, lenfail,datefail,emptyfail,
                  dead_path=False, http_get=None, malformedfail=None):
    """Fetch the 5 statement endpoints for one ticker and apply the gates.

    dead_path : forwarded to testForAPIFaults_fmp -- on the DELISTED-ENTITY
        ingestion path it BYPASSES the datefail gate (F-A) and RELAXES the >=16q
        lenfail gate (F-B) so dead names are not silently dropped.  Default False
        keeps the live path bit-for-bit.
    http_get : optional injected HTTP getter for offline testing.  When None (the
        LIVE overnight fetch path), it defaults to gdg.safe_http_get -- a bounded
        (timeout + retry/backoff) getter -- so a single stalled/hung FMP endpoint
        cannot hang the ~12h run.  This is BEHAVIOUR-PRESERVING on the happy path:
        safe_http_get returns the SAME requests.Response for a healthy 200 (only a
        10s timeout is added, which a healthy endpoint never trips), so parsed
        fundamentals are byte-identical to the old bare requests.get.  On a
        persistent timeout/connection-error or a retryable 5xx/429 that survives
        retries, safe_http_get hands back a FAILING Response (status_code in the
        400-599 failcodes, or a _FailedResponse(599)); the existing failcode gate
        then records the ticker as a normal fetch failure (tickersfailed) and the
        loop CONTINUES to the next ticker -- it never raises/aborts the run.
    """
    if http_get is None:
        http_get = gdg.safe_http_get
    failcodes = list(range(400, 600))
    failbool, whyfail, outdic = ft.testForAPIFaults_fmp(failcodes,compyear,ticker,period,limit,baseurl,api_key,
                                                        dead_path=dead_path, http_get=http_get)
    if failbool:
        tickersfailed.append(ticker)
        if whyfail == 'datefail':
            datefail.append(ticker)
        elif whyfail == 'lenfail':
            lenfail.append(ticker)
        elif whyfail == 'emptyfail':
            emptyfail.append(ticker)
            #  ALSO recorded when the body was MALFORMED rather than empty (see failTests), so
            #  the exclusion list treats it as transient, not as a 90-day vendor data gap.
            if malformedfail is not None and outdic.get('malformed_body'):
                malformedfail.append(ticker)
        km, fr, inc, bs, cf = -37707, -1, -1, -1, -1
    else:
        km = outdic['km'] #pd.DataFrame.from_dict(resp_km.json())
        fr = outdic['fr'] #pd.DataFrame.from_dict(resp_fr.json())
        inc = outdic['inc'] #pd.DataFrame.from_dict(resp_inc.json())
        bs = outdic['bs'] #pd.DataFrame.from_dict(resp_bs.json())
        cf = outdic['cf'] #pd.DataFrame.from_dict(resp_cf.json())

    return km, fr, inc, bs, cf, tickersfailed, lenfail, datefail, emptyfail

def initTempMets(dfcols,cdxcols,datevec,ticker):
    tempMetric_df = pd.DataFrame(columns=dfcols)
    tempfund = pd.DataFrame(columns=cdxcols)
    tempfund['date'] = datevec
    tempfund['source'] = ticker
    tempMetric_df['date'] = datevec
    tempMetric_df['source'] = ticker

    return tempfund, tempMetric_df