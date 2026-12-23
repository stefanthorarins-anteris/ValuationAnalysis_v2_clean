import calcMetrics as cm
import calcScore as cs
import createDicts as cdic
import meanBars as mb
import nan_policy as npol
import getData_gen as gdg
import category_order as cato
import list_order as lo
import price_room
import postBoRank as pbr
import reporting_period as rp
import forensicFlags as ff
#  Imported for the FORENSIC DATA-GAP charge into the ad-hoc penalty bucket (CEO, 2026-08-16),
#  which runs BEFORE Stage-2 -- the M-score display decoration still happens in `Sbocker` after
#  ranking, and this import does not move it.
import detectManipulation as dm
import pandas as pd
import requests
import openpyxl
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.styles import Font
from datetime import datetime, timedelta
from tqdm import tqdm
from sklearn.linear_model import LinearRegression
import numpy as np
import math
import warnings

# Suppress FutureWarning about DataFrame concatenation with empty/all-NA entries
warnings.filterwarnings('ignore', message='.*concatenation with empty or all-NA entries.*')


def generalTopN(finalBoRank_df, bands, topn, warn=True):
    """The frame the GENERAL top-N is taken from -- `head(topn)` of the result IS that list.

    When currency data is present the general top-N is the General band (>$300M), i.e.
    postRank[marketCap_usd>300e6].head(topn), so the deliverables match the banded partition.
    When banding is absent OR currency is still pending, behaviour is UNCHANGED (byte-identical
    to before): the general top-N stays postRank.head(topn), so nothing wrong ships before the
    field flows.

    Factored out of createPresentation (2026-08-04) because the industry counter has to count
    THE SAME twenty names the deck presents.  A second copy of this selection would be a
    concentration report about a list nobody sees the moment the two drifted -- so there is one
    selection, and the counter reads it with `warn=False` (the same warning printed twice for
    one run is noise, and the reporting caller is not the one that would be shrinking a list).
    """
    if bands and not bands.get('currency_pending', True):
        _gb = (bands.get('bands') or {}).get('General')
        if _gb is not None and not _gb.empty:
            # The General band is pre-capped at the MCAP_BANDS General head_N (=20). If a
            # caller ever requests MORE than that (ntopxlsx > 20), keying the list off the
            # band would SILENTLY shrink the general list -- so fall back to the unbanded
            # head(topn) and warn LOUDLY instead. No effect today (ntopxlsx == 20 == cap).
            if topn > len(_gb):
                if warn:
                    print(f"WARNING: createPresentation topn={topn} exceeds General-band size "
                          f"{len(_gb)} (MCAP_BANDS General cap); using unbanded "
                          f"postRank.head({topn}) to avoid silently shrinking the general "
                          f"list.", flush=True)
            else:
                return _gb
    return finalBoRank_df


def _diag_newest_rows(df, n=3):
    """The most recent `n` rows of a per-source frame, for a PRINT-ONLY diagnostic.

    WHY THIS IS NOT THE STRICT SORT (review L4, 2026-07-31).  The audit-C5 fix replaced
    `head(n)` -- which cannot raise -- with the forensic `_toNewestFirst`, whose
    `pd.to_datetime(s)` has NO `errors='coerce'`.  A single unparseable date in the first
    source's rows therefore raised ValueError inside `postBoWrapper`'s diagnostic block, which
    is unguarded, aborting Stage-2 and every deliverable.  Making a LOG LINE able to kill the
    run is a strictly worse defect than the mislabelling it fixed.

    The strict sort is deliberately NOT loosened: it backs the Beneish/Montier YoY shifts,
    where an unparseable date SHOULD fail loudly rather than sort as NaT.  Coercion belongs
    HERE, in the diagnostic -- and that distinction is now expressed by the policy argument
    to the shared helper (rp.ON_BAD_DATE_COERCE vs rp.ON_BAD_DATE_RAISE) instead of by which
    of two look-alike helpers the site happened to call.

    Falls back to the original `head(n)` if even the coerced sort fails, so the diagnostic
    degrades to "possibly mis-ordered" rather than to "no run".
    """
    try:
        return rp.to_newest_first(df, rp.ON_BAD_DATE_COERCE).head(n)
    except Exception:
        return df.head(n)


def _fmt4(v):
    """`"{:.4f}"` of a number, or the string 'NaN' for anything that is not one.

    Exists because `"{:.4f}".format(None)` raises TypeError and FMP genuinely returns
    `"beta": null` / `"price": null` on many non-US listings (review item 5, 2026-07-31).  bool
    is excluded deliberately: it is an int subclass, and a boolean price is corrupt data, not a
    number.  NaN in, 'NaN' out -- the column's existing sentinel, so nothing downstream changes.
    """
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 'NaN'
    try:
        if v != v:                      # NaN
            return 'NaN'
        return "{:.4f}".format(v)
    except (TypeError, ValueError):
        return 'NaN'


def _one_mean_score(df, source, col):
    """The single `col` value for `source`, or None when it is absent / duplicated / NaN.

    Replaces `df[df['source'] == s][col].isna().item()` + `.item()`, which raises ValueError on
    a zero-row OR multi-row selection (issuer clones give multi-row) and KeyError when the
    column is missing.  Returning None lets the caller emit the 'NaN' sentinel instead of
    aborting the stage (review item 5, 2026-07-31).
    """
    try:
        if df is None or col not in getattr(df, 'columns', []):
            return None
        sel = pd.to_numeric(df.loc[df['source'] == source, col], errors='coerce').dropna()
        if len(sel) != 1:
            return None                 # absent (0) or ambiguous (>1) -- both are 'NaN'
        return float(sel.iloc[0])
    except Exception:
        return None


def _pool_of_sources(general_scores, carve):
    """{source: the ONE pool label that scores it} -- 'general', then each carve-out cohort.

    Used to STAMP the pool on charges that are raised once per name over the union of every
    pool (forensic gap, negative equity), so the evidence CSV's per-(pool, source) totals
    reconcile with the score.  The carve is a strict partition today; if it ever stops being
    one, the FIRST pool wins and the name is still charged once.
    """
    out = {}
    try:
        for s in list(general_scores['source']):
            out.setdefault(s, 'general')
        if carve is not None:
            for lab, cs in (carve.get('cohorts') or {}).items():
                for s in list(cs['source']):
                    out.setdefault(s, lab)
    except Exception:
        pass
    return out


#  ---- NEGATIVE EQUITY IS A SCORED PENALTY (Stefán, 2026-12-15) ------------------------------
#  `moatIdentifier` flags book equity <= 0 in its window, but moatScore is merged AFTER the
#  ranking, so the flag reached the deck and never the rank (PBYI sat at #7 carrying it).  It
#  now charges the ad-hoc bucket, from the SAME window helper the moat note reads, so the deck
#  note and the charge cannot disagree.
#
#  THE WINDOW is the moat's: the newest 20 QUARTERS (5 years), scaled to rows-per-year.
#  THE AMOUNT, in bucket points (1 point = -0.01 AggScore):
#      points = BASE + PER_SHARE * (periods <= 0 / measured periods) + NEWEST * [newest <= 0]
#  BASE 5 (-0.05): ANY insolvent period in five years costs more than DDI's growth charge
#    (-0.04, two places), the largest single data-gap charge in routine use; one period is
#    already a statement about the balance sheet, not a data gap.
#  PER_SHARE 10: scaled by how much of the window was insolvent -- an all-insolvent window
#    adds -0.10.
#  NEWEST 10: insolvent TODAY adds -0.10 on top.
#  So the range is -0.05 (one old quarter) to -0.25 (insolvent throughout and now).  -0.25 is
#  ~18 top-20 neighbour gaps (median 0.0135 on 12-15) and ~65% of the median-to-#20 distance:
#  a currently insolvent name needs a very large lead to stay on the shortlist, but it is a
#  soft veto, not an ejection.  Strict by Stefán's standing rule ("I'm more afraid of the
#  filter being too soft").  The measured effect on the 12-15 run is in the report.
NEG_EQUITY_WINDOW_QUARTERS = 20
NEG_EQUITY_BASE_POINTS = 5.0
NEG_EQUITY_SHARE_POINTS = 10.0
NEG_EQUITY_NEWEST_POINTS = 10.0
CHECK_NEGATIVE_EQUITY = 'solvency:negative_equity'


def negative_equity_window(cdx_newest_first, n):
    """What the moat window says about book equity: (n_nonpos, n_measured, newest_nonpos,
    nonpos_dates).  `cdx_newest_first` is ONE source's rows, newest first; `n` the window in
    ROWS.  NaN equity is neither positive nor counted as measured; a NaN newest row is not
    'insolvent today' (absence is not insolvency)."""
    eq = pd.to_numeric(cdx_newest_first['totalStockholdersEquity'], errors='coerce').head(n)
    nonpos = (eq <= 0)
    dates = (cdx_newest_first['date'].head(n)[nonpos.values]
             if 'date' in cdx_newest_first.columns else pd.Series(dtype=object))
    return (int(nonpos.sum()), int(eq.notna().sum()),
            bool(len(eq) and eq.iloc[0] <= 0), dates)


def negative_equity_points(n_nonpos, n_measured, newest_nonpos):
    """Bucket points for the window (0.0 when no period was <= 0).  Monotone: never falls as
    more periods are insolvent or when the newest one is."""
    if n_nonpos <= 0 or n_measured <= 0:
        return 0.0
    share = min(1.0, float(n_nonpos) / float(n_measured))
    return (NEG_EQUITY_BASE_POINTS + NEG_EQUITY_SHARE_POINTS * share
            + (NEG_EQUITY_NEWEST_POINTS if newest_nonpos else 0.0))


def contribute_negative_equity_points(cdx_df, pool_of, penalty_book, freq_map=None,
                                      verbose=True):
    """Charge every scored name whose moat window shows book equity <= 0.  ONE charge per
    name, pool stamped from `pool_of`.  BUFFERED and committed only after the loop, so a raise
    leaves the book untouched (the caller declares the check unmeasured).  Returns the
    per-name frame of charged names."""
    cols = ['source', 'pool', 'n_nonpos', 'n_measured', 'newest_nonpos', 'points']
    if penalty_book is None or cdx_df is None or not len(cdx_df) or not pool_of:
        return pd.DataFrame(columns=cols)
    if freq_map is None:
        freq_map = rp.frequency_by_source(cdx_df)
    sub_all = cdx_df[cdx_df['source'].isin(set(pool_of))]
    pending, rows, failed = [], [], []
    for symb, g in sub_all.groupby('source', sort=False):
        #  PER-NAME CONTAINMENT, as in `moatIdentifier`: an unparseable date costs THIS name's
        #  judgement (declared below), never the other names' charges.
        try:
            g = rp.to_newest_first(g, rp.ON_BAD_DATE_RAISE)
            n = rp.scale_window(NEG_EQUITY_WINDOW_QUARTERS, rp.rows_per_year(freq_map, symb))
            k, m, newest, dates = negative_equity_window(g, n)
        except Exception as _e:
            failed.append('%s (%s)' % (symb, type(_e).__name__))
            continue
        pts = negative_equity_points(k, m, newest)
        if pts <= 0:
            continue
        why = ('book equity <= 0 in %d of %d measured period(s) of the %d-period moat window '
               '(latest %s)%s -- insolvency on the balance sheet, charged %.2f point(s)'
               % (k, m, n, pd.Timestamp(dates.iloc[0]).strftime('%Y-%m-%d') if len(dates)
                  else '?', '; NEGATIVE IN THE NEWEST PERIOD' if newest else '', pts))
        pending.append((symb, why, pts, pool_of.get(symb)))
        rows.append({'source': symb, 'pool': pool_of.get(symb), 'n_nonpos': k,
                     'n_measured': m, 'newest_nonpos': newest, 'points': pts})
    for symb, why, pts, pool in pending:
        penalty_book.add(symb, CHECK_NEGATIVE_EQUITY, why, pts, pool=pool)
    if failed:
        penalty_book.declare_unmeasured(
            CHECK_NEGATIVE_EQUITY,
            'the negative-equity window could not be read for %d name(s), which are NOT '
            'charged this run: %s' % (len(failed), ', '.join(failed[:20])))
    out = pd.DataFrame(rows, columns=cols)
    if verbose:
        print('NEGATIVE-EQUITY PENALTY: %d of %d scored name(s) charged (%d insolvent in the '
              'newest period); %.1f points total, worst %.1f = %.2f AggScore.'
              % (len(out), len(pool_of), int(out['newest_nonpos'].sum()) if len(out) else 0,
                 float(out['points'].sum()) if len(out) else 0.0,
                 float(out['points'].max()) if len(out) else 0.0,
                 -0.01 * float(out['points'].max()) if len(out) else 0.0), flush=True)
    return out


def _resolve_dollarvol_floor(as_of=None, dollarvol_floor='auto'):
    """The $/day floor THIS scoring pass may apply, or None.  See `postBoWrapper`.

    A module-level function rather than four lines inline, so the decision can be exercised
    without standing a scoring run up -- the first cut's guard was a source scan precisely
    because the decision was not reachable, and a source scan is what let the defect through.
    """
    if dollarvol_floor == 'auto':
        import carveOut as _co_floor
        return _co_floor.DOLLAR_VOLUME_FLOOR_USD if as_of is None else None
    return dollarvol_floor


def postBoWrapper(dmdic, as_of=None, dollarvol_floor='auto'):
    """Scoring orchestration.  as_of (default None) threads the point-in-time date D
    from Sbocker through Stage-1 (simpleScore_fromDict) and Stage-2
    (postBoScoreRanking).  as_of=None -> live behaviour, BIT-FOR-BIT unchanged.

    `dollarvol_floor` -- whether THIS run may apply the $1M/day traded-value floor.
    `'auto'` (default) decides from `as_of`; an explicit value, INCLUDING None, always wins.
    See the resolution block below for why this is a parameter and not a test on `as_of`.
    """
    import sys
    import numpy as np

    #  --- WHETHER THIS RUN MAY APPLY THE $1M/DAY TRADED-VALUE FLOOR -------------------
    #  *** THE FIRST CUT PUT THE OPT-IN UNCONDITIONALLY INSIDE THIS FUNCTION AND CALLED THAT
    #  THE LOOKAHEAD GUARD.  IT IS NOT ONE: `postBoWrapper` IS ITSELF A POINT-IN-TIME ENTRY
    #  POINT (reviewer, 2026-08-24). ***  `carveOut.dollar_volume_frame` reads whatever volAvg
    #  profile capture is NEWEST ON DISK -- today's liquidity -- so a re-entrant
    #  scoring a past or date-filtered panel would screen it on a fact from the future, and
    #  the thing that contaminates is the backtest that measures whether the filter works.
    #  `meanBars._prior_streaks` already recorded the re-entrancy in as many words
    #  ("postBoWrapper is the production seam but it is ALSO re-entered by the offline
    #  research"); the fact was available and the first cut failed to carry it into the guard.
    #
    #  THREE REACHABLE PIT PATHS, AND `as_of` ONLY CLOSES THE FIRST:
    #    1. `Sbocker.main` passes `as_of` straight through, and `-asof YYYY-MM-DD` is a
    #       documented production flag (see `configuration.getDataFetchConfiguration`, which
    #       describes it as "run the pipeline as-of that past date (survivorship-safe PIT
    #       universe)").  `as_of is not None` -> OFF.
    #    2. `backtest_ols_analysis.run_ols_analysis` and
    #    3. `portfolio._get_top_symbols` -- the latter is what `Sbocker` invokes when
    #       `portfoliotestyear > 0` -- both build a temp dmdic over a DATE-FILTERED panel and
    #       call with `as_of=None`.  No value of `as_of` can distinguish them from a live run,
    #       so they pass `dollarvol_floor=None` EXPLICITLY.  That is the whole reason this is
    #       a parameter rather than a one-line test on `as_of`.
    #    (SYMBOLS, NOT LINE NUMBERS, and that is an enforced house rule --
    #     `test_structural_guards.test_NO_comment_in_the_scoring_files_cites_a_LINE_NUMBER`.
    #     The first cut of this block cited six line numbers and broke it; a cite corrected
    #     from 209 to 229 was stale within 308 hours, which is the case that set the rule.)
    #
    #  NOT CLOSED HERE, AND DELIBERATELY: `normalized_analysis.run_normalized_pipeline` and the
    #  `baseline_tools` re-entrants (`run_corrected_current`, `industry_attribution`,
    #  `nan_policy_report`) score TODAY's panel and exist to reproduce or A/B the live run, so
    #  today's liquidity is the right question for them and the floor stays ON.
    _dv_floor = _resolve_dollarvol_floor(as_of, dollarvol_floor)
    if dollarvol_floor == 'auto':
        _why = ('as_of is None -> treated as LIVE' if as_of is None
                else 'as_of=%s -> point-in-time, floor withheld' % (as_of,))
    else:
        _why = 'caller passed dollarvol_floor=%r explicitly' % (dollarvol_floor,)
    if _dv_floor:
        print("TRADED-VALUE FLOOR: ON at $%.0f/day (%s). The reading is TODAY's volAvg "
              "capture, so this is a statement about liquidity NOW." % (float(_dv_floor), _why),
              flush=True)
    else:
        print("TRADED-VALUE FLOOR: OFF (%s). This scoring pass is NOT screened on today's "
              "liquidity -- which is correct for a point-in-time or date-filtered panel, and "
              "is NOT a finding that the pool is liquid." % _why, flush=True)

    #  VENDOR REPAIRS (CEO, 2026-12-23) -- BEFORE ANYTHING READS THE PANEL.  Figures the company's
    #  own other figures prove wrong are corrected on a copy, which replaces the frames in `dmdic`,
    #  so scores, filters, pages and saved results all read one panel.  The saved Bometric panel
    #  keeps the vendor's figures.  `vendor_repairs.run` never raises: a failure is loud and the
    #  panel stays as it was.  The profile (today's share count) is only for a live run.
    _vendor_cdx = dmdic.get('cdx_df', pd.DataFrame())
    try:
        import vendor_repairs as _vrp
        _vrp.run(dmdic, as_of=as_of, profile_map=None if _dv_floor else {})
    except Exception as _vre:
        print('!!! VENDOR REPAIRS COULD NOT RUN (%s: %s) -- the vendor\'s figures are used as '
              'they are.' % (type(_vre).__name__, _vre), flush=True)
    
    # Diagnostic: Check input data BEFORE any calculations
    print("\n" + "="*60, flush=True)
    print("DIAGNOSTIC: postBoWrapper input data check (BEFORE score calculation)", flush=True)
    print("="*60, flush=True)
    
    bmdf = dmdic['BoMetric_df']
    bmav = dmdic.get('BoMetric_ave', {})
    # UNEXERCISED OPTION, KEPT DELIBERATELY (marked 2026-08-02).  `bmda` is
    # `BoMetric_dateAve` -- the PER-DATE median baseline -- and it is threaded all the way
    # into `calcScore.simpleScore_fromDict` as a positional parameter that the function body
    # NEVER REFERENCES: Stage-1 scores every metric against the FULL-PERIOD median
    # (`BoMetric_ave`) only, so no per-date baseline reaches any score today.  This is
    # capability, not a defect, and it is NOT removed: the CEO has an open item about wiring
    # it up (a per-date baseline is what makes the Stage-1 score point-in-time rather than
    # full-sample), and deleting the plumbing would mean rebuilding it. The marker exists so
    # the next reader does not spend time working out whether it is live -- it is not.
    bmda = dmdic.get('BoMetric_dateAve', pd.DataFrame())
    cdx_df = dmdic.get('cdx_df', pd.DataFrame())
    n = dmdic.get('nrScorePeriods', 8)
    
    # Check BoMetric_df
    if bmdf.empty:
        print("ERROR: BoMetric_df is EMPTY!", flush=True)
    else:
        print(f"BoMetric_df shape: {bmdf.shape} (rows, columns)", flush=True)
        print(f"BoMetric_df unique sources: {bmdf['source'].nunique() if 'source' in bmdf.columns else 'NO SOURCE COLUMN'}", flush=True)
        if 'source' in bmdf.columns:
            first_source = bmdf['source'].iloc[0]
            print(f"BoMetric_df first source: {first_source}", flush=True)
            # Show sample rows for first source -- the MOST RECENT three.  Same audit-C5
            # defect as the cdx_df block below (NOT on the audit's list -- found in the same
            # sweep): BoMetric_df is stored OLDEST-first, so head(3) labelled the three oldest
            # periods "first 3".  Fixed in lockstep so both halves of this diagnostic block
            # mean the same thing; a block where one sample is newest-first and the other
            # oldest-first is worse than either.
            first_source_data = _diag_newest_rows(
                bmdf[bmdf['source'] == first_source], 3)
            print(f"Sample rows for {first_source} (3 MOST RECENT periods, newest first):",
                  flush=True)
            numeric_cols_sample = first_source_data.select_dtypes(include=[np.number]).columns[:5]
            if len(numeric_cols_sample) > 0:
                print(first_source_data[['date', 'source'] + list(numeric_cols_sample)].to_string(), flush=True)
        # Check for NaN in numeric columns
        numeric_cols = bmdf.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            nan_pct = (bmdf[numeric_cols].isna().sum() / len(bmdf) * 100).round(1)
            print(f"\nBoMetric_df NaN percentage in numeric columns (first 5):", flush=True)
            for col, pct in list(nan_pct.head(5).items()):
                print(f"  {col}: {pct}%", flush=True)
    
    # Check cdx_df
    if cdx_df.empty:
        print("\nERROR: cdx_df is EMPTY!", flush=True)
    else:
        print(f"\ncdx_df shape: {cdx_df.shape} (rows, columns)", flush=True)
        print(f"cdx_df unique sources: {cdx_df['source'].nunique() if 'source' in cdx_df.columns else 'NO SOURCE COLUMN'}", flush=True)
        if 'source' in cdx_df.columns:
            first_source = cdx_df['source'].iloc[0]
            print(f"cdx_df first source: {first_source}", flush=True)
            # Show sample rows for first source -- the MOST RECENT three (audit C5, fixed
            # 2026-07-31).  cdx_df is stored OLDEST-first, so head(3) printed the three
            # OLDEST quarters under the label "first 3": on the 07-17 panel that meant
            # ~2020 rows presented as the newest data.  This is the line the CEO reads at
            # 3am to judge whether the fetch actually picked up the current quarter, so
            # showing the oldest rows made it actively misleading rather than merely
            # cosmetic.  _diag_newest_rows sorts by PARSED date (coercing, and never raising --
            # see review L4), so the orientation is right whichever way the rows arrive.
            first_source_data = _diag_newest_rows(
                cdx_df[cdx_df['source'] == first_source], 3)
            print(f"Sample rows for {first_source} (3 MOST RECENT periods, newest first):",
                  flush=True)
            key_cols = ['date', 'source', 'marketCap', 'freeCashFlow', 'price', 'totalAssets']
            available_cols = [col for col in key_cols if col in first_source_data.columns]
            if len(available_cols) > 0:
                print(first_source_data[available_cols].to_string(), flush=True)
    
    # Check BoMetric_ave (could be dict, Series, or DataFrame)
    if bmav is None:
        print("\nWARNING: BoMetric_ave is None!", flush=True)
    elif isinstance(bmav, pd.DataFrame):
        if bmav.empty:
            print("\nWARNING: BoMetric_ave DataFrame is empty!", flush=True)
        else:
            print(f"\nBoMetric_ave DataFrame shape: {bmav.shape}", flush=True)
            print(f"BoMetric_ave columns: {list(bmav.columns[:5])}", flush=True)
    elif isinstance(bmav, pd.Series):
        if bmav.empty:
            print("\nWARNING: BoMetric_ave Series is empty!", flush=True)
        else:
            print(f"\nBoMetric_ave Series length: {len(bmav)}", flush=True)
            print(f"BoMetric_ave sample values (first 10):", flush=True)
            for idx, val in bmav.head(10).items():
                print(f"  {idx}: {val}", flush=True)
    elif isinstance(bmav, dict):
        if not bmav:
            print("\nWARNING: BoMetric_ave dict is empty!", flush=True)
        else:
            print(f"\nBoMetric_ave dict has {len(bmav)} keys", flush=True)
            print(f"BoMetric_ave sample values (first 10):", flush=True)
            for key, val in list(bmav.items())[:10]:
                print(f"  {key}: {val}", flush=True)
    else:
        print(f"\nBoMetric_ave type: {type(bmav)}", flush=True)
    
    print("="*60 + "\n", flush=True)
    sys.stdout.flush()
    
    # FREQUENCY MAP FROM cdx_df, not from BoMetric_df (review S3, 2026-07-26).
    # `period` is the authoritative frequency signal and it lands in cdx_df ONLY --
    # BoMetric_df never carries it by design (createDicts preReq fields do not reach
    # it).  Stage-1 was therefore the ONE consumer still deriving frequency from date
    # cadence while Stage-2, the forensics, the moat and reviewReference all used
    # `period`: two sources of truth for the same per-ticker decision, already
    # disagreeing on 2 names (KXIN, OBI.L) and set to diverge properly from the first
    # fetch that carries the field.  Passing the cdx-derived map makes Stage-1 read the
    # same answer as everything downstream.
    # THE UNIVERSE-WIDE FREQUENCY / CONFLICT BANNER (restored, ship-gate item 3, 2026-07-27).
    # verbose=True is LOAD-BEARING and independent of whether Stage-1 consumes the map:
    # this is the run's ONLY universe-wide frequency readout and the only place the
    # period-vs-cadence conflict list + CSV are emitted.  Both pre-ship reads call it "the
    # first thing to read after the fetch".  It got silenced when the map was threaded into
    # Stage-1 with verbose defaulted off, and the Q2 ruling then made Stage-1's use of the
    # map a no-op on the score -- so the wiring's only surviving effect had been to hide
    # the banner.  Keep the call and keep it loud.
    # CSV WRITING IS ENABLED HERE AND NOWHERE ELSE (fix, 2026-07-31): this is the run's
    # UNIVERSE-WIDE read, so it is the one entitled to write the shared
    # ReportingFrequencyConflicts_<date>.csv artifact.
    # The other verbose callers (postBoRank's top-100, calcScore, detectManipulation) run on
    # narrower pools and would clobber this artifact with a shorter list.  The conflict is now
    # detected even though this call is served from the stored ingest verdict, because
    # frequency_by_source decodes the stamped rp.FREQ_CONFLICT_COLUMN -- before that fix this
    # banner could only ever report zero, whatever the data said.
    _freq_map = rp.frequency_by_source(dmdic.get('cdx_df'), verbose=True, csv=True)

    # ONE RUN = ONE SET OF NaN-POLICY COUNTS (review finding, 2026-08-05).  `POLICY_COUNTS`
    # accumulates ACROSS POOLS on purpose -- postBoScoreRanking runs once per pool -- but it was
    # never cleared, so a process that scores twice (the backtest harness, the tuner, a test
    # session, the two arms of the acceptance report) reported the first run's conversions again
    # in the second.  Cleared HERE because postBoWrapper is exactly once per run.
    npol.reset_counts()

    # PEG'S SIGN-CROSSING SUBSTITUTION IS GONE.  THIS CALL IS A RETAINED NO-OP (CEO ruling,
    # 2026-09-03) -- and this comment said the opposite for a day, which is why it is rewritten
    # rather than trimmed.
    #
    # WHAT IT USED TO DO (2026-08-05 to 2026-09-03).  A growth rate computed from a NEGATIVE base
    # is not a growth rate, so a row whose earnings crossed zero took the POOL's median growth
    # rate instead -- neither credit nor penalty, no tuned constant -- and that median is
    # cross-sectional, which is why the call sat here rather than in `calc_special`.
    #
    # WHAT REPLACED IT.  The CEO ruled: "refuse it -- score as fail like every other undefined
    # criterion", because a loss-to-profit crossing is exactly when a PEG is least meaningful and
    # most flattering.  `peg_local`'s domain check is now `prev > 0` rather than `prev != 0`, so a
    # crossing row is already NaN when it arrives here and fails at Stage-1 on the path every
    # other undefined criterion takes.  `calcMetrics.PEG_CROSSING_SUBSTITUTION` and
    # `peg_pool_median_growth` survive as DEPRECATED structure that production no longer calls.
    #
    # SO NOTHING ON THIS LINE IS A CROSS-SECTIONAL BASELINE ANY MORE, and no pooled value is
    # computed for it: the audit-H-1 argument that used to justify the position no longer applies
    # to this call (it still applies to `BoMetric_ave` above, which is untouched).
    #
    # THE CALL AND ITS POSITION STAY ANYWAY, deliberately.  It is retained for API compatibility
    # with its two call sites (here and `baseline_tools/depth_sensitivity.py`), it prints one line
    # per run saying the substitution is disabled, and `test_nan_policy` pins BOTH that it appears
    # exactly once in this file and that it appears before Stage-1 scores the panel -- so anyone
    # reviving a cross-sectional baseline lands on the seam that was already reasoned about
    # instead of inventing a second one.  It no longer mutates `bmdf`.
    bmdf, _peg_stats = cm.substitute_peg_crossing(bmdf, dmdic.get('cdx_df'),
                                                 freq_map=_freq_map, verbose=True)

    # bmda is passed but UNUSED inside simpleScore_fromDict -- see the note at its assignment.
    BoScore_df = cs.simpleScore_fromDict(bmdf, bmav, bmda, n, as_of=as_of,
                                        freq_map=_freq_map)

    # --- MEAN-BAR FAILSAFE BAND (register C-12, CEO 2026-08-06) ----------------
    # The seven `mean` criteria are scored against STORED CONSTANTS since C-12, which is
    # what removes the sample-dependence and the pooled-median lookahead -- but a constant
    # cannot notice that the world moved.  So the run MEASURES each bar's realised pass
    # rate on the population Stage-1 actually scored and WRITES IT DOWN.
    # IT NEVER CHANGES A BAR, and that is the design, not a limitation: a bar that re-fits
    # itself to hold a pass rate IS the pooled median with a longer time constant.
    # HERE, and not in the emission block below, because this is the one place the FULL
    # post-manual-elimination panel is in memory -- the cohorts and the top-100 are
    # selected samples, and a bar judged on a selected sample is judged on the selection.
    # ONCE per run: postBoWrapper runs exactly once, the same reason npol.reset_counts()
    # sits above.  Best-effort inside meanBars; it cannot abort the run.
    _mean_dict = cdic.getDicts()[3]
    mb.emit_calibration(
        bmdf,
        {'m' + k[0].upper() + k[1:]: _mean_dict[k]['Sign'] for k in _mean_dict},
        universe=(dmdic.get('universe') or dmdic.get('tickerfilter') or 'unknown'),
        #  THE ONLY OPT-IN IN THE REPO (2026-08-06).  This is the production scoring seam, so
        #  this is the one report allowed to advance or seed the breach-streak hysteresis.
        #  Every offline/research caller reaches `emit_calibration` through its default
        #  `streak_participant=False` and therefore cannot chain a streak off a research panel
        #  -- see meanBars._prior_streaks for the `_unknown`-basename hole this closes.
        streak_participant=True)

    # --- Phase-1 cohort carve-out (BEFORE the head(100) selection) -------------
    # Partition the full BoScore-ranked universe into a GENERAL pool + three
    # disjoint side-cohorts (REITs / Mining / investment vehicles) and apply a
    # gentle $25M market-cap floor uniformly.  The MAIN shortlist is drawn ONLY
    # from the general pool; each cohort is ranked with the SAME machinery and
    # presented as a labeled side-list.  This only changes WHICH names feed each
    # ranking -- the ranking (and its as_of/live behaviour) is unchanged.
    #
    # ROBUSTNESS (critical path): the carve-out must NEVER be able to destroy the
    # main deliverable.  The partition is wrapped so a failure falls back to the
    # legacy BoScore_df.head(100) (original, no-carve behaviour); the MAIN ranking
    # + resdic are built FIRST, fully independent of the cohorts; and the
    # side-lists run afterwards in a per-cohort guarded best-effort block, so a
    # small/degenerate cohort (e.g. qcut on ~10 names) can crash at most its own
    # side-list -- never the general ranking that already succeeded.
    carve = None
    #  Did the PRE-veto short-pool warning already fire?  Read by the post-veto re-check
    #  below so a pool that was short before the veto is not warned about twice with the
    #  same number, while a pool the VETO shortened is always reported.
    _short_warned = False
    try:
        import carveOut as co
        #  `_dv_floor` is resolved at the top of this function, where `as_of` is in scope --
        #  see the long note there.  `partition_universe` itself still defaults the floor OFF,
        #  so the three offline carve callers (refit, the depth grid, the tuner) are untouched.
        carve = co.partition_universe(BoScore_df, cdx_df, dmdic.get('Tickers_df'),
                                      mcap_floor=25e6, cohort_head=25,
                                      dollarvol_floor=_dv_floor,
                                      #  THE PRODUCTION RUN, AND THE ONLY CALLER THAT SAYS
                                      #  SO (register Q-93).  `replay_label=None` is what
                                      #  claims `DedupSurvivorReport_<date>.csv` and
                                      #  `CurrencyFloorFlips_<date>.csv`; every offline/PIT
                                      #  caller inherits the default and writes under
                                      #  `output/replay/` instead, so the file named for
                                      #  the run describes the run.  On 2026-09-01 ten
                                      #  replay passes overwrote this file and the last one
                                      #  won.
                                      replay_label=None)
        general_scores = carve['general']
        gp_count = len(general_scores)
        diag = carve['diagnostics']
        #  Do not CLAIM the floor in the headline unless it actually fired. When
        #  reportedCurrency has not flowed, no name has a known USD market cap and the floor
        #  excludes nothing by design (gating, 2026-08-06); saying "after cohorts + $25M
        #  floor" would then be the banner asserting a filter that was never applied.
        _floor_claim = ("$25M floor" if diag.get('floor_enforced', True)
                        else "$25M floor NOT ENFORCED (currency pending)")
        print(f"CARVE-OUT: general pool = {gp_count} names after cohorts + {_floor_claim} "
              f"(REIT={diag['n_REIT']}, Mining={diag['n_Mining']}, Materials={diag.get('n_Materials', 0)}, "
              f"FIN1_Vehicle={diag['n_InvestmentVehicle']}, "
              f"FIN2_Manager={diag.get('n_FinManager', 0)}, "
              f"FIN3_BalanceSheet={diag.get('n_BalanceSheetFin', 0)}, "
              f"EnergyShipping={diag.get('n_EnergyShipping', 0)}, "
              f"below_floor={diag['n_below_floor']}, unknown_mcap_kept={diag['n_unknown_mcap']})",
              flush=True)
        if gp_count < 100:
            _short_warned = True
            print(f"CARVE-OUT WARNING: general pool has only {gp_count} names (<100); "
                  f"top-100 selection is short -- top-20 may not fully fill.", flush=True)
    except Exception as e:
        # LOUD FALLBACK. The carve-out/dedup IS the deliverable's integrity guarantee
        # (no issuer duplicates; 0 Basic-Materials / financials in the general pool). A
        # SILENT fallback is itself a defect: on 2026-07-13 it shipped legacy un-carved
        # output that looked like a carved deliverable and nobody noticed. Keep the
        # safety net (never crash the pipeline) but make a fallback IMPOSSIBLE to mistake
        # for success: full traceback + an unmistakable banner on BOTH stdout and stderr.
        import traceback
        banner = (
            "\n" + "!" * 78 + "\n"
            "!!! CARVE-OUT/DEDUP DID NOT RUN -- SHIPPING LEGACY UN-CARVED TOP-100 !!!\n"
            "!!! The general pool is NEITHER de-duped NOR sector-carved this run:  !!!\n"
            "!!!   expect issuer/share-class duplicates AND Basic-Materials /       !!!\n"
            "!!!   financials leaking into the general top-100.                     !!!\n"
            f"!!! Cause: {type(e).__name__}: {e}\n"
            "!!! DO NOT treat this output as a carved deliverable.                  !!!\n"
            "!!! On a live fetch run the panel is already saved (Bometric_*.pickle,  !!!\n"
            "!!!   unless -savebometric 0): fix the cause, then re-run with          !!!\n"
            "!!!   -loadbometric. No re-fetch is needed.                             !!!\n"
            + "!" * 78 + "\n")
        # stderr first (survives stdout redirection and tqdm progress-bar noise).
        print(banner, file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        print(banner, flush=True)
        traceback.print_exc(file=sys.stdout)
        carve = None
        general_scores = BoScore_df
        gp_count = len(general_scores)

    # --- STAGE-1 RED-FLAG VETO (CEO, 2026-08-05) -- FLAG DEFAULT OFF -----------
    # Ejects a name that persistently fails ANY of five solvency / earnings-reality flags,
    # BEFORE the head(100) and head(25) cuts, on THE GENERAL POOL ONLY (CEO, 2026-08-07 --
    # two of the five flags are structurally undefined on the carve-out cohorts; the measured
    # per-cohort rates and the overruled all-pools argument are in `stage1_veto`).  The
    # mechanism, the five flags, the `<=1 of 8` fail definition and why it is not `psbrfilter`
    # are in `stage1_veto` too.
    # THE COHORT CALLS BELOW ARE STILL MADE, and deliberately: `stage1_veto.VETO_POOLS` -- not
    # this caller -- decides scope, and each cohort call returns its frame UNCHANGED plus a
    # report carrying `applies=False` and the reason.  Dropping the calls would leave the
    # cohorts absent from `veto_reports`, which reads as "the veto did not run at all" rather
    # than "the veto is out of scope here", and would put the scope decision in two places.
    # WITH THE FLAG OFF THIS IS A NO-OP and the pipeline is bit-identical -- `apply_veto` returns
    # its input frame unchanged, so the `try` below cannot alter a shipped run today.
    # GUARDED like the carve-out, and for the same reason: the veto must never be able to destroy
    # the main deliverable.  A failure (e.g. an older panel with no `uInterestCoverage` column)
    # degrades to the UN-VETOED pool with a loud warning, never to a crash.
    #  --- THE AD-HOC PENALTY BUCKET (CEO, 2026-08-10) ---------------------------------
    #  ONE book per run, filled by the veto layer (which is the only thing that currently
    #  raises contributions) and handed to EVERY Stage-2 pool below.  It is created OUTSIDE
    #  the try so that a veto failure leaves an EMPTY book rather than an undefined name --
    #  a run with no veto has no data-gap findings, which is the honest state, and Stage-2
    #  then scores a zero penalty column rather than no column at all.
    import adhoc_penalty as ap
    penalty_book = ap.PenaltyBook()

    #  --- CHARGE A NAME WE CANNOT PRICE (CEO ruling; wired 2026-08-24) -----------------
    #  CEO, verbatim: *"they should be punished for not having this data ... No metric makes
    #  sense if not relative to a price."*  The backtest half of that ruling is already
    #  shipped; this is the live half.
    #
    #  *** WHAT "CANNOT RELIABLY PRICE" WAS SCOPED TO, AND WHY IT IS THIS AND NOT SOMETHING
    #  WIDER.  This charge is deliberately NARROW: it is exactly the set the $1M/day
    #  traded-value floor COULD NOT JUDGE -- `dollarVolume_usd` is NaN because the name has
    #  no profile price, no trading currency, no resolvable FX rate or no volAvg capture at
    #  all.  Three properties make it the right scope:
    #    * IT IS DISJOINT FROM THE FLOOR BY CONSTRUCTION.  The floor acts on a KNOWN value
    #      below $1M/day; this acts on NO value.  No name can be both, so this cannot become
    #      a second liquidity floor and cannot double-charge the first one.
    #    * IT IS NOT A LIQUIDITY TEST.  It says nothing about how much the name trades -- it
    #      says the price INPUT is absent, which is the CEO's own criterion.  The floor keeps
    #      these names (absence is not illiquidity, see carveOut.partition_universe), so
    #      without this charge a name we cannot price at all ranks EXACTLY as if it had
    #      cleared the floor.  That is the hole this closes, and it is the floor's own hole.
    #    * IT DOES NOT OVERLAP THE IMPUTATION LADDER.  That ladder (postBoRank) measures how
    #      much of a name's Stage-2 WEIGHT was filled with a neutral z; this measures whether
    #      the volavgdic profile capture answered.  Different inputs, different mechanisms.
    #      MEASURED on the 2026-08-22 CUR6K top-100: the one name here (OPLN, rank 93,
    #      `dollarVolume_basis = no-reading`) carries `imputed_weight_share = 0.0`, so the
    #      ladder charges it nothing and the two instruments touch disjoint names.
    #
    #  *** THE WIDER READING OF THE RULING WAS MEASURED AND DECLINED.  A charge for "the
    #  price SERIES is unreliable" -- holes in the panel's `price` column -- was scoped and
    #  found to have an EMPTY population: on the 2026-08-22 CUR6K panel, 0 of 4,954 names
    #  have a single missing or non-positive `price` in the newest 8 quarters, which is the
    #  window the price-bearing Stage-2 metrics read.  The holes that exist are all in the
    #  deep 80-quarter tail the score never looks at, and they are what the derived-price
    #  hole-fill already addresses.  Building a second instrument on an empty population
    #  would ship a latent, uncalibrated charge that first fires on some future run -- so it
    #  was not built.  This is the half of the ruling with a real, measured population. ***
    #
    #  ONE POINT PER NAME, which is the bucket's convention for one named data gap (weight
    #  0.01 -> -0.01 AggScore).  Not scaled: there is nothing to scale BY -- the reading is
    #  absent, and absence has no magnitude.
    CHECK_UNPRICEABLE = 'unpriceable:no_traded_value_reading'
    try:
        _dv_unknown = set((carve or {}).get('diagnostics', {}).get('dollarvol_unknown') or [])
        _dv_enforced = bool((carve or {}).get('diagnostics', {})
                            .get('dollarvol_floor_enforced', False))
        if _dv_unknown and not _dv_enforced:
            #  EVERY name is unknown, i.e. the capture is missing wholesale.  Charging the
            #  entire universe one point each would move nothing (a constant subtracted from
            #  every score cannot reorder) and would fill the evidence CSV with thousands of
            #  rows that say "this run had no volavgdic", which is one fact about the RUN and
            #  not a finding about any name.  Declared instead.
            penalty_book.declare_unmeasured(
                CHECK_UNPRICEABLE,
                'NOT CHARGED: this run has NO traded-value reading for ANY name (no volavgdic '
                'profile capture), so "we cannot price this name" is a statement about the run, '
                'not about %d individual names. The $/day floor did not run either.'
                % len(_dv_unknown), pool='general')
        elif _dv_unknown:
            _pools = {'general': list(general_scores['source'])}
            if carve is not None:
                _pools.update({lab: list(cs['source'])
                               for lab, cs in carve['cohorts'].items()})
            _n_charged = 0
            for _lab, _members in _pools.items():
                for _s in _members:
                    if _s in _dv_unknown:
                        penalty_book.add(
                            _s, CHECK_UNPRICEABLE,
                            'no usable traded-value reading: dollarVolume_usd could not be '
                            'formed (no profile price, no trading currency, no FX rate, or no '
                            'volAvg capture), so the $/day floor could not judge this name and '
                            'kept it. It is charged rather than screened.', 1.0, pool=_lab)
                        _n_charged += 1
            print('UNPRICEABLE CHARGE: %d name(s) across %d pool(s) carry no traded-value '
                  'reading and are charged 1 point each (-%.2f AggScore). The $/day floor '
                  'KEPT them -- absence is not illiquidity -- so this is the only thing that '
                  'acts on them.' % (_n_charged, len(_pools), ap.WEIGHT), flush=True)
    except Exception as _ue:
        #  A charge must never be able to cost the run, and a failed charge must not read as
        #  a clean pool.
        print('WARNING: the unpriceable-name charge did not run (%s: %s) -- names with no '
              'traded-value reading are scored with NO penalty this run. NOT a finding that '
              'every name could be priced.' % (type(_ue).__name__, _ue), flush=True)

    veto_reports = {}
    _gp_pre_veto = gp_count
    try:
        import stage1_veto as sv
        #  `cdx_df` is passed for the AD-HOC BUCKET ONLY -- it decides whether a refused row
        #  is a data problem (`stage1_veto.REFUSAL_CORROBORATOR`) and reaches no verdict.
        #  Without it the bucket cannot judge a refusal and SAYS SO rather than charging zero.
        general_scores, _vrep = sv.apply_veto(general_scores, bmdf, pool_label='general',
                                              penalty_book=penalty_book, cdx_df=cdx_df)
        veto_reports['general'] = _vrep
        if carve is not None and _vrep['enabled']:
            #  ONE call per cohort: it returns (kept, report) together, so the report's `n_in`
            #  is the PRE-veto count.  Calling it twice would report the post-veto pool as the
            #  input and every cohort would look like it ejected nobody.
            _vetoed = {lab: sv.apply_veto(cs, bmdf, pool_label=lab,
                                          penalty_book=penalty_book, cdx_df=cdx_df)
                       for lab, cs in carve['cohorts'].items()}
            carve['cohorts'] = {lab: kept for lab, (kept, _r) in _vetoed.items()}
            veto_reports.update({lab: r for lab, (_k, r) in _vetoed.items()})
        gp_count = len(general_scores)
    except Exception as _e:
        print('WARNING: STAGE-1 VETO DID NOT RUN -- pools are UN-VETOED this run (%s: %s)'
              % (type(_e).__name__, _e), file=sys.stderr, flush=True)
        print('WARNING: STAGE-1 VETO DID NOT RUN -- pools are UN-VETOED this run (%s: %s)'
              % (type(_e).__name__, _e), flush=True)
        veto_reports = {}

    #  --- THE FORENSIC DATA GAP FEEDS THE SAME BUCKET (CEO, 2026-08-16) ------------------
    #  *"We should not be rewarding lack of data. What we want is to have the top 20 be
    #  INFORMED good, rather than perhaps good but we don't know because we lack data."*
    #  A name whose Beneish assessment could not be made now carries points, exactly like a
    #  name the Stage-1 veto could not judge.  THE DERIVATION, THE AMOUNT (max 4 points =
    #  -0.04, half the veto's largest) AND THE MEASURED EFFECT are in `detectManipulation`
    #  beside the guards that produce the gap -- not restated here.
    #  RAISED ONCE, WITH `pool=None`, over the union of every pool Stage-2 will score: the gap
    #  is a property of the name's data, not of the pool, and `penalty_series` sums a source's
    #  contributions across pool tags -- so raising it per pool would charge a name that sits in
    #  both the general pool and a cohort twice for one finding.
    #  ITS OWN `try`, separate from the veto's: a forensic-gap failure must not be able to
    #  un-veto the pools, and a veto failure must not silence this.  Either way the bucket
    #  degrades to FEWER points, never to a wrong one.
    try:
        _gap_sources = list(general_scores['source'])
        if carve is not None:
            for _cs in carve['cohorts'].values():
                _gap_sources += list(_cs['source'])
        _gap_df = dm.contribute_forensic_gap_points(cdx_df, _gap_sources, penalty_book,
                                                    pool_of=_pool_of_sources(general_scores,
                                                                             carve))
    except Exception as _ge:
        print('WARNING: FORENSIC DATA-GAP PENALTY DID NOT RUN -- names whose Beneish '
              'assessment is missing are NOT charged this run (%s: %s)'
              % (type(_ge).__name__, _ge), file=sys.stderr, flush=True)
        print('WARNING: FORENSIC DATA-GAP PENALTY DID NOT RUN (%s: %s)'
              % (type(_ge).__name__, _ge), flush=True)
        #  BOTH checks are declared, not just the first (review L-2): a reader filtering the
        #  evidence CSV on `forensic_gap:no_verdict` would otherwise see nothing AND no caveat,
        #  which is the "charged nothing == found nothing" confusion this section exists to
        #  prevent.  The charge itself is all-or-nothing (see `contribute_forensic_gap_points`),
        #  so "cost nothing" is true here rather than approximately true.
        for _chk in (dm.CHECK_GAP_COMPONENTS, dm.CHECK_GAP_NO_VERDICT):
            penalty_book.declare_unmeasured(
                _chk,
                'the forensic data-gap charge could not be computed this run (%s: %s), so an '
                'ABSENT Beneish assessment cost nothing -- "charged nothing" here does not mean '
                '"no gaps found"' % (type(_ge).__name__, _ge))

    #  --- NEGATIVE EQUITY FEEDS THE SAME BUCKET (Stefán, 2026-12-15) -------------------
    #  The amount and its justification are beside `negative_equity_points`.  Raised ONCE per
    #  name over the union of every pool, pool stamped, in its OWN `try` for the same reason
    #  as the forensic gap: a failure degrades to FEWER points and says so, never to a crash.
    try:
        contribute_negative_equity_points(cdx_df, _pool_of_sources(general_scores, carve),
                                          penalty_book)
    except Exception as _ne:
        print('WARNING: NEGATIVE-EQUITY PENALTY DID NOT RUN -- insolvent names are NOT charged '
              'this run (%s: %s)' % (type(_ne).__name__, _ne), file=sys.stderr, flush=True)
        print('WARNING: NEGATIVE-EQUITY PENALTY DID NOT RUN (%s: %s)'
              % (type(_ne).__name__, _ne), flush=True)
        penalty_book.declare_unmeasured(
            CHECK_NEGATIVE_EQUITY,
            'the negative-equity charge could not be computed this run (%s: %s), so book '
            'insolvency cost nothing -- "charged nothing" here does not mean "no insolvent '
            'names"' % (type(_ne).__name__, _ne))

    #  SHIP THE BUCKET AS EVIDENCE, at the repo ROOT (CEO, 2026-08-10 -- the root-level
    #  artifacts travel, `output/` demonstrably did not on the 2026-08-10 run).  Written
    #  BEFORE Stage-2 rather than after, so the record of what the bucket charged survives
    #  even if the scoring stage later fails.  REWRITTEN after the last Stage-2 pool (end of
    #  this function) so the shipped file also carries the imputation-ladder charges.
    _pen_csv = ap.write_evidence_csv(penalty_book)
    print('AD-HOC PENALTY BUCKET: %d contribution(s) across %d name(s); evidence -> %s'
          % (len(penalty_book), len(penalty_book.sources), _pen_csv or '<not written>'),
          flush=True)

    #  SHIP THE EJECTION LIST TOO (register N-5, CEO 2026-08-13), beside the bucket and for
    #  the same reason: the veto is the single biggest edit this pipeline makes to the pool
    #  and it shipped no record of WHICH names it removed.  Written HERE rather than in
    #  `writeResWrapper` so the record survives a later Stage-2 failure -- the same placement
    #  argument as the bucket CSV one line up -- and written even when `veto_reports` is empty
    #  (the file's presence is the evidence the layer was reached).  Guarded twice over: the
    #  writer cannot raise, and the call is a plain statement in a function whose deliverables
    #  must not depend on it.
    _ej_csv = None
    try:
        import stage1_veto as _sv_csv
        _ej_csv = _sv_csv.write_ejection_csv(veto_reports)
        _n_ej = sum(int(r.get('n_ejected') or 0) for r in (veto_reports or {}).values())
        print('STAGE-1 VETO EJECTION LIST: %d name(s) across %d pool(s); evidence -> %s'
              % (_n_ej, len(veto_reports or {}), _ej_csv or '<not written>'), flush=True)
    except Exception as _ee:
        print('WARNING: Stage-1 veto ejection CSV not written (%s: %s); the run is '
              'unaffected, but this run ships NO list of the names the veto removed.'
              % (type(_ee).__name__, _ee), flush=True)

    # --- SHORT-POOL RE-CHECK, AFTER THE VETO (reviewer, 2026-08-05) -------------
    # THE DEFECT THIS CLOSES: the carve-out's `<100` warning above fires on the PRE-veto
    # count and was never re-checked, so with the flag ON the veto could drop the general
    # pool under 100 and the run would ship a short top-100 SILENTLY -- the one thing the
    # original warning exists to prevent.
    # THE CAUSE IS PART OF THE MESSAGE, not decoration: a pool short because we
    # DELIBERATELY ejected red-flag names is a working veto and may be entirely acceptable;
    # a pool short because the universe was thin is a data problem. A bare count cannot
    # tell those apart, and they call for opposite responses.
    _veto_ejected = _gp_pre_veto - gp_count
    if gp_count < 100 and (_veto_ejected > 0 or not _short_warned):
        if _veto_ejected > 0 and _gp_pre_veto >= 100:
            _cause = (f"THE STAGE-1 VETO CAUSED THE SHORTFALL: it ejected {_veto_ejected} "
                      f"of {_gp_pre_veto} names, which were enough before the veto ran")
        elif _veto_ejected > 0:
            _cause = (f"BOTH causes: the pool was ALREADY short at {_gp_pre_veto} before the "
                      f"veto, and the veto then ejected {_veto_ejected} more")
        else:
            _cause = ("the STAGE-1 VETO ejected 0 names -- the shortfall is the universe/carve, "
                      "not the veto")
        print(f"SHORT-POOL WARNING: general pool has only {gp_count} names (<100) going into "
              f"head(100); top-100 selection is short -- top-20 may not fully fill. {_cause}.",
              flush=True)

    # --- MAIN ranking + resdic: built first, independent of the cohorts --------
    BoS_dftop100 = general_scores.head(100)

    #  SUSPICIOUS FIGURES (CEO, 2026-12-22) -- REPORT ONLY.  Every company's newest 8 rows are
    #  checked for figures that contradict each other or break from the company's own history;
    #  the findings go to SuspiciousFigures_<date>.csv and the deck pages.  NOTHING is changed:
    #  no value is blanked (a NaN scores as a Stage-1 FAIL), no score or rank moves.
    #  `suspicious_figures.run` never raises; a failure is loud and the run goes on.
    #  It is given the VENDOR's panel, from before the repairs: on the repaired one it would
    #  go blind to exactly the errors that were repaired.
    _suspicious_summary = None
    try:
        import suspicious_figures as _sfg
        _suspicious_summary = _sfg.run(_vendor_cdx)
    except Exception as _sfe:
        _suspicious_summary = {'enabled': True,
                               'failed': 'suspicious_figures could not run (%s: %s)'
                                         % (type(_sfe).__name__, _sfe)}
        print('WARNING: SUSPICIOUS-FIGURES DETECTOR FAILED (%s) -- nothing was checked this '
              'run; the run goes on unchanged.' % _suspicious_summary['failed'], flush=True)

    #  THE FLAG FILTER (CEO, 2026-12-21) -- GENERAL LIST ONLY, AFTER the head(100) cut, NO
    #  REFILL: a name with a thin history (under 3 years of quarterly / 5 years of half-yearly
    #  reports) or interest cover (last-year median) below 2.7 is dropped and Stage-2 scores the
    #  survivors.  See `flag_filter.run_general`: OFF hands back the same frame and writes
    #  nothing (no CSV, no resdic key); a failure hands back the UNFILTERED frame, loudly, with a
    #  FILTER_FAILED record -- never a filter that "dropped nobody".
    _flag_filter_summary = None
    try:
        import flag_filter as _ffl
    except Exception as _ffe:
        _ffl = None
        _flag_filter_summary = {'enabled': True,
                                'failed': 'flag_filter could not be imported (%s: %s)'
                                          % (type(_ffe).__name__, _ffe)}
        print('WARNING: FLAG FILTER FAILED (%s) -- the general top-100 is scored UNFILTERED '
              'this run.' % _flag_filter_summary['failed'], flush=True)
    if _ffl is not None:
        BoS_dftop100, _flag_filter_summary = _ffl.run_general(BoS_dftop100, bmdf, cdx_df,
                                                              pool_label='general')

    BoM_dftop100 = bmdf[bmdf['source'].isin(list(BoS_dftop100.source))].reset_index(drop=True)
    cdx_dftop100 = cdx_df[cdx_df['source'].isin(list(BoS_dftop100.source))].reset_index(drop=True)

    #  THE NEW FILTER 3 RANKS EACH LISTED NAME AGAINST THE FIRST 800 GENERAL NAMES (post-veto), so
    #  their figures are computed here, where the whole panel is still in hand.  A failure
    #  travels as its reason and becomes a stated fallback to stage-1 order (`list_order`).
    _order_reference = None
    if lo.order_for('general') == lo.NEW_FILTER3:
        _order_reference = lo.build_reference(general_scores, list(BoS_dftop100['source']), cdx_df)

    n= 16
    # issuer names for the emission-time issuer-dedup (edge B: name+shares). cdx-based
    # edges (A/C) work without names; passing them widens dual-listing coverage.
    _tdf = dmdic.get('Tickers_df')
    _names = (dict(zip(_tdf['symbol'], _tdf['name']))
              if _tdf is not None and 'symbol' in getattr(_tdf, 'columns', [])
                 and 'name' in getattr(_tdf, 'columns', []) else {})
    rankdic = pbr.postBoScoreRanking(BoM_dftop100, BoS_dftop100, cdx_dftop100, dmdic['baseurl'], dmdic['api_key'],
                                     dmdic['period'],n,as_of=as_of,names=_names,
                                     pool_label='general', penalty_book=penalty_book,
                                     order_reference=_order_reference)

    # UNWINNED FILTER: -1.5 z-score pass-filter on six metrics (earnYield, grahamNumberToPrice,
    # RoA, EPStoEPSmean, freeCashFlowYield, revenueGrowth). Computed and stored in resdic but
    # NOT wired into any shipped deliverable — the shortlist is built from resdic['postRank']
    # only, so psbrfilter currently filters zero names. Left in place per CEO decision
    # (2026-07-14) pending a future decision to either wire it in (would require a soundness
    # review of the -1.5 cutoff on these 6 metrics) or remove it.
    # NOT REMOVED AS DEAD CODE (2026-08-02), and the reason is mechanical rather than a
    # judgement call: `psbrfilter` is STORED IN resdic, so deleting it changes the contents of
    # a saved artifact that other tools read. That makes it a CEO decision, not a cleanup.
    # NOTE the cutoff is applied to postRank's metric columns, which are z x w, NOT z --
    # so -1.5 is -1.5 WEIGHTED units, i.e. a different threshold per metric. That is part of
    # the soundness review this filter is waiting for, not something to "fix" while it is
    # inert (fixing it would change a stored artifact's contents).
    metricList = ['earnYield', 'grahamNumberToPrice', 'RoA', 'EPStoEPSmean', 'freeCashFlowYield', 'revenueGrowth']
    cutoff = 1.5
    psbrfilter = pbr.postBoRankingPassFilter(rankdic['postRank'],metricList,-cutoff,np.inf)

    regressMetricsOnROR(rankdic)

    resdic = {**rankdic, **{'BoS_dftop100': BoS_dftop100, 'BoM_dftop100': BoM_dftop100, 'cdx_dftop100': cdx_dftop100,
                          'BoScore_df': BoScore_df, 'psbrfilter': psbrfilter,  # NOT WIRED — see above comment
                          'general_pool_count': gp_count,
                          # per-pool veto report (see stage1_veto). {} when the flag is off or
                          # the layer did not run -- so a reader can tell "no ejections" from
                          # "the veto was not applied", which a bare count could not.
                          'stage1_veto': veto_reports,
                          #  The AD-HOC PENALTY BUCKET as data (CEO, 2026-08-10), beside the
                          #  dated CSV.  Itemised, so a penalised name in a saved resdic can be
                          #  explained without the CSV and without re-running the veto.
                          'adhoc_penalty': penalty_book.itemised(),
                          'adhoc_penalty_weight': ap.WEIGHT}}
    if _flag_filter_summary is not None:
        #  Only when the filter was ON, so an OFF run's saved result is unchanged.  The deck's
        #  "Flagged out" card and per-name data-gap warnings read this key.
        resdic['flag_filter'] = _flag_filter_summary
    if _suspicious_summary is not None:
        #  Only when the detector was ON.  The deck's per-name 'Check this figure' lines read it.
        resdic['suspicious_figures'] = _suspicious_summary
    if dmdic.get('vendor_repairs') is not None:
        #  Only when repairs were ON.  The deck and the XLSX pages read it.
        resdic['vendor_repairs'] = dmdic['vendor_repairs']

    # --- Side-lists: guarded best-effort, AFTER resdic is complete -------------
    # Only runs if the partition succeeded.  Per-cohort try/except so one
    # degenerate cohort degrades to "no side-list for that cohort" (visible
    # warning) without touching the others or the already-built main output.
    carveout_sidelists = {}
    if carve is not None:
        _industry = co._load_industry_map() if cato.on() else None
        for label, cohort_scores in carve['cohorts'].items():
            try:
                #  THE LIST'S OWN RULE ranks its whole pool and picks the 25 (`category_order`,
                #  Stefán 2026-12-23); switched off, the first 25 on stage 1, as before.
                head, _cat = cato.choose(cdx_df, cohort_scores, label, _industry)
                if head.empty:
                    carveout_sidelists[label] = None
                    continue
                bm = bmdf[bmdf['source'].isin(list(head.source))].reset_index(drop=True)
                cd = cdx_df[cdx_df['source'].isin(list(head.source))].reset_index(drop=True)
                # per-cohort weight vector (general/main pool keeps the default).  A cohort in
                # `co.GENERAL_VECTOR_COHORTS` (EnergyShipping, 2026-12-20) gets None -- the
                # GENERAL vector -- BY RULING; a label with no decision at all RAISES here and
                # costs only its own side-list (the except below), never silently the general
                # weights.
                wov = co.cohort_weight_override(label)
                print(f"CARVE-OUT side-list '{label}': ranking {len(head)} names"
                      f"{' with per-cohort weights' if wov else ' on the GENERAL weight vector (by ruling)'}",
                      flush=True)
                # RULE UNM's OTHER HALF, reported at the point of use (E-2, 2026-08-04).
                # A block whose question APPLIES but has no instrument keeps its budget and
                # spends it on nothing; the spendable weights then renormalise to 1, which
                # silently converts "we cannot measure this" into "this does not matter"
                # unless the residue is printed.  So it is printed, per cohort, beside the
                # ranking it qualifies.
                import scoringWeights as sw
                _unpriced = sw.COHORT_UNPRICED_RISK.get(label, 0.0)
                if _unpriced > 1e-9:
                    print(f"  UNPRICED RISK in '{label}': {_unpriced:.2%} of the cohort's "
                          f"weight budget is HELD AND UNSPENT (Rule UNM -- the question "
                          f"applies, no instrument exists). This cohort's score does NOT "
                          f"price that risk; the human review must.", flush=True)
                # pool_label=label so the missing-data fill report names THIS cohort: the
                # cohorts are the part of that calibration nobody has measured.
                carveout_sidelists[label] = pbr.postBoScoreRanking(bm, head, cd, dmdic['baseurl'], dmdic['api_key'],
                                                                   dmdic['period'], n, as_of=as_of,
                                                                   weight_override=wov,
                                                                   pool_label=label,
                                                                   penalty_book=penalty_book,
                                                                   category_order=_cat)
            except Exception as e:
                print(f"CARVE-OUT side-list '{label}' FAILED ({type(e).__name__}: {e}); "
                      f"skipping this side-list (main output unaffected).", flush=True)
                carveout_sidelists[label] = None
        resdic['carveout_sidelists'] = carveout_sidelists
        resdic['carveout_labels'] = carve['labels']
        resdic['carveout_diagnostics'] = carve['diagnostics']
        # FULL carved + size-floored membership per cohort (source lists, BEFORE the
        # head(25)/head(100) selection).  Data-only: consumed by the READ-ONLY
        # review-reference artifacts (reviewReference) to build cohort distribution
        # stats / percentiles over EVERY peer, not just the Stage-2-scored subset.
        # Never read back into scoring.
        resdic['carve_full_membership'] = {
            'general': list(general_scores['source']),
            **{lab: list(cs['source']) for lab, cs in carve['cohorts'].items()}}
    else:
        resdic['carveout_sidelists'] = {}
        resdic['carve_full_membership'] = None

    #  THE BUCKET AGAIN, NOW COMPLETE: every pool's Stage-2 imputation-ladder charge has been
    #  added to the book, so rewrite the evidence CSV (whole file, not an append) and the
    #  resdic copy, which was taken before the cohort pools ran.
    resdic['adhoc_penalty'] = penalty_book.itemised()
    _pen_csv = ap.write_evidence_csv(penalty_book)
    print('AD-HOC PENALTY BUCKET (after Stage-2, incl. imputation ladder): %d contribution(s) '
          'across %d name(s); evidence -> %s'
          % (len(penalty_book), len(penalty_book.sources), _pen_csv or '<not written>'),
          flush=True)

    return resdic

def regressMetricsOnROR(rankdic):
    # 'rankOfRanks' -> 'rankOfRanks_diag' (postBoRank.ROR_COLUMN): the emitted column was
    # renamed to mark it a DIAGNOSTIC, not a competing ranking (audit M1).
    ror = pbr.ROR_COLUMN
    # DETERMINISTIC column order (2026-08-02).  `list(set(...))` here made the OLS design
    # matrix's column order hash-seed dependent, so the printed R^2 and coefficients moved
    # in their last digits between runs of the same data -- and the reader has no way to tell
    # that from a real change.  PRINT-ONLY (this function returns None and touches no
    # artifact), so unlike getAggScore nothing downstream depends on it; it is fixed because
    # it is the same pattern and the fix is free.  The `zip(regressors, coef)` pairing below
    # was always internally consistent -- the order was arbitrary, not mismatched.
    regressors = pbr.deterministic_column_order(
        rankdic['postRank'].columns,
        exclude=(ror, 'rankOfRanks', 'AggScore', 'source', *lo.ADDED_COLUMNS))
    regressant = [ror]
    df = rankdic['postRank']
    X = df[regressors]
    y = df[regressant]
    
    # Guard: skip regression if insufficient samples (need at least 1 sample to fit)
    if X.shape[0] < 1:
        print("Warning: Insufficient samples for regression (found 0 samples). Skipping regression.")
        return None
    
    model = LinearRegression()
    model.fit(X, y)
    r_squared = model.score(X, y)
    print("R-Squared:", r_squared)
    coef = model.coef_
    intercept = model.intercept_
    print("Coefficients:", coef)
    print("regressors:", regressors)
    print("Intercept:", intercept)
    print("coefreg:", tuple(zip(regressors, coef.tolist()[0])))
    return None

def _fx_provenance(resdic=None):
    """The `fx_rates` block of the run-provenance sidecar.  NEVER raises, ALWAYS returns.

    Mirrors `_veto_provenance` below in shape and in purpose: it records WHICH FX BASIS
    produced this run's USD market caps, so a run whose FX feed was healthy and a run whose
    FX feed was dead cannot ship indistinguishable artifacts.  `state` is the important
    field -- 'live' means dated rates from v3/quotes/forex, 'failed' means every currency
    was unknown and the $25M floor did not run, and 'unset' means no feed was ever
    attempted and the UNDATED FX_TO_USD constants were used (offline tooling; production
    should never emit this)."""
    try:
        import carveOut as _co
        meta = _co.live_fx_meta() or {}
        out = {'state': _co.fx_source_state()}
        out.update(meta)
        if out['state'] == 'unset':
            out['warning'] = ('no live FX feed was installed: USD market caps were derived '
                              'from the UNDATED carveOut.FX_TO_USD constants')
        elif out['state'] == 'failed':
            out['warning'] = ('the FX feed produced no usable rate: NO reportedCurrency '
                              'resolved, so the $25M universe floor did NOT run and the '
                              'market-cap bands were skipped')
        #  PANEL COVERAGE IN THE SHIPPED ARTIFACT (F-2, reviewer 2026-08-08).  The
        #  supported-set coverage above describes the FEED; this describes what the feed
        #  actually reached on THIS universe, which is the number that qualifies any
        #  `floor_enforced` label. `resdic` is the right source here (unlike the FX stamp
        #  itself) because it is the panel this run scored. Best-effort: a coverage read
        #  must never cost the sidecar.
        try:
            _cdx = (resdic or {}).get('cdx_df')
            if _cdx is not None and len(_cdx):
                _n, _tot, _frac = _co.currency_coverage(_cdx)
                out['panel_coverage'] = round(_frac, 4)
                out['panel_sources_with_usd_mcap'] = _n
                out['panel_sources'] = _tot
                import fx_rates as _fxr
                out['panel_coverage_ok'] = bool(_frac >= _fxr.FX_MIN_PANEL_COVERAGE)
                if not out['panel_coverage_ok']:
                    out['coverage_warning'] = (
                        'the $25M floor reached only %.1f%% of this universe (%d of %d '
                        'names have a resolvable USD market cap). The rest were KEPT and '
                        'UNBANDED -- nothing was wrongly deleted, but this run is NOT '
                        'floor-filtered end to end and must not be labelled as if it '
                        'were.' % (100.0 * _frac, _n, _tot))
        except Exception as _ce:
            out['panel_coverage'] = None
            out['panel_coverage_error'] = '%s: %s' % (type(_ce).__name__, _ce)
        return out
    except Exception as _e:
        return {'state': 'unknown', 'error': '%s: %s' % (type(_e).__name__, _e)}


def _code_version(repo_dir=None, run=None):
    """{'git_commit', 'git_dirty', 'git_error'} for the code that wrote this run.  NEVER raises.

    THE DEFECT THIS CLOSES (2026-12-15).  The 12-15 sidecar carried no code version, so the
    commit that produced it had to be inferred from traceback line numbers and a start time.
    `git_dirty` counts TRACKED files only (`--untracked-files=no`): the repo root is full of
    untracked run outputs, so counting them would read every run as dirty and the flag would
    say nothing.  No git, no repo or a timeout -> commit and dirty are None and `git_error`
    says why; "unknown" is never written as "clean".  `run` is injectable for tests.
    """
    import os
    import subprocess
    out = {'git_commit': None, 'git_dirty': None, 'git_error': None}
    cwd = repo_dir or os.path.dirname(os.path.abspath(__file__))
    run = run or subprocess.run
    try:
        sha = run(['git', 'rev-parse', 'HEAD'], cwd=cwd, capture_output=True, text=True,
                  timeout=10)
        if sha.returncode != 0:
            out['git_error'] = (sha.stderr or 'git rev-parse failed').strip()[:200]
            return out
        out['git_commit'] = sha.stdout.strip()
        st = run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=cwd,
                 capture_output=True, text=True, timeout=30)
        if st.returncode != 0:
            out['git_error'] = (st.stderr or 'git status failed').strip()[:200]
            return out
        #  UNTRACKED *.py COUNTS AS DIRTY (review F4): a run importing a module that is not in
        #  the commit is not reproducible from the sha.  Untracked run artifacts (CSV, pickle,
        #  html) do not count -- the repo root is full of them.
        un = run(['git', 'ls-files', '--others', '--exclude-standard', '--', '*.py'], cwd=cwd,
                 capture_output=True, text=True, timeout=30)
        if un.returncode != 0:
            out['git_error'] = (un.stderr or 'git ls-files failed').strip()[:200]
            return out
        out['git_dirty'] = bool(st.stdout.strip()) or bool(un.stdout.strip())
    except Exception as _e:
        out['git_error'] = '%s: %s' % (type(_e).__name__, _e)
    return out


def _veto_provenance(resdic):
    """The `stage1_veto` block of the run-provenance sidecar.  NEVER raises, ALWAYS returns.

    THE DEFECT THIS CLOSES (CEO, 2026-08-07).  The veto is now ON by default for the general
    pool, and it ejects 58.4% of that pool.  Nothing in the artifacts said whether it ran: two
    runs -- one vetoed, one not -- produced deliverables that were INDISTINGUISHABLE on the one
    axis that changed the pool, so a reader had no way to know which regime produced a top-100.
    Turning the flag on is exactly what makes that unacceptable: while the default was OFF, the
    flip itself was the visible event; with the default ON, the ARTIFACT has to carry it.

    READ FROM THE RUN'S OWN REPORTS (`resdic['stage1_veto']`, one per pool, produced by
    `apply_veto` while the pool was being gated), NOT from `stage1_veto.ENABLED` at write time.
    Reading the module constant here would stamp what the code says NOW rather than what THIS
    RUN did -- and on a `-loadboresults` run, where the scoring happened in a different process
    (possibly with a different constant), that stamp would be a fabrication.  The parameters
    (`WINDOW_ROWS` etc.) ARE read from the module, because they are not carried in the report;
    they are labelled as such and are only meaningful alongside `status`.

    THREE STATUSES, DELIBERATELY DISTINCT -- the whole point is that these must not collapse:
      `applied` / `off`  the layer ran and reported; `by_pool` says what it did to each pool.
      `did_not_run`      the guarded block in `postBoWrapper` caught an exception, so the pools
                         are UN-VETOED. `n_ejected = 0` everywhere would say the same thing as a
                         clean pool, so it is spelled out instead.
      `unknown`          no report on `resdic` at all -- an older pickle re-emitted through
                         `-loadboresults`, i.e. the veto state of that run is NOT establishable.
                         An honest `unknown` beats a plausible default (see the universe stamp's
                         `unknown-not-stamped`, same rule).
    """
    out = {}
    try:
        import stage1_veto as sv
        out['params'] = {'window_rows': sv.WINDOW_ROWS,
                         'fail_max_passes': sv.FAIL_MAX_PASSES,
                         'eject_min_flags': sv.EJECT_MIN_FLAGS,
                         'flags': sorted(sv.FLAGS),
                         'params_read_from': 'stage1_veto module at write time, NOT from the run'}
    except Exception as _e:
        out['params'] = {'error': f'{type(_e).__name__}: {_e}'}

    reports = resdic.get('stage1_veto')
    if reports is None:
        out.update(status='unknown', enabled=None, pools=None, by_pool=None,
                   note=('this run carried NO veto report (pre-veto code, or a resdic loaded '
                         'from an older pickle): whether a Stage-1 veto shaped these '
                         'deliverables is NOT establishable from this run'))
        return out
    if not reports:
        out.update(status='did_not_run', enabled=None, pools=None, by_pool={},
                   note=('the guarded veto block RAISED: no pool was gated and every pool is '
                         'UN-VETOED this run. See the WARNING in logs/. This is NOT the same '
                         'as a veto that ran and ejected nobody'))
        return out
    try:
        _gen = reports.get('general') or next(iter(reports.values()))
        enabled = bool(_gen.get('enabled'))
        #  Per pool: the four counts and the by-flag ejection breakdown the report already
        #  computed, so this costs nothing to carry.  `applies` is kept per pool because
        #  "out of scope here" and "gated and found clean" are different facts and both
        #  show up as `n_ejected = 0`.  The per-source `ejected` / `short_window` lists are
        #  NOT copied -- they live in the postRank pickle (also transferred), and the
        #  sidecar is meant to stay readable.
        by_pool = {}
        for lab, r in sorted(reports.items()):
            by_pool[lab] = {'applies': bool(r.get('applies')),
                            'n_in': r.get('n_in'), 'n_ejected': r.get('n_ejected'),
                            'n_out': r.get('n_out'),
                            'ejected_by_flag': r.get('by_flag') or {},
                            'abstained_by_flag': r.get('n_short_window') or {}}
            if not r.get('applies'):
                by_pool[lab]['not_applicable_reason'] = r.get('not_applicable_reason')
        out.update(status='applied' if enabled else 'off', enabled=enabled,
                   pools=sorted(l for l, r in reports.items() if r.get('applies')),
                   pools_reported=sorted(reports), by_pool=by_pool)
        if not enabled:
            out['note'] = ('the veto was OFF this run: every pool was returned UNCHANGED and '
                           'these deliverables are un-vetoed')
    except Exception as _e:
        #  The key is still emitted, carrying the failure -- dropping it would read as
        #  "no veto", which is the one thing this block exists to prevent.
        out.update(status='unknown', enabled=None, pools=None, by_pool=None,
                   note=f'veto report present but unreadable ({type(_e).__name__}: {_e})')
    return out


def writeResWrapper(resdic):
    import os as _os
    ntopagg = resdic['ntopagg']
    ntopxlsx = resdic['ntopxlsx']
    fidag = datetime.today().strftime('%Y-%m-%d')
    fb_df = resdic['postRank']

    #  THE DELIVERABLE-STAGE HTTP WINDOW (2026-09-02).  Baseline at the top, delta at the
    #  bottom, so `deliverables.audit_deliverables` can say whether the vendor was
    #  refusing calls WHILE THESE FILES WERE WRITTEN rather than at some point in the
    #  preceding twelve hours.  Written onto `resdic` for the same reason the per-stage
    #  reports are: `Sbocker.main` needs them and this function's return value is a list
    #  of filenames that three call sites already consume as such.
    _deliv_http_base = gdg.http_tally_snapshot()

    # --- market-cap band segmentation (ADDITIVE size axis over the general pool) ---
    # GROUP the existing general ranking (postRank) by USD market cap: General (>$300M)
    # -> top-20; Mid ($150-300M)/Small ($50-150M)/Micro (<$50M) -> top-5 each. No re-score,
    # no re-rank -- the ordering is only PARTITIONED. Best-effort + fully guarded so it can
    # NEVER touch the main deliverables. Degrades gracefully when reportedCurrency has not
    # yet flowed (currency_pending): sub-band CSVs are then SKIPPED rather than emitting
    # misbanded output (CEO 2026-07-17: nothing wrong ships now).
    marketcap_bands = None
    try:
        import carveOut as co
        _tdf_b = resdic.get('Tickers_df')
        _cols_b = getattr(_tdf_b, 'columns', [])
        _names_b = (dict(zip(_tdf_b['symbol'], _tdf_b['name']))
                    if _tdf_b is not None and 'symbol' in _cols_b and 'name' in _cols_b else {})
        marketcap_bands = co.partition_by_marketcap(fb_df, resdic.get('cdx_df'), _names_b)
        resdic['marketcap_bands'] = marketcap_bands['bands']
        resdic['marketcap_band_counts'] = marketcap_bands['band_counts']
        resdic['marketcap_currency_pending'] = marketcap_bands['currency_pending']
        resdic['marketcap_band_selective'] = marketcap_bands.get('band_selective', {})
        resdic['marketcap_band_note'] = marketcap_bands.get('band_note', {})
        _pend = marketcap_bands['currency_pending']
        print("MARKET-CAP BANDS: " + ("CURRENCY PENDING (sub-bands suppressed this run) -- " if _pend else "")
              + ", ".join(f"{lab}={marketcap_bands['band_counts'].get(lab, 0)}"
                          for lab, *_ in co.MCAP_BANDS)
              + f" (unknown_mcap->General={marketcap_bands['unknown_mcap']})", flush=True)
        # MIN-N: name the bands whose "top-N" selects nothing, so a zero-selectivity list
        # is never read as a shortlist (audit M5).
        _nonsel = [lab for lab, sel in (marketcap_bands.get('band_selective') or {}).items()
                   if not sel and marketcap_bands['band_counts'].get(lab, 0) > 0]
        if _nonsel:
            print("MARKET-CAP BANDS -- NOT A SELECTION (band size <= requested top-N, "
                  "every member is listed): "
                  + "; ".join(marketcap_bands['band_note'][lab] for lab in _nonsel),
                  flush=True)
    except Exception as _be:
        print(f"WARNING: market-cap banding skipped ({type(_be).__name__}: {_be}); "
              f"main deliverables unaffected.", flush=True)
        marketcap_bands = None

    mscore = resdic['SLmeanMscore']
    cscore = resdic['SLmeanCscore']
    baseurl = resdic['baseurl']
    api_key = resdic['api_key']
    tickerfilter = resdic['tickerfilter']
    datasource = resdic['datasource']
    years = 6

    # Build the per-name forensic-flag table ONCE (offline, no API calls) and route
    # it into every top-N output. Promotes the already-computed M/C forensic signals
    # + Sloan accruals + financial indicator from decoration to decision-support.
    # Covers ntopagg so both the CSV (ntopagg) and the presentation (ntopxlsx) can
    # index into it. FLAGS, NOT VERDICTS: nothing here drops a name.
    #  AND IT NOW COVERS THE CARVE COHORTS TOO (Q-66, CEO ruling 2026-09-01).  It was scoped to
    #  `postRank.head(ntopagg)` -- the GENERAL pool -- so no cohort name received an M-Score or
    #  a C-Score in ANY artifact: not this CSV, not the XLSX, not the 25 of the deck's 45 pages
    #  that are cohort pages.  ONE TABLE, not one per surface: the side-list CSVs, the AggScore
    #  merge, the XLSX block and the deck all index into this frame, so a cohort name cannot be
    #  described differently in two files.
    #  WHAT THE TABLE DOES WITH EACH COHORT IS `carveOut`'s RULING, NOT THIS CALL'S -- Mining is
    #  scored, the other four are REFUSED WITH A STATED REASON.  See the block above
    #  `carveOut.COHORT_FORENSIC_VALIDITY` for the per-component argument and the measurements.
    #  `carveout_labels` is passed as well as the membership: it is the run's own label for each
    #  name, and re-deriving it from the working tree's `sectorsdic_fmp.pickle` (undated, and a
    #  DIFFERENT TAXONOMY from the copy a run used) flipped six of the 2026-08-29 deck's pages.
    _cohort_members = {lab: list(sd['postRank']['source'])
                       for lab, sd in (resdic.get('carveout_sidelists') or {}).items()
                       if sd and sd.get('postRank') is not None
                       and not sd['postRank'].empty}
    flag_df = ff.buildForensicFlagTable(resdic, ntopagg,
                                        cohort_members=_cohort_members,
                                        carve_labels=resdic.get('carveout_labels'))
    fname_forensic = f'ForensicFlagsTop{ntopagg}-{fidag}_{datasource}_{tickerfilter}.csv'

    # create csv listing the ntopagg stocks. writeBoAggToCSV fetches the API
    # `sector` per name and cross-checks it against the pickle-derived financial
    # classification (ff.applySectorFallback), returning the reconciled flag_df.
    fname_AggScoretop = f'AggScoreTop{ntopagg}-{fidag}_{datasource}_{tickerfilter}.csv'
    # GUARDED (fix, 2026-07-31), matching the convention every other block in this function
    # already follows.  writeBoAggToCSV makes ~4-5 API calls x ntopagg names, and it ran
    # UNGUARDED here: anything it raised took out not only the AggScore CSV but every
    # deliverable AFTER it -- the forensic CSV, the presentation XLSX, the side-lists, the band
    # CSVs and the pick-log -- i.e. the entire output of a 12-hour fetch, for a transient
    # post-processing error. The calls themselves are now hardened (gdg.safe_json_list), so
    # this is the second line of defence rather than the first.
    # flag_df is DELIBERATELY left at its pre-call value on failure: writeBoAggToCSV returns
    # the sector-reconciled table, so on failure we publish the unreconciled one (which is
    # what the forensic CSV was built from) rather than None, which would cascade.
    try:
        flag_df = writeBoAggToCSV(fb_df, mscore, cscore, baseurl, api_key, ntopagg,
                                  fname_AggScoretop, flag_df,
                                  raw_df=resdic.get('postScoreMetric_raw'),
                                  cdx_df=resdic.get('cdx_dftop100'),
                                  missing_fill_df=resdic.get('missing_fill_by_name'),
                                  ue_reasons_df=resdic.get('postScoreMetric_reasons'),
                                  run_date=fidag,
                                  universe_stamp={
                                      'universe': resdic.get('universe'),
                                      'universe_fingerprint':
                                          resdic.get('universe_fingerprint')})
    except Exception as _e:
        print(f'WARNING: AggScore CSV stage failed ({type(_e).__name__}: {_e}); '
              f'{fname_AggScoretop} may be missing or partial and the API sector '
              f'cross-check did not run. Every LATER deliverable (forensic CSV, XLSX, '
              f'side-lists, band CSVs, pick-log) still runs.', flush=True)

    # Write the standalone forensic decision-support CSV AFTER the API-sector
    # cross-check, so it carries the reconciled (conservative) financial classification.
    #  `order_basis`: which score ordered each row's list, and any fallback.  On a COPY, and only
    #  when AggScore does not order the general list (`list_order`).
    _ff_out = flag_df
    if lo.agg_is_information(fb_df) and 'source' in getattr(flag_df, 'columns', ()):
        _ff_out = flag_df.assign(order_basis=np.where(
            flag_df['source'].isin(set(fb_df['source'])), lo.basis_text(fb_df),
            flag_df['source'].map({s: cato.basis_text(sd['postRank']) for sd in (
                resdic.get('carveout_sidelists') or {}).values() if sd for s in sd['postRank']['source']}
                ).fillna('AggScore sets the order')))
    ff.writeForensicFlagsCSV(_ff_out, fname_forensic)
    print(f'Forensic-flag table written to: {fname_forensic}')

    # create presentation xlsx of ntopxlsx stocks. When currency data is present the
    # general top-N is drawn from the General band (>$300M); pending currency -> unchanged.
    #  PRICE SINCE THE FILTER DATE AND ROOM TO RISE (`price_room`): information only, never raises.
    #  After the AggScore CSV stage, whose profile answers it may use; before the XLSX, which prints it.
    _price_table = price_room.run(resdic, fidag)
    fname_presentationtop= f'PresentationTop{ntopxlsx}-{fidag}_{datasource}_{tickerfilter}.xlsx'
    # GUARDED (fix, 2026-07-31), same reasoning as the AggScore CSV above: ~7 API calls x
    # ntopxlsx names, previously unguarded, and everything after it (side-lists, band CSVs,
    # reviewReference, pick-log) died with it.
    #  THE REPORT SURVIVES THE GUARD.  `resdic['xlsx_report']` is set to None FIRST, so a
    #  stage that raised leaves an EXPLICIT "no expectation was recorded" rather than the
    #  key being absent -- which the audit would otherwise be unable to distinguish from
    #  an older resdic that predates the report.
    resdic['xlsx_report'] = None
    try:
        resdic['xlsx_report'] = createPresentation(
            fb_df, mscore, cscore, baseurl, api_key, ntopxlsx, fname_presentationtop,
            years, flag_df, bands=marketcap_bands,
            #  THE SAME FRAME `writeBoAggToCSV` GETS, twelve lines above (register Q-96).
            #  It is what makes the workbook's current ratio and the CSV's the same number:
            #  one panel, one function (`_current_ratio_panel_table`), two artifacts.
            #  `cdx_dftop100` covers the top-100, so it covers these twenty names.
            cdx_df=resdic.get('cdx_dftop100'),
            repairs=resdic.get('vendor_repairs'),
            price_lines=price_room.by_source(_price_table))
    except Exception as _e:
        print(f'WARNING: presentation XLSX stage failed ({type(_e).__name__}: {_e}); '
              f'{fname_presentationtop} may be missing or partial. Every LATER deliverable '
              f'(side-lists, band CSVs, reviewReference, pick-log) still runs.', flush=True)
    else:
        _xr = resdic['xlsx_report'] or {}
        if _xr.get('skipped'):
            #  SAID ONCE MORE, AT THE STAGE BOUNDARY.  `createPresentation` already prints
            #  a skipped-page summary from inside its progress bar; on 2026-09-01 that line
            #  landed at line 2209 of a 5,222-line log.  This one is what the end-of-run
            #  audit banner will repeat, and it is here so the count is in the log even if
            #  the audit itself is skipped.
            print('!!! PRESENTATION XLSX INCOMPLETE: %d of %d page(s) written to %s'
                  % (_xr.get('written'), _xr.get('expected'), fname_presentationtop),
                  flush=True)

    # Phase-1 carve-out: write each labeled side-list (REIT / Mining / investment
    # vehicles) as its own compact CSV alongside the main deliverables. Best-effort
    # and self-contained: never raises, and is a no-op when no side-lists are
    # present (e.g. an older resdic), so the main path is unchanged.
    #
    #  DECLARED BEFORE IT IS WRITTEN (2026-09-03, CEO ruling).  This block used to append
    #  each filename to the deliverable list AFTER `to_csv` returned -- so a side-list that
    #  FAILED to write REMOVED ITSELF FROM THE DECLARATION, and the end-of-run audit, whose
    #  expected set IS this declaration, could not possibly report it missing.  A
    #  deliverable that never declares itself is invisible to a gate that checks
    #  declarations, and that was the largest hole in the 2026-09-02 gate as shipped.
    #
    #  THE SHAPE THAT FIXES IT: build every frame and every filename FIRST, declare them,
    #  then write in a second loop with ONE GUARD PER FILE.  Two consequences, both wanted:
    #    * a write that raises leaves a DECLARED-BUT-ABSENT file and the audit exits 2;
    #    * cohort 3 failing no longer takes cohorts 4 and 5 down with it (the old single
    #      try/except around the whole loop abandoned every remaining cohort silently).
    #  The declared ROW COUNT is `len(sl_out)` -- the frame this file is written FROM, taken
    #  AFTER the forensic merge below, so producer and auditor are measuring the same thing
    #  from two different places.  A merge that fans rows out is therefore counted as
    #  written, not as an expectation the writer cannot meet.
    #
    #  WHAT IS STILL NOT COVERED: a cohort whose FRAME PREPARATION raises before its
    #  filename is known is not declared.  Preparation is pure pandas over a <=100-row
    #  frame; the write is the I/O and the write is what is now covered.
    sidelist_fnames = []
    sidelist_rows = {}
    _sidelist_plan = []
    try:
        sidelists = resdic.get('carveout_sidelists') or {}
        for label, sdic in sidelists.items():
            if not sdic or 'postRank' not in sdic:
                continue
            sl_df = sdic['postRank'].head(ntopagg).copy()
            keep = [c for c in ['source', *cato.columns(sl_df), 'AggScore', pbr.ROR_COLUMN] if c in sl_df.columns]
            fname_sidelist = f'SideList_{label}_Top{ntopagg}-{fidag}_{datasource}_{tickerfilter}.csv'
            sl_out = sl_df[keep]
            if cato.columns(sl_df):
                sl_out = sl_out.assign(order_basis=cato.basis_text(sl_df), in_plain_words=[
                    '. '.join('%s: %s' % kv for kv in cato.in_words(r).items()) for _i, r in sl_df.iterrows()])
            #  THE FORENSIC READING TRAVELS WITH THE SIDE-LIST (Q-66).  These five CSVs are the
            #  only artifact in which a cohort name appears at all outside the deck, and until
            #  now they carried a score and a rank and nothing about whether the forensic layer
            #  had anything to say.  Merged FROM `flag_df` -- the same table the AggScore CSV,
            #  the XLSX and the deck read -- rather than recomputed here, so a cohort name
            #  cannot be described one way in this file and another way on its deck page.
            #  For four of the five cohorts every one of these cells is BLANK with
            #  `forensicReason` filled in: that is the ruling, stated in the file, and it is why
            #  the reason column is merged even though the score columns will be empty.
            if flag_df is not None and not flag_df.empty:
                _fcols = [c for c in ['source', 'carveLabel', 'forensicValid',
                                      'forensicReason', 'forensicNote', 'M_score_mean',
                                      'M_flag_gt_-1.78', 'M_drivers', 'M_abstain_reason',
                                      'C_score_mean', 'C_flag_ge_4', 'C_flags_fired',
                                      'sloanAccruals', 'sloan_worstQuintile_inShortlist',
                                      'forensicTag'] if c in flag_df.columns]
                if len(_fcols) > 1:
                    sl_out = sl_out.merge(flag_df[_fcols], on='source', how='left')
            _sidelist_plan.append((fname_sidelist, sl_out))
            sidelist_fnames.append(fname_sidelist)
            sidelist_rows[fname_sidelist] = int(len(sl_out))
    except Exception as _e:
        print(f'WARNING: carve-out side-list PREPARATION failed '
              f'({type(_e).__name__}: {_e}); {len(_sidelist_plan)} cohort side-list(s) '
              f'were prepared and are DECLARED, so any that then fail to write will be '
              f'reported by the end-of-run deliverable audit.', flush=True)
    #  EVERY company of every category list: its place and figures, or why it is not ranked.
    if cato.on():
        import transfer_utils as _tu_cat
        _cat_csv = cato.write_csv({lab: (sd or {}).get('category_order') for lab, sd in (
            resdic.get('carveout_sidelists') or {}).items()}, fidag, _tu_cat.EVIDENCE_DIR)
        if _cat_csv:
            print(f'Category ranking, whole pools, written to: {_cat_csv}', flush=True)
    for _sl_fname, _sl_out in _sidelist_plan:
        try:
            _sl_out.to_csv(_sl_fname, index=False)
            print(f'Carve-out side-list written to: {_sl_fname} '
                  f'({len(_sl_out)} row(s) declared)')
        except Exception as _e:
            #  DECLARED ALREADY, so this is loud twice: here, and in the audit banner at
            #  the tail of the log.  The 2026-09-01 lesson is that one WARNING at line
            #  2209 of 5,222 is not a report.
            print(f'!!! CARVE-OUT SIDE-LIST FAILED TO WRITE: {_sl_fname} '
                  f'({type(_e).__name__}: {_e}). It is DECLARED, so the end-of-run '
                  f'deliverable audit will report it MISSING and the run will exit 2.',
                  flush=True)

    # Market-cap band CSVs -- one compact CSV per band, MIRRORING the SideList block
    # above. General (>$300M) top-20 + Mid/Small/Micro top-5. Best-effort + self-
    # contained (never raises; no-op when banding was skipped or absent). SKIPPED
    # entirely when currency data is pending, so no misbanded file ever ships (the
    # General-band CSV would just duplicate the top-20 and the sub-bands would be
    # misbanded) -- the feature becomes correct automatically once reportedCurrency flows.
    #  DECLARED BEFORE WRITTEN, for the same reason and in the same shape as the
    #  side-lists above (2026-09-03).  Every input to the filename is known before the
    #  write: the `_ALLMEMBERS_NOT_A_SELECTION` marker comes from `band_selective`, which
    #  `carveOut.partition_by_marketcap` has already decided.
    band_fnames = []
    band_rows = {}
    _band_plan = []
    try:
        if marketcap_bands and not marketcap_bands.get('currency_pending', True):
            _sel_map = marketcap_bands.get('band_selective') or {}
            _note_map = marketcap_bands.get('band_note') or {}
            for label, band_df in (marketcap_bands.get('bands') or {}).items():
                if band_df is None or band_df.empty:
                    continue
                keep = [c for c in ['source', *lo.score_columns(band_df), 'AggScore', pbr.ROR_COLUMN]
                        if c in band_df.columns]
                out_band = band_df[keep].copy()
                # MIN-N LABEL (audit M5): carry the selectivity statement INTO the file --
                # a "top-5" over a 4-member band selected nothing, and a CSV read out of
                # context gives the reader no way to know that. Also marked in the filename
                # so it is visible before the file is even opened.
                _note = _note_map.get(label, '')
                out_band['band_selection'] = _note
                #  WHICH SCORE THE ROWS ARE SORTED BY, in the file (list_order); absent when it is
                #  AggScore, as before.
                if lo.agg_is_information(band_df):
                    out_band['order_basis'] = lo.basis_text(band_df)
                # AVERAGE VOLUME -- REPORTED, NEVER SCREENED ON (register J-1, CEO
                # 2026-08-06).  Same two columns as the AggScore CSV, for the same reason:
                # these band CSVs ARE the per-band shortlist a human reads.  Appended to an
                # already-selected, already-ordered frame, so it cannot affect membership or
                # order; absence reads as absence (see carveOut.volavg_report_frame).
                try:
                    _bvol = co.volavg_report_frame(list(out_band['source']))
                    out_band['volAvg_report'] = _bvol['volAvg_report'].values
                    out_band['volAvg_asof'] = _bvol['volAvg_asof'].values
                except Exception as _bve:
                    print(f'WARNING: volAvg report columns not added to the {label} band CSV '
                          f'({type(_bve).__name__}: {_bve}); the band selection itself is '
                          f'unaffected (the columns are REPORT-ONLY).', flush=True)
                _selective = _sel_map.get(label, True)
                _marker = '' if _selective else '_ALLMEMBERS_NOT_A_SELECTION'
                fname_band = (f'MarketCapBand_{label}{_marker}-{fidag}_'
                              f'{datasource}_{tickerfilter}.csv')
                _band_plan.append((fname_band, out_band, _note))
                band_fnames.append(fname_band)
                band_rows[fname_band] = int(len(out_band))
        elif marketcap_bands and marketcap_bands.get('currency_pending', True):
            print('Market-cap band CSVs SKIPPED this run: reportedCurrency not yet in the '
                  'data (correct automatically from the next full fetch).', flush=True)
    except Exception as _e:
        print(f'WARNING: market-cap band CSV PREPARATION failed '
              f'({type(_e).__name__}: {_e}); {len(_band_plan)} band CSV(s) were prepared '
              f'and are DECLARED.', flush=True)
    for _b_fname, _b_out, _b_note in _band_plan:
        try:
            _b_out.to_csv(_b_fname, index=False)
            print(f'Market-cap band CSV written to: {_b_fname} '
                  f'({len(_b_out)} row(s) declared)'
                  + (f'   [{_b_note}]' if _b_note else ''))
        except Exception as _e:
            print(f'!!! MARKET-CAP BAND CSV FAILED TO WRITE: {_b_fname} '
                  f'({type(_e).__name__}: {_e}). It is DECLARED, so the end-of-run '
                  f'deliverable audit will report it MISSING and the run will exit 2.',
                  flush=True)

    # READ-ONLY review-reference DATA artifacts (RawMetricsTop100 + CohortMetricStats).
    # Computed AFTER scoring from the RAW metrics captured before normalizeAndDropNA
    # (postBoRank -> rankdic['postScoreMetric_raw']); NEVER read back into scoring or the
    # ranking (see reviewReference module docstring -- feeding cohort stats into the score
    # would be cross-sectional sector-neutralization, CEO-ratified OFF). Gated internally
    # on carve labels present (pre-carve run -> skipped with a note) and fully guarded so
    # it can never crash the deliverables. Filenames travel with the other deliverables.
    #
    #  DECLARED BEFORE THEY ARE WRITTEN (register Q-95, closed 2026-09-07).  These were the
    #  LAST TWO deliverables still appended AFTER their write returned -- so a failed write
    #  removed them from the declaration, and `deliverables.audit_deliverables`, whose
    #  expected set IS this declaration, could not report them missing.  That residual is
    #  named in `deliverables`' own "WHAT THE AUDIT CANNOT DETECT" block.
    #
    #  THE NAMES ARE NOT RE-DERIVED HERE, AND THAT IS THE POINT.  Both the filenames AND
    #  the three preconditions that decide whether either file exists at all (cohort
    #  labels, a captured raw-metric frame, full cohort membership) live in
    #  `reviewReference`; guessing them here would be the second-enumeration defect this
    #  repo has logged twice, and it would be worse than the hole: a caller that declared
    #  two files a legitimate PRE-CARVE run was never going to write would turn a correct
    #  run into an exit-2.  So `plan_live` answers both questions, returns [] with a stated
    #  reason when the gate is closed, and `emit_live` calls the SAME function -- there is
    #  no second copy of either the names or the gate.
    reviewref_fnames = []
    try:
        import reviewReference as rr
        _rr_plan = rr.plan_live(resdic, fidag, datasource, tickerfilter)
        #  DECLARED HERE, i.e. BEFORE the write attempt on the next line.
        reviewref_fnames = list(_rr_plan.get('files') or [])
        rr.emit_live(resdic, fidag, datasource, tickerfilter)
    except Exception as _e:
        #  LOUD, and it names the consequence -- the 2026-09-01 lesson is that one WARNING
        #  at line 2209 of a 5,222-line log is not a report.  Whatever `plan_live` returned
        #  STAYS declared: that is what makes a failed write catchable at all.
        print(f'!!! REVIEW-REFERENCE STAGE FAILED ({type(_e).__name__}: {_e}); '
              f'{len(reviewref_fnames)} artifact(s) are DECLARED, so the end-of-run '
              f'deliverable audit will report any that are absent as MISSING and the run '
              f'will exit 2. Every LATER deliverable still runs.', flush=True)

    # ------------------------------------------------------------------------------ #
    #  UNIVERSE-PROVENANCE SIDECAR (2026-08-03).                                       #
    #                                                                                #
    #  The universe stamp reached the three PICKLES but none of the human-readable      #
    #  deliverables -- and those are what actually get opened, mailed and compared.     #
    #  Every one of them is named `<kind>-<date>_<ds>_<tickerfilter>`, i.e. by a         #
    #  universe NAME whose meaning changed on 2026-08-02, so two files could carry       #
    #  identical names while describing different pools.                                #
    #                                                                                #
    #  A SIDECAR rather than in-file stamping, deliberately:                            #
    #    * the XLSX is produced by a 160 KB generator with its own sheet layout, and     #
    #      threading a stamp through it risks the deck for no extra information;         #
    #    * the CSVs have consumers (baseline_tools, the backtest) that select columns    #
    #      by name, and a sidecar cannot break any of them;                             #
    #    * it covers EVERY deliverable this run wrote, including ones added later,       #
    #      because it lists them by filename.                                           #
    #  Guarded: a sidecar failure must never cost a deliverable.                         #
    # ------------------------------------------------------------------------------ #
    deliverables = ([fname_AggScoretop, fname_presentationtop, fname_forensic]
                    + sidelist_fnames + band_fnames + reviewref_fnames)
    price_room.add_to_csvs(_price_table, deliverables)

    #  THE ROW DECLARATION (2026-09-03).  {filename: len(frame it was written from)} for the
    #  two COMPACT kinds -- the ones no byte floor can judge, because a five-row cohort list
    #  is correct at 187 bytes and a header-only one is correct-looking at 50.
    #  `deliverables.audit_deliverables` counts the rows in the written file and compares;
    #  the two numbers come from different places, which is the only reason a producer that
    #  declared 25 and wrote 0 is catchable.  There is deliberately NO MINIMUM: a cohort can
    #  have one member (the 2026-08-07 Micro band did), so the expectation is always this
    #  run's own frame length.
    _deliverable_rows = {}
    _deliverable_rows.update(sidelist_rows)
    _deliverable_rows.update(band_rows)

    #  DECLARED-BUT-NOT-WRITTEN, MEASURED HERE AND RECORDED IN THE SIDECAR.  Now that the
    #  declaration is INTENT rather than a post-hoc record of success, "declared" and
    #  "written" are two different facts and both have to be representable.  Every write
    #  above has already happened by this point, so this is the complete discrepancy for
    #  everything except the sidecar itself (which is in flight) -- and it is stated in the
    #  artifact that TRAVELS TO DRIVE, not only in the run log, so the discrepancy is
    #  diagnosable from the transferred set alone.
    _declared_absent = [n for n in deliverables if not _os.path.exists(n)]
    if _declared_absent:
        print('!!! DECLARED BUT NOT WRITTEN: %d deliverable(s) -- %s. The end-of-run '
              'deliverable audit will report these MISSING and the run will exit 2.'
              % (len(_declared_absent), ', '.join(_declared_absent)),
              flush=True)

    #  THE SIDECAR DECLARES ITSELF, BEFORE IT IS WRITTEN.  It was appended after
    #  `json.dump` returned, i.e. it had the same hole: a sidecar that failed to write
    #  removed itself from the set the audit measures.  Listing itself inside its own
    #  `deliverables` block is not a problem -- a manifest that names itself is a normal
    #  manifest, and no consumer reads that key programmatically (checked 2026-09-03:
    #  `test_universes` asserts only that it is non-empty; nothing else reads it).
    fname_prov = f'RunProvenance-{fidag}_{datasource}_{tickerfilter}.json'
    deliverables = deliverables + [fname_prov]
    try:
        import json as _json
        _prov = {k: resdic.get(k) for k in (
            'universe', 'universe_label', 'universe_fingerprint', 'universe_exchanges',
            'universe_every_exchange', 'universe_expected_count',
            'universe_definition_changed', 'universe_previous_exchanges',
            'universe_codes_verified', 'universe_note', 'universe_resolved_members')}
        # The explicit member list is recorded for a curated universe -- it IS the
        # definition there, and 144 symbols is cheap.
        if resdic.get('universe_symbols'):
            _prov['universe_symbols'] = list(resdic['universe_symbols'])
        _prov.update({'run_date': fidag, 'datasource': datasource,
                      'tickerfilter_flag': tickerfilter,
                      #  WHICH PANEL WAS SCORED: its own fetch date, and the file on a replay
                      #  (`-loadbometric`).  `panel_loaded_from` None = scored from this fetch.
                      'panel_fetch_date': resdic.get('panel_fetch_date'),
                      'panel_loaded_from': resdic.get('panel_loaded_from'),
                      #  WHICH CODE WROTE THESE FILES (2026-12-15): commit sha + tracked-file
                      #  dirty flag, None with a reason when git is unavailable.
                      'code_version': _code_version(),
                      #  WHICH VETO REGIME PRODUCED THESE FILES (CEO, 2026-08-07).  The
                      #  universe keys above say WHICH NAMES WENT IN; this says which of them
                      #  a gate then removed -- 58.4% of the general pool with the veto on.
                      #  Without it, a vetoed and an un-vetoed run are indistinguishable on
                      #  the one axis that changed the pool.  Never raises (see
                      #  `_veto_provenance`), so it cannot cost the universe stamp.
                      'stage1_veto': _veto_provenance(resdic),
                      #  WHICH FX PRODUCED THESE USD NUMBERS (2026-08-08).  A stale-FX run
                      #  and a clean-FX run must NEVER produce identical artifacts -- that
                      #  is the 2026-08-07 post-mortem rule (the allowlist note in
                      #  Sbocker.transfer_outputs_to_drive), and FX is
                      #  now a live input that can differ run to run or fail outright.
                      #  `fx_rates_as_of` + the dated FxRates_*.csv are what make
                      #  the two distinguishable on the receiving machine.
                      #
                      #  READ FROM MODULE STATE, NEVER FROM resdic: on the -loadbometric /
                      #  -loadboresults paths resdic is rebuilt from a SAVED pickle, which
                      #  can carry a PREVIOUS run's FX stamp. carveOut's state always
                      #  describes the process that is writing this file.
                      'fx_rates': _fx_provenance(resdic),
                      'deliverables': list(deliverables),
                      #  WHAT `deliverables` NOW MEANS, SAID IN THE FILE (2026-09-03).
                      #  Before this change the key was a record of files that HAD been
                      #  written; it is now the producer's INTENT, declared before each
                      #  write.  Two sidecars either side of this change would otherwise
                      #  make the same claim while meaning different things -- which is the
                      #  exact defect this sidecar was created to end (a universe NAME whose
                      #  meaning changed on 2026-08-02).  So the semantics are stamped, and
                      #  the discrepancy is published beside them rather than left to be
                      #  inferred from a directory listing.
                      'deliverables_declaration': 'declared-intent-before-write',
                      'deliverables_declared_not_written':
                          list(_declared_absent),
                      'deliverables_expected_rows': dict(_deliverable_rows)})
        #  WHICH SCORE ORDERED THE GENERAL LIST; no key = AggScore, as in every older run.
        if resdic.get('list_order'):
            _prov['list_order'] = resdic['list_order']
        _cat_prov = {lab: cato.basis_text(sd['postRank'])
                     for lab, sd in (resdic.get('carveout_sidelists') or {}).items()
                     if sd and sd.get('category_order') is not None}
        if _cat_prov:
            _prov['category_order'] = _cat_prov
        if not _prov.get('universe_fingerprint'):
            _prov['universe_fingerprint'] = 'unknown-not-stamped'
            _prov['warning'] = ('this run carried no universe stamp; its membership is '
                                'NOT establishable from the artifacts')
        with open(fname_prov, 'w') as _f:
            _json.dump(_prov, _f, indent=1, default=str)
        _vp = _prov.get('stage1_veto') or {}
        print(f'Universe provenance sidecar written to: {fname_prov} '
              f"(universe={_prov.get('universe')} "
              f"fingerprint={_prov.get('universe_fingerprint')} "
              f"stage1_veto={_vp.get('status')} pools={_vp.get('pools')})", flush=True)
    except Exception as _e:
        print(f'!!! UNIVERSE-PROVENANCE SIDECAR FAILED: {fname_prov} '
              f'({type(_e).__name__}: {_e}). The other deliverables are unaffected, but '
              f'the sidecar is DECLARED, so the end-of-run audit will report it MISSING '
              f'and the run will exit 2.', flush=True)

    # ------------------------------------------------------------------------------ #
    #  INDUSTRY COUNTER -- top-100 and top-20 (CEO, 2026-08-04).                       #
    #                                                                                #
    #  The 07-17 corrected top-100 holds 11 Marine Shipping (7 of the top-20) and NO   #
    #  deliverable said so.  The CEO reviews the shortlist by hand, so concentration is #
    #  something he has to SEE -- it is NOT something the filter may act on (standing   #
    #  ruling: no hard gates in the filtering logic).                                   #
    #                                                                                #
    #  Printed LAST, after every deliverable, so it is the composition summary of the   #
    #  files just listed and so nothing downstream of it exists to be influenced.       #
    #  Counts THE SAME twenty names the deck presents (generalTopN, shared with         #
    #  createPresentation) rather than a second guess at the general top-N.             #
    #  Read-only + guarded: no resdic key is written, no frame is mutated, and a failure #
    #  here costs a text block, never a deliverable.                                    #
    # ------------------------------------------------------------------------------ #
    try:
        import industry_concentration as ic
        _cdx_ind = resdic.get('cdx_df')
        _uni = (sorted(set(_cdx_ind['source']))
                if _cdx_ind is not None and 'source' in getattr(_cdx_ind, 'columns', [])
                else None)
        _top100 = list(fb_df['source'].head(ntopagg))
        _top20 = list(generalTopN(fb_df, marketcap_bands, ntopxlsx,
                                  warn=False)['source'].head(ntopxlsx))
        print("\n" + "\n".join(ic.report_lines(
            _top100, _top20, universe_sources=_uni,
            labels=(f'top-{ntopagg}', f'top-{ntopxlsx}'))), flush=True)
    except Exception as _e:
        print(f'WARNING: industry counter skipped ({type(_e).__name__}: {_e}); '
              f'deliverables unaffected.', flush=True)

    #  CLOSE THE HTTP WINDOW opened at the top of this function.  Guarded: an audit
    #  input must never be the thing that costs a deliverable.
    try:
        resdic['deliverable_http'] = gdg.http_tally_delta(_deliv_http_base)
        _dh = resdic['deliverable_http']
        _429 = (_dh.get('by_status') or {}).get(429, 0)
        print('DELIVERABLE-STAGE HTTP: %d request(s), %d x 429, %d non-200. Every retry '
              'is a separately charged request.'
              % (_dh.get('calls', 0), _429, _dh.get('non_200', 0)), flush=True)
    except Exception as _e:
        print(f'WARNING: deliverable HTTP tally unavailable '
              f'({type(_e).__name__}: {_e}); the audit will not be able to attribute a '
              f'failure to throttling.', flush=True)

    #  THE DECLARED SET, RECORDED FOR THE AUDIT.  Same list this function returns and the
    #  same list the RunProvenance sidecar carries -- deliberately not a second
    #  enumeration.  `deliverables.audit_deliverables` measures reality against THIS.
    resdic['declared_deliverables'] = list(deliverables)
    resdic['deliverable_rows'] = dict(_deliverable_rows)

    # Return the human-readable top-N deliverables just written (same pattern as
    # utils.saveWrapper returning its pickle name) so Sbocker.main can copy them to
    # the Drive-synced transfer dir at the pre-ingestion phase boundary. Data-only:
    # nothing here changes scoring/ranking/forensic output.
    return deliverables

def _current_ratio_panel_table(cdx_df):
    """{source: currentRatio} for the published `currentRatio` column, COMPUTED from the
    run's OWN panel.  Newest row per source, taken by DATE (same reason as
    `_pe_ttm_panel_table`).  Returns {} on any failure -- this feeds a REPORT column, so it
    degrades to the vendor fallback rather than costing the CSV.

    *** THE DEFECT THAT FORCED THIS (2026-08-24). ***  The column was FMP's `currentRatio`
    read straight off a SEPARATE live `v3/ratios/<symb>?period=quarter&limit=4` call and
    printed.  The consumer TYPE-CHECKED the value and never VALUE-CHECKED it, so a vendor
    `0` formatted as "0.0000" while a missing key correctly produced the 'NaN' sentinel.
    On the shipped 2026-08-22 CUR6K top-100 that put 0.0000 against `092730.KQ` at **RANK
    7** and `041830.KQ` at rank 27 -- and `generate_presentation` flags `currentRatio < 1.0`
    as a solvency red flag, so a rank-7 pick shipped a red flag it does not have, in the CSV
    the CEO's manual review reads.  Both names are solvent by a wide margin: the panel's own
    balance sheet gives 184,604,415,000 / 32,089,653,000 KRW = **5.75** and
    230,256,128,000 / 43,462,233,000 = **5.30**.

    IT IS NOT A COLUMN-WIDE ERROR, AND THAT WAS CHECKED BEFORE CHANGING ANYTHING.  Across
    the same 100 names the vendor value and this computed one agree to a relative difference
    below 4e-5 on 97 of them; the only other deviation is `067160.KQ` at 7.8%, a
    reporting-vintage difference (the live call's newest quarter is later than the panel's),
    not a defect.  The two zeros are the whole population, both `.KQ`, 2 of 18 Korean names
    and 0 of 82 others.

    WHY COMPUTE RATHER THAN VALUE-CHECK THE CELL.  The house rule: the vendor supplies RAW
    INPUTS, we compute the derived quantity -- the same rule that moved `PE-ratio`,
    `dividendYield` and `GrahamNumberToPrice` off the vendor's own fields.  The
    reconstruction is free: `totalCurrentAssets` and `totalCurrentLiabilities` are already
    in the panel, and the ratio IS their quotient (verified: the panel's own `currentRatio`
    column equals the quotient to floating point on both zero cases).  A value-check alone
    would still leave the published number coming from a second, later, unreconciled live
    call -- a whole class of divergence, not one bad cell.

    *** THIS DOES NOT REMOVE AN API CALL, AND AN EARLIER FRAMING SAID IT WOULD. ***  The
    same `v3/ratios` response still supplies `grossProfitMargin`, so the call stays.  What is
    removed is the DIVERGENCE, not the request.  (It also supplied the `priceEarningsRatio`
    vendor fallback until 2026-09-03; that fallback is gone, and `currentRatio` is now the
    LAST vendor field this response is read for besides `grossProfitMargin` -- so if the
    margin ever moves to the panel too, the whole `v3/ratios` call goes with it, ~97 GETs
    per run.  Not done here: `grossProfitMargin`'s panel reconstruction has not been checked.)

    SCORING IS UNAFFECTED AND THIS IS MEASURED, NOT ASSUMED.  `uCurrentRatio` is
    `FIELD_EVIDENCE='counts'`, so a 0 behaves in Stage-1 exactly as a NaN does, and of the
    407 general-pool `uCurrentRatio` ejections **0 of 407 flip** when the impossible zeros
    are repaired.  This is a DISPLAY change.
    """
    try:
        if cdx_df is None:
            return {}
        cols = getattr(cdx_df, 'columns', [])
        if 'totalCurrentAssets' not in cols or 'totalCurrentLiabilities' not in cols:
            return {}
        df = cdx_df.copy()
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.sort_values(['source', 'date'], ascending=[True, False])
        newest = df.groupby('source', sort=False).head(1)
        out = {}
        for _, r in newest.iterrows():
            ca = pd.to_numeric(r.get('totalCurrentAssets'), errors='coerce')
            cl = pd.to_numeric(r.get('totalCurrentLiabilities'), errors='coerce')
            ratio = (ca / cl) if (pd.notna(ca) and pd.notna(cl) and cl != 0) else None
            out[r['source']] = _current_ratio_value(ratio)
        return out
    except Exception:
        return {}


def _current_ratio_value(v):
    """`v` as a float if it is a POSSIBLE current ratio, else None.

    THE ONE RULE, and it is the rule the old type-check was missing: a current ratio of
    exactly ZERO is not a solvency reading, it is a vendor null wearing a number.  It would
    mean a company with current assets of exactly nothing while carrying current
    liabilities -- and the two names it fired on hold 184.6bn and 230.3bn KRW of current
    assets.  A NEGATIVE ratio is impossible on the same argument (neither side of the
    quotient can be negative), and a non-finite one is arithmetic debris.  All three become
    None, which the caller renders as the 'NaN' sentinel a MISSING key already produced --
    so "the vendor said nothing" and "the vendor said something impossible" finally read the
    same, which is the whole defect.

    WHAT THIS CANNOT DETECT: a WRONG-BUT-POSSIBLE ratio.  A vendor 1.0 on a company whose
    balance sheet says 5.75 passes this guard untouched and would still ship a red flag one
    side of the deck's 1.0 line.  Nothing here reconciles the two sources -- reading the
    panel is what does that, and this function is only the backstop for the path where the
    panel cannot answer.
    """
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0:
        return None
    return f


# =========================================================================== #
#  ONE P/E, ON ONE BASIS, AND THE BASIS IS PUBLISHED WITH IT                    #
#  (CEO ruling, 2026-09-03)                                                     #
# =========================================================================== #
#  THE DEFECT.  On the shipped 2026-08-31 run the #1 name showed the SAME FACT as two
#  different numbers in two deliverables the CEO reads side by side:
#
#      TNK, 2026-08-31          AggScoreTop100      PresentationTop20.xlsx
#      P/E                      2.4980              5.26
#      GrahamNumberToPrice      2.2941              1.31
#
#  Three price bases and two earnings bases between them, and not one label anywhere.  The
#  CSV's 2.4980 was `1 / (rpy x earningsYield)` on the NEWEST SINGLE QUARTER, annualised --
#  so a name at a cyclical peak published a quarter's peak earnings as if it earned that
#  four times a year.  TNK is a crude tanker owner at a freight peak, which is exactly the
#  shape that flatters most: its newest quarter annualises to EPS 25.97 against a
#  trailing-twelve-month 17.01, so the published P/E was a THIRD too cheap.
#
#  THE RULING, TWO STANDING RULES MEETING.
#    (a) COMPUTE, DO NOT CONSUME.  One basis, and it is OURS: TTM EPS over the price the
#        ratio is actually taken at.  FMP's `priceEarningsRatio` is DROPPED FROM THE
#        DELIVERABLE ENTIRELY -- not relabelled and shown beside ours.  A vendor second
#        opinion on a quantity we compute is not extra information, it is a contradiction
#        the reader has to arbitrate with no basis for doing so.
#    (b) WHERE TWO OF OUR OWN BASES BOTH APPLY, PUBLISH THE LESS FLATTERING ONE.  The CEO:
#        "we should always side with being more careful and pick the 'lesser' [depending on
#        direction of good] number."  For a P/E, less flattering is HIGHER, and at a
#        cyclical peak TTM is the higher one.  The caveat he accepted rather than had
#        hidden from him: less flattering is NOT always more accurate -- a company whose
#        newest quarter just collapsed shows a WORSE single-quarter P/E than TTM, and this
#        rule will understate its cheapness.  For a preserve-capital list that is the right
#        error to make, and the `PE-ratio_basis` column is what lets him overrule it by eye.
#
#  WHY THIS IS NOT MERELY A DIFFERENT WINDOW.  `epsTTM` is stamped at ingest by
#  `getData_fmp.stamp_frequency_and_graham` as `sum(netIncome over rpy rows) /
#  weightedAverageShsOut` -- rpy-aware, so a semi-annual filer sums 2 rows for a real
#  twelve months, and on the SAME share basis as the panel `price`
#  (`marketCap / weightedAverageShsOut`).  So `price / epsTTM` is:
#    * FX-FREE BY CONSTRUCTION.  Both legs are `reportedCurrency` quantities off one row of
#      one panel, so no rate can be stale or wrong.  This is the property that makes the
#      Graham ratio safe (register N-3) and it now covers the P/E too.  Dividing the CSV's
#      `price` COLUMN by `epsTTM` would NOT have it: that column is a live profile quote in
#      the TRADING currency (SHEL.L quotes GBp and reports USD), so it would have restored
#      exactly the currency-mixing defect N-3 exists to remove, on the CEO's own front page.
#      That is the one reading of "at the displayed price" this deliberately does not take,
#      and `PE-ratio_basis` says so on every row.
#    * INDEPENDENT OF THE VENDOR'S PRICE.  `earningsYield` is FMP's own field, computed
#      against FMP's price -- the very price `nan_policy` section 5 refuses on the ATRI and
#      QBY0.DE shapes.  The new basis reads the run's own corrected panel instead.
#    * NOT THE SCORED METRIC, AND THAT STAYS ON PURPOSE.  Stage-2's `earnYield` is a
#      SIXTEEN-QUARTER windowed mean (`stage2_metrics.STAGE2_METRIC_SPEC`, WINDOW_SCORING).
#      A report column is the P/E a reader would compute from today's statements; a score
#      wants a cycle-length average.  They share a panel and a sign convention, not a value.
#
#  WHAT A READER SEES.  `PE-ratio` carries the number and `PE-ratio_basis`, immediately
#  beside it, carries one of the four tokens below -- so a blank is never ambiguous between
#  "loss-maker", "we refused a corrupt input" and "the panel had nothing".
PE_BASIS_TTM = 'epsTTM/periodEndPrice(reportedCurrency)'
PE_BASIS_REFUSED = 'refused-input'
PE_BASIS_NO_TTM_EPS = 'no-positive-ttm-eps'
PE_BASIS_UNAVAILABLE = 'unavailable'

#  THE PANEL FIELDS THE PUBLISHED P/E IS BUILT FROM, listed so `_pe_refused_sources` cannot
#  drift away from `_pe_ttm_panel_table`.  `price` and `epsTTM` are what the ratio divides;
#  the other three are what THEY are derived from at ingest, and a section-5 refusal lands on
#  the RAW field, so checking only the derived pair would miss the refusal that caused the gap.
PE_INPUT_FIELDS = ('price', 'epsTTM', 'marketCap', 'weightedAverageShsOut', 'netIncome')


def _pe_cell(pe_ours, symb, refused_sources):
    """The published `PE-ratio` cell and WHY -- ('value-or-NaN', basis-token).

    EXTRACTED SO THE DECISION CAN BE TESTED (2026-09-01), and it earns the extraction: it
    used to be an inline four-branch chain in the middle of a ~300-line function, beside two
    API responses, so the only way to check it was to assert on the ORDER OF TOKENS in this
    file -- and a mutation that DELETED the refusal branch survived that assertion, because
    the token still appears where the set is built.  A three-way decision that picks what
    the CEO reads deserves to be callable.

    THE THREE OUTCOMES, and the vendor is no longer one of them (CEO ruling, 2026-09-03):
      PE_BASIS_TTM          our own panel answered -- `price / epsTTM`, the normal case.
      PE_BASIS_REFUSED      section 5 refused one of `PE_INPUT_FIELDS` on this name's newest
                            row.  Publish NaN.
      PE_BASIS_NO_TTM_EPS   the panel is intact and there is simply no positive trailing
                            EPS -- a loss-maker.  Publish NaN: a negative P/E on a value
                            screen invites the reading "cheap", which is the sign-inversion
                            class this repo keeps finding.
    (`PE_BASIS_UNAVAILABLE` is the caller's token for a name absent from the panel table
    altogether; it never reaches this function's refusal branches.)

    THE REFUSAL IS TESTED FIRST, AND THAT ORDER IS NOW LOAD-BEARING (found while testing
    the new basis, 2026-09-03).  It used to be tested SECOND, after the computed value, and
    that was harmless only because of what the old basis read: a section-5 refusal NULLED
    `earningsYield` itself, so a refused name could never produce a computed value and the
    order could not be observed.  The new basis reads `price` and `epsTTM`, and both are
    DERIVED COLUMNS STAMPED BEFORE THE REFUSAL RUNS -- `getData_fmp` calls
    `stamp_frequency_and_graham` during frame assembly and `refuse_impossible_cells` after it,
    per ticker.  So section 5 can refuse `marketCap` (which is exactly what the price-scale
    rule refuses -- not `price`) and leave a perfectly finite `price` behind it, derived from
    the very market cap just judged corrupt.  Tested value-first, that name would publish a
    P/E built on a refused input and label it as ours.
    That is also `refuse_impossible_cells`'s own stated rule, applied one layer out: when a
    relation is violated BOTH sides are refused, because "using either one as if it were the
    sound half is exactly the assumption that produced the finding in the first place".

    THE FOURTH OUTCOME IS DELETED, NOT DISABLED.  There used to be a `vendor` branch that
    published FMP's `priceEarningsRatio` for any name our panel could not answer for, behind
    a positive-sign test.  It is gone under (a) COMPUTE, DO NOT CONSUME.  Two things are
    lost with it and they are named rather than glossed: a genuine loss-maker whose VENDOR
    P/E was positive on a different (fiscal-year) window now shows NaN instead of a number,
    and so does a name whose panel row is simply missing.  Both were mixing a second,
    unlabelled basis into a column whose whole promise is that it has one -- which is what
    the CSV was doing on the shipped runs, and the reason a reader could not tell the 2.4980
    from the 5.26.
    """
    if str(symb) in (refused_sources or ()):
        return 'NaN', PE_BASIS_REFUSED
    if pe_ours is not None:
        return "{:.4f}".format(pe_ours), PE_BASIS_TTM
    return 'NaN', PE_BASIS_NO_TTM_EPS


def _pe_refused_sources(cdx_df):
    """Sources whose NEWEST row had ANY of `PE_INPUT_FIELDS` REFUSED by nan_policy section 5.

    A REFUSAL AND AN ABSENCE ARE DIFFERENT FACTS AND MUST NOT PRINT AS ONE.  Both give a
    blank `PE-ratio`, but "the pipeline judged this name's inputs to contradict each other"
    and "this company has no positive trailing earnings" are different things to know about a
    name in the CEO's top 20, so they get different `PE-ratio_basis` tokens.  This mirrors the
    `_cr_refused` idiom the `currentRatio` column already uses.

    IT USED TO WATCH ONE FIELD, AND IT WATCHED THE WRONG ONE AS OF 2026-09-03: it checked
    `earningsYield`, because the published P/E was `1 / (rpy x earningsYield)`.  The P/E is
    now `price / epsTTM`, so the fields that can make it wrong are the ones in
    `PE_INPUT_FIELDS` -- the two the ratio divides plus the three they are derived from at
    ingest, since a section-5 refusal lands on the RAW field.  Watching a field the number no
    longer reads would have mislabelled every refusal as a loss-maker.

    THE VENDOR-FALLBACK ARGUMENT THAT USED TO LIVE HERE IS RETIRED WITH THE FALLBACK.  It ran:
    a refused name must not fall back to FMP's `priceEarningsRatio`, because that is derived
    from the SAME price the refusal rejected (1/1000 of the truth on the ATRI shape, ~100x too
    small on the QBY0.DE shape), so the fallback republishes the defect the refusal exists to
    remove.  There is no fallback now, so the hazard is structural rather than guarded --
    but the DISTINCTION is kept, because it is what the basis column reports.
    """
    try:
        import nan_policy as _npol
        cols = getattr(cdx_df, 'columns', [])
        if cdx_df is None or _npol.SANITY_REFUSED_COLUMN not in cols or 'source' not in cols:
            return set()
        df = cdx_df.copy()
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        newest = df.sort_values(['source', 'date'], ascending=[True, False]).groupby(
            'source', sort=False).head(1)
        mask = None
        for _f in PE_INPUT_FIELDS:
            m = _npol.refused_fields_mask(newest, _f).fillna(False)
            mask = m if mask is None else (mask | m)
        if mask is None:
            return set()
        return set(newest.loc[mask.to_numpy(dtype=bool), 'source'].astype(str))
    except Exception:
        #  A REPORT column: degrade to "not refused" rather than cost the CSV.  The cell is
        #  still blank; only the reason it gives is coarser.
        return set()


def _pe_ttm_panel_table(cdx_df):
    """{source: (period-end price, trailing-twelve-month EPS)} from the run's OWN panel.

    Newest row per source, taken by DATE rather than by arrival order, because nothing on
    this path guarantees the ingestion order (the same reason Stage-1 and Stage-2 both
    re-sort at their own boundary).  Returns {} on any failure -- this feeds a REPORT column,
    so it degrades to a blank rather than costing the CSV.

    BOTH LEGS COME OFF ONE ROW OF ONE PANEL, which is the whole point: `price` is
    `marketCap / weightedAverageShsOut` and `epsTTM` is
    `sum(netIncome over rpy rows) / weightedAverageShsOut`, both stamped at ingest by
    `getData_fmp.stamp_frequency_and_graham`, both in `reportedCurrency`, both on the same
    share basis.  Their ratio therefore has no currency in it and no rpy correction left to
    apply -- unlike the `1 / (rpy x earningsYield)` reading this replaces, which needed a
    per-source annualisation factor and inherited FMP's price.

    IT REPLACES `_pe_panel_table`, WHICH IS DELETED RATHER THAN KEPT BESIDE IT.  Two
    definitions of one published ratio drifting apart is the defect class this file keeps
    finding; a superseded helper left in place under its old name is how the second
    definition gets there.
    """
    try:
        cols = getattr(cdx_df, 'columns', [])
        if cdx_df is None or 'price' not in cols or 'epsTTM' not in cols:
            return {}
        df = cdx_df.copy()
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.sort_values(['source', 'date'], ascending=[True, False])
        newest = df.groupby('source', sort=False).head(1)
        px = pd.to_numeric(newest['price'], errors='coerce')
        eps = pd.to_numeric(newest['epsTTM'], errors='coerce')
        return {s: (float(p), float(e))
                for s, p, e in zip(newest['source'].astype(str), px, eps)}
    except Exception:
        return {}


def _pe_ttm_ratio(table, symb):
    """The published `PE-ratio` for `symb`, COMPUTED, or None if the panel cannot answer.

    `price / epsTTM` on the newest panel row -- see the ruling block above this group for
    why that basis and not the other three that were in circulation.

    NONE (-> a blank cell, never a fallback) when either leg is missing, non-finite, or NOT
    POSITIVE.
      * a non-positive `epsTTM` is a LOSS-MAKER over the trailing year.  There is no
        meaningful P/E; publishing the negative one invites it to be read as "cheap", which
        is the sign-inversion class this repo keeps finding.
      * a non-positive `price` is corrupt, not cheap: `marketCap / weightedAverageShsOut`
        cannot be <= 0 for a live listing, so the honest answer is that we do not know.

    NO SECOND FALLBACK BASIS, deliberately.  `1 / (rpy x earningsYield)` still computes for
    some of the names this refuses, and using it would put two bases in one column again --
    which is the exact defect being fixed.  One name, one number, or nothing.
    """
    try:
        px, eps = table.get(symb, (None, None))
        if px is None or eps is None:
            return None
        if not np.isfinite(px) or not np.isfinite(eps) or px <= 0 or eps <= 0:
            return None
        return float(px) / float(eps)
    except Exception:
        return None


# =========================================================================== #
#  THE DISPLAY COLUMNS THAT MIXED TWO CURRENCIES  (register N-3, CEO 2026-08-13) #
# =========================================================================== #
#  THE DEFECT.  `GrahamNumberToPrice` was `v3/key-metrics.grahamNumber / v3/profile.price`
#  -- a STATEMENT-currency numerator over a TRADING-currency denominator, with no FX
#  anywhere.  Every cross-listed name in the shortlist therefore published a ratio off by
#  its own exchange rate.  MEASURED on the shipped 2026-08-13 top-100:
#
#      SKHY        6763.0518     (KRW graham / USD price)     true, panel-computed: 3.99
#      SMSN.L        51.7596     (KRW graham / USD price)     true:                 0.23
#      SHEL.L         0.0113     (USD graham / GBp price)     true:                 1.47
#      column median  0.5275                                  true median:        0.9545
#
#  and the direction matters as much as the size: SKHY read as a 6,763x Graham bargain and
#  SHEL.L as 88x overvalued, from the same bug.  The RANKING WAS NEVER AFFECTED -- Stage-2
#  builds `grahamNumberToPrice` from the panel, where numerator and denominator are both in
#  `reportedCurrency` (`createDicts`: Upper='grahamNumber', Lower='price', and panel `price`
#  IS `marketCap / weightedAverageShsOut`, i.e. a statement-currency quantity).  This was a
#  DISPLAY defect only -- but the display is what the shortlist is read from.
#
#  THE FIX IS THE HOUSE RULE, NOT AN FX PATCH.  We could have multiplied by the run's live
#  rate; instead the column is now sourced from the metric the pipeline ALREADY COMPUTED for
#  the score.  The vendor supplies raw inputs; we compute the derived quantity.  An FX patch
#  would have left two definitions of one ratio in the codebase, and the whole class of
#  defect this repo keeps finding is two definitions drifting apart.
#
#  A SECOND CURRENCY DEFECT IS **NOT** FIXED HERE AND MUST NOT BE READ AS FIXED: the `price`
#  column itself is a raw quote in the LINE'S OWN currency (000660.KS = 1,616,000 KRW next
#  to TNK = 76.21 USD).  Converting it would be wrong -- the CEO reads it as the price he
#  would pay -- so it is LABELLED instead, by the new `priceCurrency` column beside it.
#  THE TOKENS NAME A BASIS, NOT A CODE PATH (CEO requirement, 2026-09-03).  They used to
#  read `scored` / `panel-latest`, which told a reader WHERE the number came from inside this
#  program and nothing about WHICH PRICE or WHICH EARNINGS it divides -- and the price is the
#  whole question, because the XLSX was simultaneously publishing FMP's annual `grahamNumber`
#  over the DCF endpoint's quote under the same English name (TNK, 2026-08-31: 2.2941 here
#  against 1.31 there).  That vendor column is now deleted; these say what survives.
#
#  BOTH BASES ARE FX-FREE and both divide by the PERIOD-END price
#  (`marketCap / weightedAverageShsOut`, `reportedCurrency`) -- NOT the `price` column in this
#  same CSV, which is a live profile quote in the trading currency.  `grahamNumber` is
#  `sqrt(22.5 x epsTTM x bookValuePerShare)`, stamped at ingest, so both legs are statement
#  currency and no rate can be stale or wrong.  The two differ only in WINDOW: the scored one
#  is Stage-2's sixteen-quarter mean of the per-row ratio (the literal number that RANKED the
#  name), the fallback is the newest row alone.
GRAHAM_BASIS_SCORED = 'scored:16q-mean of ttmGraham/periodEndPrice'
GRAHAM_BASIS_PANEL = 'panel-latest:ttmGraham/periodEndPrice'


def _graham_to_price_panel_latest(cdx_df):
    """{source: grahamNumber / price} from the NEWEST panel row per source.

    FX-FREE BY CONSTRUCTION, which is the entire point: both columns are `reportedCurrency`
    quantities off the same row of the same panel (`grahamNumber` is stamped in-pipeline by
    `getData_fmp.stamp_frequency_and_graham`; `price` is `marketCap / weightedAverageShsOut`),
    so their ratio has no currency in it at all and no rate can be stale or wrong.

    This is the FALLBACK basis, not the primary -- see `_graham_to_price_published`.  Newest
    row taken by DATE, not by arrival order, for the same reason `_pe_ttm_panel_table` does.
    Returns {} on any failure: this feeds a report column and must not cost the CSV.
    """
    try:
        cols = getattr(cdx_df, 'columns', [])
        if cdx_df is None or 'grahamNumber' not in cols or 'price' not in cols:
            return {}
        df = cdx_df.copy()
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.sort_values(['source', 'date'], ascending=[True, False])
        newest = df.groupby('source', sort=False).head(1)
        gn = pd.to_numeric(newest['grahamNumber'], errors='coerce')
        px = pd.to_numeric(newest['price'], errors='coerce')
        ratio = (gn / px.where(px > 0)).replace([np.inf, -np.inf], np.nan)
        return {s: float(v) for s, v in zip(newest['source'], ratio) if np.isfinite(v)}
    except Exception:
        return {}


def _graham_to_price_published(raw_df, cdx_df):
    """({source: value}, {source: basis}) for the published `GrahamNumberToPrice`.

    PRIMARY = THE SCORED METRIC (`resdic['postScoreMetric_raw']['grahamNumberToPrice']`).
    Deliberately the literal number that ranked the name rather than a fresh point-in-time
    reading, because publishing a DIFFERENT number under a scored metric's own name is how
    `CycleHeat` came to ship a column whose correlation with the truth was -1.0000.  One name,
    one number.

    FALLBACK = the newest panel row, used ONLY where the scored value is NaN -- i.e. where
    Stage-2's window could not compute the metric and `normalizeAndDropNA` imputed it.  On
    the 2026-08-13 top-100 that is exactly THREE names -- STRT, ENS and PET.TO -- and for all
    three the newest row DOES compute (1.2613 / 0.5086 / 0.3024).  Publishing that is more
    informative than a blank.
    (An earlier version of this note said "exactly two names (STRT, PET.TO)" and UNDERSTATED
    its own evidence, reviewer L-1: the fallback set is EXACTLY the >=90%-imputed set found by
    register N-4 -- all three names, no more and no fewer.  That coincidence is not decoration,
    it is the mechanism: Stage-2 imputes the metric precisely when its window cannot compute
    it, which is the same condition that drives `imputed_weight_share` up.)

    THE MIX IS NAMED, NOT SILENT -- and from 2026-08-13 it is a COLUMN, not just a log line
    (`GrahamNumberToPrice_basis`, reviewer H-2).  The basis map is returned so the caller can
    publish and log which names fell back, as `PE-ratio_basis` now does for the P/E.  A column
    that quietly carries two bases is a column that has stopped meaning one thing.

    NO VENDOR FALLBACK AT ALL, unlike the P/E.  The vendor's value here IS the defect: it is
    the FX-mixed ratio this whole block exists to remove, so falling back to it would restore
    the bug for precisely the names we know least about.
    """
    vals, basis = {}, {}
    try:
        cols = getattr(raw_df, 'columns', [])
        if raw_df is not None and 'source' in cols and 'grahamNumberToPrice' in cols:
            v = pd.to_numeric(raw_df['grahamNumberToPrice'], errors='coerce')
            for s, x in zip(raw_df['source'], v):
                if np.isfinite(x):
                    vals[s] = float(x)
                    basis[s] = GRAHAM_BASIS_SCORED
    except Exception:
        pass
    for s, x in _graham_to_price_panel_latest(cdx_df).items():
        if s not in vals:
            vals[s] = x
            basis[s] = GRAHAM_BASIS_PANEL
    return vals, basis


def _dividend_yield_ttm_from_panel(cdx_df):
    """{source: TRAILING-TWELVE-MONTH dividend yield, in PERCENT} from the run's own panel.

    THE DEFECT THIS REPLACES, AND IT IS NOT THE ONE THE BRIEF NAMED.  The column was
    `v3/key-metrics?period=quarter.dividendYield * 100`, and the brief that raised it read
    `TCL-A.TO = 259.87%` as a vendor fraction that was already a percent being multiplied by
    100 again.  IT IS NOT.  Our OWN panel, computed independently, puts TCL-A.TO's trailing
    yield at 272.6%: its newest row pays CAD 1.1536bn of dividends against a CAD 444m market
    cap after the price fell 23.10 -> 5.31 in one quarter.  That is a real distribution (or
    real broken vendor data about one), not a unit error, and `*100` is arithmetically
    correct.  The prescription was wrong and is recorded here so the next reader does not
    "fix" a scaling bug that never existed.

    THE DEFECT THAT IS REAL: `period=quarter` makes it a SINGLE QUARTER's yield published
    under a name every reader takes as ANNUAL.  Across the shipped 2026-08-13 top-100 the
    median ratio of the true trailing-twelve-month yield to the published number is 3.09
    across the 57 names that pay anything at all -- i.e. the column understated income by
    roughly the number of periods in a year, for every dividend payer in the shortlist.  SHEL.L shipped 0.9957% against a real trailing 3.87%; TNK shipped 1.9184%
    against 3.07%.  A 4x understatement of yield is not cosmetic on a value screen.

    THE BASIS: `-sum(dividendsPaid over rpy rows) / marketCap(newest row) * 100`.
      * `dividendsPaid` is a cash OUTFLOW and therefore negative in FMP's cash-flow
        statement, hence the leading minus; a POSITIVE reported value is refused rather than
        sign-flipped, because we do not know what it would mean.
      * `rpy` is the source's own rows-per-year, so a semi-annual filer sums 2 rows for a
        real twelve months instead of 4 rows for twenty-four -- the same treatment
        `stamp_frequency_and_graham` gives EPS.
      * numerator and denominator are BOTH `reportedCurrency`, so this is FX-free by
        construction -- the same property that makes the Graham ratio above safe.
      * the window must be COMPLETE (all `rpy` rows present and numeric).  A 3-of-4 sum
        masquerading as a year is the failure mode `ttm_aligned_sums` exists to refuse, and
        it would UNDERSTATE the yield, which is the direction that reads as safe.
    Returns {} on any failure.
    """
    try:
        cols = getattr(cdx_df, 'columns', [])
        if cdx_df is None or 'dividendsPaid' not in cols or 'marketCap' not in cols:
            return {}
        import reporting_period as _rp
        df = cdx_df.copy()
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.sort_values(['source', 'date'], ascending=[True, False])
        try:
            freq = _rp.frequency_by_source(df, verbose=False)
        except Exception:
            freq = None
        out = {}
        for s, g in df.groupby('source', sort=False):
            try:
                rpy = int(_rp.rows_per_year(freq, s) if freq is not None
                          else _rp.DEFAULT_ROWS_PER_YEAR)
            except Exception:
                rpy = int(_rp.DEFAULT_ROWS_PER_YEAR)
            dp = pd.to_numeric(g['dividendsPaid'], errors='coerce').head(rpy)
            mc = pd.to_numeric(g['marketCap'], errors='coerce').iloc[0]
            if len(dp) < rpy or not dp.notna().all() or not np.isfinite(mc) or mc <= 0:
                continue
            total = float(dp.sum())
            if total > 0:
                continue                    # sign convention violated -- refuse, never flip
            #  `+ 0.0` NORMALISES NEGATIVE ZERO, and it is not a cosmetic (reviewer H-3).
            #  A non-payer sums `dividendsPaid` to exactly 0.0, and IEEE-754 makes `-0.0 / mc`
            #  a NEGATIVE zero, which `_fmt4` renders as `'-0.0000'`.  That hit 20 of the 100
            #  names on the shipped 2026-08-13 top-100 -- a fifth of the shortlist showing a
            #  negative-signed dividend yield -- and it was a REGRESSION against the vendor
            #  column this replaced, which printed a plain `0.0`.  `-0.0 + 0.0` is `+0.0` by
            #  the standard, and no other value is touched.
            out[s] = -total / float(mc) * 100.0 + 0.0
        return out
    except Exception:
        return {}


#  A TRAILING YIELD THIS LARGE IS A FINDING, NOT AN INCOME OPPORTUNITY, and the display layer
#  has to say so without inventing a verdict.  25% is the "no ordinary dividend policy pays
#  this" line: on the 2026-08-13 top-100 exactly one name (TCL-A.TO, 272.6%) is past it and
#  the 75th percentile is 3.87%.  Consumed by the HTML report to mark the value NEUTRALLY
#  (verify-this), never as a positive.
DIVIDEND_YIELD_IMPLAUSIBLE_PCT = 25.0


def writeBoAggToCSV(fb_df, mscore, cscore, baseurl, api_key, ntopagg, fname_AggScoretop,
                    flag_df=None, raw_df=None, universe_stamp=None, cdx_df=None,
                    missing_fill_df=None, run_date=None, ue_reasons_df=None):
    """raw_df : resdic['postScoreMetric_raw'] -- the UNWEIGHTED, UN-NORMALISED metric
    frame.  Required to publish any metric under its own name: `fb_df` is postRank,
    whose metric columns are all `z x w` (see the CycleHeat note below).  ALSO the primary
    source of the published `GrahamNumberToPrice` (register N-3).

    cdx_df : resdic['cdx_dftop100'] -- the run's OWN fundamentals panel for these names.
    Used to COMPUTE the published `PE-ratio`, `dividendYield`, `currentRatio` and the
    fallback `GrahamNumberToPrice` instead of consuming FMP's -- see `_pe_ttm_ratio`,
    `_dividend_yield_ttm_from_panel`, `_current_ratio_panel_table` and
    `_graham_to_price_published`.  Since 2026-09-03 the P/E has NO vendor fallback at all, so
    this frame is the only source the column has.

    missing_fill_df : resdic['missing_fill_by_name'] -- the run's own per-name imputation
    audit (postBoRank.missing_data_fill_report).  Supplies `imputed_weight_share`, so a
    reader can see that a name was scored almost entirely on fills (register N-4).

    run_date : the run's date stamp.  Used ONLY to find THIS run's
    `VendorContaminationFlags_<date>.csv`, so the clone markers on `dollarVolume_basis` come
    from the same run as the numbers they qualify -- never from whichever dated file happens
    to be newest on disk, which is the cross-run mixing the deck's `resolve_run_artifacts`
    refuses for the same reason."""
    fbdf_tocsv = fb_df.head(ntopagg)
    symblist = list(fbdf_tocsv['source'])
    #BoComp_tocsv = pd.DataFrame(columns=['source','currentRatio','dividendYield','grahamNumberToPrice','price','beta',
    #                                    'sector','fmpRating','PEratio','M_score','C_score'])
    BoComp_tocsv = pd.DataFrame()
    BoComp_tocsv['source'] = symblist
    #quote_full = pd.DataFrame(requests.get(f'{baseurl}v3/quote/{symblist}?&apikey={api_key}').json())
    crVec = []
    priceVec = []
    margin = []
    dcf2p = []
    betaVec = []
    sectorVec = []
    ratingVec_fmp = []
    mscoreVec = []
    cscoreVec = []
    #  THE TRADING CURRENCY OF THE `price` COLUMN (register N-3).  Captured from the SAME
    #  profile response the price comes out of, so the label and the number cannot disagree
    #  -- an exchange suffix is NOT a substitute (SHEL.L quotes GBp and reports USD; the LSE
    #  IOB `0*.L` lines are foreign issuers).  `carveOut.trading_currency` is the offline
    #  fallback for a name whose profile call degraded.
    ccyVec = []
    #  THE P/E IS RESOLVED HERE, BEFORE THE LOOP, AND NO LONGER INSIDE IT (2026-09-03).
    #  It reads NOTHING from a vendor response any more -- `price` and `epsTTM` are both on
    #  the run's own panel -- so it takes the same treatment `dividendYield` and
    #  `GrahamNumberToPrice` took on 2026-08-13, and for the identical reason: a value we
    #  already hold offline must not sit inside the pad-to-length row guard, where a
    #  throttled `profile` or `rating` call on ONE name would blank it.  A degraded row must
    #  cost only what actually came from the vendor, which is what the DEGRADED-ROW SUMMARY
    #  below claims it costs.  (This is why `_row_vectors` is 10 and not 11.)
    #  Built ONCE for the whole CSV: it is a groupby over the panel, and doing it inside the
    #  loop would be 100 passes over it.
    _pe_ttm = _pe_ttm_panel_table(cdx_df)
    _pe_panel_refused = _pe_refused_sources(cdx_df)
    _pe_vals, _pe_basis = {}, {}
    for _s in symblist:
        if _s not in _pe_ttm:
            #  Absent from the panel altogether -- a different fact from "refused" and from
            #  "loss-maker", so it gets its own token rather than being folded into either.
            _pe_vals[_s], _pe_basis[_s] = 'NaN', PE_BASIS_UNAVAILABLE
            continue
        _pe_vals[_s], _pe_basis[_s] = _pe_cell(
            _pe_ttm_ratio(_pe_ttm, _s), _s, _pe_panel_refused)
    _pe_refused = [s for s in symblist if _pe_basis.get(s) == PE_BASIS_REFUSED]
    _pe_no_eps = [s for s in symblist if _pe_basis.get(s) == PE_BASIS_NO_TTM_EPS]
    _pe_unavail = [s for s in symblist if _pe_basis.get(s) == PE_BASIS_UNAVAILABLE]
    #  COMPUTED, NOT CONSUMED -- both built once, for the same reason as the P/E table.  See
    #  the register N-3 block above `_graham_to_price_panel_latest` for what these replace and
    #  why an FX patch on the vendor's numbers was the wrong fix.
    _gtp_vals, _gtp_basis = _graham_to_price_published(raw_df, cdx_df)
    _gtp_panel_fallback = sorted(s for s, b in _gtp_basis.items()
                                 if b == GRAHAM_BASIS_PANEL and s in set(symblist))
    _div_ttm = _dividend_yield_ttm_from_panel(cdx_df)
    #  COMPUTED, NOT CONSUMED -- see `_current_ratio_panel_table` for the rank-7 false red
    #  flag that forced it.  Built once, for the same reason the P/E table is.
    _cr_panel = _current_ratio_panel_table(cdx_df)
    _cr_vendor_fallback = []
    _cr_refused = []
    #  Resolved ONCE, offline, from the run's volavgdic capture -- it is only the FALLBACK
    #  for a name whose live profile response degraded, so a per-row lookup would re-read the
    #  pickle 100 times for a value the loop usually does not need.
    try:
        import carveOut as _co_ccy
        _trading_ccy = {s: _co_ccy.trading_currency(s) for s in symblist}
    except Exception as _ce:
        print('WARNING: offline trading-currency fallback unavailable (%s: %s); the '
              '`priceCurrency` column falls back to NaN for any name whose profile call '
              'degrades.' % (type(_ce).__name__, _ce), flush=True)
        _trading_ccy = {}
    # Note: Bulk endpoints require higher subscription tier, using individual API calls only
    profile_bulk_dict = {}
    rating_bulk_dict = {}
    dcf_bulk_dict = {}
    
    print(f'Writing top {ntopagg} stocks to .csv')
    # GRANULARITY: THREE LAYERS, because the first two are not enough (review item 5,
    # 2026-07-31 -- this supersedes an earlier note here that argued a per-row guard was
    # impossible).
    #   1. THE CALL degrades: every request goes through gdg.safe_json_list, which cannot raise
    #      and returns [] -- so a throttled/hung endpoint costs that field, not the stage.
    #   2. THE VALUE degrades: `_fmt4` / `_one_mean_score` absorb the present-but-awkward values
    #      (`beta: null`, a duplicated issuer) that a healthy 200 can carry and that layer 1
    #      cannot help with.
    #   3. THE ROW degrades: the pad-to-length guard below, as a backstop for anything neither
    #      layer anticipated.
    # WHY LAYER 3 IS SAFE, since the obvious form is not: the twelve vectors are appended once
    # per name and then assigned as columns of a fixed-length frame, so a plain
    # `try/except: continue` leaves them RAGGED and the assignment raises "Length of values does
    # not match length of index" -- a one-name fault becoming total loss.  Padding in `finally`
    # to a per-row target length cannot ragged them, which is what makes the guard workable.
    #  THE COUNT MOVED 11 -> 10 ON 2026-09-03, and the DIRECTION is the point (it moved
    #  12 -> 11 on 2026-08-13 for exactly this reason).  `pEratioVec` LEFT the tuple:
    #  `PE-ratio` is now computed from the run's own panel like `dividendYield` and
    #  `GrahamNumberToPrice`, so it needs no vendor response and must not sit inside a guard
    #  that nulls a row when one fails.  The literal stays a literal on purpose -- a new
    #  per-row vector that is NOT added here is invisible to the pad, would ragged on the
    #  first degraded row, and would take the whole CSV with it.
    _row_vectors = (priceVec, ccyVec, betaVec, sectorVec, ratingVec_fmp, crVec,
                    margin, dcf2p, mscoreVec, cscoreVec)
    assert len(_row_vectors) == 10, len(_row_vectors)
    _rows_degraded = []
    # TOTAL TAKEN FROM THE FRAME THE LOOP ITERATES, not from the REQUESTED count: `fb_df` can
    # be shorter than `ntopagg` (a small universe, or a carve-out cohort with fewer members
    # than the ask), and the bar then hangs short of its total forever.  `desc` names the
    # stage because three bars run back-to-back after the fetch and 'the second one' is not
    # an identification.  Display only.
    #  disable=None -- auto-disable off a TTY; see the note at calcScore's Stage-1 bar.
    pbar = tqdm(total=len(BoComp_tocsv), desc='AggScore CSV', unit='name',
                smoothing=0.05, dynamic_ncols=True, disable=None)
    for _row_i, row in enumerate(BoComp_tocsv.itertuples(), start=1):
        # PAD-TO-LENGTH GUARD (review item 5, 2026-07-31).  My earlier reasoning that a
        # per-row guard was impossible here was wrong: only the NAIVE form is defeated by
        # the parallel per-row vectors (eleven of them since 2026-08-13; it was twelve when
        # this note was written).  A `finally` that pads every vector to this row's
        # target length CANNOT ragged them, so the column assignment after the loop can
        # never hit 'Length of values does not match length of index'.  A partially-
        # appended row is completed with the 'NaN' sentinel the columns already use.
        _want = _row_i                      # this row's target length for every vector
        try:
            symb = row.source
            # HARDENED (fix, 2026-07-31).  These were bare `requests.get(...).json()` -- no
            # timeout, no retry, and `.json()` chained to the call inside a loop body with NO
            # try/except anywhere in it.  ~4-5 calls x 100 names, fired immediately after 12+
            # hours of sustained API load, i.e. exactly when a throttle is most likely.  A
            # throttled 200 with an HTML body raised JSONDecodeError straight out of the stage and
            # cost the CSV, the XLSX, the forensic CSV, the postRank pickle AND the pick-log; with
            # no timeout, a hung socket stalled the unattended run indefinitely.
            # safe_json_list returns [] on any failure, so a FAILED CALL degrades that column for
            # that name.
            #
            # CORRECTION (review item 5, 2026-07-31).  An earlier version of this comment claimed
            # "every consumer below already guards on `len(...) == 0` -> 'NaN'".  That is FALSE, and
            # it was the false premise used to argue no per-row guard was needed.  Three raise paths
            # remained, all confirmed by execution, and NONE of them is a failed call -- each is a
            # healthy 200 with an awkward VALUE, which safe_json_list cannot help with:
            #   * `"{:.4f}".format(None)` -> TypeError on `price` and `beta`.  FMP returns
            #     `"beta": null` for plenty of non-US listings, and these two checked key PRESENCE
            #     but not None -- while the grahamNumberToPrice block a few lines down does check
            #     None explicitly, so the omission was an oversight, not a convention.
            #   * `grossProfitMargin` summed rows [1..3] after type-checking only row [0], so a
            #     None in any later row raised TypeError on `float + None`.  (NOT named in the
            #     review -- found applying its lesson to the rest of the loop.)
            #   * `.item()` on a zero-row (KeyError) or duplicated (ValueError) mscore/cscore
            #     selection -- issuer clones are a known phenomenon in this pipeline.
            # All three are now closed at the point of use, AND a pad-to-length guard backstops the
            # whole row (see the loop preamble) so no future raise here can ragged the vectors.
            temp_resp_km = gdg.safe_json_list(
                f'{baseurl}v3/key-metrics/{symb}?period=quarter&limit=4&apikey={api_key}',
                label='key-metrics %s' % symb)
            temp_resp_fr = gdg.safe_json_list(
                f'{baseurl}v3/ratios/{symb}?period=quarter&limit=4&apikey={api_key}',
                label='ratios %s' % symb)

            # Use bulk data for profile, rating, and DCF if available, otherwise fallback to individual calls
            if symb in profile_bulk_dict:
                temp_resp_pr = [profile_bulk_dict[symb]]  # Convert dict to list format
            else:
                temp_resp_pr = gdg.safe_json_list(
                    f'{baseurl}v3/profile/{symb}?apikey={api_key}', label='profile %s' % symb)
            price_room.note_profile(symb, temp_resp_pr)

            # ==== VA_OFFLINE_NO_DCF DOES **NOT** GATE THIS FETCH -- CEO, 2026-08-31 ====
            # DELIBERATE, NOT AN OVERSIGHT, and the weight is written here so it reads as a
            # trade rather than as a bug.  The flag suppresses the STAGE-2 SCORING fetch only
            # (`postBoRank._fetch_ticker_dcf`).  This loop and `createPresentation` each keep
            # their own per-name `v3/discounted-cash-flow` GET -- about 97 here plus about 20
            # there, so roughly 117 paid calls per run -- and between them they feed exactly
            # TWO DISPLAY CELLS: `DCF-to-Price` in the AggScore CSV and `Price-to-fair value`
            # in the XLSX.
            #
            # THE COST IS ACCEPTED WITH THE WEIGHT IN VIEW.  The SCORED twin `DcfToPrice`
            # carries weight **0.000** in every vector in force -- the main one and all five
            # cohort overrides, asserted by
            # `test_post_fetch_hardening.test_the_deployed_DcfToPrice_weight_really_IS_zero`.
            # These calls therefore move no score and buy no ranking accuracy whatever.  They
            # buy two numbers the CEO reads on the pages he reviews.  Offered all three
            # options on 2026-08-31 -- gate them, keep them, or find a cheaper source -- he
            # chose "keep them for now as is".
            #
            # SO DO NOT "FIX" THIS BY WIRING THE FLAG IN.  It WAS gated once, on exactly this
            # evidence, and reverted by that ruling.  Changing it is a CEO decision, not a
            # cleanup.  `test_post_fetch_hardening` pins the scope claim in both directions:
            # a NEW DCF call site fails until somebody records it, and this one is recorded
            # as deliberately ungated.
            _dcf_status = 'bulk'
            if symb in dcf_bulk_dict:
                temp_resp_dcf = [dcf_bulk_dict[symb]]  # Convert dict to list format
            else:
                # safe_json_list already normalises the dict/Error-Message body the block below
                # used to handle by hand, and never raises on an unparseable one.
                temp_resp_dcf = gdg.safe_json_list(
                    f'{baseurl}v3/discounted-cash-flow/{symb}?apikey={api_key}',
                    label='dcf %s' % symb)
                _dcf_status = 'ok' if temp_resp_dcf else 'empty-or-failed'

            # Diagnostic: Check what the DCF API actually returns (only for first ticker)
            if len(crVec) == 0:  # Only print for first ticker to avoid spam
                # Emitted through gdg.bar_print: this block fires on the FIRST name, i.e.
                # one line after the bar appears, and a multi-line dump into a live '\r'
                # render strands the bar on screen for the rest of the stage.  Same text.
                gdg.bar_print(f"\nDEBUG: DCF API response for {symb}:")
                gdg.bar_print(f"  Status: {_dcf_status}")
                gdg.bar_print(f"  Response type: {type(temp_resp_dcf)}")
                if isinstance(temp_resp_dcf, list):
                    gdg.bar_print(f"  Response length: {len(temp_resp_dcf)}")
                    if len(temp_resp_dcf) > 0:
                        gdg.bar_print(f"  First element type: {type(temp_resp_dcf[0])}")
                        if isinstance(temp_resp_dcf[0], dict):
                            gdg.bar_print(f"  First element keys: {list(temp_resp_dcf[0].keys())}")
                elif isinstance(temp_resp_dcf, dict):
                    gdg.bar_print(f"  Dict keys: {list(temp_resp_dcf.keys())}")
                    gdg.bar_print(f"  Dict content: {temp_resp_dcf}")
                else:
                    gdg.bar_print(f"  Response content: {temp_resp_dcf}")
        
            # Handle case where API returns a dict instead of a list (API might have changed)
            if isinstance(temp_resp_dcf, dict):
                # If it's a dict, try to convert to list format or extract error
                if 'Error Message' in temp_resp_dcf or 'error' in str(temp_resp_dcf).lower():
                    temp_resp_dcf = []  # Treat as empty
                else:
                    # Try to wrap in list if it's a single DCF object
                    temp_resp_dcf = [temp_resp_dcf] if temp_resp_dcf else []
        
            # Check if API responses are empty before accessing
            # currentRatio -- THE PANEL FIRST, the vendor only as a fallback, and BOTH
            # value-checked.  See `_current_ratio_panel_table`: this column used to be the
            # vendor's field behind a TYPE check with no VALUE check, so a vendor 0 shipped
            # as "0.0000" and the deck flagged a rank-7 pick as insolvent.
            _cr = _cr_panel.get(symb)
            if _cr is None:
                _cr_vendor_fallback.append(symb)
                _cr_raw = (temp_resp_fr[0].get('currentRatio')
                           if len(temp_resp_fr) and isinstance(temp_resp_fr[0], dict)
                           else None)
                _cr = _current_ratio_value(_cr_raw)
                #  A value the vendor SUPPLIED and this refused -- recorded by name, because
                #  a refusal that shows up only as 'NaN' is indistinguishable from the vendor
                #  never answering, and those are different facts about the run.
                if _cr is None and _cr_raw is not None:
                    _cr_refused.append('%s=%r' % (symb, _cr_raw))
            crVec.append('NaN' if _cr is None else "{:.4f}".format(_cr))
            
            #  `dividendYield` and `GrahamNumberToPrice` USED TO BE APPENDED HERE and are
            #  now assigned AFTER the loop -- see the block above their column assignments.
            #  They no longer need a vendor response, so they must not sit inside the row
            #  guard that nulls a row when one does.

            # The TRADING CURRENCY of the price on this same row -- from THIS response, so a
            # 1,616,000 (KRW) and a 76.21 (USD) can no longer sit in one column unlabelled.
            _cur = temp_resp_pr[0].get('currency') if len(temp_resp_pr) else None
            if not isinstance(_cur, str) or not _cur.strip():
                _cur = _trading_ccy.get(symb)             # offline fallback (volavgdic)
            ccyVec.append(_cur.strip() if isinstance(_cur, str) and _cur.strip() else 'NaN')


            # Check price -- _fmt4, because these two checked key PRESENCE but not None and
            # FMP returns `"price": null` / `"beta": null` on many non-US listings, so
            # `"{:.4f}".format(None)` raised TypeError here and cost the whole stage
            # (review item 5, 2026-07-31; the grahamNumberToPrice block above always
            # checked None explicitly, so these two were simply missed).
            if len(temp_resp_pr) == 0 or 'price' not in temp_resp_pr[0]:
                priceVec.append('NaN')
            else:
                priceVec.append(_fmt4(temp_resp_pr[0]['price']))

            # Check beta
            if len(temp_resp_pr) == 0 or 'beta' not in temp_resp_pr[0]:
                betaVec.append('NaN')
            else:
                betaVec.append(_fmt4(temp_resp_pr[0]['beta']))
            
            # Check sector
            if len(temp_resp_pr) == 0 or 'sector' not in temp_resp_pr[0]:
                sectorVec.append('NaN')
            else:
                sectorVec.append(temp_resp_pr[0]['sector'])
            
            #  `PE-ratio` USED TO BE APPENDED HERE and is now resolved BEFORE the loop --
            #  see the block above `_pe_ttm`.  It no longer reads FMP's `priceEarningsRatio`
            #  (CEO ruling, 2026-09-03: compute, do not consume), so it needs no vendor
            #  response and must not sit inside the row guard that nulls a row when one
            #  fails.  Same move `dividendYield` and `GrahamNumberToPrice` made on
            #  2026-08-13, for the same reason.

            # Check rating
            # Use bulk rating data if available, otherwise fallback to individual call
            if symb in rating_bulk_dict:
                temp_resp_rating = [rating_bulk_dict[symb]]
            else:
                temp_resp_rating = gdg.safe_json_list(
                    f'{baseurl}v3/rating/{symb}?apikey={api_key}', label='rating %s' % symb)
            if len(temp_resp_rating) == 0 or 'ratingRecommendation' not in temp_resp_rating[0]:
                ratingVec_fmp.append('NaN')
            else:
                ratingVec_fmp.append(temp_resp_rating[0]['ratingRecommendation'])
            
            # Check M_Score / C_Score -- via _one_mean_score, because the old
            # `[...].isna().item()` + `.item()` raised ValueError on a DUPLICATED source
            # (issuer clones are a known phenomenon here) and KeyError on an ABSENT one, either
            # of which cost the whole stage (review item 5, 2026-07-31).  Semantics are
            # unchanged for the healthy single-row case; absent/duplicated/NaN -> 'NaN'.
            mscoreVec.append(_fmt4(_one_mean_score(mscore, symb, 'M_Score_mean')))

            cscoreVec.append(_fmt4(_one_mean_score(cscore, symb, 'C_Score_mean')))

            # Check grossProfitMargin (needs 4 periods).  The sum spans rows [0..3] but only
            # row [0] was type-checked, so a None in ANY of rows 1-3 raised TypeError on
            # `float + None`.  NOT named in the review -- found applying its lesson to the rest
            # of the loop.  All four rows are now validated before summing.
            if len(temp_resp_fr) == 0 or 'grossProfitMargin' not in temp_resp_fr[0]:
                margin.append('NaN')
            elif len(temp_resp_fr) < 4:
                margin.append('NaN')
            else:
                _gpm = [temp_resp_fr[i].get('grossProfitMargin') for i in range(4)]
                if all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == v
                       for v in _gpm):
                    margin.append(_fmt4(sum(_gpm) * 25))
                else:
                    margin.append('NaN')

            # Check DCF to Price
            if len(temp_resp_dcf) == 0:
                dcf2p.append('NaN')
            elif 'dcf' not in temp_resp_dcf[0]:
                dcf2p.append('NaN')
            elif temp_resp_dcf[0]['dcf'] is None:
                dcf2p.append('NaN')
            elif type(temp_resp_dcf[0]['dcf']) == int or type(temp_resp_dcf[0]['dcf']) == float:
                if 'Stock Price' not in temp_resp_dcf[0]:
                    dcf2p.append('NaN')
                elif temp_resp_dcf[0]['Stock Price'] is None:
                    dcf2p.append('NaN')
                elif type(temp_resp_dcf[0]['Stock Price']) == int or type(temp_resp_dcf[0]['Stock Price']) == float:
                    dcf2p.append("{:.4f}".format(temp_resp_dcf[0]['dcf']/(temp_resp_dcf[0]['Stock Price'])))
                else:
                    dcf2p.append('NaN')
            else:
                dcf2p.append('NaN')
        except Exception as _row_err:
            gdg.bar_print('WARNING: %s row degraded to NaN in the AggScore CSV (%s: %s) -- the'
                          ' remaining names and every later deliverable still run.'
                          % (symb, type(_row_err).__name__, _row_err))
            _rows_degraded.append(symb)
        finally:
            for _v in _row_vectors:
                del _v[_want:]              # discard a partial append, then pad to length
                while len(_v) < _want:
                    _v.append('NaN')
        # `len(_rows_degraded)` is the SAME list the summary below reports -- nothing computed
        # for display, so the live view and the summary cannot disagree.  refresh=False: the
        # update on the next line renders it.
        pbar.set_postfix_str('degraded=%d' % len(_rows_degraded), refresh=False)
        pbar.update(n=1)
    # THE BAR IS STILL OPEN from here down -- `pbar.close()` is at the END of the function, so
    # every summary/warning between the loop and it lands on the bar's un-terminated line and
    # gets glued to the right-hand end of it.  Routed through the bar-safe writer, same text.
    if _rows_degraded:
        gdg.bar_print('AGGSCORE-CSV DEGRADED-ROW SUMMARY: %d of %d name(s) had their API-sourced '
                      'columns written as NaN: %s'
                      % (len(_rows_degraded), len(BoComp_tocsv),
                         ', '.join(map(str, _rows_degraded))))
    #  SAY HOW MANY CELLS THE VENDOR STILL SUPPLIED.  A silently-mixed column is the thing
    #  this change exists to stop, so the count of fallback cells is printed rather than left
    #  to be inferred from the numbers.
    #  THREE REASONS A P/E CELL IS BLANK, COUNTED SEPARATELY.  They are different facts
    #  about the run and a bare 'NaN' cannot tell them apart; each name also carries its
    #  reason in the `PE-ratio_basis` column beside the value, so the log and the artifact
    #  say the same thing.
    if _pe_refused:
        gdg.bar_print(
            "PE-ratio: %d of %d name(s) publish NaN because nan_policy section 5 REFUSED one "
            "of %r on their newest panel row -- the vendor's numbers for that row contradict "
            "each other: %s. FMP's `priceEarningsRatio` is NOT used as a fallback for these, "
            "or for anything else (CEO ruling, 2026-09-03)."
            % (len(_pe_refused), len(BoComp_tocsv), list(PE_INPUT_FIELDS),
               ', '.join(map(str, _pe_refused[:20]))))
    if _pe_no_eps:
        gdg.bar_print(
            "PE-ratio: %d of %d name(s) publish NaN because they have NO POSITIVE trailing-"
            "twelve-month EPS on the newest panel row -- a LOSS-MAKER over the trailing year, "
            "which has no meaningful P/E: %s. Publishing the negative value would invite it to "
            "be read as 'cheap'."
            % (len(_pe_no_eps), len(BoComp_tocsv), ', '.join(map(str, _pe_no_eps[:20]))))
    if _pe_unavail:
        gdg.bar_print(
            "PE-ratio: %d of %d name(s) are ABSENT from the panel P/E table altogether: %s.%s"
            % (len(_pe_unavail), len(BoComp_tocsv), ', '.join(map(str, _pe_unavail[:20])),
               #  THE SYMMETRIC LINE THE GRAHAM COLUMN LEARNED THE HARD WAY (reviewer L-2).
               #  `_pe_ttm_panel_table` returns {} on ANY failure -- a renamed panel column, a
               #  bad frame -- which writes an ALL-BLANK column and, without this, says nothing
               #  at all.  A silently empty column is worse than a wrong one, because nobody
               #  goes looking for a number that was never there.
               ("  THE WHOLE COLUMN IS EMPTY: this is a FAILURE of the computation, not a "
                "property of these companies -- `price` or `epsTTM` is missing from the panel, "
                "or postBo._pe_ttm_panel_table raised. Check it before reading this run."
                if len(_pe_unavail) == len(symblist) else '')))
    #  currentRatio: the SAME two lines the P/E gets, and for the same reason.  The first
    #  reports how many cells did NOT come from our own balance sheet; the second reports
    #  values the vendor supplied and this REFUSED, which a bare 'NaN' cannot distinguish
    #  from a vendor that never answered.
    if _cr_vendor_fallback:
        gdg.bar_print(
            "currentRatio: %d of %d name(s) fell back to FMP's `currentRatio` because our "
            "own panel could not answer (no usable totalCurrentAssets/totalCurrentLiabilities "
            "on the newest row): %s. Every OTHER cell is COMPUTED as "
            "totalCurrentAssets/totalCurrentLiabilities from the run's own panel -- see "
            "postBo._current_ratio_panel_table."
            % (len(_cr_vendor_fallback), len(BoComp_tocsv),
               ', '.join(map(str, _cr_vendor_fallback[:20]))))
    if _cr_refused:
        gdg.bar_print(
            "currentRatio: REFUSED %d impossible vendor value(s) (<=0 or non-finite), written "
            "as NaN rather than shipped: %s. Before 2026-08-24 a vendor 0 printed as '0.0000' "
            "and the deck flagged it as a solvency red flag -- 092730.KQ at RANK 7 on the "
            "2026-08-22 run."
            % (len(_cr_refused), ', '.join(map(str, _cr_refused[:20]))))
    if not _cr_panel:
        gdg.bar_print(
            "currentRatio: THE PANEL TABLE IS EMPTY -- every cell in this column came from "
            "the vendor's live `v3/ratios` call. Not a finding that the panel is clean; the "
            "computed basis did not run at all (missing totalCurrentAssets / "
            "totalCurrentLiabilities columns, or a failure inside "
            "postBo._current_ratio_panel_table).")
    #  SAY WHICH CELLS CAME OFF THE FALLBACK BASIS, exactly as the P/E line above does.  A
    #  column carrying two bases must name the rows, or it is a silently-mixed column.
    if _gtp_panel_fallback:
        gdg.bar_print(
            "GrahamNumberToPrice: %d of %d name(s) could not be published from the SCORED "
            "metric (Stage-2's window imputed it) and fall back to the newest panel row's "
            "grahamNumber/price: %s. Both bases are FX-free (statement currency over "
            "statement currency); neither is the vendor's FX-mixed ratio. These names also "
            "carry a high `imputed_weight_share` in this same CSV."
            % (len(_gtp_panel_fallback), len(BoComp_tocsv),
               ', '.join(map(str, _gtp_panel_fallback[:20]))))
    #  THE SYMMETRIC LINE, AND IT IS THE ONE THAT MATTERS MORE (reviewer L-2).  The block
    #  above reports the FALLBACK; this reports ABSENCE.  Both helpers behind
    #  `_graham_to_price_published` return `{}` on any exception, so a wholesale failure --
    #  a renamed panel column, a bad frame -- writes an ALL-NaN column and, without this,
    #  says nothing at all.  A silently empty column is worse than the wrong one it replaced,
    #  because nobody goes looking for a number that was never there.
    _gtp_missing = [s for s in symblist if s not in _gtp_vals]
    if _gtp_missing:
        gdg.bar_print(
            "GrahamNumberToPrice: %d of %d name(s) have NO published value -- neither the "
            "scored metric nor the newest panel row could answer: %s.%s"
            % (len(_gtp_missing), len(BoComp_tocsv),
               ', '.join(map(str, _gtp_missing[:20])),
               ("  THE WHOLE COLUMN IS EMPTY: this is a FAILURE of the computation, not a "
                "property of these companies -- check postBo._graham_to_price_published."
                if len(_gtp_missing) == len(symblist) else '')))
    _dy_missing = [s for s in symblist if s not in _div_ttm]
    if _dy_missing:
        gdg.bar_print(
            "dividendYield: %d of %d name(s) have NO trailing-twelve-month yield -- the panel "
            "does not hold a COMPLETE rpy-row dividend window for them, and a partial sum "
            "would understate the yield while looking like a real number: %s."
            % (len(_dy_missing), len(BoComp_tocsv), ', '.join(map(str, _dy_missing[:20]))))
    BoComp_tocsv['price'] = priceVec
    #  IMMEDIATELY BESIDE `price`, deliberately: column order is what a human reads, and the
    #  defect was that 1,443,000 and 76.21 sat in one column with nothing to distinguish them.
    BoComp_tocsv['priceCurrency'] = ccyVec
    BoComp_tocsv['PE-ratio'] = [_pe_vals.get(s, 'NaN') for s in symblist]
    #  WHICH PRICE AND WHICH EARNINGS BASIS, AS A COLUMN (CEO requirement, 2026-09-03).
    #  Immediately beside the value, deliberately -- `priceCurrency` sits beside `price` and
    #  `GrahamNumberToPrice_basis` beside its value for the same reason: column order is what
    #  a human reads.  It matters MORE here than for Graham, because the `price` column two
    #  to the left is a DIFFERENT price (a live profile quote in the trading currency) from
    #  the one this ratio was taken at, so a reader who divides the two gets a number that
    #  means nothing.  The token says which.
    #  POSITIONAL over `symblist` is safe here: this runs before the flag_df merge, so the
    #  frame is still exactly one row per requested name in order (the same reason the
    #  dividendYield / Graham block below can do it).
    BoComp_tocsv['PE-ratio_basis'] = [
        _pe_basis.get(s, PE_BASIS_UNAVAILABLE) for s in symblist]
    BoComp_tocsv['beta'] = betaVec
    BoComp_tocsv['sector'] = sectorVec
    BoComp_tocsv['rating_fmp'] = ratingVec_fmp
    BoComp_tocsv['currentRatio'] = crVec
    #  THESE TWO ARE ASSIGNED FROM THE PANEL, OUTSIDE THE ROW GUARD (2026-08-13).
    #  They were per-row vectors while they were vendor fields, and they had to be: the value
    #  arrived with the API response for that name.  Now that both are COMPUTED from the run's
    #  own panel they need no response at all, and leaving them inside the loop would keep
    #  them in the blast radius of the pad-to-length guard -- so a throttled `key-metrics`
    #  call on one name would blank a number we already held offline.  A degraded row must
    #  cost only what actually came from the vendor, which is what the DEGRADED-ROW SUMMARY
    #  above claims it costs.
    #  POSITIONAL over `symblist` is safe HERE and only here: this runs before the flag_df
    #  merge, so the frame is still exactly one row per requested name in order (the same
    #  reason the CycleHeat block below can do it, and the reason the volAvg block further
    #  down maps on `source` instead).
    BoComp_tocsv['dividendYield'] = [_fmt4(_div_ttm.get(s)) for s in symblist]
    BoComp_tocsv['GrahamNumberToPrice'] = [_fmt4(_gtp_vals.get(s)) for s in symblist]
    #  WHICH BASIS EACH CELL CAME FROM (reviewer H-2).  The column carries two -- the Stage-2
    #  scored metric for 97 of the 2026-08-13 top-100, the newest panel row for 3 -- and until
    #  now that was stated only in the run log.  It is published as a COLUMN because this same
    #  change added `dollarVolume_basis` for exactly this reason and `volAvg_asof` already sat
    #  beside `volAvg_report`: leaving Graham as the one two-basis column with no basis field
    #  is an inconsistency inside one diff, not a considered difference.
    #  An earlier version of this argued the mix was self-evident because the fallback names
    #  carry a high `imputed_weight_share` in the row beside it.  That is TRUE -- the fallback
    #  set is exactly the >=90%-imputed set -- but it asks the reader to cross-reference two
    #  columns AND know the rule connecting them.  A basis column just says it.
    BoComp_tocsv['GrahamNumberToPrice_basis'] = [
        _gtp_basis.get(s, 'unavailable') for s in symblist]
    BoComp_tocsv['GrossProfitMargin_ttm'] = margin
    BoComp_tocsv['DCF-to-Price'] = dcf2p
    BoComp_tocsv['M-Score'] = mscoreVec
    BoComp_tocsv['C-Score'] = cscoreVec
    # CycleHeat -- PUBLISHED FROM THE RAW FRAME, NOT FROM postRank (fix, 2026-07-29).
    #
    # THE DEFECT THIS REPLACES.  `fb_df` is resdic['postRank'], and postBoRank multiplies
    # every metric column by its weight BEFORE assembling that frame (the weighting loop in
    # postBoRank.postBoScoreRanking, just above its getAggScore call), so
    # postRank['CycleHeat'] is `z x (-0.080)` -- NOT the metric.
    # Because CycleHeat is winsor-EXEMPT (bounded/discrete), its z is an exact affine
    # function of the raw value, so multiplying by a NEGATIVE weight inverts it EXACTLY:
    # measured on the 2026-07-17 panel, corr(published, true) = -1.000000 and median ratio
    # -0.027282.  The published column's MINIMUM was therefore the HOTTEST name in the pool.
    #
    # SCOPE -- ONLY THIS CSV WAS AFFECTED.  The HTML deck was NOT: it sources CycleHeat from a
    # recomputed raw value and matches RawMetricsTop100 to 4.44e-16 (corr +1.000000).  An
    # earlier version of this comment claimed "the deck's cyclicality read was inverted for
    # every name" -- that was FALSE and is corrected here, because a wrong scope in a permanent
    # comment is how a wrong scope reaches a report.
    #
    # THE CLASS, swept exhaustively (2026-07-29): all 21 metric columns in postRank are
    # `z x w`, none are raw, and THREE sites copied metric-named columns out of it:
    #   * postBo.writeBoAggToCSV (here)          -- the defect above, fixed;
    #   * backtest_outputs.save_stock_picks      -- 7 columns, now renamed *_weighted_contrib;
    #   * backtest_unified / backtest_ols_analysis -- regressed on `z x w`, so CycleHeat's
    #     coefficient was reported sign-flipped; both now un-weight first.
    #   * moatScore -- SAFE, and deliberately left as-is: merged into postRank by Sbocker
    #     (`resdic['postRank'].merge(moat_merge, ...)`, after the postBoWrapper call), i.e.
    #     AFTER getAggScore has run, so never weighted, never summed into AggScore, and not a
    #     weight_series key.  Verified: integral values.  Pinned by
    #     test_published_columns.test_moatScore_is_raw_because_it_is_merged_after_scoring,
    #     which asserts the ORDER of those two Sbocker statements.
    # A first inspection found only two of the three sites; the frozen inventory in
    # baseline_tools/test_published_columns.py now fails on any unreviewed reader, because
    # "every metric column here is z x w" means a new reader is wrong BY DEFAULT.
    # That is why this now reads from `raw_df` and REFUSES to fall back to postRank.
    if raw_df is not None and 'CycleHeat' in getattr(raw_df, 'columns', []):
        # STRUCTURAL, not just by variable name: raw_df must DECLARE the raw basis
        # (postBoRank stamps it), so pointing this at a weighted frame is now caught here
        # instead of publishing an exactly sign-inverted column again.  An UNDECLARED frame
        # passes -- attrs are dropped by concat/merge -- which is why the frozen inventory in
        # baseline_tools/test_published_columns.py stays as the backstop.
        pbr.assert_metric_basis(raw_df, pbr.BASIS_RAW, label='writeBoAggToCSV raw_df')
        _cyc = raw_df.set_index('source')['CycleHeat']
        BoComp_tocsv['CycleHeat'] = [_cyc.get(s, np.nan) for s in symblist]
    elif 'CycleHeat' in fbdf_tocsv.columns:
        # Do NOT silently publish the weighted column again.  Emit the gap loudly instead:
        # a missing column is recoverable, a sign-inverted one is not detectable downstream.
        gdg.bar_print('!' * 78)
        gdg.bar_print('!!! CycleHeat OMITTED from %s: postScoreMetric_raw was not supplied, and the\n'
                      '!!! only other source (postRank) holds the WEIGHTED z (w=-0.080), which is\n'
                      '!!! SIGN-INVERTED against the metric. Publishing a gap, not a wrong number.'
                      % fname_AggScoretop)
        gdg.bar_print('!' * 78)
    #  THE UNUSUAL-EARNINGS PAIR (2026-12-16) -- published RAW from the same frame and for the
    #  same reason as CycleHeat: both carry NEGATIVE weights, so postRank's z x w column would
    #  read upside down.  AN UNMEASURABLE CELL IS BLANK (delta review D-2): the raw snapshot is
    #  blanked by `postBoRank.ue_publish_raw`, and `<col>_reason` says why (short-history,
    #  vendor-gap, no-ttm-block, zero-pretax, ...; '' = measured).  The fill the scorer charged
    #  is in the score, never in this cell.  If the raw frame is absent the CycleHeat block above
    #  has already said so; the columns are omitted.
    if raw_df is not None:
        _ue_rs = (ue_reasons_df.set_index('source')
                  if ue_reasons_df is not None and 'source' in ue_reasons_df.columns else None)
        for _ue_col in ('earningsVsHistory', 'nonOperatingShare'):
            if _ue_col in getattr(raw_df, 'columns', []):
                _ue = raw_df.set_index('source')[_ue_col]
                BoComp_tocsv[_ue_col] = [_ue.get(s, np.nan) for s in symblist]
                _rc = _ue_col + '_reason'
                if _ue_rs is not None and _rc in _ue_rs.columns:
                    BoComp_tocsv[_rc] = [_ue_rs[_rc].get(s, 'not recorded') for s in symblist]
                else:
                    BoComp_tocsv[_rc] = 'not recorded'
                    gdg.bar_print('NOTE: %s published without per-name reasons -- a blank '
                                  'cell\'s cause is not recorded this run' % _ue_col)
    # moatScore -- raw by construction (merged post-weighting by Sbocker, after the
    # postBoWrapper call); see above.
    if 'moatScore' in fbdf_tocsv.columns:
        BoComp_tocsv['moatScore'] = fbdf_tocsv['moatScore'].values

    # Merge in the forensic-flag decision-support columns (offline-computed; no API).
    # These make the M/C flags, their drivers, Sloan accruals, the financial-invalid
    # indicator and the summary tag visible alongside the aggregate scores.
    if flag_df is not None and not flag_df.empty:
        # Cross-check the offline (pickle-based) financial classification against the
        # API `sector` just fetched (sectorVec is aligned to symblist): if EITHER
        # source says bank/insurer/REIT, the name is forensic-invalid (conservative).
        flag_df = ff.applySectorFallback(flag_df, dict(zip(symblist, sectorVec)))
        #  `M_abstain_reason` RIDES THE SAME MERGE (CEO, 2026-08-16), for the same reason
        #  `forensicTag` does: the HTML deck reads this CSV, not the forensic one, so a reason
        #  that stopped here would explain the abstention in the artifact the CEO opens least.
        #  `carveLabel` / `forensicReason` / `forensicNote` RIDE THE SAME MERGE (Q-66), for the
        #  reason `M_abstain_reason` was added to it: the deck reads THIS CSV for a general-pool
        #  name, so a refusal reason that stopped at the forensic CSV would explain the blank in
        #  the artifact the CEO opens least.  `forensicNote` is the caveat that ships WITH a
        #  score (Mining only today) and is deliberately a different column from the reason a
        #  score is absent -- a caveat rendered where a refusal belongs would read as a refusal.
        forensic_cols = ['source', 'carveLabel', 'isFinancial', 'financialKind',
                         'forensicValid', 'forensicReason', 'forensicNote',
                         'M_flag_gt_-1.78', 'M_drivers', 'M_abstain_reason', 'C_flag_ge_4',
                         'C_flags_fired', 'sloanAccruals',
                         'sloan_worstQuintile_inShortlist', 'forensicTag']
        keep = [c for c in forensic_cols if c in flag_df.columns]
        BoComp_tocsv = BoComp_tocsv.merge(flag_df[keep], on='source', how='left')

    # AVERAGE VOLUME -- REPORTED, NEVER SCREENED ON (register J-1, CEO 2026-08-06).
    # Two APPENDED columns (`volAvg_report`, `volAvg_asof`) beside the names the CEO actually
    # reads.  The CEO's ruling is report-only: no liquidity floor, no exclusion, no effect on
    # ordering -- so this runs AFTER `fbdf_tocsv = fb_df.head(ntopagg)` has already fixed both
    # the membership and the order, and it only ever ADDS columns to a frame whose rows are
    # settled.  It cannot reach the dedup survivor pick either: that happens far upstream in
    # carveOut, and the tiebreak's own reader (`_volavg_liquidity_term`) is untouched.
    # OFFLINE: the values come from the volavgdic pickle, so this adds ZERO API calls to a
    # stage that already makes ~4-5 per name.
    # Absence reads as absence, not as zero -- see carveOut.volavg_report_frame; every pickle
    # written before 2026-08-06 has no volume map at all, so `not-captured` is the expected
    # value on current data and an empty numeric cell must not be read as an illiquid name.
    try:
        import carveOut as _co_vol
        # MAPPED ON `source`, NOT POSITIONAL.  This is the first column assignment AFTER the
        # flag_df merge, and that merge is a `how='left'` on a table that can carry a
        # duplicated source (issuer clones are a known phenomenon here), so the frame is not
        # guaranteed to still be len(symblist).  A positional `.values` assignment would then
        # raise -- or, worse under a future refactor, misalign a volume onto the wrong name.
        _vol = _co_vol.volavg_report_frame(list(dict.fromkeys(BoComp_tocsv['source'])))
        _vol.index = list(dict.fromkeys(BoComp_tocsv['source']))
        BoComp_tocsv['volAvg_report'] = BoComp_tocsv['source'].map(_vol['volAvg_report'])
        BoComp_tocsv['volAvg_asof'] = BoComp_tocsv['source'].map(_vol['volAvg_asof'])
    except Exception as _ve:
        gdg.bar_print(f'WARNING: volAvg report columns not added to {fname_AggScoretop} '
                      f'({type(_ve).__name__}: {_ve}); CSV otherwise unaffected. The columns are '
                      f'REPORT-ONLY, so nothing selected or ranked is affected either.')

    # TRADED VALUE PER DAY -- the CEO's own named example (2026-08-13).  REPORT-ONLY on
    # exactly the same terms as `volAvg_report` above: appended to a frame whose membership
    # and order are already settled, no floor, no exclusion, no effect on ranking.
    # WHY IT IS ADDED AT ALL when `volAvg_report` is already here: `volAvg` is a SHARE count
    # and is therefore not comparable across listings -- 45.7M shares of a $154 line and 45.7M
    # shares of a KRW 1.5M line differ by four orders of magnitude in money.  Traded VALUE is
    # the comparable quantity, and it is now computable for 100% of the universe offline
    # (measured 2026-08-13: 3,144 of 3,145 names, the one gap being a name with no volume
    # reading at all).  See carveOut.dollar_volume_frame for the currency contract -- it
    # converts with the TRADING currency, which is the opposite of `marketcap_usd_series` and
    # correct for the same reason.
    # ZERO API CALLS: volAvg, price and currency all come from one volavgdic entry sharing
    # one `asof`, and the rate comes from the run's live FX table.
    try:
        import carveOut as _co_dv
        _uniq = list(dict.fromkeys(BoComp_tocsv['source']))
        #  THE CLONE MARKERS, from this run's own contamination artifact (reviewer H-5).
        #  Guarded separately from the frame itself: a missing/unreadable flags CSV must cost
        #  the QUALIFIER, never the number -- an unmarked traded value is a smaller loss than
        #  no traded value, and `clone_counterparts` already returns {} rather than raising.
        try:
            import vendor_contamination as _vc
            _clone = _vc.clone_counterparts(run_date=run_date)
        except Exception:
            _clone = {}
        _dv = _co_dv.dollar_volume_frame(_uniq, clone_map=_clone)
        _dv.index = _uniq
        BoComp_tocsv['dollarVolume_usd'] = BoComp_tocsv['source'].map(_dv['dollarVolume_usd'])
        BoComp_tocsv['dollarVolume_basis'] = BoComp_tocsv['source'].map(_dv['dollarVolume_basis'])
    except Exception as _de:
        gdg.bar_print(f'WARNING: dollarVolume columns not added to {fname_AggScoretop} '
                      f'({type(_de).__name__}: {_de}); CSV otherwise unaffected. REPORT-ONLY, '
                      f'so nothing selected or ranked is affected either.')

    # HOW MUCH OF THIS NAME'S SCORE IS FILL (register N-4, CEO 2026-08-13).
    # The run ALREADY computes this -- `postBoRank.missing_data_fill_report` writes it to
    # `MissingDataFillReport_<date>.csv` -- and it reached no artifact a shortlist reader
    # opens.  MEASURED on the shipped 2026-08-13 top-100: STRT (rank 55) is 93.2% fill, ENS
    # (rank 64) 93.2%, PET.TO (rank 71) 90.0%.  STRT and PET.TO carry `forensicTag = clean`;
    # ENS is tagged `data-incomplete: dig-deeper`, so the forensic layer caught one of the
    # three and not the other two -- which is the point, the two tags measure different things.  That tag is
    # not lying -- it describes the FORENSIC checks and nothing else -- but nothing in the CSV
    # told a reader the score was almost entirely imputed.  Top-100 MEDIAN is 0.0000, so this
    # is a three-name tail, not a systemic problem, and it is surfaced rather than acted on:
    # nothing here drops or re-orders a name.
    # A FRACTION OF WEIGHT, NOT A COUNT OF COLUMNS: the columns carry weights spanning ~20x,
    # so "16 of 19 columns" and "90% of the weight" are different statements and only the
    # second one says how much of the score is guesswork.
    try:
        if missing_fill_df is not None and not missing_fill_df.empty \
                and 'source' in missing_fill_df.columns:
            _imp = missing_fill_df.drop_duplicates('source').set_index('source')
            BoComp_tocsv['imputed_weight_share'] = BoComp_tocsv['source'].map(
                pd.to_numeric(_imp['imputed_weight_share'], errors='coerce'))
        else:
            #  ABSENCE READS AS ABSENCE.  A pre-2026-08-13 resdic carries no per-name fill
            #  table, and an all-zero column would assert "nothing was imputed" -- which is
            #  the one thing this column exists to stop anyone believing by default.
            gdg.bar_print(
                'NOTE: `imputed_weight_share` not added to %s -- this run carries no per-name '
                'missing-data fill table (resdic["missing_fill_by_name"]). The column is '
                'OMITTED rather than written as zeros, because a zero here would assert that '
                'nothing was imputed.' % fname_AggScoretop)
    except Exception as _ie:
        gdg.bar_print(f'WARNING: imputed_weight_share not added to {fname_AggScoretop} '
                      f'({type(_ie).__name__}: {_ie}); CSV otherwise unaffected.')

    #  THE SCORE THAT SETS THE ORDER, AND AggScore AS INFORMATION (list_order, 2026-12-22).
    #  This file never carried any of them.  Not when AggScore itself is the order, so an
    #  OLD_FILTER3 file is unchanged.  Mapped on `source`, as every column after the merge is.
    if lo.agg_is_information(fbdf_tocsv):
        _ord = fbdf_tocsv.set_index('source')
        for _oc in (*lo.score_columns(fbdf_tocsv), 'AggScore'):
            BoComp_tocsv[_oc] = BoComp_tocsv['source'].map(_ord[_oc])
        BoComp_tocsv['order_basis'] = lo.basis_text(fbdf_tocsv)

    # UNIVERSE STAMP IN THE RANKED CSV ITSELF (2026-08-03), not only in the sidecar.
    # This is the artifact most often read standalone, and its FILENAME carries only a
    # universe name whose meaning changed on 2026-08-02 -- so a reader comparing two
    # AggScore CSVs had nothing to compare bases on. Two constant columns, APPENDED, so
    # no existing consumer that selects columns by name is affected. Guarded: a stamp
    # must never cost the deliverable.
    try:
        BoComp_tocsv['universe'] = universe_stamp.get('universe') if universe_stamp else None
        BoComp_tocsv['universe_fingerprint'] = (
            (universe_stamp or {}).get('universe_fingerprint') or 'unknown-not-stamped')
    except Exception as _se:
        gdg.bar_print(f'WARNING: universe stamp not added to {fname_AggScoretop} '
                      f'({type(_se).__name__}: {_se}); CSV otherwise unaffected.')

    BoComp_tocsv.to_csv(fname_AggScoretop)
    pbar.close()
    return flag_df

def createPresentation(finalBoRank_df, mscore, cscore, baseurl, api_key, topn, fname, years, flag_df=None,
                       bands=None, cdx_df=None, repairs=None, price_lines=None):
    """`repairs` -- `resdic['vendor_repairs']`: the vendor figures corrected for these names.

    `cdx_df` -- `resdic['cdx_dftop100']`, the run's OWN fundamentals panel for these
    names.  It supplies the ONE current ratio this sheet publishes (see `XL_CURRATIO_CELL`),
    computed by `_current_ratio_panel_table`, i.e. the SAME FUNCTION over the SAME FRAME
    that fills the `currentRatio` column of `AggScoreTop100`.

    THE FUNCTION IS RE-CALLED RATHER THAN THE VALUE PASSED IN, and that is the established
    shape here, not a shortcut: `generate_presentation.py` re-calls `postBo._pe_ttm_panel_
    table(cdx_df)` for the deck's P/E for the same reason.  A pure function over one frame
    cannot return two answers, so there is no second basis to keep in step -- whereas
    threading a precomputed dict through `writeResWrapper` into two stages gives the value a
    life of its own between them.  The cost is one groupby over a <=100-name panel.

    `None` -> the current-ratio cell reads `'N/A'` on every page and the stage SAYS SO
    (see the empty-table line after the loop).  It is never filled from the vendor here.
    """
    #test
    #fname = fname_spreadSheet
    #topn = 20
    #years = 10
    # Market-cap banding (ADDITIVE): see generalTopN -- the General band (>$300M) when currency
    # data is present, unbanded postRank.head(topn) otherwise (byte-identical to pre-banding).
    # TODO: emit each sub-band's top-5 as its own labelled sheet block once the field flows
    # (deferred: the HTML presentation already carries the full banded view; adding sheets
    # here multiplies the per-symbol live API calls).
    _general_df = generalTopN(finalBoRank_df, bands, topn)
    symblist = list(_general_df['source'].head(topn))

    # AVERAGE VOLUME ON THE XLSX FACE -- REPORTED, NEVER SCREENED ON (register J-1; CEO
    # 2026-08-06, extending the AggScore-CSV columns to the XLSX because the XLSX is where he
    # actually reviews the top 20).
    #
    # WHY THIS CANNOT AFFECT SELECTION OR ORDERING, structurally rather than by intention:
    # `symblist` is FIXED on the two lines above, before this lookup exists, and nothing below
    # rebinds it, re-sorts it, or filters it -- the loop is `for symb in symblist[::-1]` and the
    # only thing done with a volume here is `ws.cell(...).value = ...`. There is no threshold,
    # no comparison and no floor anywhere in this block, so there is no code path by which a
    # volume reading can drop a page or move one. The dedup survivor tiebreak that DOES read
    # volume (`carveOut._volavg_liquidity_term`) ran far upstream and is untouched.
    #
    # OFFLINE, DELIBERATELY. Resolved ONCE here from the local volavgdic pickle -- NOT per
    # symbol and NOT from the profile response inside the loop, even though `pr[0]` happens to
    # carry a `volAvg`. Two reasons: this loop already fires ~7 live calls per name straight
    # after a 12-hour fetch and must not gain more work, and the profile's `volAvg` is UNDATED,
    # so using it would silently break the "the date travels with the number" rule that the CSV
    # columns keep. Same source, same three absence markers, same as-of date as the CSV -- one
    # number the CEO can compare across both artifacts.
    _vol_x = {}
    try:
        import carveOut as _co_volx
        _vf = _co_volx.volavg_report_frame(list(dict.fromkeys(symblist)))
        _vf.index = list(dict.fromkeys(symblist))
        _vol_x = {s: (_vf['volAvg_report'].get(s), _vf['volAvg_asof'].get(s))
                  for s in _vf.index}
    except Exception as _vex:
        # The volume cells are REPORT-ONLY, so their absence costs a number on a page and
        # nothing else. Never let it cost the XLSX -- but never let it pass quietly either:
        # an empty volume cell must be attributable to a named failure, not guessed at.
        print(f'WARNING: average-volume cells not added to {fname} '
              f'({type(_vex).__name__}: {_vex}); every page and every other deliverable is '
              f'unaffected, and nothing selected or ranked is affected either.', flush=True)

    #eyVec = []
    #quote_full = pd.DataFrame(requests.get(f'{baseurl}v3/quote/{symblist}?&apikey={api_key}').json())

    almago = datetime.today() - timedelta(weeks=5)
    if almago.day >= 5:
        lastlast_5th = almago.replace(day=5)
    else:
        lastlast_5th = (almago - timedelta(days=almago.day)).replace(day=5)
    #  `%Y-%m-%d`, NOT `%Y-%d-%m` (fix, 2026-09-03).  The format had DAY AND MONTH SWAPPED, and
    #  the corruption was invisible in the SHAPE of the string, which is what let it live:
    #  `lastlast_5th` is always the 5th of some month, so the emitted string was always
    #  `YYYY-05-<real month number>` -- a real, parseable, in-range date every single time
    #  (May has 31 days and the month number is at most 12, so it never even fails to parse).
    #
    #  THE CONSEQUENCE, STATED PLAINLY: every run all year asked
    #  `v4/sector_price_earning_ratio` for a date in MAY.  On 2026-09-03 the intent is
    #  `2026-07-05` and the request said `2026-05-07`.  So the `Sector Average PE-ratio` cell on
    #  the CEO's XLSX pages has been a MAY reading presented as a recent one for as long as this
    #  line has existed -- the S2 shape exactly: a right page carrying a wrong number, with
    #  nothing on the page or in the log to say so, because the endpoint answered happily.
    ll5 = lastlast_5th.strftime('%Y-%m-%d')
    wb = openpyxl.Workbook()
    print(f'Writing top {topn} stocks to an .xlsx file for presentation')
    # Total from `symblist`, the list the loop iterates, not from the REQUESTED `topn`:
    # `generalTopN(...).head(topn)` returns fewer names whenever the banded general pool is
    # smaller than the ask, and the bar then stops short of its total for good.  Display only.
    #  disable=None -- auto-disable off a TTY; see the note at calcScore's Stage-1 bar.
    pbar = tqdm(total=len(symblist), desc='XLSX presentation', unit='page', disable=None,
                smoothing=0.05, dynamic_ncols=True)
    _pages_skipped = []
    #  --- THE ONE CURRENT RATIO, RESOLVED ONCE, OFFLINE, BEFORE THE LOOP ----------------
    #  Register Q-96.  See `XL_CURRATIO_CELL` for the two numbers this replaces and for why
    #  it is a cell and not a column.  Built ONCE for the same reason the AggScore CSV builds
    #  it once and the volume map above is resolved once: it is a groupby over the panel, and
    #  doing it per page would be twenty passes over the same frame for twenty lookups.
    #  `_current_ratio_panel_table` never raises (it returns {} on any failure), so this line
    #  cannot cost a page -- but an EMPTY table is reported below rather than left to look
    #  like a run in which no company had a current ratio.
    _cr_panel = _current_ratio_panel_table(cdx_df)
    _cr_absent = []
    #  THE STAGE DECLARES WHAT IT MEANT TO WRITE (2026-09-02).  On 2026-09-01 all twenty
    #  pages were skipped and the file shipped as one empty sheet, and no consumer could
    #  tell that from a legitimately small run, because this function returned None: the
    #  only record of `len(symblist)` was a printed sentence.  `deliverables.audit_
    #  deliverables` needs the EXPECTATION from the producer and measures the ACTUAL off
    #  the workbook, so a stage that reports twenty pages and writes one is still caught.
    #  The HTTP baseline is taken HERE, i.e. immediately before the per-name loop, so the
    #  window covers this stage's calls and not the 12-hour fetch's.
    _http_base = gdg.http_tally_snapshot()
    for symb in symblist[::-1]:
        # HARDENED (fix, 2026-07-31): seven bare `requests.get(...).json()` calls per name,
        # x topn names, run immediately after 12+ hours of sustained API load and with no
        # timeout, no retry and `.json()` chained to the call.  Now routed through
        # gdg.safe_json_list -- 10s timeout, 3 retries with backoff, and [] instead of a
        # JSONDecodeError on a throttled 200 carrying an HTML body.
        km = pd.DataFrame(gdg.safe_json_list(
            f'{baseurl}v3/key-metrics/{symb}?period=annual&limit={years}&apikey={api_key}',
            label='key-metrics %s' % symb))
        fr = pd.DataFrame(gdg.safe_json_list(
            f'{baseurl}v3/ratios/{symb}?period=annual&limit={years}&apikey={api_key}',
            label='ratios %s' % symb))
        pr = gdg.safe_json_list(
            f'{baseurl}v3/profile/{symb}?apikey={api_key}', label='profile %s' % symb)
        rating = gdg.safe_json_list(
            f'{baseurl}v3/rating/{symb}?apikey={api_key}', label='rating %s' % symb)
        #target = requests.get(
        # f'https://financialmodelingprep.com/api/v4/price-target-consensus?symbol{symb}&apikey={api_key}').json()
        sp = gdg.safe_json_list(
            f'{baseurl}v4/stock_peers?symbol={symb}&apikey={api_key}', label='peers %s' % symb)
        cf = pd.DataFrame(gdg.safe_json_list(
            f'{baseurl}v3/cash-flow-statement/{symb}?period=annual&limit={years}&apikey={api_key}',
            label='cash-flow %s' % symb))
        # ==== VA_OFFLINE_NO_DCF DOES **NOT** GATE THIS FETCH -- CEO, 2026-08-31 ====
        # The THIRD DCF call site, and the one the 08-31 finding did not count: about 20 more
        # per-name GETs on top of the ~97 in the AggScore-CSV loop, roughly 117 per run in
        # total.  It feeds ONE DISPLAY CELL, `Price-to-fair value`, and the SCORED twin
        # `DcfToPrice` carries weight **0.000**, so it moves no score.  Gated once on that
        # evidence and reverted by CEO ruling ("keep them for now as is") -- he reviews these
        # pages.  Changing it is his decision, not a cleanup.  Fuller note at the same ruling
        # in `writeBoAggToCSV`.
        dcf_resp = gdg.safe_json_list(
            f'{baseurl}v3/discounted-cash-flow/{symb}?apikey={api_key}', label='dcf %s' % symb)
        dcf = pd.DataFrame.from_dict(dcf_resp) if dcf_resp else pd.DataFrame()

        # PAGE-LEVEL DEGRADATION (fix, 2026-07-31).  pr / rating / sp / dcf / nspe are each
        # empty-guarded below, but km, fr and cf are NOT: every column of the sheet indexes
        # `km.<field>` / `fr['<field>']` / `cf.freeCashFlow` directly, so an empty response for
        # any of those three is an AttributeError/KeyError that propagates out of the loop and
        # costs the WHOLE XLSX -- and, before writeResWrapper guarded this call, every
        # deliverable after it too.  Hardening the transport does not fix that on its own: a
        # genuinely empty FMP response produces the same empty frame as a failed call.  So skip
        # THIS PAGE, name it, and report the total at the end.
        if km.empty or fr.empty or cf.empty:
            _missing = ', '.join(n for n, d in (('key-metrics', km), ('ratios', fr),
                                                ('cash-flow', cf)) if d.empty)
            gdg.bar_print(f'  WARNING: {symb} presentation page SKIPPED -- empty/failed {_missing}. '
                          f'The remaining pages and every later deliverable still run.')
            _pages_skipped.append(symb)
            pbar.set_postfix_str('skipped=%d' % len(_pages_skipped), refresh=False)
            pbar.update(n=1)
            continue

        # Check if DCF has required columns, use fallback if empty
        dcf_has_data = not dcf.empty and 'Stock Price' in dcf.columns and 'dcf' in dcf.columns

        NYSEspe = gdg.safe_json_list(
            f'https://financialmodelingprep.com/api/v4/sector_price_earning_ratio?date={ll5}&exchange=NYSE&apikey={api_key}',
            label='sector-PE')
        nspe_df = pd.DataFrame(NYSEspe) if isinstance(NYSEspe, list) and len(NYSEspe) > 0 else pd.DataFrame()
        nspe_has_data = not nspe_df.empty and 'sector' in nspe_df.columns and 'pe' in nspe_df.columns
        # =================================================================== #
        #  THE VENDOR'S P/E, THE VENDOR'S GRAHAM AND `priceFairValue` ARE GONE #
        #  (CEO ruling, 2026-09-03)                                           #
        # =================================================================== #
        #  THE DEFECT.  This sheet is the artifact the CEO actually reviews, and for the
        #  #1 name on the 2026-08-31 run it disagreed with the AggScore CSV about two of
        #  its own facts:
        #
        #      TNK, 2026-08-31        CSV                XLSX (this table)
        #      P/E                    2.4980             5.26
        #      Graham-number-to-price 2.2941             1.31
        #
        #  Not one number rounded two ways -- FOUR different quantities under two names.
        #  The CSV's P/E was the newest single quarter annualised; this one was FMP's
        #  fiscal-year `peRatio`.  The CSV's Graham was our Stage-2 metric; this one was
        #  FMP's annual `grahamNumber` over the DCF endpoint's `Stock Price`.  Three price
        #  bases and two earnings bases across two deliverables, none of them labelled.
        #
        #  THE RULING, AND IT IS TWO STANDING RULES MEETING.  (a) COMPUTE, DO NOT CONSUME:
        #  there is to be ONE basis and it is OURS, so the vendor's P/E and the vendor's
        #  Graham are DROPPED FROM THE DELIVERABLES ENTIRELY rather than relabelled and
        #  shown beside ours -- a second reading of a fact we compute is not extra
        #  information, it is a contradiction the reader has to arbitrate.  (b) Where two
        #  of OUR OWN bases both genuinely apply, publish the LESS FLATTERING one; TNK sits
        #  at a freight peak, so the trailing-twelve-month basis gives the higher, less
        #  flattering P/E, and that is the one the AggScore CSV now leads with.
        #
        #  WHERE THE NUMBERS WENT, so this reads as a move and not a loss: the ONE P/E and
        #  the ONE Graham-to-price now live in `AggScoreTop100`, each beside a `_basis`
        #  column naming its price and earnings basis, and the HTML deck reads the CSV's
        #  P/E.  They are NOT recomputed here because this table is a TEN-YEAR ANNUAL
        #  history off `v3/key-metrics?period=annual` while our figures are single
        #  point-in-time readings off the run's own quarterly panel -- writing one number
        #  down a ten-row annual column would be a third basis, not a fix.
        #
        #  `priceFairValue` GOES FOR A DIFFERENT REASON (finding 2): it was not merely
        #  redundant, it was MISNAMED.  Published as `Price-to-fair value`, it is
        #  identical to the `Price-to-book` column on every row inspected -- it IS P/B.  A
        #  vendor field that duplicates a computed one under a name implying a DCF or
        #  fair-value comparison is worse than a missing column, because the reader believes
        #  he is seeing a second, independent opinion.  Deleted rather than relabelled.
        #
        #  EVERY REMAINING COLUMN NAMES ITS BASIS IN ITS OWN HEADER.  What is left in this
        #  table is FMP's reported annual history and nothing else, and the headers now say
        #  so -- so no cell here can be mistaken for one of the run's computed figures, and
        #  a reader can tell the vendor's fiscal-year price from the live profile quote in
        #  the CSV's `price` column and from the DCF endpoint's quote in `Price` below.
        #
        #  `Current ratio` IS NO LONGER IN THIS TABLE (register Q-96, closed 2026-09-07).
        #  It was the last vendor survivor of the 2026-09-03 ruling: FMP's fiscal-year
        #  reading here against ours from the panel in `AggScoreTop100` -- TNK 7.9788 vs
        #  9.9860 on the shipped 08-31 pair.  The ONE current ratio is now a side CELL on
        #  this same sheet, computed by the CSV's own `_current_ratio_panel_table`; see
        #  `XL_CURRATIO_CELL` for why a point-in-time number may not be written down a
        #  ten-row annual column.
        #
        #  THREE COLUMNS THAT REMAIN ARE VENDOR READINGS OF QUANTITIES THIS PIPELINE ALSO
        #  COMPUTES, AND THEY ARE FLAGGED RATHER THAN CHANGED -- the ruling named the P/E,
        #  the Graham and `priceFairValue`, and the CEO's own note is that dropping a
        #  further column is a product call, not a cleanup.  MEASURED on the shipped
        #  2026-08-31 pair (TNK), strongest case first, so the next ruling has numbers:
        #
        #    1. `Dividend yield %` -- THE SAME SHAPE THE CURRENT RATIO JUST HAD, on the
        #       face and not one step away: this column is FMP's annual reading (3.7325)
        #       while `AggScoreTop100` publishes ours, TTM from the panel (3.0673).  One
        #       fact, two numbers, both shipped, in the two artifacts read side by side.
        #       If the current ratio had to move, so does this -- the only reason it has
        #       not is that it is his call and the two are not the same call.
        #    2. `Earnings yield %` -- the RECIPROCAL of the vendor P/E deleted on
        #       2026-09-03, and the reconstruction is exact: 100/18.9976 = 5.264 against
        #       the 5.2631 that was removed from the next column.  So the deletion moved
        #       the vendor's P/E one algebraic step, it did not remove it.  It bites harder
        #       than the current ratio did, because `earnYield` is a SCORED,
        #       weight-bearing Stage-2 metric, where `uCurrentRatio` is evidence-counting
        #       only.  WHAT KEEPS IT: this column is a TEN-YEAR SERIES and its information
        #       is the trend; our panel answers one date, so deleting the column deletes
        #       the only earnings-yield history in any deliverable and replaces it with
        #       nothing.  A defensible resolution exists and is NOT taken here -- keep the
        #       vendor series, add ONE point-in-time cell carrying ours, exactly as the
        #       current ratio just did.
        #    3. `Price-to-book` -- reciprocal of `bVpRatio`, also scored and also published
        #       (RawMetricsTop100 has TNK at 1.0144, i.e. P/B 0.9858, against 0.9046 here).
        #       Same argument as 2, one degree weaker: no deliverable prints a P/B.
        symb_df = pd.DataFrame(
            columns=['Symbol', 'Date', XL_EARNYIELD_COL, XL_PTB_COL,
                     XL_DIVYIELD_COL, XL_PRICE_COL])
        symb_df['Symbol'] = fr['symbol']
        symb_df['Date'] = fr['date']
        #  `_xl_num`, NOT `format_num` (finding 3, 2026-09-03).  `format_num` is a bare
        #  `"{:.4f}".format(x)`: it renders a missing value as the literal text `nan` and
        #  raises TypeError on a `None`.  `_xl_num` renders every shape of absence as the
        #  `'N/A'` this sheet already uses for `beta`, `Company` and the DCF cells -- one
        #  absence marker per artifact.
        #  `pd.to_numeric(..., errors='coerce')` ON EVERY LEG, AND IT IS NOT DECORATION.
        #  FMP returns JSON `null` freely on non-US listings, and pandas builds an OBJECT
        #  column of `None` from a response whose field is null on every row -- on which
        #  `col * 100` raises TypeError.  Nothing in this loop catches that: the page guard
        #  above tests only for an EMPTY response, so a healthy 200 with one all-null field
        #  would take the page, and (before `writeResWrapper` guarded the call) the workbook
        #  with it.  `.fillna(0)` used to mask exactly this on the dividend column, which is
        #  the second reason it was there and the reason removing it needs this line.
        #  `errors='coerce'` turns every unparseable shape into NaN, which `_xl_num` renders
        #  as `'N/A'` -- absence stays absence, and no page can die of a null.
        symb_df[XL_EARNYIELD_COL] = (
            pd.to_numeric(km.earningsYield, errors='coerce') * 100).apply(_xl_num)
        symb_df[XL_PTB_COL] = pd.to_numeric(km.ptbRatio, errors='coerce').apply(_xl_num)
        #  NO `.fillna(0)` (finding 3, 2026-09-03).  This column WAS
        #  `(km.dividendYield.fillna(0)*100)`, so a company FMP holds no dividend figure for
        #  printed `0.0000` -- an affirmative claim that it pays nothing, on the page the CEO
        #  reviews, made out of an absence.  A zero is a finding; a blank is a gap; they are
        #  different facts, and this is the same rule the AggScore CSV's TTM yield already
        #  follows (it refuses a partial window rather than summing 3 of 4 quarters and
        #  calling it a year).
        symb_df[XL_DIVYIELD_COL] = (
            pd.to_numeric(km.dividendYield, errors='coerce') * 100).apply(_xl_num)
        # Handle empty DCF data (common for non-US stocks)
        if dcf_has_data:
            symb_df[XL_PRICE_COL] = pd.to_numeric(
                dcf['Stock Price'], errors='coerce').apply(_xl_num)
        else:
            symb_df[XL_PRICE_COL] = 'N/A'

        fcf = cf.freeCashFlow
        shares = fcf/km.freeCashFlowPerShare
        #qdDCFperPrice = quickDCF(fcf,0.12,0,km.interestDebtPerShare*shares,shares,price)

        if symb not in wb.sheetnames:
            ws = wb.create_sheet(symb, 0)
            ws.title = symb
        else:
            ws = wb[symb]
        wb.active = ws

        for r in dataframe_to_rows(symb_df, index=False, header=True):
            ws.append(r)

        for cell in ws['A'] + ws[1]:
            cell.style = 'Pandas'

        bold_font = Font(bold=True)
        psdf_col = len(symb_df.columns)+2
        psdf_row = 1
        
        # Check if profile data is available
        pr_has_data = pr and len(pr) > 0 and isinstance(pr[0], dict)
        
        ws.cell(row=psdf_row, column=psdf_col).font = bold_font
        ws.cell(row=psdf_row, column=psdf_col).value = 'Company'
        ws.cell(row=psdf_row+1, column=psdf_col).value = pr[0].get('companyName', 'N/A') if pr_has_data else 'N/A'

        ws.cell(row=psdf_row, column=psdf_col + 1).font = bold_font
        ws.cell(row=psdf_row, column=psdf_col+1).value = 'beta'
        if pr_has_data and pr[0].get('beta') is not None:
            ws.cell(row=psdf_row+1, column=psdf_col+1).value = "{:.4f}".format(pr[0]['beta'])
        else:
            ws.cell(row=psdf_row+1, column=psdf_col+1).value = 'N/A'

        ws.cell(row=psdf_row, column=psdf_col + 2).font = bold_font
        ws.cell(row=psdf_row, column=psdf_col+2).value = 'Market Cap'
        if pr_has_data and pr[0].get('mktCap') is not None:
            ws.cell(row=psdf_row+1, column=psdf_col+2).value = "{:,.2f}".format(pr[0]['mktCap']/1000000) + " million"
        else:
            ws.cell(row=psdf_row+1, column=psdf_col+2).value = 'N/A'

        ws.cell(row=psdf_row, column=psdf_col + 3).font = bold_font
        ws.cell(row=psdf_row, column=psdf_col+3).value = 'Industry & Sector'
        if pr_has_data and 'industry' in pr[0]:
            ws.cell(row=psdf_row+1, column=psdf_col+3).value = pr[0]['industry']
            ws.cell(row=psdf_row+2, column=psdf_col+3).value = pr[0].get('sector', 'N/A')
        else:
            ws.cell(row=psdf_row+1, column=psdf_col+3).value = 'N/A'
            ws.cell(row=psdf_row+2, column=psdf_col+3).value = 'N/A'

        ws.cell(row=psdf_row, column=psdf_col + 4).font = bold_font
        ws.cell(row=psdf_row, column=psdf_col+4).value = 'Sector Average PE-ratio'
        # Handle sector PE ratio - may not be available on all subscriptions
        if nspe_has_data and pr_has_data and 'sector' in pr[0]:
            sector_match = nspe_df[nspe_df['sector'] == pr[0]['sector']]
            if not sector_match.empty:
                secpe = sector_match.pe.iloc[0]
                ws.cell(row=psdf_row+1, column=psdf_col + 4).value = str(round(float(secpe), 4))
            else:
                ws.cell(row=psdf_row+1, column=psdf_col + 4).value = 'N/A'
        else:
            ws.cell(row=psdf_row+1, column=psdf_col + 4).value = 'N/A'

        # --- Average volume (REPORT-ONLY; resolved offline before the loop) ---------------
        # THE DATE TRAVELS WITH THE NUMBER, and the THREE KINDS OF ABSENCE stay distinguishable
        # on the sheet face exactly as they are in the CSV -- 'not-captured' (symbol absent from
        # the volume map), 'no-reading' (present but null/0/non-finite, FMP's usual answer for a
        # thin line) and 'undated-capture' (a real value from the pre-dating pickle shape). The
        # NUMBER cell is left EMPTY rather than 0 when there is no reading, because a 0 in a
        # volume column is a finding and an empty one is a gap; the status goes in the 'as of'
        # cell beneath, so a blank number is never ambiguous. This is why the marker strings are
        # read from carveOut rather than re-spelled here.
        ws.cell(row=psdf_row, column=psdf_col + 5).font = bold_font
        ws.cell(row=psdf_row, column=psdf_col + 5).value = 'Average volume'
        _v, _vasof = _vol_x.get(symb, (None, None))
        try:
            _vnum = float(_v)
        except (TypeError, ValueError):
            _vnum = float('nan')
        if _vnum == _vnum and _vnum > 0:                      # finite and positive
            ws.cell(row=psdf_row + 1, column=psdf_col + 5).value = "{:,.0f}".format(_vnum)
        else:
            #  No usable reading: leave the NUMBER cell blank (absence is not zero).
            ws.cell(row=psdf_row + 1, column=psdf_col + 5).value = None
        ws.cell(row=psdf_row + 2, column=psdf_col + 5).value = (
            'as of %s' % _vasof if _vasof else 'as of unknown -- lookup unavailable')

        # --- THE ONE CURRENT RATIO, AND IT IS OURS (register Q-96) -----------------------
        # Computed by `_current_ratio_panel_table` -- the SAME function over the SAME frame
        # that fills `AggScoreTop100`'s `currentRatio` -- so this cell and that column cannot
        # be two different numbers for one fact, which is what they were until 2026-09-07
        # (TNK 7.9788 here against 9.9860 there on the shipped 08-31 pair).
        #
        # IT SITS IN THE SIDE BLOCK, WITH `beta` AND `Market Cap` AND `Average volume`, and
        # not in the table, because it is a POINT-IN-TIME reading and that table is a ten-row
        # ANNUAL history.  The header names the basis so the cell cannot be read as the
        # vendor's fiscal-year figure that used to be one column over.
        #
        # `_xl_num`, so every shape of absence -- name not in the panel, no usable
        # totalCurrentAssets/totalCurrentLiabilities, an impossible <=0 the value guard
        # refused -- reads as this sheet's own `'N/A'`.  NO VENDOR FALLBACK: the only vendor
        # figure in scope on this page is the ANNUAL one, which is a third basis, so an
        # unanswerable name gets absence and is NAMED in the log after the loop.
        ws.cell(row=psdf_row, column=psdf_col + 6).font = bold_font
        ws.cell(row=psdf_row, column=psdf_col + 6).value = XL_CURRATIO_CELL
        _cr_x = _cr_panel.get(symb)
        if _cr_x is None:
            _cr_absent.append(symb)
        ws.cell(row=psdf_row + 1, column=psdf_col + 6).value = _xl_num(_cr_x)

        #  WHAT ORDERS THESE PAGES (`list_order`); nothing when AggScore does, as before.
        if lo.agg_is_information(finalBoRank_df):
            _why, _warn = lo.fallback_reason(finalBoRank_df), lo.data_warning(finalBoRank_df)
            _own = finalBoRank_df[finalBoRank_df['source'] == symb].iloc[0]
            for _r, _k, _t in ((3, 'List order', lo.basis_text(finalBoRank_df).split('; FALLBACK')[0].split('; WARNING')[0]),
                               (4, 'FALLBACK', _why and 'new filter 3 could not be computed: ' + _why),
                               (4, 'WARNING', _warn and 'unusually many blanks: ' + _warn),
                               *((8 + _i, _k, _t) for _i, (_k, _t) in enumerate(lo.nf3.in_words(_own).items()))):
                if _t:
                    ws.cell(row=psdf_row + _r, column=psdf_col).font = bold_font
                    ws.cell(row=psdf_row + _r, column=psdf_col).value = _k
                    #  Excel's widest column is 255, and `resize_columns` sizes to the text.
                    ws.cell(row=psdf_row + _r, column=psdf_col + 1).value = _t[:250]

        ws.cell(row=psdf_row + 5, column=psdf_col).font = bold_font
        ws.cell(row=psdf_row + 5, column=psdf_col).value = 'Rating Recommendation'
        # Handle empty rating response
        if rating and len(rating) > 0 and 'ratingRecommendation' in rating[0]:
            ws.cell(row=psdf_row + 6, column=psdf_col).value = rating[0]['ratingRecommendation']
        else:
            ws.cell(row=psdf_row + 6, column=psdf_col).value = 'N/A'

        ws.cell(row=psdf_row + 5, column=psdf_col+2).font = bold_font
        ws.cell(row=psdf_row + 5, column=psdf_col+2).value = '(QD?) DCF per price'
        if dcf_has_data:
            ws.cell(row=psdf_row + 6, column=psdf_col+2).value = str(round(float(dcf['dcf']/dcf['Stock Price']), 4))
        else:
            ws.cell(row=psdf_row + 6, column=psdf_col+2).value = 'N/A'
        #ws.cell(row=psdf_row + 6, column=psdf_col+2).value = qdDCFperPrice

        ws.cell(row=psdf_row+5, column=psdf_col + 4).font = bold_font
        ws.cell(row=psdf_row + 5, column=psdf_col + 4).value = 'List of peers'
        # Handle empty stock peers response
        if sp and len(sp) > 0 and isinstance(sp[0], dict) and 'peersList' in sp[0]:
            peerslist = sp[0]['peersList']
            for i, peer in enumerate(peerslist):
                ws.cell(row=psdf_row + 6 + i, column=psdf_col + 4).value = peer
        else:
            ws.cell(row=psdf_row + 6, column=psdf_col + 4).value = 'N/A'

        # --- Forensic decision-support block (offline; from precomputed flag_df) ---
        # FLAGS, NOT VERDICTS. Surfaces the M/C flags + drivers, Sloan accruals, the
        # financial-invalid indicator and the summary tag so the CEO's manual review
        # sees the risk and its driver. No API call here.
        if flag_df is not None and not flag_df.empty and (flag_df['source'] == symb).any():
            frow = flag_df[flag_df['source'] == symb].iloc[0]
            fcol = psdf_col
            frow0 = psdf_row + 13
            ws.cell(row=frow0, column=fcol).font = bold_font
            ws.cell(row=frow0, column=fcol).value = 'FORENSIC FLAGS (guidance, not a drop)'
            #  THREE-VALUED, NOT TRUTHY-WITH-A-True-DEFAULT (Q-44, 2026-08-31).  This is the
            #  P-4 defect in the column one to the left, pointing the other way: a blank read
            #  as True SUPPRESSES the banner, i.e. it asserts the Beneish / Montier / Sloan
            #  models apply to a name nobody classified.  `bool(np.nan)` is True as well, so a
            #  round-tripped blank lands on the same silent branch.  Latent here today
            #  (`buildForensicFlagTable` always writes a real bool), and routed through the one
            #  reader anyway -- the deck's copy of this same expression is what made its
            #  low-confidence guard unable to fire at all.
            _fv = ff.published_forensic_validity(frow.get('forensicValid'))
            #  THE REASON, NOT A CATEGORY (Q-66).  The banner used to name only the financial
            #  KIND, which is the sector classification -- so a name refused by its CARVE LABEL
            #  would have read "INVALID for " with an empty kind.  `forensicReason` is the one
            #  sentence the CSV, this cell and the deck all render, so the three cannot give the
            #  reader three accounts of one blank.
            #  `ff.cell_text`, not `str(x or '')`: NaN is TRUTHY, so the short-circuit form
            #  yields the literal string 'nan' for a blank that has been through a CSV -- which
            #  then reads as a REASON and prints "nan" where the applicability sentence goes.
            #  `flag_df` reaches this function in memory today, so the unsafe form is latent
            #  here rather than live; it is routed through the shared reader anyway, because
            #  the identical expression WAS live one layer over in the deck (it put
            #  "Why there is no M / C score: nan" on all five Mining pages) and a second copy
            #  of a defect that has already fired once is not worth keeping.
            _reason = ff.cell_text(frow.get('forensicReason'))
            if _fv is not True:
                ws.cell(row=frow0, column=fcol + 1).value = (
                    (_reason or
                     f"INVALID for {frow.get('financialKind', 'financial')} — use financial lens")
                    if _fv is False else
                    'forensic applicability NOT DETERMINED for this name — no '
                    'classification in this run; not a clean reading')
            #  A CAVEAT ON A SCORE THAT EXISTS gets its own line and only when there IS one --
            #  never in the cell above, which is where a refusal goes.
            elif ff.cell_text(frow.get('forensicNote')):
                ws.cell(row=frow0, column=fcol + 1).value = (
                    'READ WITH THIS CAVEAT — ' + ff.cell_text(frow.get('forensicNote')))
            forensic_items = [
                ('Summary tag', frow.get('forensicTag', '')),
                #  THREE-VALUED, NOT TRUTHY (P-4, 2026-08-29).  `M_flag_gt_-1.78` is BLANK on a
                #  row with no M-score, and the two ways of getting this wrong are opposite:
                #  `... else 'no'` prints a negative finding where the pipeline abstained (the
                #  defect itself), and a bare truthiness test on the NaN the column carries
                #  after any CSV round-trip prints 'FLAG' -- a red flag on a name nobody
                #  assessed.  `ff.flag_display` is the one reader that distinguishes all three;
                #  the '  Why no M-score' line directly below then carries the reason.
                ('Beneish M > -1.78?', ff.flag_display(frow.get('M_flag_gt_-1.78'))),
                #  WHY THERE IS NO M AT ALL (CEO, 2026-08-16).  Blank for a name that HAS an
                #  M, so the line appears exactly where it is needed; an abstention with a
                #  reason reads as a refusal, an abstention without one reads as a bug.
                ('  Why no M-score', frow.get('M_abstain_reason', '') or '-'),
                ('  M drivers', frow.get('M_drivers', '') or '-'),
                ('Montier C >= 4?', ff.flag_display(frow.get('C_flag_ge_4'))),
                ('  C flags fired', frow.get('C_flags_fired', '') or '-'),
                ('Sloan accruals', frow.get('sloanAccruals', '')),
                #  THREE-VALUED HERE TOO (Q-66).  This line was a bare truthiness test, which
                #  had both of the failure modes its two neighbours already guard against: a
                #  blank rendered as `no` asserts "assessed, and not in the worst quintile"
                #  about a name excluded from the quantile entirely, and the string 'False' a
                #  CSV round-trip produces is TRUTHY, so it would have printed `FLAG`.  The
                #  column now carries `''` for a name the models do not apply to, so it goes
                #  through the same one reader as the M and C flags above.
                ('  Sloan worst-quintile (within its pool)?',
                 ff.flag_display(frow.get('sloan_worstQuintile_inShortlist'))),
                ('Financial (bank/insurer/REIT)?', 'YES' if frow.get('isFinancial') else 'no'),
            ]
            for i, (label, val) in enumerate(forensic_items, start=1):
                ws.cell(row=frow0 + i, column=fcol).font = bold_font
                ws.cell(row=frow0 + i, column=fcol).value = label
                ws.cell(row=frow0 + i, column=fcol + 1).value = ('' if val is None else str(val))

        #  NOTES UNDER EVERYTHING ELSE, one line each: the vendor figures corrected for this name, the first
        #  one its own filing contradicts, and the price since the filter date.  Below the last used row of these two columns, so nothing written
        #  above (warnings, the list of peers, the forensic block) can share a cell with them.
        _rep = [x for x in ((repairs or {}).get('lines') or {}).get(symb, ()) if x.startswith('Repaired')]
        _notes = [('Vendor figures repaired', ('%d repairs, see the deck. ' % len(_rep) if len(_rep) > 1 else '')
                   + _rep[0])] if _rep else []
        import vendor_repairs as _vr
        _notes += [('Vendor figure to check', x) for x in ((repairs or {}).get('lines') or {}).get(symb, ())
                   if _vr.FILED in x][:1]
        _notes += [('Price since the filter date' if _i == 0 else None, _t) for _i, _t in
                   enumerate(x for x in (price_lines or {}).get(symb, ()) if x)]
        _last = max(c.row for col in ws.iter_cols(min_col=psdf_col, max_col=psdf_col + 1) for c in col
                    if c.value is not None)
        for _r, (_k, _t) in enumerate(_notes, _last + 2):
            ws.cell(row=_r, column=psdf_col).font = bold_font
            ws.cell(row=_r, column=psdf_col).value = _k
            ws.cell(row=_r, column=psdf_col + 1).value = _t[:250]

        resize_columns(ws)

        pbar.update(n=1)

    #  THE CURRENT-RATIO CELL GETS THE SAME TWO LINES THE CSV's COLUMN GETS, and for the
    #  same reason: a cell that reads 'N/A' cannot tell the reader whether this company has
    #  no usable balance sheet on the panel or the computation did not run at all.  The
    #  SECOND line is the one the Graham column learned the hard way (reviewer L-2) -- an
    #  all-empty column is worse than a wrong one, because nobody goes looking for a number
    #  that was never there.
    if _cr_absent:
        gdg.bar_print(
            'Current ratio: %d of %d page(s) publish N/A -- our own panel could not answer '
            '(name absent from it, or no usable totalCurrentAssets/totalCurrentLiabilities '
            'on its newest row): %s. There is NO vendor fallback on this sheet by design; '
            'the only vendor figure here is the ANNUAL one, which is a different basis.'
            % (len(_cr_absent), len(symblist), ', '.join(map(str, _cr_absent[:20]))))
    if not _cr_panel:
        gdg.bar_print(
            'Current ratio: THE PANEL TABLE IS EMPTY -- every page reads N/A. This is a '
            'FAILURE of the computation, not a property of these companies: cdx_df was not '
            'passed to createPresentation, or totalCurrentAssets / totalCurrentLiabilities '
            'is missing from the panel, or postBo._current_ratio_panel_table returned {}. '
            'The AggScore CSV prints the same finding for the same reason -- check it before '
            'reading this workbook.')

    # Still inside the bar's lifetime -- `pbar.close()` is below the workbook save.
    if _pages_skipped:
        gdg.bar_print('PRESENTATION SKIPPED-PAGE SUMMARY: %d of %d page(s) omitted for empty/failed '
                      'API data: %s'
                      % (len(_pages_skipped), len(symblist),
                         ', '.join(map(str, _pages_skipped))))

    wb.save(fname)
    wb.close()
    pbar.close()

    #  THE STAGE'S OWN REPORT.  `expected` is `len(symblist)` -- the list the loop
    #  iterated, NOT the requested `topn`: `generalTopN(...).head(topn)` returns fewer
    #  names whenever the banded general pool is smaller than the ask, so auditing
    #  against `topn` would fire on every legitimately small run.  `written` is derived,
    #  not counted separately, so it cannot disagree with `skipped`.
    return {'kind': 'xlsx', 'path': fname, 'requested': topn,
            'expected': len(symblist), 'written': len(symblist) - len(_pages_skipped),
            'skipped': list(_pages_skipped),
            'http': gdg.http_tally_delta(_http_base)}

# Function to resize columns in an Excel sheet
def resize_columns(ws):
    for column_cells in ws.iter_cols():
        length = max(len(str(cell.value)) for cell in column_cells)
        ws.column_dimensions[column_cells[0].column_letter].width = length

def format_num(x):
    return "{:.4f}".format(x)


#  WHICH PRICE, AND WHICH EARNINGS BASIS -- IN THE HEADER (CEO requirement, 2026-09-03).
#  Every displayed ratio with a price in it has to say which price, so a reader can tell a
#  vendor fiscal-year price from a period-end synthetic one from a live quote WITHOUT going
#  to the source.  These are the XLSX per-name history table's headers.  What survives in
#  that table is FMP's reported ANNUAL series and nothing else -- our own P/E and
#  Graham-to-price live in `AggScoreTop100`, on a basis named in their own `_basis` columns
#  -- so every header here says `FMP annual`, and the two that divide by a price say WHOSE.
#
#  CONSTANTS, NOT LITERALS, because each header string is used twice per column (the frame's
#  `columns=` list and the assignment below it) and a typo in either would silently create a
#  second, empty column beside the real one instead of raising.
XL_EARNYIELD_COL = 'Earnings yield % (FMP annual, vendor price)'
XL_PTB_COL = 'Price-to-book (FMP annual, vendor price)'
XL_DIVYIELD_COL = 'Dividend yield % (FMP annual, vendor price)'
XL_PRICE_COL = 'Price (FMP DCF-endpoint quote, trading currency)'

#  =========================================================================== #
#  THE CURRENT RATIO IS OURS ON THIS SHEET TOO, AND IT IS A CELL, NOT A COLUMN   #
#  (register Q-96, CEO ruling of 2026-09-03 applied)                            #
#  =========================================================================== #
#  WHAT IT WAS.  `Current ratio (FMP annual)` was a column of the history table above,
#  filled from `km.currentRatio` -- FMP's fiscal-year reading -- while `AggScoreTop100`
#  published OURS for the same name, computed from the run's own panel by
#  `_current_ratio_panel_table`.  MEASURED on the shipped 2026-08-31 workbook and CSV,
#  TNK, the #1 name of that run:
#
#      TNK, 2026-08-31        AggScoreTop100        PresentationTop20.xlsx
#      currentRatio           9.9860                7.9788   (row 2025-12-31)
#
#  One fact, two numbers, 25% apart, on the two artifacts the CEO reviews side by side --
#  the identical shape as the P/E (2.4980 vs 5.26) that was deleted on 2026-09-03, one
#  column over, and it was the last vendor survivor of that ruling.
#
#  AND IT IS NOT A ROUNDING QUARREL: `_current_ratio_panel_table` was run over that run's
#  own saved `cdx_dftop100` and compared page by page.  ALL TWENTY pages published a
#  different number from the CSV, and the replacement matches the shipped CSV cell on 20 of
#  20.  ONE NAME CROSSES THE DECK'S SOLVENCY LINE:
#
#      MGY, 2026-08-31        XLSX  1.5361  (comfortably liquid)
#                             CSV   0.9591  (below 1.0 -- `generate_presentation` flags
#                                            `currentRatio < 1.0` as a solvency red flag)
#
#  So on the run the CEO last reviewed, the workbook and the deck gave OPPOSITE verdicts on
#  one name's short-term solvency, and nothing on either artifact said which to believe.
#  `ARX.TO` moved 0.7015 -> 0.8786 (below the line on both bases) and `STNG` 9.3329 ->
#  6.9317; the rest move by less and none of them changes side.
#
#  WHY A SIDE CELL AND NOT A COLUMN, which is the whole reason this is not a one-line
#  swap.  The table is a TEN-ROW ANNUAL HISTORY off `v3/ratios?period=annual`; our figure
#  is ONE point-in-time reading off the run's own newest quarterly panel row.  Writing one
#  number down ten annual rows would be a THIRD basis -- the exact objection that stopped
#  the P/E and the Graham being recomputed into this table -- so the number goes where a
#  point-in-time fact already belongs on this sheet: the side block that carries `Company`,
#  `beta`, `Market Cap` and `Average volume`, none of which is an annual series either.
#
#  NO VENDOR FALLBACK HERE, DELIBERATELY, AND IT DIFFERS FROM THE CSV ON PURPOSE.  The CSV
#  falls back to FMP's QUARTERLY `v3/ratios` reading when the panel cannot answer; the only
#  vendor figure in scope on this page is the ANNUAL one, which is a different basis again.
#  So an unanswerable name reads `'N/A'` -- absence, not a third basis -- and the run says
#  which names those were.
XL_CURRATIO_CELL = ('Current ratio (run panel: totalCurrentAssets/'
                    'totalCurrentLiabilities, newest row)')


def _xl_num(v):
    """`"{:.4f}"` of a number for an XLSX cell, or `'N/A'` for every shape of absence.

    THE `_fmt4` RULE, WITH THIS ARTIFACT'S OWN ABSENCE MARKER.  The CSV writes the string
    `'NaN'`; this sheet already writes `'N/A'` for `beta`, `Company`, the rating and the DCF
    cells, so one marker per artifact rather than two.

    IT REPLACES A BARE `format_num`, WHICH HAD BOTH FAILURE MODES.  `"{:.4f}".format(None)`
    raises TypeError -- and this is a per-page loop whose page guard only checks for EMPTY
    responses, so a present-but-null cell inside a healthy 200 cost the page.  A NaN did not
    raise; it rendered as the literal text `nan`, which is the shape `forensicFlags.cell_text`
    exists to stop one artifact over ("Why there is no M / C score: nan" on five Mining pages
    of the 2026-08-31 deck).

    bool is excluded for the same reason `_fmt4` excludes it: it is an int subclass, and a
    boolean in a ratio column is corrupt data, not a number.
    """
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 'N/A'
    try:
        if v != v:                      # NaN
            return 'N/A'
        return "{:.4f}".format(v)
    except (TypeError, ValueError):
        return 'N/A'

def moatIdentifier(symblist, cdx_df, n=20, freq_map=None):
    """Per-name 0-11 moat criteria count.  DISPLAY-ONLY (merged into postRank AFTER
    getAggScore, so it is never weighted and never summed into AggScore) -- but it reaches
    the CEO as an absolute count, so its windows matter.

    RUN-KILLER FIXED 2026-08-02 (CEO-authorised error-path change).  The per-symbol re-sort
    uses rp.ON_BAD_DATE_RAISE, and the production call site
    (Sbocker: `pb.moatIdentifier(resdic['BoScore_df']['source'], resdic['cdx_df'])`) is
    UNGUARDED and runs over the FULL universe (~7.7k names).  One unparseable date on ANY
    name used to raise out of this function and take down everything after it in Sbocker --
    detectManipulation, writeResWrapper, and with it every deliverable of a 12-hour fetch.
    Same shape as the `_FailedResponse.text` outage, and invisible to every bit-identity
    check, because it fires only on a rare data shape that no saved panel contains.

    THE FIX IS PER-NAME CONTAINMENT, NOT A LOOSER DATE POLICY and NOT a guard at the call
    site.  Each name is scored inside its own try; a failure yields that name's row with
    every criterion and moatScore NaN, and the loop continues.  The distinction is
    deliberate:
      * relaxing ON_BAD_DATE_RAISE would score the name off a NaT-sorted window -- a wrong
        number instead of a missing one, on a figure the CEO reads as an absolute count;
      * a try/except around the Sbocker call would save the run but silently drop the moat
        score for the ENTIRE universe.  This drops ONE name and names it.
    Failures are reported at the end of the loop -- loudly with every name when there are
    any, and as an affirmative "0 per-name failures" line when there are none, so a dead
    guard is distinguishable from a healthy one.
    """
    #moatdf = pd.DataFrame(columns=['source','moatScore'])
    #for symb in symbollist:
    # calculate FCFyield (>5-10%), Gross Margin (GrossProfit/Revenue>30%)
    # Calculate sales/Assets (>0.75)
    # Calculate RoE (>15%) and RoA(>10%) and ROIC (>15%)
    # High earnings even when market earnings are down (beta < 1?)
    # Calculate SG&A/GrossProfit (<15%) [sale, general and administrative expenses]
    # Calculate Depreciation/GrossProfit (<10%)
    # Calculate InterestExpenses/OperatingIncome (<15%)
    # Calculate NetMargin [NetIncome/Revenue] (>20%)
    # Calculate Capex/NetIncome (<25%)
    # Calculate TotalLiabilities/ShareholderEquity (<0.8)
    #moatdf = pd.DataFrame(columns=['source','moatScore','FCFyield','GrossMargin','RevtoASS','RoE','RoA','ROIC','SGAtoGP','DeptoGP',
    #                               'InteresttoOI', 'NetMargin','CapExtoEarnings','TLtoEquity'])
    moatdf = pd.DataFrame(columns=['source','moatScore','FCFyield','GrossMargin','RevtoASS','RoE','RoA','ROIC','SGAtoGP','DeptoGP',
                                   'NetMargin','CapExtoEarnings','TLtoEquity','negativeEquity',
                                   'negativeEquityNote','negativeEquityNewest'])
    nan_dict = {'source': np.nan,  'moatScore': np.nan, 'FCFyield': np.nan, 'GrossMargin': np.nan, 'RevtoASS': np.nan,
                'RoE': np.nan, 'RoA': np.nan, 'ROIC': np.nan, 'SGAtoGP': np.nan, 'DeptoGP': np.nan,
                'NetMargin': np.nan, 'CapExtoEarnings': np.nan, 'TLtoEquity': np.nan,
                'negativeEquity': np.nan, 'negativeEquityNote': '', 'negativeEquityNewest': np.nan}
    # Every criterion below is a head(n) mean over the name's own history, so `n` is
    # scaled per source to its rows-per-year: n=20 is 5 years of quarters but TEN years
    # of halves, which graded semi-annual filers on twice the history (row-based site
    # NOT on the audit's list -- found in the 2026-07-25 sweep). Display-only metric,
    # but it reaches the CEO as an absolute 0-11 count.
    if freq_map is None:
        freq_map = rp.frequency_by_source(cdx_df)
    tempdf_orig = pd.concat([moatdf, pd.DataFrame([nan_dict])], ignore_index=True)
    # The 11 moat criteria that ARE the score -- each column is already expressed as
    # (value - threshold), so "> 0" means "passes".  Counting these EXPLICITLY (rather
    # than every numeric column) is half of the audit M2 fix below.
    moat_criteria = ['FCFyield', 'GrossMargin', 'RevtoASS', 'RoE', 'RoA', 'ROIC',
                     'SGAtoGP', 'DeptoGP', 'NetMargin', 'CapExtoEarnings', 'TLtoEquity']
    _n_quarterly = n            # the caller's window, expressed in QUARTERS
    #  PER-NAME CONTAINMENT (fix, 2026-08-02) -- see the docstring.  One company's bad data
    #  must cost THAT COMPANY's moat row, never the other ~7,700 names and everything
    #  Sbocker runs after this call.
    _failed = []
    for symb in symblist:
        # .copy() -- audit M2 fix (2026-07-19).  `tempdf = tempdf_orig` bound the SAME
        # one-row frame every iteration, so the PREVIOUS ticker's moatScore was still
        # sitting in it when `select_dtypes(include='number') > 0` counted the criteria,
        # and any prior score > 0 was counted as a 12th criterion.  Effect on the shipped
        # 2026-07-17 universe: moatScore too high by exactly +1 on 7,751 of 7,752 names
        # (only the first-processed ticker, whose carried value was still NaN, was right),
        # and the observed minimum was 1 on an 0-11 scale where 0 must be attainable --
        # 496 names shown as "1" are really 0.  The number is display-only (moatScore is
        # merged AFTER Stage-2, so AggScore never saw it), but it reaches the CEO as an
        # absolute count.
        tempdf = tempdf_orig.copy()
        # NEWEST-FIRST BEFORE head(n) (ship-gate BLOCKER, fixed 2026-07-27).
        # Every comparator below is a `.head(n).mean()`, i.e. a RECENCY window -- but
        # cdx_df arrives OLDEST-first (data_quality sorts ascending; verified 7,752 of
        # 7,752 sources), so head(n) was reading the name's OLDEST rows.  Median lag of
        # the window from the newest filing was 1.00 year for a quarterly filer and
        # 7.00 years for a semi-annual one: the 2026-07-25 window scaling (head(20) ->
        # head(10) for rpy=2) AMPLIFIED the pre-existing defect by anchoring a shorter
        # window at the wrong end.  moatScore differed on 50.2% of 400 real names, by up
        # to +-7 points on an 0-11 scale.
        # Goes through the SHARED row-order boundary (reporting_period, "ROW ORDER") with the
        # policy stated in the call, rather than a fresh sort or a bare helper name: there is
        # ONE definition of "newest-first" in the pipeline and one place that decides what an
        # unparseable date means.  It sorts by PARSED date, so it is robust to however the
        # rows happen to arrive.
        #
        # ON_BAD_DATE_RAISE is deliberately KEPT (2026-08-02).  moatScore's comparators are
        # all `head(n)` recency windows, so a date that will not parse means THIS NAME's
        # window cannot be trusted -- the strict policy is right, and relaxing it here would
        # silently score the name off a NaT-sorted window.  What was wrong was the BLAST
        # RADIUS, not the strictness: the raise escaped an unguarded call site and cost every
        # other name.  It is now contained per name (see the `except` at the end of this
        # loop), so the strict verdict costs exactly the company it is about.
        try:
            cdx_temp = rp.to_newest_first(cdx_df[cdx_df['source'] == symb],
                                          rp.ON_BAD_DATE_RAISE)
            _rpy = rp.rows_per_year(freq_map, symb)
            n = rp.scale_window(_n_quarterly, _rpy)
            # ANNUALIZE the FLOW-over-STOCK comparators (specialist ruling, 2026-07-25).
            # Every bar below is an ANNUAL rule of thumb -- FCF yield > 10%, sales/assets >
            # 0.75, RoE > 15%, RoA > 10%, ROIC > 15% -- but the ratios were per-PERIOD, so a
            # quarterly filer was being asked to earn a full YEAR's return in three months.
            # Five of the eleven comparators were therefore near-unpassable by construction.
            # `af` is a TRUE annualisation (x4 quarterly, x2 semi-annual) because these
            # thresholds are ABSOLUTE; it deliberately changes quarterly names too, and
            # moatScores rise materially as a result.
            # NOT annualized (flow/flow or stock/stock -- scale cancels): GrossMargin,
            # SGAtoGP, DeptoGP, NetMargin, CapExtoEarnings, TLtoEquity.
            af = rp.annualize_factor(_rpy)
            tempdf['source'] = symb
            #  ---- THE WINDOW IS POSITIONAL: MASK TO NaN, NEVER FILTER BEFORE head(n) -------
            #  (fetch-depth audit, 2026-08-14.)  Four of the eleven comparators used to DROP
            #  their inadmissible rows and THEN take head(n) -- `series[mask].head(n)`.  A
            #  filtered-then-windowed series has NO CALENDAR BOUND: head(20) over a series
            #  with the loss-making / zero-denominator rows removed reaches back until it has
            #  found 20 SURVIVING rows, however far that is.  So the window's calendar span
            #  was a function of the FETCH DEPTH for exactly the names most likely to have
            #  inadmissible rows -- and at `-nrperiods 80` it could reach back TWENTY YEARS to
            #  fill a window whose own comment calls it "5 years of quarters".
            #  MEASURED: on the 2026-08-13 CUR3K panel, re-deepening 24 -> 80 moved moatScore
            #  by a full point on 5 of 1,884 quarterly names with nothing else changed
            #  (baseline_tools/depth_sensitivity.py) -- and it is display-only but the CEO
            #  reads it as an absolute 0-11 count.
            #
            #  THE ON-PANEL COST OF THE FIX ITSELF, AT TODAY'S DEPTH, WITH THE COUNTING RULE
            #  STATED (2,629 sources; review item M-6 asked for exactly this, because a single
            #  "flip count" merges three different events and two readers got two answers).
            #  moatScore is `sum(criterion > 0)` and `NaN > 0` is False, so what moves the
            #  score is a change in the `> 0` BOOLEAN:
            #        value -> value sign flips ....... 47
            #        NaN   -> pass  (score +1) ......   0
            #        pass  -> NaN   (score -1) ......  24
            #        NaN transitions moving nothing ..  25   (not counted)
            #        --------------------------------------
            #        SCORE-RELEVANT flips ...........  71   of 10,516 evaluations
            #  The VALUES move far more often than the verdicts: CapExtoEarnings moves on
            #  54.2% of sources (loss quarters are common, and the old window reached PAST
            #  them), FCFyield 4.4%, SGAtoGP 4.0%, DeptoGP 3.4%.
            #  WHAT THE CEO ACTUALLY SEES: 68 of 2,629 names (2.59%) change their 0-11 count,
            #  by -1 on 33, +1 on 33, +2 on 1 and -3 on 1.  Max movement 3 points.
            #  THE FIX IS THE PIPELINE'S OWN CONVENTION, not a new one: every other window
            #  here -- `nan_policy.window_verdict`, `calcScore.calcByTier` -- keeps an
            #  inadmissible row IN PLACE as NaN and windows POSITIONALLY, then lets `.mean()`
            #  skip it.  The value becomes "the mean over the computable rows INSIDE the
            #  newest n", which is the honest reading and is fetch-depth invariant.
            #  BEHAVIOUR CHANGE, on this panel too, for any name with an inadmissible row
            #  inside its window -- declared, not silent.  It only ever moves the window
            #  NEWER.
            _pfcf = pd.to_numeric(cdx_temp['pfcfRatio'], errors='coerce')
            fcfyield_filter = _pfcf.where(_pfcf != 0)
            tempdf['FCFyield'] = (1/fcfyield_filter).head(n).mean()*af-0.1
            tempdf['GrossMargin'] = cdx_temp['grossProfitMargin'].head(n).mean()-0.3
            tempdf['RevtoASS'] = (cdx_temp['revenue']/cdx_temp['totalAssets']).head(n).mean()*af-0.75
            #  SOLVENCY GATE (2026-11-29): RoE and TL/Equity are undefined on equity <= 0 --
            #  negative over negative passes the RoE bar and a negative TL/E passes the 0.8
            #  bar.  Strict: one such row in the window FAILS the criterion (NaN > 0 is False).
            #  ONE window helper, shared with the scored charge
            #  (`contribute_negative_equity_points`), so the note and the charge agree.
            _n_neg, _n_meas, _neg_newest, _neg_dates = negative_equity_window(cdx_temp, n)
            _insolvent = _n_neg > 0
            #  Not criteria: what the deck's R4 states, as measured on this window.
            tempdf['negativeEquity'] = _insolvent
            tempdf['negativeEquityNewest'] = _neg_newest
            tempdf['negativeEquityNote'] = (
                'equity <= 0 in %d of %d periods in the moat window (latest: %s)'
                % (_n_neg, _n_meas, pd.Timestamp(_neg_dates.iloc[0]).strftime('%Y-%m-%d'))
                if _insolvent else '')
            tempdf['RoE'] = (np.nan if _insolvent
                             else cdx_temp['returnOnEquity'].head(n).mean()*af-0.15)
            tempdf['RoA'] = cdx_temp['returnOnAssets'].head(n).mean()*af-0.1
            tempdf['ROIC'] = cdx_temp['returnOnCapitalEmployed'].head(n).mean()*af - 0.15
            #  Masked to NaN IN PLACE, not filtered out -- see the FCFyield note above.
            _gp = pd.to_numeric(cdx_temp['grossProfit'], errors='coerce')
            gp_filter = _gp.where(_gp != 0)
            tempdf['SGAtoGP'] = 0.15-(cdx_temp['sellingGeneralAndAdministrativeExpenses']/gp_filter).head(n).mean()
            tempdf['DeptoGP'] = 0.1 - (cdx_temp['depreciationAndAmortization']/gp_filter).head(n).mean()
            #tempdf['InteresttoOI'] = 0.15 - (cdx_df['interestExpense']/cdx_df['operatingIncome']).head(n).mean()
            tempdf['NetMargin'] = cdx_temp['netProfitMargin'].head(n).mean() - 0.2
            # CapEx/Earnings: |capex| / |NI| < 0.20, GATED ON NI > 0 (domain review S8, fixed
            # 2026-07-26).  It was `0.2 - mean(capexPerShare/netIncomePerShare)`, which
            # free-passed 100.0% of loss-makers vs 44.5% of profitable names.
            # NOTE the audit's stated MECHANISM was wrong and would have produced the wrong fix:
            # it blamed "FMP capexPerShare negative", but on this panel capexPerShare is POSITIVE
            # on 86.5% of 176,604 rows and negative on 0.0000% (median +0.084).  The real cause is
            # the DENOMINATOR -- for NI < 0 the ratio is negative on 83.4% of rows, so
            # `0.2 - negative > 0` is an automatic tick.
            # "Capex is a small share of earnings" is UNDEFINED when there are no earnings, so a
            # loss-making period is NOT-COMPUTABLE (NaN), not a pass: NaN > 0 is False, so it
            # neither ticks the box nor counts against the other ten comparators.
            #  `_prof` is applied with `.where`, NOT as a row filter -- see the FCFyield note
            #  above.  The gate itself (NI > 0 is required for the ratio to mean anything) is
            #  UNCHANGED; only the window stops sliding backwards to replace the gated rows.
            _ni_ps = pd.to_numeric(cdx_temp['netIncomePerShare'], errors='coerce')
            _cx_ps = pd.to_numeric(cdx_temp['capexPerShare'], errors='coerce')
            _prof = _ni_ps > 0
            tempdf['CapExtoEarnings'] = (0.2 - (_cx_ps.abs() / _ni_ps.abs())
                                         .where(_prof).head(n).mean())
            tempdf['TLtoEquity'] = (np.nan if _insolvent else 0.8 - (
                cdx_temp['totalLiabilities']/cdx_temp['totalStockholdersEquity']).head(n).mean())
            # Count ONLY the 11 criteria -- never moatScore itself, and never any column that
            # happens to be numeric.  NaN > 0 is False, so a non-computable criterion does not
            # pass (an unchanged property of the old code).
            mask = tempdf[moat_criteria].apply(pd.to_numeric, errors='coerce') > 0
            tempdf['moatScore'] = mask.sum(axis=1)
        except Exception as _e:
            # PER-NAME CONTAINMENT (fix, 2026-08-02).  This loop runs over the FULL universe
            # (~7.7k names) from an UNGUARDED Sbocker call site, so an exception here used to
            # propagate out and take down detectManipulation, writeResWrapper and every
            # deliverable of a 12-hour fetch -- one company's malformed date destroying the
            # expensive work done for every other company.  That is the same failure shape as
            # `_FailedResponse.text` aborting Stage-2 for all six pools.
            #
            # CONTAINED PER NAME, NOT AT THE CALL SITE, and the difference matters: a guard
            # around the call in Sbocker would also save the run, but it would silently lose
            # the moat score for the WHOLE UNIVERSE.  This loses ONE name and says which.
            #
            # The row is rebuilt from the pristine NaN template so a PARTIALLY-written tempdf
            # can never be emitted as if it were scored: every criterion is NaN, and because
            # `NaN > 0` is False the name would score 0 anyway -- so moatScore is left NaN
            # rather than 0, which is the honest 'not computable' and is what the downstream
            # `merge(..., how='left')` already produces for an absent name.
            tempdf = tempdf_orig.copy()
            tempdf['source'] = symb
            _failed.append((symb, '%s: %s' % (type(_e).__name__, _e)))

        moatdf = pd.concat([moatdf, tempdf]).reset_index(drop=True)

    # ZERO IS REPORTED AS A RESULT, NOT AS SILENCE -- the same standard as the
    # reporting-frequency watchdog (reporting_period.log_conflicts), and for the same reason:
    # a guard that is silent when healthy cannot be told apart from a guard that is dead, and
    # a SILENTLY skipped name is exactly how a defect hides.  One line on the happy path, a
    # banner naming every casualty otherwise.
    if _failed:
        print('!' * 78, flush=True)
        print('!!! moatIdentifier: %d of %d name(s) could NOT be scored and carry moatScore =\n'
              '!!! NaN. The run CONTINUES -- these are per-name failures, contained so one\n'
              '!!! company\'s data cannot cost the other %d. Most likely cause: a date that will\n'
              '!!! not parse (the recency window is unusable, so the name is not scored).'
              % (len(_failed), len(moatdf), max(0, len(moatdf) - len(_failed))), flush=True)
        for _s, _why in _failed[:40]:
            print('!!!   %-16s %s' % (_s, _why), flush=True)
        if len(_failed) > 40:
            print('!!!   ... (+%d more)' % (len(_failed) - 40), flush=True)
        print('!' * 78, flush=True)
    else:
        print('moatIdentifier: %d name(s) scored, 0 per-name failures.' % len(moatdf),
              flush=True)

    moatdf.sort_values(by='moatScore', ascending=False, inplace=True)

    return moatdf


#CLEAN THIS UP
def findHighestOfEachSector(resdic):
    #sectorlist = resdic['sectorlist']
    #sectorlist =  ['all', 'Unspecified', 'Basic Materials', 'Healthcare', 'Financial Services',
    #              'Energy', 'Consumer Cyclical', 'Consumer Defensive', 'Industrials',
    #              'Communication Services', 'Technology', 'Real Estate', 'Utilities','Biotechnology']
    #sectorlist.remove('all')
    #sectorlist.remove('Unspecified')
    sectordic = pd.read_pickle('sectorsdic_fmp.pickle')
    sectorlist = list(sectordic.keys())
    baseurl = resdic['baseurl']
    api_key = resdic['api_key']
    sectorsfound = []
    sectorsnotfound = sectorlist
    bsdf = resdic['BoScore_df'].reset_index(drop=True)
    bsdf['score'] = bsdf['score'].astype(float)
    bshs = pd.DataFrame(columns=['source', 'score', 'sector'])
    symblist = bsdf['source']

    for sector in sectorlist:
        sslist = sectordic[sector]
        if len(bsdf.loc[bsdf['source'].isin(sslist), 'score']) > 0:
            highest_rowid = bsdf.loc[bsdf['source'].isin(sslist), 'score'].idxmax()
            newrow = {'source': bsdf.loc[highest_rowid]['source'], 'score': bsdf.loc[highest_rowid]['score'], 'sector': sector}
            tempdf = pd.DataFrame([newrow])
            bshs = pd.concat([bshs, tempdf], ignore_index=True)
    bshs = bshs.reset_index(drop=True)

    #bshs['sector'] = sectorlist

    # Removed second loop that was searching for sectors not in sectordic
    # The first loop (lines 388-394) already finds the highest-scoring stock for each sector
    # that exists in the current dataset. The second loop was inefficiently searching through
    # all symbols for sectors that don't exist due to sector mapping/consolidation.

    resdic = {**resdic, **{'BoScore_highsectors': bshs}}

    return resdic

#see sector performance
#https://financialmodelingprep.com/api/v3/stock/sector-performance?apikey=YOUR_API_KEY
#https://financialmodelingprep.com/api/v3/historical-sectors-performance?limit=50&apikey={api_key}

## Inspect Owner's Earnings

## Get historical dividends via
#https://financialmodelingprep.com/api/v3/historical-price-full/stock_dividend/AAPL?apikey=YOUR_API_KEY

## see analyst estimates: https://financialmodelingprep.com/api/v3/analyst-estimates/AAPL?limit=30&apikey=YOUR_API_KEY
