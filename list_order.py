"""THE ORDER OF THE PUBLISHED GENERAL LIST (Stefán, 2026-12-22).

ONE SETTING, `GENERAL_ORDER`, with three values:

  OLD_FILTER3  AggScore, highest first.  Every output is what it was before this module.
  FILTER1      the STAGE-1 score, highest first; ties by AggScore, then ticker.
  NEW_FILTER3  the new filter-3 score (`new_filter3`), highest first; ties by the stage-1 score,
               then ticker.  THE DEFAULT.

Under the last two, AggScore, its metrics, the soft penalties and the single-metric share cap are
computed and saved exactly as before, but they are INFORMATION: none of them moves a general-list
name, with one exception: in FILTER1 order AggScore breaks a tie on the stage-1 score.  What still REMOVES names is unchanged:
the issuer de-duplication, the imputation ladder's exclusion and the confirmed parent/subsidiary
pairs, all of which run on the published order.

IF THE NEW SCORE CANNOT BE COMPUTED the list ships in FILTER1 order, loudly.  The log, the saved
result, the run record, the deck (its list-order card and every general page), the XLSX pages and
the AggScore, band, raw-metrics and forensic CSVs say so with the reason.  THE PICK LOG DOES NOT: a
new column would quarantine it, so a warning is printed when it is written.  IF A STAGE-1 SCORE IS MISSING there
is no order to fall back to and the run STOPS (`ListOrderError`).

THE CATEGORY LISTS ARE NOT TOUCHED: `category_order` has their rules and their own switch.

A FRAME SAYS WHICH ORDER IT IS IN, by its columns (`order_of`).  Consumers ask the frame, never the
setting, so a saved run is described by what that run did and not by what the code says today.
(`postRank['BoScore']` is NOT the stage-1 score: its weight is 0, so that column is all zeros.)
"""

import numpy as np
import pandas as pd

import new_filter3 as nf3

OLD_FILTER3 = 'old_filter3'
FILTER1 = 'filter1'
NEW_FILTER3 = 'new_filter3'
SETTINGS = (OLD_FILTER3, FILTER1, NEW_FILTER3)

GENERAL_ORDER = NEW_FILTER3

GENERAL_POOL = 'general'
STAGE1_COLUMN = 'stage1Score'
#  Present only on a list that fell back; every row carries the reason.
FALLBACK_COLUMN = 'nf3_fallback_reason'
#  Every column this module can add to a ranked frame.  None of them is a Stage-2 metric.
ADDED_COLUMNS = [STAGE1_COLUMN] + nf3.COLUMNS + [FALLBACK_COLUMN]

#  Scores are compared at 9 decimals.  A stage-1 score is a sum of tier weights times k/8, so two
#  equal scores can differ by ~2e-15 depending on the order of the additions (seen on the
#  2026-12-15 panel).  Compared exactly, that noise would decide the order instead of the tie rule.
SCORE_DECIMALS = 9

ORDER_BASIS = ('stage-1 score sets the order (ties: AggScore, then ticker); '
               'AggScore is otherwise information only')
NEW_ORDER_BASIS = ('new filter 3 score sets the order: average of three places, on the stage-1 '
                   'score, on worst-year yield with cash paid to owners, and on moat, free '
                   'cash flow, low debt and earnings (ties: stage-1 score, then ticker); '
                   'AggScore is information only')


class ListOrderError(RuntimeError):
    """The list's order cannot be established.  Never caught into a fallback order."""


def setting(value=None):
    """`value`, or the module's setting when None.  RAISES on an unknown name: a typo must not
    quietly become some other order."""
    v = GENERAL_ORDER if value is None else value
    if v not in SETTINGS:
        raise ListOrderError('unknown list order %r; use one of %s' % (v, ', '.join(SETTINGS)))
    return v


def order_for(pool_label):
    """The setting that applies to this pool.  No label means general, as in the rest of
    `postBoRank`; every other pool is a category list, which `category_order` orders (AggScore when that is off)."""
    return setting() if (pool_label or GENERAL_POOL) == GENERAL_POOL else OLD_FILTER3


def order_of(frame):
    """Which order THIS ranked frame was published in.  Read off the frame itself."""
    cols = getattr(frame, 'columns', ())
    if nf3.SCORE in cols:
        return NEW_FILTER3
    return FILTER1 if STAGE1_COLUMN in cols else OLD_FILTER3


def agg_is_information(frame):
    """True when something other than AggScore set this frame's order."""
    return order_of(frame) != OLD_FILTER3


def fallback_reason(frame):
    """Why this list is in stage-1 order although the new filter 3 was asked for; '' if it is not."""
    if FALLBACK_COLUMN not in getattr(frame, 'columns', ()) or len(frame) == 0:
        return ''
    return str(frame[FALLBACK_COLUMN].iloc[0])


def data_warning(frame):
    """The new filter 3's sentence about unusually blank input columns; '' if there is none."""
    if nf3.DATA_WARNING not in getattr(frame, 'columns', ()) or len(frame) == 0:
        return ''
    return str(frame[nf3.DATA_WARNING].iloc[0] or '')


def basis_text(frame):
    """One sentence for a CSV: what sets the order of these rows."""
    order = order_of(frame)
    if order == NEW_FILTER3:
        warn = data_warning(frame)
        return NEW_ORDER_BASIS + ('; WARNING, unusually many blanks: %s' % warn if warn else '')
    if order == OLD_FILTER3:
        return ''
    why = fallback_reason(frame)
    return ORDER_BASIS + ('; FALLBACK, the new filter 3 score could not be computed: %s' % why
                          if why else '')


def score_columns(frame):
    """The columns a CSV should carry beside AggScore to show this frame's order, in order."""
    cols = getattr(frame, 'columns', ())
    return [c for c in [nf3.SCORE] + nf3.PARTS + [STAGE1_COLUMN] + nf3.RAW if c in cols]


def stage1_scores(top_df):
    """{source: stage-1 score} from the stage-1 pool (`source`, `score`).  RAISES
    `ListOrderError` when a score is missing or not a finite number, or a source repeats."""
    cols = getattr(top_df, 'columns', ())
    if 'source' not in cols or 'score' not in cols:
        raise ListOrderError('the stage-1 pool has no source/score column, so the general list '
                             'cannot be put in stage-1 order')
    if top_df['source'].duplicated().any():
        raise ListOrderError('the stage-1 pool lists a name twice: %s' % ', '.join(
            sorted(set(top_df.loc[top_df['source'].duplicated(), 'source'].astype(str)))))
    score = pd.to_numeric(top_df['score'], errors='coerce').astype('float64')
    bad = ~np.isfinite(score.to_numpy())
    if bad.any():
        raise ListOrderError('no usable stage-1 score for %d name(s): %s' % (
            int(bad.sum()), ', '.join(top_df.loc[bad, 'source'].astype(str))))
    return dict(zip(top_df['source'], score))


def _with_stage1(ranked_df, scores):
    missing = [s for s in ranked_df['source'] if s not in scores]
    if missing:
        raise ListOrderError('no stage-1 score for %d ranked name(s): %s'
                             % (len(missing), ', '.join(map(str, missing))))
    out = ranked_df.reset_index(drop=True)            # a new frame; a repeated index is safe
    out[STAGE1_COLUMN] = [float(scores[s]) for s in out['source']]
    return out


def _sorted(out, keys):
    key = pd.DataFrame({'k%d' % i: pd.to_numeric(out[c], errors='coerce').round(d)
                        if d is not None else pd.to_numeric(out[c], errors='coerce')
                        for i, (c, d) in enumerate(keys)})
    key['source'] = out['source'].astype(str)
    order = key.sort_values(list(key.columns), ascending=[False] * len(keys) + [True],
                            kind='mergesort').index
    return out.loc[order].reset_index(drop=True)


def order_by_stage1(ranked_df, scores):
    """A COPY of `ranked_df` (one row per source, needs `AggScore`) in FILTER1 order, carrying
    `STAGE1_COLUMN`.  RAISES `ListOrderError` when any row has no stage-1 score."""
    return _sorted(_with_stage1(ranked_df, scores), [(STAGE1_COLUMN, SCORE_DECIMALS),
                                                     ('AggScore', None)])


def order_by_new_filter3(ranked_df, scores, reference):
    """A COPY of `ranked_df` in NEW_FILTER3 order, carrying the score, its three parts, the raw
    figures and `STAGE1_COLUMN`.  The percentiles are taken over the rows of `ranked_df`."""
    out = _with_stage1(ranked_df, scores)
    parts = nf3.score(reference, {s: scores[s] for s in out['source']})
    for c in nf3.COLUMNS:
        out[c] = out['source'].map(parts[c])
    return _sorted(out, [(nf3.SCORE, SCORE_DECIMALS), (STAGE1_COLUMN, SCORE_DECIMALS)])


def build_reference(stage1_df, listed, cdx_df):
    """`new_filter3.reference`, or None and the reason: (reference, failure).  The reason travels
    to `publish`, which falls back to stage-1 order and says so."""
    try:
        return nf3.reference(stage1_df, listed, cdx_df), ''
    except Exception as e:
        return None, '%s: %s' % (type(e).__name__, e)


def publish(ranked_df, scores, order, reference=None, failure=''):
    """`ranked_df` in the asked `order` (FILTER1 or NEW_FILTER3).  A new filter-3 score that cannot
    be computed gives FILTER1 order with the reason in `FALLBACK_COLUMN` and a banner in the log."""
    if order == FILTER1:
        return order_by_stage1(ranked_df, scores)
    _with_stage1(ranked_df, scores)                   # no stage-1 score: raise, never fall back
    if reference is None:
        failure = failure or 'the statement panel of the reference set was not supplied'
    else:
        try:
            out = order_by_new_filter3(ranked_df, scores, reference)
            if data_warning(out):
                print('!!! LIST ORDER WARNING: unusually many blanks in the figures behind the new '
                      'filter 3 score: %s. A blank counts as 0 or as the middle rank. !!!'
                      % data_warning(out), flush=True)
            return out
        except Exception as e:
            failure = '%s: %s' % (type(e).__name__, e)
    print('!' * 78 + '\nLIST ORDER: THE NEW FILTER 3 SCORE COULD NOT BE COMPUTED (%s).\n'
          'The general list ships in STAGE-1 order instead. The deck, the XLSX and the CSVs of '
          'the general list say so; the pick log has no column for it.\n'
          % failure + '!' * 78, flush=True)
    out = order_by_stage1(ranked_df, scores)
    out[FALLBACK_COLUMN] = failure
    return out


def summary(ranked_df, penalty_column='adhocPenalty'):
    """What the order rests on, as plain data for the saved result and the run record."""
    pen = (pd.to_numeric(ranked_df[penalty_column], errors='coerce').fillna(0.0)
           if penalty_column in ranked_df.columns else pd.Series(dtype='float64'))
    order = order_of(ranked_df)
    out = {'rule': ORDER_BASIS, 'pool': GENERAL_POOL, 'n_names': int(len(ranked_df)),
           'n_with_soft_penalty': int((pen < 0).sum()),
           'soft_penalty_total_aggscore': float(pen.sum()),
           'soft_penalties_move_the_order': 'only between names tied on the stage-1 score'}
    if order == NEW_FILTER3:
        out['rule'] = basis_text(ranked_df)
        out['soft_penalties_move_the_order'] = False
        out['names_with_a_missing_measure'] = {
            str(s): str(m) for s, m in zip(ranked_df['source'], ranked_df[nf3.MISSING]) if m}
    elif fallback_reason(ranked_df):
        out['rule'] = basis_text(ranked_df)
        out['new_filter3_failed'] = fallback_reason(ranked_df)
    return out


def log_line(info):
    line = ('LIST ORDER [%s]: %s. The soft penalties (%d of %d name(s), %.4f AggScore in total) '
            'and the single-metric share cap lower AggScore only, so they %s. '
            'Names removed for too much missing data are still removed.'
            % (info['pool'], info['rule'], info['n_with_soft_penalty'], info['n_names'],
               info['soft_penalty_total_aggscore'],
               'can move a name only within a tie on the stage-1 score'
               if info['soft_penalties_move_the_order'] else 'do NOT move this list'))
    miss = info.get('names_with_a_missing_measure')
    if miss:
        line += (' %d name(s) had a measure missing and took the middle rank for it: %s.'
                 % (len(miss), '; '.join('%s (%s)' % kv for kv in miss.items())))
    return line
