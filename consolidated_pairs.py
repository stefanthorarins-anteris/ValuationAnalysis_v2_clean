"""consolidated_pairs.py -- one business, two tickers: a parent and its consolidated subsidiary.

THE PROBLEM.  The issuer dedup (carveOut.dedup_ranked, getData_gen.isin_same_issuer_groups)
collapses lines of ONE ISSUER -- share classes, cross-listings, same ISIN, same normalised
name.  It cannot see a parent and a separately-listed subsidiary it controls and
consolidates: two issuers, two ISINs, two names, but ONE economic bet, because the
subsidiary's revenue and profit are already inside the parent's consolidated statements.
Live case in the 2026-12-15 run: DoubleUGames (192080.KS, #3) owns ~2/3 of DoubleDown
Interactive (DDI, #16) and consolidates it.

WHAT THIS MODULE DOES, in two halves that are deliberately NOT the same thing:

  1. DETECT (candidates, never acted on).  Two independent signals over every pair inside a
     pool's ranked top-N:
       a. REVENUE OVERLAP from the statements panel -- a consolidated subsidiary's revenue is
          a large, steady share of the parent's, never exceeds it, and the two move together
          year on year -- and the parent carries non-controlling interest big enough to hold
          the subsidiary's public float (a necessary condition; see NCI_MIN_FRAC).
       b. DESCRIPTION MENTION -- one company's FMP profile description names the other,
          with subsidiary / parent / controlled / majority-owned language nearby.  Needs
          `descriptiondic_fmp_*.pickle` (captured by findAllSectors from the next profile
          rebuild on); when it is absent the signal reads 'unavailable', never 'no mention'.
     Output: `ConsolidatedPairCandidates_<date>.csv`, one row per flagged pair with the
     evidence for both signals.

  2. HONOUR (confirmed pairs only).  `ConsolidatedPairsConfirmed.csv` is a HUMAN-CONFIRMED,
     pinned list.  For each confirmed group, only the highest-ranked member still present in
     a pool's ranking survives into the deliverable lists.  A candidate is never removed
     until a person has put it in that file.

The removal shortens the list; nothing is promoted from rank 101 (same as the imputation
ladder beside it in postBoRank, and for the same reason: there is no scored name to promote).
"""
import glob
import itertools
import math
import os
import re
import sys

import numpy as np
import pandas as pd

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIRMED_FILE = 'ConsolidatedPairsConfirmed.csv'
CANDIDATE_KIND = 'ConsolidatedPairCandidates'
DESCRIPTION_PICKLE_GLOB = 'descriptiondic_fmp_*.pickle'

# --------------------------------------------------------------------------- #
#  REVENUE RULE -- thresholds                                                  #
# --------------------------------------------------------------------------- #
#  Calibrated against the pairwise distribution of the 2026-12-15 CUR6K panel, NOT against
#  the one known positive: see `revenue_rule_reason` and the offline run notes.  Each
#  threshold encodes a property consolidation IMPLIES:
#    * MIN_OVERLAP -- 8 aligned quarters (two years) is the least on which "steady" means
#      anything, and gives >= 4 year-on-year points for the correlation.
#    * SHARE_MIN / SHARE_LE1_FRAC -- the subsidiary's revenue is a MATERIAL part of the
#      parent's (below 10% the pair barely moves the parent and the co-movement test has no
#      power) and is never larger than it (90% of quarters at <= 1.05x, allowing for
#      intercompany eliminations and timing).
#    * SHARE_CV_MAX -- the share is STEADY.  Peers in one industry co-move, but their
#      relative size drifts with fleets, contracts and market share; a consolidated slice's
#      share of its parent moves only with the parent's OTHER business.
#    * YOY_CORR_MIN -- year-on-year growth, never quarter-on-quarter: QoQ correlation is
#      dominated by shared seasonality (on 12-15 BOSS.DE/PET.TO scored 0.91 QoQ).
MIN_OVERLAP = 8
MIN_YOY_POINTS = 4
SHARE_MIN = 0.10
SHARE_LE1_FRAC = 0.90
SHARE_LE1_TOL = 1.05
SHARE_CV_MAX = 0.15
YOY_CORR_MIN = 0.70

#  NCI -- a NECESSARY condition, not a fitted one.  A LISTED subsidiary has public float, and
#  a parent that consolidates it must carry that float as non-controlling interest: roughly
#  (1 - ownership) x the subsidiary's equity.  So the parent's NCI must be at least
#  NCI_MIN_FRAC of the subsidiary's equity (i.e. implied ownership <= 90%).  The parent's NCI
#  also holds its OTHER subsidiaries' minorities, and purchase accounting re-measures NCI, so
#  there is deliberately NO upper bound.  When either figure is missing or the subsidiary's
#  equity is not positive, the test ABSTAINS ('unknown') and does not veto.
NCI_MIN_FRAC = 0.10

#  EVIDENCE STRENGTH (a sort key for the human, not a gate).  Consolidation means
#  d(parent) = d(subsidiary) + d(other business), so the level-change slope is ~1 plus however
#  much the parent's other business co-moves; two unrelated companies co-moving in PERCENT
#  give ~1/share instead (5x at a 0.2 share).  A revenue-flagged pair whose slope sits in this
#  range, or any pair whose description states the relationship, is 'strong'; the rest are
#  'weak'.  The slope has no power at large shares (1/share is itself < 2 above 0.5), which is
#  why it ranks the list rather than cutting it.
SLOPE_STRONG_RANGE = (0.5, 2.0)

#  When the dated FX history stops (it is a periodic pull), quarters after its end may use
#  the run's spot rate, but only if the quarter ended within this many days of the spot quote.
SPOT_FX_MAX_DAYS = 120


# --------------------------------------------------------------------------- #
#  FX                                                                          #
# --------------------------------------------------------------------------- #
class DatedFx(object):
    """USD-per-unit for (currency, date): the dated history first, the run's spot rate for
    quarters ending shortly before the spot quote, otherwise None (the quarter is dropped,
    never converted at a rate from another year)."""

    def __init__(self, pit_table=None, spot=None, spot_date=None,
                 spot_max_days=SPOT_FX_MAX_DAYS):
        self.pit = pit_table
        self.spot = dict(spot or {})
        self.spot_date = pd.Timestamp(spot_date) if spot_date is not None else None
        self.spot_max_days = spot_max_days

    def rate(self, currency, when):
        if not isinstance(currency, str) or not currency.strip():
            return None
        cur = currency.strip()
        scale = 1.0
        try:
            import fx_rates as _fx
            if cur in _fx.MINOR_UNITS:
                cur, div = _fx.MINOR_UNITS[cur]
                scale = 1.0 / div
        except Exception:
            pass
        if cur == 'USD':
            return scale
        ts = pd.Timestamp(when)
        if self.pit is not None:
            r = self.pit.rate_for(cur, ts)
            if r is not None:
                return float(r) * scale
        if self.spot_date is not None and cur in self.spot:
            age = (self.spot_date - ts).days
            if 0 <= age <= self.spot_max_days:
                return float(self.spot[cur]) * scale
        return None


def load_spot_csv(path):
    """{currency: rate} from an `FxRates_<date>.csv`, usable rows only, plus its date."""
    df = pd.read_csv(path)
    if 'usable' in df.columns:
        df = df[df['usable'].astype(str).str.lower() == 'true']
    m = re.search(r'(\d{4}-\d{2}-\d{2})', os.path.basename(path))
    return dict(zip(df['currency'], df['rate'].astype(float))), (m.group(1) if m else None)


def default_fx(search_dirs=None):
    """The run's FX: newest FxRatesHistorical_* (dated) + newest FxRates_<date>.csv (spot).
    Either may be missing; a pair whose currencies cannot be resolved is simply not scored on
    revenue, and the report says so."""
    import fx_rates as _fx
    dirs = search_dirs or [_MODULE_DIR, os.path.join(_MODULE_DIR, 'output'), '.', 'output']
    pit = None
    hist = sorted({p for d in dirs for p in glob.glob(os.path.join(d, 'FxRatesHistorical_*.csv'))},
                  key=os.path.basename)
    if hist:
        pit = _fx.load_pit_rates(path=hist[-1])
    spots = sorted({p for d in dirs for p in glob.glob(os.path.join(d, 'FxRates_*.csv'))},
                   key=os.path.basename)
    spot, sdate = ({}, None)
    if spots:
        try:
            spot, sdate = load_spot_csv(spots[-1])
        except Exception:
            spot, sdate = {}, None
    return DatedFx(pit, spot, sdate)


# --------------------------------------------------------------------------- #
#  REVENUE SIGNAL                                                              #
# --------------------------------------------------------------------------- #
def _quarter_series(cdx, source):
    """Per-quarter (revenue, currency, period-end) for one source, positive revenue only.
    Keyed by calendar quarter of `date` (the panel's normalised period date)."""
    g = cdx[cdx['source'] == source]
    if g.empty or 'revenue' not in g.columns:
        return pd.DataFrame(columns=['revenue', 'cur', 'end'])
    rev = pd.to_numeric(g['revenue'], errors='coerce')
    d = pd.to_datetime(g['date'], errors='coerce')
    end = (pd.to_datetime(g['periodEndDate'], errors='coerce')
           if 'periodEndDate' in g.columns else pd.Series(pd.NaT, index=g.index))
    end = end.fillna(d + pd.offsets.QuarterEnd(0))
    cur = g['reportedCurrency'] if 'reportedCurrency' in g.columns else pd.Series(None, index=g.index)
    df = pd.DataFrame({'revenue': rev, 'cur': cur, 'end': end, 'q': d.dt.to_period('Q')})
    df = df[(df['revenue'] > 0) & df['q'].notna()]
    return df.groupby('q').last()


def _nci_and_equity(cdx, source):
    """Latest (minorityInterest, totalStockholdersEquity, currency, period-end) or Nones."""
    g = cdx[cdx['source'] == source]
    if g.empty:
        return None, None, None, None
    g = g.assign(_d=pd.to_datetime(g['date'], errors='coerce')).sort_values('_d')
    for _, row in g.iloc[::-1].iterrows():
        nci = row.get('minorityInterest')
        eq = row.get('totalStockholdersEquity')
        if pd.notna(eq):
            end = row.get('periodEndDate')
            end = pd.Timestamp(end) if pd.notna(end) else row['_d']
            return (float(nci) if pd.notna(nci) else None, float(eq),
                    row.get('reportedCurrency'), end)
    return None, None, None, None


def revenue_overlap(cdx, a, b, fx, _cache=None):
    """Pair statistics for the revenue-overlap signal.  Returns a dict; 'revenue_flag' is the
    verdict of the rule and 'revenue_reason' says which condition decided it.

    `big`/`small` are by median revenue in the overlap -- the PRESUMED parent and subsidiary.
    Same-currency pairs are compared in their own currency (converting both adds a shared FX
    factor to both growth series); cross-currency pairs are converted at DATED rates and a
    quarter with no dated rate is dropped."""
    cache = _cache if _cache is not None else {}
    sa = cache.get(a)
    if sa is None:
        sa = cache[a] = _quarter_series(cdx, a)
    sb = cache.get(b)
    if sb is None:
        sb = cache[b] = _quarter_series(cdx, b)
    out = {'n_overlap': 0, 'fx_basis': '', 'revenue_flag': False}
    j = sa.join(sb, how='inner', lsuffix='_a', rsuffix='_b')
    if j.empty:
        out['revenue_reason'] = 'no overlapping quarters'
        return out
    curs = set(j['cur_a'].dropna()) | set(j['cur_b'].dropna())
    if len(curs) == 1 and (j['cur_a'] == j['cur_b']).all():
        va, vb = j['revenue_a'], j['revenue_b']
        out['fx_basis'] = 'same currency (%s)' % next(iter(curs))
    else:
        ra = [fx.rate(c, e) if fx is not None else None for c, e in zip(j['cur_a'], j['end_a'])]
        rb = [fx.rate(c, e) if fx is not None else None for c, e in zip(j['cur_b'], j['end_b'])]
        ra = pd.Series([np.nan if r is None else r for r in ra], index=j.index)
        rb = pd.Series([np.nan if r is None else r for r in rb], index=j.index)
        va, vb = j['revenue_a'] * ra, j['revenue_b'] * rb
        # Express both in the PRESUMED PARENT's own currency, which is the frame in which a
        # parent consolidates.  Comparing in USD would put the same USD-index move into BOTH
        # growth series and manufacture co-movement between any two non-USD reporters.
        # (The share ratio is identical in either frame; only the growth series differ.)
        a_is_parent = not (va.notna().any() and vb.notna().any()) or \
            va.dropna().median() >= vb.dropna().median()
        rp = ra if a_is_parent else rb
        va, vb = va / rp, vb / rp
        parent_cur = (j['cur_a'] if a_is_parent else j['cur_b']).dropna()
        out['fx_basis'] = 'dated FX into %s (%s)' % (
            parent_cur.iloc[-1] if len(parent_cur) else '?',
            '/'.join(sorted(str(c) for c in curs)))
    v = pd.DataFrame({'a': va, 'b': vb}).dropna()
    out['n_overlap'] = int(len(v))
    if len(v) < MIN_OVERLAP:
        out['revenue_reason'] = 'only %d aligned quarter(s) (< %d)' % (len(v), MIN_OVERLAP)
        return out
    if v['a'].median() >= v['b'].median():
        big, small, vbig, vsmall = a, b, v['a'], v['b']
    else:
        big, small, vbig, vsmall = b, a, v['b'], v['a']
    share = vsmall / vbig
    out.update({'presumed_parent': big, 'presumed_subsidiary': small,
                'share_median': float(share.median()),
                'share_cv': float(share.std(ddof=1) / share.mean()) if share.mean() > 0 else np.nan,
                'share_le1_frac': float((share <= SHARE_LE1_TOL).mean())})
    # Year-on-year on the PERIOD index (q vs q-4), never positional -- a missing quarter must
    # not silently turn a 4-row step into a 5-quarter one.
    lb, ls = np.log(vbig), np.log(vsmall)
    idx = set(v.index)
    pts = [(lb[q] - lb[q - 4], ls[q] - ls[q - 4], vbig[q] - vbig[q - 4], vsmall[q] - vsmall[q - 4])
           for q in v.index if (q - 4) in idx]
    out['n_yoy'] = len(pts)
    if len(pts) >= MIN_YOY_POINTS:
        gb, gs, db, ds = (np.array(x) for x in zip(*pts))
        out['corr_yoy'] = (float(np.corrcoef(gb, gs)[0, 1])
                           if gb.std() > 0 and gs.std() > 0 else np.nan)
        # Level-change slope: d(parent) on d(subsidiary), same currency.  Consolidation implies
        # ~1 (each unit of subsidiary revenue is a unit of parent revenue) when the parent's
        # other business is steady; an unrelated pair of share s co-moving in percent implies
        # ~1/s.  Reported as evidence, not used in the verdict.
        out['delta_slope'] = (float(np.polyfit(ds, db, 1)[0]) if ds.std() > 0 else np.nan)
    else:
        out['corr_yoy'] = np.nan
        out['delta_slope'] = np.nan
    # NCI (parent minorities vs subsidiary equity, at each one's latest period, same frame).
    nci, _, cur_p, end_p = _nci_and_equity(cdx, big)
    _, eq_s, cur_s, end_s = _nci_and_equity(cdx, small)
    own = np.nan
    if nci is not None and eq_s is not None and eq_s > 0:
        if cur_p == cur_s:
            rp = rs = 1.0
        else:
            rp = fx.rate(cur_p, end_p) if fx is not None else None
            rs = fx.rate(cur_s, end_s) if fx is not None else None
        if rp is not None and rs is not None:
            own = 1.0 - (nci * rp) / (eq_s * rs)
    out['nci_implied_ownership'] = float(own) if pd.notna(own) else np.nan
    if pd.isna(out['nci_implied_ownership']):
        out['nci_consistent'] = 'unknown'
    elif out['nci_implied_ownership'] < 0:
        # The parent's NCI exceeds the subsidiary's whole equity: it is mostly OTHER minorities,
        # so the test passes but says nothing about this pair.
        out['nci_consistent'] = 'uninformative'
    else:
        out['nci_consistent'] = ('yes' if out['nci_implied_ownership'] <= 1.0 - NCI_MIN_FRAC
                                 else 'no')
    out['revenue_flag'], out['revenue_reason'] = revenue_rule(out)
    return out


def revenue_rule(s):
    """(flag, reason) -- the revenue-overlap verdict on a stats dict."""
    if s.get('n_overlap', 0) < MIN_OVERLAP:
        return False, 'too few aligned quarters'
    if s.get('share_median', 0) < SHARE_MIN:
        return False, 'share %.2f < %.2f' % (s['share_median'], SHARE_MIN)
    if s.get('share_le1_frac', 0) < SHARE_LE1_FRAC:
        return False, 'smaller exceeds larger in %.0f%% of quarters' % (100 * (1 - s['share_le1_frac']))
    if not (s.get('share_cv', np.inf) <= SHARE_CV_MAX):
        return False, 'share not steady (cv %.3f > %.2f)' % (s.get('share_cv', np.nan), SHARE_CV_MAX)
    if s.get('n_yoy', 0) < MIN_YOY_POINTS or pd.isna(s.get('corr_yoy')):
        return False, 'too few year-on-year points'
    if s['corr_yoy'] < YOY_CORR_MIN:
        return False, 'YoY growth corr %.2f < %.2f' % (s['corr_yoy'], YOY_CORR_MIN)
    if s.get('nci_consistent') == 'no':
        return False, ('parent NCI below %.0f%% of subsidiary equity (implied ownership %.2f) '
                       '-- a listed consolidated subsidiary\'s float would show as NCI'
                       % (100 * NCI_MIN_FRAC, s['nci_implied_ownership']))
    return True, ('steady share %.2f (cv %.3f) over %d quarters, YoY corr %.2f, NCI %s'
                  % (s['share_median'], s['share_cv'], s['n_overlap'], s['corr_yoy'],
                     s.get('nci_consistent', 'unknown')))


# --------------------------------------------------------------------------- #
#  DESCRIPTION SIGNAL                                                          #
# --------------------------------------------------------------------------- #
_LEGAL = {
    'inc', 'incorporated', 'corp', 'corporation', 'co', 'company', 'ltd', 'limited', 'plc',
    'ag', 'se', 'sa', 'nv', 'bv', 'ab', 'asa', 'as', 'oyj', 'spa', 'srl', 'gmbh', 'kgaa',
    'llc', 'lp', 'holdings', 'holding', 'group', 'the', 'and', 'class', 'a', 'b', 'adr',
    'sab', 'de', 'cv', 'tbk', 'bhd', 'berhad', 'pte', 'kk', 'publ',
}
#  Words that, as a whole stripped name, would match almost any description.
_GENERIC = {
    'global', 'international', 'first', 'national', 'american', 'general', 'united',
    'capital', 'energy', 'resources', 'technologies', 'technology', 'industries', 'systems',
    'solutions', 'services', 'partners', 'financial', 'bank', 'pharma', 'gold', 'mining',
    'games', 'interactive', 'entertainment', 'media', 'royalty', 'royalties', 'medical',
}
_RELATION = re.compile(
    r'subsidiar|parent|controll|majority[\s-]*owned|wholly[\s-]*owned|owned by|'
    r'consolidat|affiliate|spun[\s-]*off|spin[\s-]*off|stake in|interest in|member of',
    re.IGNORECASE)
RELATION_WINDOW = 200


def name_core(name):
    """Lower-case, punctuation-free name with legal-form words removed: 'DoubleDown
    Interactive Co., Ltd.' -> 'doubledown interactive'."""
    if not isinstance(name, str):
        return ''
    toks = [w for w in _norm_text(name).split() if w not in _LEGAL]
    return ' '.join(toks)


def _name_is_matchable(core):
    """A stripped name is safe to search for if it is not a single generic or short word."""
    toks = core.split()
    if not toks:
        return False
    if len(toks) == 1:
        return len(toks[0]) >= 5 and toks[0] not in _GENERIC
    return not all(w in _GENERIC for w in toks)


def _norm_text(text):
    """Lower-case words separated by single spaces, padded.  Dots between letters are
    dropped first so 'N.V.' / 'S.A.' become 'nv' / 'sa' (legal forms) in names and text alike."""
    t = re.sub(r'(?<=[a-z])\.(?=[a-z])', '', text.lower())
    return ' ' + re.sub(r'[^0-9a-z]+', ' ', t.replace('&', ' and ')) + ' '


def _find_name(hay, core):
    """Start offset in the normalised text `hay` of the name `core`, compared SPACE-
    INSENSITIVELY but on whole-word boundaries, or -1.  'DoubleUGames' (the listing name)
    must find 'DoubleU Games' (how a description writes it), and vice versa, while 'Petro'
    must not find 'Petrofac'."""
    needle = core.replace(' ', '')
    pos_map = [i for i, ch in enumerate(hay) if ch != ' ']
    compact = hay.replace(' ', '')
    k = compact.find(needle)
    while k >= 0:
        start, end = pos_map[k], pos_map[k + len(needle) - 1]
        if hay[start - 1] == ' ' and hay[end + 1] == ' ':
            return start
        k = compact.find(needle, k + 1)
    return -1


def description_mention(desc_of_a, names_of_b, name_of_a=None):
    """Does A's description name B?  `names_of_b` is one name or several (listing name and
    profile companyName).  Returns (status, snippet):
      'mention+relationship' -- B's name with ownership language within RELATION_WINDOW chars
      'mention'              -- B's name, no ownership language nearby
      'no mention'           -- description present, B's name absent
      'unavailable'          -- no description, or no searchable (non-generic) name for B
    """
    if not isinstance(desc_of_a, str) or not desc_of_a.strip():
        return 'unavailable', ''
    if isinstance(names_of_b, str) or names_of_b is None:
        names_of_b = [names_of_b]
    own = name_core(name_of_a).replace(' ', '') if name_of_a else None
    cores = []
    for n in names_of_b:
        c = name_core(n)
        # an unsearchable name, or the SAME name as A (the issuer dedup's job), is skipped
        if _name_is_matchable(c) and c.replace(' ', '') != own and c not in cores:
            cores.append(c)
    if not cores:
        return 'unavailable', ''
    hay = _norm_text(desc_of_a)
    best = ('no mention', '')
    for core in cores:
        pos = _find_name(hay, core)
        if pos < 0:
            continue
        window = hay[max(0, pos - RELATION_WINDOW):pos + len(core) + RELATION_WINDOW]
        if _RELATION.search(window):
            return 'mention+relationship', window.strip()[:300]
        best = ('mention', window.strip()[:300])
    return best


def description_signal(a, b, descriptions, names, alt_names=None):
    """Both directions; the stronger result wins.  Returns (status, direction, snippet).
    `alt_names` (profile companyName) is tried alongside `names` (listing name)."""
    if not descriptions:
        return 'unavailable', '', ''
    alt_names = alt_names or {}
    rank = {'mention+relationship': 3, 'mention': 2, 'no mention': 1, 'unavailable': 0}
    best = ('unavailable', '', '')
    for x, y in ((a, b), (b, a)):
        st, snip = description_mention(descriptions.get(x),
                                       [names.get(y), alt_names.get(y)],
                                       names.get(x) or alt_names.get(x))
        if rank[st] > rank[best[0]]:
            best = (st, '%s names %s' % (x, y) if st.startswith('mention') else '', snip)
    return best


def _newest_description_pickle(path=None):
    if path is None:
        cands = sorted(glob.glob(os.path.join(_MODULE_DIR, DESCRIPTION_PICKLE_GLOB)))
        if not cands:
            cands = sorted(glob.glob(DESCRIPTION_PICKLE_GLOB))
        path = cands[-1] if cands else None
    if not path or not os.path.exists(path):
        return {}
    try:
        d = pd.read_pickle(path)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def load_descriptions(path=None):
    """symbol -> description from the newest `descriptiondic_fmp_*.pickle` (entries
    {'description', 'companyName'}), or {} when none exists -- every artifact before the
    first profile rebuild with `description` captured."""
    out = {}
    for k, v in _newest_description_pickle(path).items():
        text = v.get('description') if isinstance(v, dict) else v
        if isinstance(text, str) and text.strip():
            out[k] = text
    return out


def load_profile_names(path=None):
    """symbol -> profile `companyName` from the same pickle, so pools ranked without a names
    map (the carve-out cohorts) can still be matched.  {} when absent."""
    return {k: v['companyName'] for k, v in _newest_description_pickle(path).items()
            if isinstance(v, dict) and isinstance(v.get('companyName'), str)}


# --------------------------------------------------------------------------- #
#  DETECTOR                                                                    #
# --------------------------------------------------------------------------- #
REPORT_COLUMNS = [
    'pool', 'rank_hi', 'source_hi', 'name_hi', 'rank_lo', 'source_lo', 'name_lo',
    'evidence_strength', 'revenue_flag', 'revenue_reason', 'presumed_parent', 'presumed_subsidiary', 'n_overlap',
    'share_median', 'share_cv', 'share_le1_frac', 'n_yoy', 'corr_yoy', 'delta_slope',
    'fx_basis', 'nci_implied_ownership', 'nci_consistent',
    'description_signal', 'description_direction', 'description_snippet',
    'confirmed', 'action',
]


def detect_candidates(ranked_sources, cdx, names=None, descriptions=None, fx=None,
                      pool='general', top_n=100, confirmed=None, alt_names=None):
    """Every pair inside `ranked_sources[:top_n]` flagged by EITHER signal, with the evidence
    for both.  `ranked_sources` is rank order (best first).  Returns a DataFrame with
    REPORT_COLUMNS; empty frame when nothing is flagged."""
    names = names or {}
    descriptions = descriptions or {}
    confirmed = confirmed or []
    srcs = list(ranked_sources)[:top_n]
    rank = {s: i + 1 for i, s in enumerate(srcs)}
    sub = cdx[cdx['source'].isin(srcs)] if cdx is not None and len(cdx) else cdx
    cache, rows = {}, []
    for a, b in itertools.combinations(srcs, 2):
        st = revenue_overlap(sub, a, b, fx, _cache=cache) if sub is not None else \
            {'revenue_flag': False, 'revenue_reason': 'no panel', 'n_overlap': 0}
        dsig, ddir, dsnip = description_signal(a, b, descriptions, names, alt_names)
        # A bare mention (a customer, a competitor) is evidence on a row, never a row by itself.
        if not (st.get('revenue_flag') or dsig == 'mention+relationship'):
            continue
        is_conf = _same_group(a, b, confirmed)
        lo, hi = SLOPE_STRONG_RANGE
        slope = st.get('delta_slope')
        strong = (dsig == 'mention+relationship' or
                  (st.get('revenue_flag') and slope is not None and pd.notna(slope)
                   and lo <= slope <= hi))
        alt = alt_names or {}
        rows.append(dict(
            pool=pool, rank_hi=rank[a], source_hi=a, name_hi=names.get(a) or alt.get(a, ''),
            rank_lo=rank[b], source_lo=b, name_lo=names.get(b) or alt.get(b, ''),
            evidence_strength='strong' if strong else 'weak',
            description_signal=dsig, description_direction=ddir, description_snippet=dsnip,
            confirmed=is_conf,
            action=('only %s kept in the deliverable lists' % a) if is_conf
            else 'candidate -- needs human confirmation',
            **{k: st.get(k) for k in REPORT_COLUMNS if k in st}))
    df = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    return df


def write_candidates_csv(df, pool, path):
    """Write `df` as `pool`'s rows of the candidate report at `path`, REPLACING any earlier
    rows for that pool and keeping every other pool's.  The ranking runs once per pool, so a
    plain overwrite would leave only the last pool; a plain append would duplicate a pool on
    a re-run of the same date."""
    prev = None
    if os.path.exists(path):
        try:
            prev = pd.read_csv(path)
            prev = prev[prev['pool'].astype(str) != str(pool)]
        except Exception:
            prev = None
    frames = [f.reindex(columns=REPORT_COLUMNS) for f in (prev, df) if f is not None and len(f)]
    out = (pd.concat(frames, ignore_index=True) if frames
           else pd.DataFrame(columns=REPORT_COLUMNS))
    out = out.astype(object).drop_duplicates(subset=['pool', 'source_hi', 'source_lo', 'action'])
    out.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- #
#  CONFIRMED PAIRS -- keep the higher-ranked member                            #
# --------------------------------------------------------------------------- #
def load_confirmed(path=None, as_of=None):
    """List of confirmed groups (sets of symbols) from the pinned CSV, as they stand on
    `as_of` (the run date, or a backtest anchor; None -> today).

    Columns `source_a, source_b` (order free) and OPTIONAL `valid_from, valid_to`
    (YYYY-MM-DD, inclusive).  A row with neither date applies at every date; a dated row
    applies only inside its window, so a backtest anchor before the parent took control does
    not lose the subsidiary.  Further columns are documentation.  A missing file is an empty
    list -- nothing has been confirmed."""
    path = path or os.path.join(_MODULE_DIR, CONFIRMED_FILE)
    if not os.path.exists(path):
        return []
    when = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.today().normalize()
    df = pd.read_csv(path, comment='#', dtype=str).fillna('')
    pairs = []
    for _, r in df.iterrows():
        a, b = r.get('source_a', '').strip(), r.get('source_b', '').strip()
        if not (a and b):
            continue
        lo, hi = r.get('valid_from', '').strip(), r.get('valid_to', '').strip()
        if lo and when < pd.Timestamp(lo):
            continue
        if hi and when > pd.Timestamp(hi):
            continue
        pairs.append((a, b))
    return _components(pairs)


def _components(pairs):
    """Union-find: confirmed pairs that share a member form one business (a parent with two
    listed subsidiaries, or a chain parent -> sub -> sub-sub)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups = {}
    for x in list(parent):
        groups.setdefault(find(x), set()).add(x)
    return [g for g in groups.values() if len(g) > 1]


def _same_group(a, b, groups):
    return any(a in g and b in g for g in groups)


def keep_higher_ranked(ranked_sources, groups):
    """(kept, dropped) -- `ranked_sources` in rank order; for each confirmed group, the first
    (highest-ranked) member PRESENT survives and every later member is dropped.  `dropped` is
    a list of (dropped, kept_instead).  Members absent from the ranking are irrelevant, so a
    subsidiary stays when its parent was already removed upstream."""
    owner = {}
    for gi, g in enumerate(groups):
        for s in g:
            owner[s] = gi
    first = {}
    kept, dropped = [], []
    for s in ranked_sources:
        gi = owner.get(s)
        if gi is None:
            kept.append(s)
        elif gi not in first:
            first[gi] = s
            kept.append(s)
        else:
            dropped.append((s, first[gi]))
    return kept, dropped


def apply_confirmed(postRank, groups):
    """Filter a ranked frame (one row per `source`, best first) to the higher-ranked member of
    each confirmed group.  Returns (frame, dropped)."""
    if not groups or postRank is None or postRank.empty:
        return postRank, []
    kept, dropped = keep_higher_ranked(postRank['source'].tolist(), groups)
    if not dropped:
        return postRank, []
    drop = {d for d, _ in dropped}
    return postRank[~postRank['source'].isin(drop)].reset_index(drop=True), dropped


SPAN_ACTION = 'confirmed pair spans pools -- both members kept; pools are not deduplicated against each other'
PRESENT_ACTION = 'confirmed-pair member present in this pool'


def _cross_pool_rows(groups, ranked, pool, prev):
    """This pool's membership rows for confirmed groups, plus a SPAN row for every member of
    the same group already recorded by ANOTHER pool of this run (order-independent: whichever
    pool runs second sees the first one's membership rows in the report)."""
    present = [s for s in ranked if any(s in g for g in groups)]
    rows = [dict(pool=pool, source_hi=s, action=PRESENT_ACTION,
                 source_lo=';'.join(sorted(next(g for g in groups if s in g) - {s})))
            for s in present]
    if prev is not None and len(prev):
        seen = prev[(prev['action'] == PRESENT_ACTION) & (prev['pool'].astype(str) != pool)]
        for s in present:
            g = next(g for g in groups if s in g)
            for _, o in seen[seen['source_hi'].isin(g - {s})].iterrows():
                rows.append(dict(pool='%s|%s' % tuple(sorted([str(o['pool']), pool])),
                                 source_hi=min(s, o['source_hi']),
                                 source_lo=max(s, o['source_hi']), action=SPAN_ACTION,
                                 confirmed=True))
    return pd.DataFrame(rows, columns=REPORT_COLUMNS)


def run_in_ranking(postRank, cdxtop, names, pool_label, top_n=100, confirmed_path=None,
                   report_path=None, descriptions=None, fx=None, detect=True, as_of=None):
    """The postBoRank hook.  Returns (postRank, dropped, candidates).

    THE CONFIRMED PAIRS ARE APPLIED FIRST and nothing after them can undo it: detection
    (FX, descriptions, the pairwise statistics) and the report are best-effort and each
    guarded, so a malformed FX file or an odd panel costs the REPORT, never the removal.
    `detect=False` (a point-in-time / replay pass) skips detection and the report.
    `as_of` selects the confirmed rows valid on that date (None -> today)."""
    pool = pool_label or 'general'
    path = confirmed_path or os.path.join(_MODULE_DIR, CONFIRMED_FILE)
    groups = load_confirmed(path, as_of=as_of)
    print('CONSOLIDATED PAIRS [%s]: %d confirmed group(s) in force from %s%s'
          % (pool, len(groups), path,
             '' if os.path.exists(path) else ' -- FILE ABSENT, so no confirmed pair is honoured'),
          flush=True)
    out, dropped = apply_confirmed(postRank, groups)
    cands = None
    if not detect:
        return out, dropped, cands
    try:
        descriptions = load_descriptions() if descriptions is None else descriptions
        fx = default_fx() if fx is None else fx
        ranked = postRank['source'].tolist()          # PRE-removal, so a confirmed pair shows
        cands = detect_candidates(ranked, cdxtop, names or {}, descriptions, fx, pool=pool,
                                  top_n=top_n, confirmed=groups,
                                  alt_names=load_profile_names())
        print('CONSOLIDATED PAIRS [%s]: %d candidate pair(s) in the top-%d (descriptions %s)'
              % (pool, len(cands), top_n,
                 ('available for %d symbols' % len(descriptions)) if descriptions
                 else 'UNAVAILABLE -- description signal not evaluated'), flush=True)
    except Exception as _e:
        print('!!! CONSOLIDATED-PAIR DETECTION FAILED [%s] (%s: %s) -- no candidate report for '
              'this pool; confirmed pairs WERE applied (%d removed). !!!'
              % (pool, type(_e).__name__, _e, len(dropped)), file=sys.stderr, flush=True)
        return out, dropped, None
    try:
        if report_path is None:
            import carveOut as _co
            report_path = _co.evidence_csv_path(CANDIDATE_KIND, None)
        prev = None
        if os.path.exists(report_path):
            try:
                prev = pd.read_csv(report_path)
            except Exception:
                prev = None
        span = _cross_pool_rows(groups, postRank['source'].tolist()[:top_n], pool, prev)
        n_span = int((span['action'] == SPAN_ACTION).sum())
        if n_span:
            print('CONSOLIDATED PAIRS [%s]: %d confirmed pair(s) SPAN pools -- both members kept '
                  'in their own lists' % (pool, n_span), flush=True)
        write_candidates_csv(pd.concat([cands, span], ignore_index=True) if len(span) else cands,
                             pool, report_path)
    except Exception as _e:
        print('WARNING: consolidated-pair candidate report not written [%s] (%s: %s); '
              '%d candidate(s) are still in rankdic' % (pool, type(_e).__name__, _e,
                                                        len(cands)), flush=True)
    return out, dropped, cands
