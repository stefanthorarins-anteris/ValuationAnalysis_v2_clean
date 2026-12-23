"""PRICE SINCE THE FILTER DATE, AND ROOM TO RISE (Stefán, 2026-12-23).  Information only: nothing
here changes a score, a rank or who is on a list.

The filter scores a company at the share price of the end of its last reported period.  For every
company on every published list this adds:

  1. that price and its date, the price of the run day and its date, and the change in %;
  2. ROOM TO RISE: the smallest price rise, all else equal, at which it would no longer be a pick:
     (a) out of the top 20 of its list, (b) off the list itself (general: filter 1's top 100; a
     category list: its first 25 in its own order, `category_order`);
  3. how much of (a) the change since then has used;
  4. THE PRICE ITSELF: P/E and free cash flow yield over the last twelve months, at the score price and at
     the run-day price.  Where the company is still in at +200% the list gives no price limit, and the page
     says to judge by these two figures.  Its place at +50% and +100% shows what a rise does to the order.  P/E is the CSV's own (`postBo._pe_ttm_ratio`: panel price /
     `epsTTM`); the yield is the newest `rows per year` periods of free cash flow, all present, / market cap;
  5. when ONE YES/NO TEST of stage 1 decides the exit, which test and how many places it costs.

HOW 2 IS DONE.  One company at a time.  Its newest row is copied with the price, the market cap and
the vendor ratios built on them moved by the rise (`_raised`), and THE REAL SCORING CODE runs on
it: `build_bometric_rows` + `simpleScore_fromDict` (stage 1), `new_filter3` through `list_order`
(general order), `category_order` (category lists; when it is off, `_compute_ticker_metrics` + `normalizeAndDropNA` + the share cap +
`getAggScore`).  Everybody else stays as in the run.  First the run's own scores and order are
reproduced at a rise of 0; a list that does not come out the same gets "not known".  All of it reads
`res['cdx_df']`; `_same_panel` refuses a run whose scoring read other figures than the ones saved there.
The rises tried are `GRID` (`GRID_SIDE` for the top 20 of a category list), and the first step that loses the place is halved down to 0.1 point.
A company that comes back at a higher price is said to.

RUN-DAY PRICE.  The run's own profile capture (`carveOut.profile_map_for_run`, the one reader of that file).
Most runs reuse older maps and have no fresh capture; then the profile answers that the AggScore CSV stage has
just fetched for the general top 100 are used (`note_profile`).  No extra vendor calls.
A change is shown only when both prices are in one unit: pence against pounds is a fixed 100;
another currency needs the run's live rate, and the run-day price is then turned into the
statement currency.  The shares implied by the capture (market cap / price) must match the panel's.
The vendor sometimes labels a price with the wrong currency, and share counts cannot show that: a move beyond
`MOVE_LOW`..`MOVE_HIGH`, or two prices that agree only without the conversion, is not shown, nor P/E and yield.
Anything else reads "not known" with the reason.

FILES.  `PriceRoom_<date>.csv` beside the run's other evidence (the deck reads it), the same columns at
the end of every published CSV with a `source` column, a line on each XLSX page.

`run` never raises: a failure prints a banner and the outputs ship without these columns.
"""
import contextlib
import csv
import datetime as dt
import io
import os
import time
from html import escape

import numpy as np
import pandas as pd

FILE = 'PriceRoom_%s.csv'
TOP_N = 20
FILTER1_N = 100                    # postBo: general_scores.head(100)
ROWS_READ = 40                     # the newest stage-1 row looks back about 4 years at most
SCORING_NQ = 16                    # postBo: n=16 for Stage 2
GRID = (0, 2, 4, 6, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 125, 150, 200)     # % rises
GRID_SIDE = (0, 10, 25, 50, 75, 100, 150, 200)    # category lists: top 20 of about 25, and slower
STEP = 0.1                         # the answer is right to this many points
MAX_SECONDS = 600                  # the rest reads "not known" rather than holding up the run
MAX_CAPTURE_AGE = 7                # days between the captured price and the run
SHARES_REFUSE, SHARES_FLAG = 1.20, 1.10
MOVE_LOW, MOVE_HIGH = -60, 150     # % since the score price; beyond this a data error is as likely as a real move
ORDINARY = (-33, 50)               # % a move that needs no second look
PLACES_AT = (50, 100)              # % rises at which the place in the list is shown
#  What moves with the newest price, and what moves against it.
PRICE_UP = ('price', 'marketCap', 'marketCap_usd', 'pbRatio', 'pfcfRatio', 'priceEarningsToGrowthRatio')
PRICE_DOWN = ('earningsYield', 'dividendYield')

#  Appended to the CSVs, in this order.
COLUMNS = ['score_price', 'score_price_currency', 'score_price_date', 'run_price',
           'run_price_currency', 'run_price_date', 'price_change_pct', 'price_change_note',
           'leaves_top20_at_pct', 'leaves_list_at_pct', 'room_used_pct',
           'place', *('place_at_%d_pct' % p for p in PLACES_AT),
           'pe_at_score_price', 'pe_at_run_price', 'fcf_yield_at_score_price_pct', 'fcf_yield_at_run_price_pct',
           'deciding_test', 'price_room']
OFF_GRID = '>%d' % GRID[-1]
OFF = 'off'                        # the place of a company that is no longer on the list


_FIGURES = COLUMNS[COLUMNS.index('pe_at_score_price'):COLUMNS.index('deciding_test')]


class PriceRoomError(RuntimeError):
    """The room of one list or one company cannot be worked out."""


# ---- the run-day price ----------------------------------------------------------- #
_SEEN = {}


def note_profile(symbol, answer):
    """Keep the profile answer the AggScore CSV stage has just fetched.  Never raises."""
    try:
        p = answer[0]
        if p.get('price') is not None:
            _SEEN[symbol] = {'price': p['price'], 'currency': p.get('currency'),
                             'mktCap': p.get('mktCap'), 'asof': dt.date.today().isoformat()}
    except Exception:
        pass


def _capture(run_dir, run_date, fetch_date):
    """The run's own profile capture.  The maps are written when the fetch starts, so a run that
    passes midnight has them under the day before."""
    import carveOut as co
    day = dt.date.fromisoformat(run_date)
    dates = [day, day - dt.timedelta(days=1)]
    with contextlib.suppress(TypeError, ValueError):
        f = dt.date.fromisoformat(str(fetch_date)[:10])
        dates += [f, f - dt.timedelta(days=1)]
    for d in dates:
        if 0 <= (day - d).days <= MAX_CAPTURE_AGE:
            got = co.profile_map_for_run(run_dir, d.isoformat())
            if got:
                return got
    return {}


def _num(v):
    v = pd.to_numeric(v, errors='coerce')
    return float(v) if np.isfinite(v) else np.nan


def _unit(code):
    """(main currency, how many of this unit make one of it)."""
    import fx_rates as fxr
    code = code.strip() if isinstance(code, str) else ''
    return fxr.MINOR_UNITS.get(code, (code, 1.0))


def _live_rate(frm, to):
    """`to` per `frm` from the run's live table, or None.  Never the built-in sanity constants."""
    import carveOut as co
    if co.fx_source_state() != 'live':
        return None
    a, b = co._fx_to_usd(frm), co._fx_to_usd(to)
    return a / b if a and b else None


def compare_prices(row, entry, run_date):
    """Part 1 for one company.  `row` = its newest panel row, `entry` = its profile capture or None."""
    cur = row.get('reportedCurrency')
    cur = cur.strip() if isinstance(cur, str) else ''
    price, shares = _num(row.get('price')), _num(row.get('weightedAverageShsOut'))
    end = pd.to_datetime(row.get('periodEndDate'), errors='coerce')
    out = {'score_price': price, 'score_price_currency': cur,
           'score_price_date': '' if pd.isna(end) else end.date().isoformat(),
           'run_price': np.nan, 'run_price_currency': '', 'run_price_date': '',
           'price_change_pct': np.nan, 'price_change_note': '', '_run_in_cur': np.nan, '_doubt': False}

    def no(why):
        out['price_change_note'] = why
        return out
    entry = entry if isinstance(entry, dict) else {}
    now, asof = _num(entry.get('price')), str(entry.get('asof') or '')[:10]
    if not now > 0:
        return no('no price was captured on the run day')
    if not asof:
        return no('the captured price has no date')
    try:
        age = (dt.date.fromisoformat(run_date) - dt.date.fromisoformat(asof)).days
    except ValueError:
        return no('the captured price has no usable date')
    if age > MAX_CAPTURE_AGE or age < 0:
        return no('the newest captured price is from %s' % asof)
    unit = entry.get('currency')
    unit = unit.strip() if isinstance(unit, str) else ''
    out.update(run_price=now, run_price_currency=unit, run_price_date=asof)
    if not price > 0:
        return no('the panel has no price for the newest period')
    if pd.isna(end):
        return no('the panel has no end date for the newest period')
    if end.date().isoformat() > asof:
        return no('the captured price is older than the price behind the score')
    if not unit or not cur:
        return no('the currency of one of the prices is missing')
    main, per = _unit(unit)
    #  The score's price in the units of the listing, when that needs no exchange rate.
    if main == cur:
        out.update(score_price=price * per, score_price_currency=unit)
        here = now / per
    else:
        rate = _live_rate(main, cur)
        if rate is None:
            return no('prices are in %s and %s and this run has no exchange rate for them' % (cur, unit))
        here = now / per * rate
    #  The market cap is in the main unit also where the price is in pence.
    held = _num(entry.get('mktCap')) / (now / per)
    note, change = '', 100 * (here / price - 1)
    ordinary = lambda x: ORDINARY[0] < x < ORDINARY[1]
    if not (held > 0 and shares > 0):
        note = 'the share count could not be compared, so a split would not be seen'
    else:
        off = max(held / shares, shares / held)
        if off > SHARES_REFUSE:
            #  At about the same price this is no split: the market cap behind the score is in doubt.
            out['_doubt'] = ordinary(change)
            return no('share counts do not match (%s in the statements, %s behind today\'s price): a split, '
                      'new shares, a depositary line or a data error' % (_big(shares), _big(held)))
        if off > SHARES_FLAG:
            note = 'share counts differ by %.0f%%: check for a split or new shares' % (100 * (off - 1))
    plain = 100 * (now / per / price - 1)                        # the change with no conversion at all
    #  Only where a rate is 2 or more: at 1.4 (USD and CAD) a real fall looks the same.
    if (main != cur and abs(np.log(here / (now / per))) > np.log(2) and not ordinary(change) and ordinary(plain)
            and abs(np.log1p(plain / 100)) < abs(np.log(here / price)) / 3):
        out['_doubt'] = True
        return no('the two prices fit together only without the conversion from %s to %s, so the vendor has '
                  'probably put the wrong currency on one' % (main, cur))
    if not MOVE_LOW <= change <= MOVE_HIGH:
        out['_doubt'] = True
        return no('the two prices are too far apart to trust. One may be in another currency or for another kind '
                  'of share')
    out.update(price_change_pct=change, price_change_note=note)
    if main != cur:
        out['_run_in_cur'] = here
    return out


def value_figures(frame, rpy, pe, change):
    """Part 4 for one company.  `frame`: its newest-first panel rows, `pe`: (price, epsTTM) of the newest
    one, `change`: the price change in %, or NaN.  Only the price moves between the two dates."""
    import postBo as pb
    price, eps = (_num(v) for v in pe)
    #  A year is `rpy` rows with every one present, as `generate_presentation.ttm_sum` has it.
    fcf = pd.to_numeric(frame['freeCashFlow'], errors='coerce').head(rpy) if 'freeCashFlow' in frame else []
    fcf = float(fcf.sum()) if len(fcf) == rpy and fcf.notna().all() else np.nan
    cap = _num(frame['marketCap'].iloc[0])
    pe, f = pb._pe_ttm_ratio({'x': (price, eps)}, 'x'), 1 + change / 100
    fcf = 100 * fcf / cap if cap > 0 else np.nan
    return {'pe_at_score_price': pe or np.nan, 'pe_at_run_price': (pe or np.nan) * f,
            'fcf_yield_at_score_price_pct': fcf, 'fcf_yield_at_run_price_pct': fcf / f,
            '_no_pe': 'a loss over the last twelve months' if eps <= 0 else 'earnings not known'}


# ---- the rescoring --------------------------------------------------------------- #
@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def _raised(frame, pct):
    """A copy of one company's newest-first frame with the price of row 0 up by `pct` %."""
    out, f = frame.copy(), 1 + pct / 100.0
    for cols, by in ((PRICE_UP, f), (PRICE_DOWN, 1 / f)):
        for c in cols:
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors='coerce').astype('float64')
                out.iloc[0, out.columns.get_loc(c)] *= by
    return out


def _same_panel(res):
    """The scorer keeps the rows it read for filter 1's list; they must be the saved ones."""
    top, cdx = res.get('cdx_dftop100'), res['cdx_df']
    if top is None:
        return
    cdx = cdx[cdx['source'].isin(set(top['source']))]
    for c in ('source', 'date', *PRICE_UP, *PRICE_DOWN, 'netIncome', 'epsTTM', 'freeCashFlow', 'operatingIncome',
              'totalStockholdersEquity', 'netCashProvidedByOperatingActivities', 'weightedAverageShsOut'):
        if c in cdx and not (c in top and cdx[c].reset_index(drop=True).equals(top[c].reset_index(drop=True))):
            raise PriceRoomError('the scoring read another panel than the one in the saved result (%s)' % c)


#  The yes/no tests of stage 1 that read a price and carry weight, in plain words.
def _test_words(col):
    import meanBars as mb
    year = lambda: 100 * 4 * mb.BARS[col]['value']                # the bars of flows are per quarter
    return {'mBookToPrice': lambda: 'price-to-book must be below %.3g' % (1 / mb.BARS[col]['value']),
            'mEarningsYield': lambda: 'P/E on the newest period alone must be below %.3g' % (100 / year()),
            'mFreeCashFlowToMarketCap': lambda: 'free cash flow yield on the newest period alone must be above '
                                                '%.3g%% a year' % year(),
            'dBookToPrice': lambda: 'book value per unit of price must be higher than one report earlier',
            'dCFOtoMarketCap': lambda: 'operating cash flow per unit of price must be higher than one report '
                                       'earlier',
            'PEG': lambda: 'P/E divided by growth (PEG) must be between 0 and 1'}[col]()


class _Panel:
    """The run's saved panel for the listed companies, and stage 1 for any of them at any rise."""

    def __init__(self, res, names):
        import calcMetrics as cm
        import createDicts as cdic
        import reporting_period as rp
        self.ave, self.n = res['BoMetric_ave'], res.get('nrScorePeriods', 8)
        cdx, bm = res['cdx_df'], res['BoMetric_df']
        cdx = cdx[cdx['source'].isin(names)]
        self.freq = rp.frequency_by_source(cdx)
        self.rpy = {s: int(rp.rows_per_year(self.freq, s)) for s in names}
        self.cdx = {s: (g.iloc[::-1] if cm._is_oldest_first(g) else g).reset_index(drop=True)
                    for s, g in cdx.groupby('source', sort=False)}
        bm = bm[bm['source'].isin(names)].assign(date=lambda d: pd.to_datetime(d['date'], errors='coerce'))
        self.bm = {s: g.sort_values('date', ascending=False, kind='mergesort').reset_index(drop=True)
                   for s, g in bm.groupby('source', sort=False)}
        dd = cdic.getDicts()
        moves = set(PRICE_UP + PRICE_DOWN)
        #  Only the metrics that read a price are rebuilt; the rest of the row cannot change.
        self.specs = tuple({k: v for k, v in d.items() if moves & {v.get('Upper'), v.get('Lower')}}
                           for d in (dd[2], dd[3], dd[5], dd[4])) + ({'PEG': dd[6]['PEG']},)
        self._memo = {}

    def newest(self, s):
        """Row 0, after checking that every scorer reads the same row as the newest."""
        g = self.cdx[s]
        d = pd.to_datetime(g['date'], errors='coerce')
        e = pd.to_datetime(g['periodEndDate'], errors='coerce').fillna(d) if 'periodEndDate' in g else d
        if d.isna().iloc[0] or (d.iloc[0], e.iloc[0]) != max(zip(d.dropna(), e[d.notna()])):
            raise PriceRoomError('the newest report cannot be told from the dates')
        return g.iloc[0]

    def _price_rows(self, s, rises):
        """The newest stage-1 row at each rise, from the real builder.  The builder takes one frame, so
        the newest rows of the company go in once per rise, with blank rows between: every copy's
        newest row then reads its own history only."""
        import getData_fmp as gdf
        head = self.cdx[s].head(ROWS_READ)
        blank = head.reindex(range(-ROWS_READ, 0))
        tf = pd.concat([x for p in rises for x in (_raised(head, p), blank)], ignore_index=True)
        tmp = pd.DataFrame({'date': tf['date'].values, 'source': s})
        got = gdf.build_bometric_rows(tf, tmp, self.rpy[s], dicts=self.specs, trim=False)
        got = got.iloc[::len(head) + ROWS_READ].drop(columns=['date', 'source'])
        return got[[c for c in got.columns if c in self.bm[s].columns]].apply(
            pd.to_numeric, errors='coerce').astype('float64').reset_index(drop=True)

    def stage1(self, s, pct):
        """The stage-1 score at one rise."""
        if (s, pct) not in self._memo:
            self._fill(s, list(GRID) if pct in GRID else [pct])
        return self._memo[s, pct]

    def _fill(self, s, rises):
        import meanBars as mb
        frame, rows = self.bm[s], self._price_rows(s, rises)
        if rises[0] == 0:
            was = pd.to_numeric(frame.loc[0, rows.columns], errors='coerce').astype('float64')
            #  A running sum depends on the rows before it in the last digits, hence not exactly equal.
            if not np.allclose(rows.loc[0].to_numpy(), was.to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True):
                raise PriceRoomError('its stage-1 figures could not be reproduced')
        #  Every bar a criterion can be held against; same side of all of them = same score.
        ave = [_num(self.ave.get(c)) for c in rows.columns]
        bars = [np.zeros(len(ave)), np.ones(len(ave)), np.nan_to_num(ave), np.nan_to_num(
            [_num(mb.mean_bar(c, a)) if c in mb.BARS else a for c, a in zip(rows.columns, ave)])]
        for i, pct in enumerate(rises):
            key = (s,) + tuple(np.sign(rows.loc[i].to_numpy() - b).tobytes() for b in bars)
            if key not in self._memo:
                self._memo[key] = self._score(s, rows.loc[i])
            self._memo[s, pct] = self._memo[key]

    def _score(self, s, row):
        import calcScore as cs
        frame = self.bm[s].copy()
        for c in row.index:
            frame[c] = pd.to_numeric(frame[c], errors='coerce').astype('float64')
            frame.loc[0, c] = row[c]
        with _quiet():
            return float(cs.simpleScore_fromDict(frame, self.ave, None, self.n,
                                                 freq_map=self.freq)['score'].iloc[0])

    def flips(self, s, lo, hi):
        """{column: the score at `hi` with this one test as it was at `lo`}, where that differs."""
        rows, at = self._price_rows(s, [lo, hi]), self.stage1(s, hi)
        out = {}
        for c in rows.columns:
            row = rows.loc[1].copy()
            row[c] = rows.at[0, c]
            x = self._score(s, row)
            if abs(x - at) > 1e-9:
                out[c] = x
        return out


class _AggOrder:
    """AggScore order of one pool, from the run's own raw metrics; only the raised company is recomputed."""

    def __init__(self, sd, stage1, panel, label):
        import carveOut as co
        import createDicts as cdic
        import postBoRank as pbr
        self.panel, self.label = panel, label
        with _quiet():
            self.raw = pbr.ue_scoring_frame(sd['postScoreMetric_raw'], sd.get('postScoreMetric_reasons'))
        self.raw = self.raw.reset_index(drop=True)
        self.dicts = cdic.getPostDict()
        self.weights = {k: d[k]['w'] for d in self.dicts for k in d}
        if label != 'general':
            self.weights.update(co.cohort_weight_override(label) or {})
        was = sd['postRank_predupe'].set_index('source')
        self.penalty = was[pbr.ADHOC_PENALTY_COLUMN]
        self.stage1 = pd.DataFrame({'source': list(stage1), 'score': list(stage1.values())})
        got = self.frame(None, 0).set_index('source')['AggScore']
        if not np.allclose(got.reindex(was.index), was['AggScore'].astype(float), rtol=0, atol=1e-9):
            raise PriceRoomError('the AggScore of this list could not be reproduced')

    def frame(self, s, pct):
        import metric_share_cap as msc
        import postBoRank as pbr
        import stage2_metrics as sm
        raw = self.raw.copy()
        with _quiet():
            if s is not None:
                tf = _raised(self.panel.cdx[s], pct)
                tf['mcapQuants'] = sm.add_mcap_quants(tf)          # fixed USD bands: needs no pool
                one = raw[raw['source'] == s].reset_index(drop=True)
                keep = one['DcfToPrice'].iloc[0] if 'DcfToPrice' in one else np.nan
                pbr._compute_ticker_metrics(s, tf, pd.DataFrame(), self.stage1, SCORING_NQ, 1,
                                            *self.dicts, one, rpy=self.panel.rpy[s], pool=self.label)
                if 'DcfToPrice' in one:
                    one['DcfToPrice'] = _num(keep) / (1 + pct / 100.0)
                raw.loc[raw['source'] == s, raw.columns] = one[raw.columns].values
            for c in raw.columns.drop('source'):
                raw[c] = pd.to_numeric(raw[c], errors='coerce')
            z, _ = pbr.normalizeAndDropNA(raw, weight_series=self.weights, pool_label=self.label)
            w = z.drop('source', axis=1)
            for c in w.columns:
                w[c] = z[c].values * self.weights.get(c, 1)
            if self.label in msc.CAPPED_POOLS:
                w, _ = msc.apply_share_cap(w, sources=list(z['source']))
            w = pd.concat([z[['source']], w], axis=1)
            w[pbr.ADHOC_PENALTY_COLUMN] = w['source'].map(self.penalty).astype(float).to_numpy()
            return pbr.getAggScore(w)

    def __call__(self, s, pct, _stage1):
        return list(self.frame(s, pct)['source'])


class _GeneralOrder:
    """The general list's order (`list_order`) with one company's figures replaced."""

    def __init__(self, res, stage1, panel, pool):
        import list_order as lo
        import new_filter3 as nf3
        self.panel, was = panel, res['postRank_predupe']
        self.rows = was[['source', 'AggScore']].reset_index(drop=True)
        self.order, self.ref, self.fallback = lo.order_of(was), None, None
        if self.order == lo.NEW_FILTER3:
            self.ref = nf3.reference(pool, list(stage1), res['cdx_df'])
        elif self.order == lo.OLD_FILTER3:
            self.fallback = _AggOrder(res, stage1, panel, 'general')

    def __call__(self, s, pct, stage1):
        import list_order as lo
        import new_filter3 as nf3
        if self.fallback:
            return self.fallback(s, pct, stage1)
        if self.order == lo.FILTER1:
            return list(lo.order_by_stage1(self.rows, stage1)['source'])
        ref = self.ref
        if s is not None and pct:
            ref = ref.copy()
            one = nf3.measures(_raised(self.panel.cdx[s], pct), [s])
            for c in one.columns.drop(nf3.DATA_WARNING):
                ref.at[s, c] = one.at[s, c]
        return list(lo.order_by_new_filter3(self.rows, stage1, ref)['source'])


class _List:
    """One published list: who is on it at stage 1, and the place of one company at a given rise."""

    def __init__(self, label, res, sd, panel, pages):
        self.label, self.panel, self.pages, self._places = label, panel, set(pages), {}
        scores = res['BoScore_df'].set_index('source')['score']
        members = list(res['carve_full_membership'][label])
        self.pool = pd.DataFrame({'source': members, 'score': [float(scores[s]) for s in members]})
        rows, self.listed = sd['postRank_predupe'], set(sd['postRank']['source'])
        #  The general list is the first 100 less the flagged names; a category list is its first 25.
        self.limit = FILTER1_N if label == 'general' else len(rows)
        listed = [s for s in members[:self.limit] if s in set(rows['source'])]
        if len(listed) != len(rows):
            raise PriceRoomError('the stage-1 list could not be reproduced')
        self.stage1 = {s: float(scores[s]) for s in listed}
        self.order = (_GeneralOrder(res, self.stage1, panel, self.pool) if label == 'general'
                      else _AggOrder(sd, self.stage1, panel, label))
        if self.order(None, 0, self.stage1) != list(rows['source']):
            raise PriceRoomError('the order of this list could not be reproduced')

    def check(self, s):
        self.panel.newest(s)
        if self.panel.stage1(s, 0) != self.stage1[s]:
            raise PriceRoomError('its stage-1 score could not be reproduced')

    def place(self, s, x):
        """Place at the stage-1 score `x` (ties by ticker, as the scorer sorts), 1 = best."""
        o = self.pool[self.pool['source'] != s]
        return int(((o['score'] > x) | ((o['score'] == x) & (o['source'] < s))).sum()) + 1

    def on_list(self, s, pct, x=None):
        """Still among the first `limit` on the stage-1 score.  `x`: use this score instead."""
        return self.place(s, self.panel.stage1(s, pct) if x is None else x) <= self.limit

    def list_place(self, s, pct, x=None):
        """Place in the published list, 1 = best (the deck counts companies above $300M by themselves), or
        None when it is off the list.  `x`: as in `on_list`."""
        x = self.panel.stage1(s, pct) if x is None else x
        if (s, pct, x) not in self._places:
            at = None
            if self.on_list(s, pct, x):
                shown = self.pages if s in self.pages else self.listed
                at = [t for t in self.order(s, pct, {**self.stage1, s: x}) if t in shown].index(s) + 1
            self._places[s, pct, x] = at
        return self._places[s, pct, x]

    def in_top(self, s, pct, x=None):
        at = self.list_place(s, pct, x)
        return at is not None and s in self.pages and at <= TOP_N

    def deciding_test(self, s, at, inside):
        """(test, place before, place after) when one test of stage 1, failing at the rise `at`, is what
        takes the company out; None when it is not one test alone."""
        flips = self.panel.flips(s, max(at - STEP, 0), at)
        if len(flips) != 1:
            return None
        (test, x), = flips.items()
        return (test, self.place(s, x), self.place(s, self.panel.stage1(s, at))) if inside(s, at, x) else None


class _CategoryList(_List):
    """A category list in its own order (`category_order`): its whole pool is ranked again with one company at a
    higher price, and the first `PUBLISHED` are the list."""

    def __init__(self, label, res, sd, panel, pages):
        import category_order as cato
        self.label, self.panel, self.pages, self._places, self._orders = label, panel, set(pages), {}, {}
        self.limit, self.listed = cato.PUBLISHED, set(sd['postRank']['source'])
        scores = res['BoScore_df'].set_index('source')['score']
        self.all1 = {s: float(scores[s]) for s in res['carve_full_membership'][label]}
        self.stage1 = {s: self.all1[s] for s in self.listed}
        self.saved = sd['category_order']['table'].set_index('source')
        self.kinds = self.saved[cato.KIND]
        self.got, _un, _w = cato.prepare(res['cdx_df'], list(self.all1), label)
        self.raw = pd.DataFrame({s: cato.measure(p) for s, p in self.got.items()}).T.astype(float)
        was = list(sd['postRank_predupe']['source'])
        if self.order(None, 0) != list(self.saved.index) or self.order(None, 0)[:len(was)] != was:
            raise PriceRoomError('the order of this list could not be reproduced')
        self.removed = set(was) - self.listed         # a second line of the same company

    def order(self, s, pct):
        import category_order as cato
        if (s, pct) not in self._orders:
            raw, one = self.raw, self.all1
            if s is not None and pct:
                raw = raw.copy()
                got = cato.measure(self.got[s], 1 + pct / 100.0)
                raw.loc[s] = [got[c] for c in raw.columns]
                one = {**one, s: self.panel.stage1(s, pct)}
            self._orders[s, pct] = list(cato.rank(raw, one, self.label, self.kinds).index)
        return self._orders[s, pct]

    def on_list(self, s, pct, x=None):
        return s in self.order(s, pct)[:self.limit]

    def list_place(self, s, pct, x=None):
        first = [t for t in self.order(s, pct)[:self.limit] if t not in self.removed]
        return first.index(s) + 1 if s in first else None

    def deciding_test(self, s, at, inside):
        return None                                   # no yes/no test picks these lists


def first_exit(inside, grid=GRID, step=STEP):
    """(smallest rise in % at which `inside` is no longer true, or None within the grid; the first
    higher grid rise at which it is true again, or None)."""
    last = grid[0]
    if not inside(last):
        raise PriceRoomError('it is not in this list at the price of the run')
    for i, g in enumerate(grid[1:], 1):
        if inside(g):
            last = g
            continue
        lo, hi = float(last), float(g)
        while hi - lo > step:
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if inside(mid) else (lo, mid)
        return hi, next((b for b in grid[i + 1:] if inside(b)), None)
    return None, None


# ---- words ------------------------------------------------------------------------- #
PAST = ': ALREADY PAST THAT POINT'


def _big(v):
    return '%.4gbn' % (v / 1e9) if v >= 1e9 else '%.4gm' % (v / 1e6) if v >= 1e6 else '%.0f' % v


def _money(v, cur):
    if cur in ('GBp', 'GBX'):
        return ('%.3gp' if v < 1 else '%.1fp' if v < 100 else '%.0fp') % v
    if v < 1:
        return '%.3g %s' % (v, cur or '(currency not known)')
    return ('{:,.0f} {}' if v >= 1000 else '{:,.2f} {}').format(v, cur or '(currency not known)')


def _day(iso, run_date):
    if not iso:
        return 'an unknown date'
    d = dt.date.fromisoformat(iso)
    return '%d %s' % (d.day, d.strftime('%b' if iso[:4] == run_date[:4] else '%b %Y'))


def _pct(v):
    return '%+.*f%%' % (0 if abs(v) >= 9.95 else 1, v)


def price_words(r, run_date):
    if not r['score_price'] > 0:
        return 'Price not known: %s.' % (r['price_change_note'] or 'no price in the panel')
    out = 'Price %s on %s' % (_money(r['score_price'], r['score_price_currency']),
                              _day(r['score_price_date'], run_date))
    if r['run_price'] > 0:
        about = (' (about {:,.{}f} {})'.format(r['_run_in_cur'], 0 if r['_run_in_cur'] >= 100 else 2,
                                          r['score_price_currency'])
                 if r['_run_in_cur'] > 0 else '')
        #  In another currency the change holds the currency move too.
        out += ', %s%s on %s' % (_money(r['run_price'], r['run_price_currency']), about,
                                 _day(r['run_price_date'], run_date))
    if np.isfinite(r['price_change_pct']):
        note = r['price_change_note']
        return out + ': %s%s.%s' % (_pct(r['price_change_pct']), ' in %s, with the currency move in it'
                                    % r['score_price_currency'] if r['_run_in_cur'] > 0 else '', ' ' + note[0].upper() + note[1:] + '.' if note else '')
    return out + '. Change not known: %s.' % r['price_change_note']


def _exit_words(place, found, change, still_in, share=True):
    """`still_in`: at a run-day price past the exit, is it in again?  `share`: say how much is used."""
    at, back = found
    if at is None:
        return ' It would stay in %s even at +%d%%.' % (place, GRID[-1])
    out = ' It would leave %s at %s' % (place, _pct(at))
    if back is not None:
        out += ' (and be back at about +%d%%)' % back
    if np.isfinite(change):
        if change < at:
            out += '' if not share else (': %.0f%% of that room is used' % (100 * change / at) if change > 0
                                         else ': none of that room is used')
        else:
            out += ': past that point, but in again at the price of the run day' if still_in else PAST
    return out + '.'


def value_words(r):
    if r.get('_doubt'):
        return ' P/E and free cash flow yield not known, for the same reason.'
    pe, pe2, y, y2 = (r[c] for c in ('pe_at_score_price', 'pe_at_run_price', 'fcf_yield_at_score_price_pct',
                                     'fcf_yield_at_run_price_pct'))
    two = lambda a, b, fmt: fmt % a + ' at the score price' + (', %s at the run-day price' % (fmt % b)
                                                              if np.isfinite(b) else '')
    return ((' P/E %s.' % two(pe, pe2, '%.1f') if np.isfinite(pe) else ' No P/E (%s).' % r['_no_pe'])
            + (' Free cash flow yield %s.' % two(y, y2, '%.1f%%') if np.isfinite(y)
               else ' Free cash flow yield not known.')
            + ('' if np.isfinite(pe2) or np.isfinite(y2) or not (np.isfinite(pe) or np.isfinite(y))
               else ' At the run-day price: not known.'))


NO_LIMIT = ' So the list sets no price limit.'
JUDGE = ' Judge the price by the P/E and the free cash flow yield.'


def _place_words(r):
    at = [r['place'], *(r['place_at_%d_pct' % p] for p in PLACES_AT)]
    return ' Place in the list: %s at the score price, %s.' % (at[0], ', '.join(
        '%s at +%d%%' % ('off the list' if a == OFF else a, p) for a, p in zip(at[1:], PLACES_AT)))


def _test_sentence(at, test, was, now, general):
    return ' One yes/no test decides the exit at %s: %s. Failing it moves the company from place %d to %d %s.' % (
        _pct(at), _test_words(test), was, now, 'in filter 1' if general else 'on the stage-1 score')


# ---- the stage ------------------------------------------------------------------- #
def _lists(res):
    """[(label, saved result, sources as published, the sources whose pages show the top 20)]"""
    out = []
    pr = res['postRank']
    band = (res.get('marketcap_bands') or {}).get('General')
    banded = not res.get('marketcap_currency_pending', True) and band is not None and len(band)
    pages = list(pr['source'])
    if banded:
        #  The deck and the XLSX count their top 20 among companies above $300M; smaller ones have
        #  their own size lists.
        pages = _large_names(res, pr)
        if pages[:TOP_N] != list(band['source'])[:TOP_N]:
            raise PriceRoomError('the general top %d of the deck could not be reproduced' % TOP_N)
    out.append(('general', res, list(pr['source']), pages))
    for lab, sd in (res.get('carveout_sidelists') or {}).items():
        if sd and sd.get('postRank') is not None and len(sd['postRank']):
            out.append((lab, sd, list(sd['postRank']['source']), list(sd['postRank']['source'])))
    return out


def _large_names(res, pr):
    """The whole General size band in list order (the saved band is cut to its first 20)."""
    import carveOut as co
    with _quiet():
        cdx = res['cdx_df']
        usd = co.marketcap_usd_by_source(cdx[cdx['source'].isin(pr['source'])])
    return [s for s in pr['source'] if co.band_for_marketcap_usd(usd.get(s)) in (None, 'General')]


def build(res, run_date, run_dir='.', now=time.time):
    """The table: one row per company per published list.  RAISES only on a broken input."""
    import postBo as pb
    t0, lists = now(), _lists(res)
    _same_panel(res)
    names = {s for _l, _sd, listed, _p in lists for s in listed}
    panel = _Panel(res, names)
    pe = pb._pe_ttm_panel_table(res['cdx_df'][res['cdx_df']['source'].isin(names)])
    seen = {**_SEEN, **{s: e for s, e in _capture(run_dir, run_date, res.get('panel_fetch_date')).items()
                        if s in names and (s not in _SEEN or (_num(e.get('price')) > 0 and str(
                            e.get('asof') or '') >= _SEEN[s]['asof']))}}
    rows, jobs = {}, []
    for label, sd, listed, pages in lists:
        try:
            own = 'table' in (sd.get('category_order') or {}) if label != 'general' else False
            one, why = (_CategoryList if own else _List)(label, res, sd, panel, pages), ''
        except Exception as e:
            one, why = None, _reason(e)
            print('!!! PRICE ROOM: no room to rise for the %s list: %s !!!' % (label, why), flush=True)
        for i, s in enumerate(listed, 1):
            try:
                r = compare_prices(panel.newest(s), seen.get(s), run_date)
            except Exception as e:
                r = {**compare_prices({}, None, run_date), 'price_change_note': _reason(e)}
            r.update(value_figures(panel.cdx[s], panel.rpy[s], pe.get(s, (np.nan, np.nan)), r['price_change_pct']))
            if r['_doubt']:
                r.update(dict.fromkeys(_FIGURES, np.nan))
            top = s in pages[:TOP_N]
            rows[label, s] = {'list': label, 'list_place': i, 'source': s, **r, 'leaves_top20_at_pct': '',
                              'leaves_list_at_pct': '', 'room_used_pct': '', 'place': '',
                              **{'place_at_%d_pct' % p: '' for p in PLACES_AT}, '_top': top, '_why': why}
            if one:
                jobs.append((not top, label != 'general', i, one, s))
    #  The top 20s first, so that a slow machine loses the least important answers.
    for _a, _b, _i, one, s in sorted(jobs, key=lambda j: j[:3]):
        r = rows[one.label, s]
        if now() - t0 > MAX_SECONDS:
            r['_why'] = 'the time limit was reached'
            continue
        try:
            with np.errstate(all='ignore'):
                one.check(s)
                change = r['price_change_pct']
                past = lambda found: found[0] is not None and np.isfinite(change) and change >= found[0]
                if r['_top']:
                    r['_a'] = first_exit(lambda p: one.in_top(s, p),
                                         GRID if one.label == 'general' else GRID_SIDE)
                    r['_still_a'] = past(r['_a']) and one.in_top(s, change)
                r['_b'] = first_exit(lambda p: one.on_list(s, p))
                r['_still_b'] = past(r['_b']) and one.on_list(s, change)
                r['_places'] = [one.list_place(s, p) or OFF for p in (0, *PLACES_AT)]
                #  The first exit that there is: the top 20 where the company is in it.
                for at, inside in ((r.get('_a', (None,))[0], one.in_top), (r['_b'][0], one.on_list)):
                    if at is not None:
                        r['_test'] = one.deciding_test(s, at, inside)
                        r['_test_at'] = at
                        break
        except Exception as e:
            r['_why'] = _reason(e)
            for k in ('_a', '_b', '_test'):
                r.pop(k, None)
    out = pd.DataFrame([_finish(r, run_date) for r in rows.values()])
    out = out[['list', 'list_place', 'source'] + COLUMNS]
    out.attrs['seconds'] = now() - t0
    return out


def _reason(e):
    """Words for the page.  An error of the code goes to the log, not to the reader."""
    if isinstance(e, PriceRoomError):
        return str(e)
    print('!!! PRICE ROOM: %s: %s !!!' % (type(e).__name__, e), flush=True)
    return 'the calculation failed for this one; the run log says why'


def _finish(r, run_date):
    words = price_words(r, run_date) + value_words(r)
    r['deciding_test'] = ''
    shown = lambda f: '' if f is None else OFF_GRID if f[0] is None else round(f[0], 1)
    if r['_why']:
        words += ' Room to rise not known: %s.' % r['_why']
    else:
        change, a = r['price_change_pct'], r.get('_a')
        if a:
            words += _exit_words('the top %d' % TOP_N, a, change, r['_still_a'])
            r['leaves_top20_at_pct'] = shown(a)
            if a[0] is not None and np.isfinite(change):
                r['room_used_pct'] = round(100 * max(change, 0) / a[0])
        words += _exit_words("filter 1's top %d" % FILTER1_N if r['list'] == 'general'
                             else 'its category list', r['_b'], change, r['_still_b'], share=not a)
        r['leaves_list_at_pct'] = shown(r['_b'])
        r.update(zip(('place', *('place_at_%d_pct' % p for p in PLACES_AT)), r['_places']))
        words += _place_words(r)
        if (a or r['_b'])[0] is None:
            words += NO_LIMIT + ('' if r['_doubt'] else JUDGE)
        if r.get('_test'):
            words += _test_sentence(r['_test_at'], *r['_test'], r['list'] == 'general')
            r['deciding_test'] = _test_words(r['_test'][0])
    r['price_room'] = words
    for c in ('score_price', 'run_price', 'price_change_pct'):
        r[c] = '' if not np.isfinite(r[c]) else float('%.6g' % r[c]) if c != 'price_change_pct' else round(r[c], 1)
    for c in _FIGURES:
        r[c] = round(r[c], 2) if np.isfinite(r[c]) else ''
    return r


def run(res, run_date, run_dir=None):
    """The table, saved as `PriceRoom_<date>.csv`; None after a failure.  Never raises."""
    try:
        import transfer_utils as tu
        table = build(res, run_date, run_dir or os.getcwd())
        path = os.path.join(run_dir or tu.EVIDENCE_DIR, FILE % run_date)
        try:
            table.to_csv(path, index=False)
        except Exception as e:
            _banner('could not be saved for the deck', e)
        known = (table['price_change_pct'] != '').sum()
        room = (table['leaves_list_at_pct'] != '').sum()
        print('PRICE SINCE THE FILTER DATE: %d companies on %d lists; price change known for %d, room to '
              'rise for %d; %.0f s -> %s' % (len(table), table['list'].nunique(), known, room,
                                             table.attrs['seconds'], path), flush=True)
        if known < len(table) or room < len(table):
            print('!!! PRICE ROOM: %d price change(s) and %d room(s) are "not known"; each says why in the '
                  'price_room column !!!' % (len(table) - known, len(table) - room), flush=True)
        return table
    except Exception as e:
        _banner('could not be worked out', e)
        return None
    finally:
        _SEEN.clear()


def _banner(what, e):
    print('\n' + '!' * 78 + '\n!!! PRICE SINCE THE FILTER DATE %s (%s: %s).\n!!! The lists, the scores and '
          'the other outputs are not affected.\n' % (what, type(e).__name__, e) + '!' * 78, flush=True)


_PARTS = ((' P/E ', ' No P/E '), (' It would ', ' Room to rise '), (' So the list ', ' One yes/no test '))


def parts(words):
    """[the price, the two figures, the room, what decides it]: `price_room` cut where each part begins."""
    out = []
    for marks in _PARTS:
        cut = min([i for i in map(words.find, marks) if i > 0], default=len(words))
        out.append(words[:cut].strip())
        words = words[cut:]
    return out + [words.strip()]


def by_source(table):
    """{ticker: `parts`}, for the XLSX cells (its widest column holds 255 characters)."""
    return {s: [p[:250] for p in parts(words)]
            for s, words in (() if table is None else zip(table['source'], table['price_room']))}


def add_to_csvs(table, paths):
    """Append `COLUMNS` to every CSV in `paths` that has a `source` column.  What was in the file is
    kept as it was.  Never raises."""
    if table is None:
        return []
    cells = {str(s): ['' if v is None else str(v) for v in row]
             for s, row in zip(table['source'], table[COLUMNS].itertuples(index=False))}
    done = []
    for path in paths:
        if not str(path).lower().endswith('.csv') or not os.path.exists(path):
            continue
        tmp = str(path) + '.tmp'
        try:
            with open(path, encoding='utf-8', newline='') as f:
                text = f.read()
            eol = '\r\n' if '\r\n' in text.split('\n', 1)[0] + '\n' else '\n'
            rows = list(csv.reader(io.StringIO(text, newline='')))
            if not rows or 'source' not in rows[0] or COLUMNS[0] in rows[0]:
                continue
            at, blank = rows[0].index('source'), [''] * len(COLUMNS)
            new = [rows[0] + COLUMNS] + [r + cells.get(r[at], blank) if r else r for r in rows[1:]]
            with open(tmp, 'w', encoding='utf-8', newline='') as f:
                csv.writer(f, lineterminator=eol).writerows(new)
            os.replace(tmp, path)
            done.append(path)
        except Exception as e:
            _banner('was not added to %s' % path, e)
            with contextlib.suppress(OSError):
                os.remove(tmp)
    return done


# ---- the deck --------------------------------------------------------------------- #
def load(run_dir, run_date):
    """[row] from this run's file; None when it has none."""
    try:
        t = pd.read_csv(os.path.join(str(run_dir), FILE % run_date), dtype=str, keep_default_na=False)
        return t.to_dict('records') if 'price_room' in t else None
    except Exception:
        return None


def page_html(rows, ticker):
    """The block on one company's page."""
    r = next((r for r in rows or [] if r['source'] == ticker), None)
    return ('' if r is None else
            '<div class="section price-room"><h2>Price since the filter date</h2>%s</div>'
            % ''.join('<p>%s</p>' % escape(p) for p in parts(r['price_room']) if p))


def table_html(rows, groups):
    """The overview.  `groups` = [(title, [ticker])] as the deck shows them."""
    head = '<div class="industry-counter"><span class="ic-head">Price since the filter date</span> '
    if rows is None:
        return head + '<strong>Not worked out in this run.</strong></div>'
    by, body, e = {r['source']: r for r in rows}, '', lambda v: escape(str(v))
    at = lambda v: '' if v == '' else e(v if v.startswith('>') else '%+g' % float(v)) + '%'
    for title, tickers in groups:
        got = [t for t in tickers if t in by]
        if not got:
            continue
        body += '<tr><th colspan="10">%s</th></tr>' % e(title)
        for i, t in enumerate(got, 1):
            r = by[t]
            price = lambda k: (e(_money(float(r[k]), r[k + '_currency'])) + '<br>' + e(r[k + '_date'])
                               if r[k] else 'not known')
            used = r['room_used_pct']
            #  The sentence names the top 20 first and the list second.
            top = r['price_room'].split(" It would leave filter 1's")[0].split(' It would leave its category')[0]
            past = lambda words: '<br><strong>already past</strong>' if PAST in words else ''
            #  Score price first, run-day price under it.
            pair = lambda a, b, fmt, none: (fmt % float(r[a]) + '<br>' + (fmt % float(r[b]) if r[b] else 'not known')
                                            if r[a] else none)
            body += ('<tr><td>%d</td><td><a href="#%s">%s</a></td>' + '<td>%s</td>' * 8 + '</tr>') % (
                i, e(t), e(t), price('score_price'), price('run_price'),
                at(r['price_change_pct']) or '<span title="%s">not known</span>' % e(r['price_change_note']),
                pair('pe_at_score_price', 'pe_at_run_price', '%.1f', 'no P/E'),
                pair('fcf_yield_at_score_price_pct', 'fcf_yield_at_run_price_pct', '%.1f%%', 'not known'),
                at(r['leaves_top20_at_pct']) + (past(top) or ('<br>%s%% used' % e(used) if used else '')),
                at(r['leaves_list_at_pct']) + past(r['price_room'][len(top):]),
                e(' / '.join([str(r['place']), *(str(r['place_at_%d_pct' % p]) for p in PLACES_AT)])) if r['place'] else '')
    return (head + 'The score uses the price at the end of the last reported period. "Leaves" = the price rise '
            'since that date, all else equal, at which the company would drop out. The list itself: filter 1\'s '
            'top %d, or the category list. The filter reads eight periods and only the newest price is moved, so '
            'filter 1 reacts slowly. &gt;200%% = still in at +200%%, though mostly at a lower place, so the list sets no '
            'price limit: judge the price by the P/E and the free cash flow yield, both over the last twelve months.<table class="ratio-table"><tr><th>#</th><th>Company</th>'
            '<th>Price behind the score</th><th>Price on the run day</th><th>Change</th>'
            '<th>P/E at the score price, then at the run-day price</th>'
            '<th>Free cash flow yield, the same way</th>'
            '<th>Leaves the top %d at</th><th>Leaves the list at</th>'
            '<th>Place at the score price / +50%% / +100%%</th></tr>%s</table></div>' % (FILTER1_N, TOP_N, body))
