"""PICK REVIEWS (Stefán, 2026-12-22): the human check of the top names, saved per company and
shown in the HTML deck.

One JSON file per review in <run-dir>/pick_reviews/, following the pick-review protocol: nine
checks (AI risk is one of them), a verdict, the sources, and an empty `decision` for Stefán.
Information only: nothing here is read by the scorer, so a review never moves a name.

    py -3.13 pick_review.py blank TICKER                     the empty form
    py -3.13 pick_review.py facts --run-dir DIR TICKER ...   what the run says about a company
    py -3.13 pick_review.py check --run-dir DIR              do all saved reviews follow the rules

No network.  The deck reads the newest review of each company; one older than `OLD_AFTER_DAYS` is
marked as old.  A file that breaks the rules is named in the deck and not shown as a review.
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys
from html import escape

FOLDER = 'pick_reviews'
OLD_AFTER_DAYS = 100
MARKS = ('good', 'ok', 'concern', 'stop', 'unknown')
VERDICTS = ('buy', 'watch', 'no')
LEVELS = ('low', 'medium', 'high')
CHECKS = {'numbers': 'Are the numbers real?', 'why_cheap': 'Why is it cheap?', 'moat': 'Moat',
          'ai': 'AI risk', 'cash': 'Free cash flow', 'debt': 'Debt and a bad year',
          'earnings': 'Earnings', 'owners': 'Management and owners', 'against': 'The case against'}
AI_PARTS = {'replace': 'Can customers replace it with AI?', 'price_model': 'Price model',
            'go_between': 'AI between it and its customers', 'protection': 'Protection',
            'in_numbers': 'In the numbers yet?', 'gain': 'What it can gain', 'watch': 'Early sign to watch'}
IN_NUMBERS = ('yes', 'no', 'unclear')
MIN_SOURCES = 3


def blank(ticker=''):
    checks = {k: {'mark': 'unknown', 'note': ''} for k in CHECKS}
    checks['ai'].update({'level': '', 'seen': ''}, **{k: '' for k in AI_PARTS})
    return {'ticker': ticker, 'company': '', 'list_date': '', 'reviewed_on': '', 'reviewer': '',
            'summary': '', 'checks': checks, 'verdict': 'watch', 'sure': 'low', 'open_question': '',
            'sell_if': '', 'not_found': [], 'sources': [{'title': '', 'url': '', 'date': ''}],
            'decision': {'verdict': '', 'note': '', 'date': ''}}


def _text(v):
    return isinstance(v, str) and bool(v.strip())


def _date(v):
    try:
        d = dt.date.fromisoformat(v)
    except (TypeError, ValueError):
        return None
    return d if d.isoformat() == v else None          # dates are compared as text


def _link(u):
    return isinstance(u, str) and u.lower().startswith(('https://', 'http://'))


def problems(r):
    """What breaks the protocol in one review, in plain words; [] when nothing does."""
    if not isinstance(r, dict):
        return ['the file does not hold one review']
    out = ['%s is missing' % k for k in ('ticker', 'company', 'reviewer', 'summary') if not _text(r.get(k))]
    if _date(r.get('reviewed_on')) is None:
        out.append('reviewed_on is not a date (YYYY-MM-DD)')
    if _text(r.get('ticker')) and r['ticker'] != r['ticker'].strip():
        out.append('the ticker has spaces around it')
    checks = r.get('checks') if isinstance(r.get('checks'), dict) else {}
    marks = {}
    #  A review may end at a stop: then the checks still marked unknown were not done.
    ended = r.get('verdict') == 'no' and any(isinstance(c, dict) and c.get('mark') == 'stop'
                                             for c in checks.values())
    for k, name in CHECKS.items():
        c = checks.get(k) if isinstance(checks.get(k), dict) else {}
        marks[k] = c.get('mark')
        if marks[k] not in MARKS:
            out.append('"%s" has no valid mark' % name)
        if not _text(c.get('note')) and not (ended and marks[k] == 'unknown'):
            out.append('"%s" has no note' % name)
    ai = checks.get('ai') if isinstance(checks.get('ai'), dict) else {}
    if marks.get('ai') == 'unknown':
        if ai.get('level') in LEVELS:
            out.append('AI risk is marked unknown but has a level')
    else:
        if ai.get('level') not in LEVELS:
            out.append('AI risk has no level (low, medium, high)')
        if ai.get('seen') not in IN_NUMBERS:
            out.append('AI risk does not say whether it is in the numbers yet (yes, no, unclear)')
        out += ['AI risk does not answer "%s"' % v for k, v in AI_PARTS.items() if not _text(ai.get(k))]
    if ai.get('level') == 'high' and marks.get('ai') in ('good', 'ok'):
        out.append('high AI risk cannot be marked %s' % marks['ai'])

    v = r.get('verdict')
    if v not in VERDICTS:
        out.append('verdict is not buy, watch or no')
    if r.get('sure') not in LEVELS:
        out.append('sure is not low, medium or high')
    stops = [CHECKS[k] for k in CHECKS if marks[k] == 'stop']
    unknown = [CHECKS[k] for k in CHECKS if marks[k] == 'unknown']
    if stops and v in ('buy', 'watch'):
        out.append('a stop means the verdict is no: %s' % ', '.join(stops))
    if v == 'buy' and unknown:
        out.append('a buy cannot have an unknown: %s' % ', '.join(unknown))
    if v == 'buy' and not _text(r.get('sell_if')):
        out.append('a buy must say what would make you sell')
    if v == 'watch' and not _text(r.get('open_question')):
        out.append('a watch must name the open question')

    src = r.get('sources') if isinstance(r.get('sources'), list) else []
    good = [s for s in src if isinstance(s, dict) and _link(s.get('url')) and _text(s.get('title'))]
    if len(good) < len(src) or len({s['url'] for s in good}) < MIN_SOURCES:
        out.append('needs at least %d different sources, each with a title and a link' % MIN_SOURCES)
    if not isinstance(r.get('not_found', []), list):
        out.append('not_found is not a list')
    d = r.get('decision') or {}
    if not isinstance(d, dict) or d.get('verdict', '') not in ('',) + VERDICTS:
        out.append('decision is not buy, watch, no or empty')
    return out


def load(run_dir):
    """(newest valid review by ticker, [(file name, [problems])])."""
    got, bad = {}, []
    for f in sorted(glob.glob(os.path.join(str(run_dir), FOLDER, '*.json'))):
        try:
            with open(f, encoding='utf-8-sig') as h:
                r = json.load(h)
            json.dumps(r, ensure_ascii=False).encode('utf-8')     # half a character would break the deck
            why = problems(r)
        except (OSError, ValueError, RecursionError) as e:
            why = ['cannot be read: %s' % e]
        if why:
            bad.append((os.path.basename(f), why))
        elif r['ticker'] not in got or r['reviewed_on'] >= got[r['ticker']]['reviewed_on']:
            got[r['ticker']] = r
    return got, bad


# ---- the deck ------------------------------------------------------------------ #
_COLOUR = {'good': 'GREEN', 'ok': 'GREEN', 'concern': 'AMBER', 'unknown': 'AMBER', 'stop': 'RED',
           'buy': 'GREEN', 'watch': 'AMBER', 'no': 'RED', 'low': 'GREEN', 'medium': 'AMBER', 'high': 'RED'}


def _tag(word, prefix=''):
    return '<span class="flag %s">%s%s</span>' % (_COLOUR[word], prefix, word)


def _age(r, today):
    days = (today - _date(r['reviewed_on'])).days
    return ('<strong>OLD REVIEW (%d days): check it again.</strong> ' % days) if days > OLD_AFTER_DAYS else ''


def page_html(r, today=None):
    """The review block of one company's page; '' without a review."""
    if not r:
        return ''
    today, e = today or dt.date.today(), lambda v: escape(str(v))
    ai, d = r['checks']['ai'], r.get('decision') or {}
    rows = ''
    for k, name in CHECKS.items():
        c = r['checks'][k]
        more = ''
        if k == 'ai' and ai.get('level') in LEVELS:
            more = ('<br>%s Seen in the numbers yet: %s.<ul>' % (_tag(ai['level'], 'risk: '), e(ai['seen']))
                    + ''.join('<li><strong>%s</strong> %s</li>' % (v, e(ai[p])) for p, v in AI_PARTS.items())
                    + '</ul>')
        rows += '<tr><td><strong>%s</strong></td><td>%s</td><td>%s%s</td></tr>' % (
            name, _tag(c['mark']), e(c.get('note') or 'not done'), more)
    line = lambda label, v: '<p><strong>%s</strong> %s</p>' % (label, e(v)) if _text(v) else ''
    links = ''.join('<li><a href="%s" target="_blank" rel="noopener noreferrer">%s</a>%s</li>' % (
        e(s['url']), e(s['title']), ' (%s)' % e(s['date']) if _text(s.get('date')) else '')
        for s in r['sources'])
    return (
        '<div class="section pick-review"><h2>Review</h2>'
        '<p>%s%s <strong>How sure:</strong> %s. By %s, %s. Opinion with sources; it does not change '
        'the order of the list.</p>' % (_age(r, today), _tag(r['verdict'], 'verdict: '), e(r['sure']),
                                        e(r['reviewer']), e(r['reviewed_on']))
        + line('In short:', r['summary']) + line('Open question:', r.get('open_question'))
        + '<table class="ratio-table">%s</table>' % rows
        + line('Sell if:', r.get('sell_if'))
        + line('Not found:', '; '.join(str(x) for x in r.get('not_found') or []))
        + '<p><strong>Sources</strong></p><ul>%s</ul>' % links
        + ('<p><strong>Stefán\'s decision:</strong> %s %s %s</p>' % (
            _tag(d['verdict']), e(d.get('note', '')), e(d.get('date', ''))) if d.get('verdict')
           else '<div class="editable"><label>Stefán\'s decision: ____________________</label></div>')
        + '</div>')


def table_html(reviews, bad, listed, today=None):
    """The overview at the start of the deck; '' when nobody has reviewed anything."""
    if not reviews and not bad:
        return ''
    today, e = today or dt.date.today(), lambda v: escape(str(v))
    rows = ''
    for i, t in enumerate(listed, 1):
        r = reviews.get(t)
        if r:
            d = (r.get('decision') or {}).get('verdict')
            rows += '<tr><td>%d</td><td><a href="#%s">%s</a></td><td>%s</td><td>%s</td><td>%s%s</td><td>%s</td></tr>' % (
                i, e(t), e(t), _tag(r['verdict']), _tag(r['checks']['ai'].get('level') or 'unknown'), _age(r, today),
                e(r['summary']), _tag(d) if d else '')
        else:
            rows += '<tr><td>%d</td><td><a href="#%s">%s</a></td><td colspan="4">not reviewed</td></tr>' % (i, e(t), e(t))
    n = sum(t in reviews for t in listed)
    other = sorted(set(reviews) - set(listed))
    if other:
        bad = list(bad) + [('not in this table', ['reviewed: ' + ', '.join(other)])]
    warn = ''.join('<div><strong>Review not shown here:</strong> %s: %s</div>' % (e(f), e('; '.join(w)))
                   for f, w in bad)
    return ('<div class="industry-counter"><span class="ic-head">Reviews</span> %d of the %d names below are '
            'reviewed. Opinions with sources; they do not change the order.%s<table class="ratio-table">'
            '<tr><th>#</th><th>Company</th><th>Verdict</th><th>AI risk</th><th>In short</th>'
            '<th>Stefán</th></tr>%s</table></div>' % (n, len(listed), warn, rows))


# ---- the command line ------------------------------------------------------------ #
def facts(run_dir, tickers):
    """The run's own figures for each company, as text: what the reviewer must check."""
    import numpy as np
    import pandas as pd
    import new_filter3 as nf3
    import reporting_period as rp
    import vendor_repairs as vr
    files = sorted(glob.glob(os.path.join(run_dir, 'postRank_*.pickle')))
    if not files:
        raise SystemExit('no postRank_*.pickle in %s' % run_dir)
    run = pd.read_pickle(files[-1])
    rank, cdx = run['postRank'].reset_index(drop=True), run['cdx_df']
    freq, out = rp.frequency_by_source(cdx[cdx['source'].isin(tickers)]), ['Run: ' + os.path.basename(files[-1])]
    flows = ['revenue', 'operatingIncome', 'netIncome', 'freeCashFlow', 'interestExpense',
             'dividendsPaid', 'commonStockRepurchased', 'commonStockIssued', 'stockBasedCompensation']
    stocks = ['marketCap', 'totalDebt', 'cashAndCashEquivalents', 'weightedAverageShsOut']
    for t in tickers:
        g = cdx[cdx['source'] == t]
        if g.empty:
            out.append('\n%s: not in this run' % t)
            continue
        g = rp.to_newest_first(g, rp.ON_BAD_DATE_RAISE)
        n, at = int(rp.rows_per_year(freq, t)), rank.index[rank['source'] == t]
        cur = str(g['reportedCurrency'].iloc[0]) if 'reportedCurrency' in g else '?'
        out.append('\n%s: place %s. Millions of %s, newest year first.' % (
            t, at[0] + 1 if len(at) else 'not in the general list', cur))
        cap, sh = (pd.to_numeric(g[k], errors='coerce').iloc[0] for k in ('marketCap', 'weightedAverageShsOut'))
        end = rp.period_end_month(g['periodEndDate'] if 'periodEndDate' in g else [None] * len(g), g['date'])
        out.append('  Newest period ended %s. Price behind the score: %.4g a share. Compare it with today\'s.' % (
            list(end)[0], cap / sh))
        for k in [c for c in flows + stocks if c in g]:
            v = pd.to_numeric(g[k], errors='coerce').to_numpy(dtype=float)
            if k in nf3.ONE_WAY:                      # as the score reads them
                if vr.COLUMN in g:                    # already repaired, for every reader
                    rows = [i for i, x in enumerate(g[vr.COLUMN]) if vr.is_estimate(x, k)]
                else:
                    v, rows = nf3._mend_quarter(v, n)
                v = np.abs(v)
                if any(i < 5 * n for i in rows):
                    out.append('  (%s: a quarter that only cancelled the ones before it is estimated)' % k)
            year = [v[i * n:(i + 1) * n] for i in range(min(5, len(v) // n))]
            out.append('  %-24s %s' % (k, '  '.join('%12s' % ('-' if not np.isfinite(x) else '%.1f' % (x / 1e6))
                                                   for x in ([y.sum() for y in year] if k in flows
                                                             else [y[0] for y in year]))))
        if len(at) and nf3.SCORE in rank:
            row = rank.loc[at[0]]
            out += ['  %s: %s' % (nf3.LEGEND[c], row[c]) for c in nf3.COLUMNS
                    if c in rank and c in nf3.LEGEND and str(row[c]) not in ('', 'nan')]
    return '\n'.join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=['blank', 'facts', 'check'])
    p.add_argument('tickers', nargs='*')
    p.add_argument('--run-dir', default='.')
    a = p.parse_args(argv)
    if a.what == 'blank':
        print(json.dumps(blank(*a.tickers[:1]), indent=1, ensure_ascii=False))
    elif a.what == 'facts':
        print(facts(a.run_dir, a.tickers))
    else:
        good, bad = load(a.run_dir)
        print('%d valid: %s' % (len(good), ', '.join(sorted(good))))
        for f, why in bad:
            print('NOT VALID %s\n  - %s' % (f, '\n  - '.join(why)))
        return 1 if bad or not good else 0
    return 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main())
