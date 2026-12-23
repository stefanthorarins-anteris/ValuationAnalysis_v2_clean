"""`pick_review` (Stefán, 2026-12-22): the saved human reviews, their rules, and the deck."""
import copy
import datetime as dt
import json

import pytest

import pick_review as pr

DAY = dt.date(2026, 12, 22)


def _good(**kw):
    r = pr.blank('ABC')
    r.update(company='Abc', reviewed_on='2026-12-22', reviewer='Claude', summary='Fine.', verdict='buy',
             sure='high', sell_if='The moat goes.',
             sources=[{'title': 'T%d' % i, 'url': 'https://x.test/%d' % i, 'date': ''} for i in range(3)])
    for c in r['checks'].values():
        c.update(mark='good', note='Because.')
    r['checks']['ai'].update({k: 'Answer.' for k in pr.AI_PARTS}, level='low', seen='no')
    r.update(kw)
    return r


def _with(check, **kw):
    r = _good()
    r['checks'][check].update(kw)
    return r


def test_the_empty_form_is_not_a_review_and_a_full_one_is():
    assert pr.problems(_good()) == []
    assert pr.problems(pr.blank('ABC')) and pr.problems([]) and pr.problems({})


@pytest.mark.parametrize('bad, says', [
    (_with('debt', mark='stop'), 'a stop means the verdict is no: Debt and a bad year'),
    ({**_with('debt', mark='stop'), 'verdict': 'watch', 'open_question': 'Q'}, 'a stop means'),
    (_with('moat', mark='unknown'), 'a buy cannot have an unknown: Moat'),
    (_with('moat', note=' '), '"Moat" has no note'),
    (_with('moat', mark='great'), '"Moat" has no valid mark'),
    (_with('ai', level='high'), 'high AI risk cannot be marked good'),
    (_with('ai', level=''), 'AI risk has no level'),
    (_with('ai', seen='maybe'), 'in the numbers yet'),
    (_with('ai', protection=''), 'AI risk does not answer "Protection"'),
    (_good(sell_if=''), 'what would make you sell'),
    (_good(verdict='watch'), 'must name the open question'),
    (_good(verdict='maybe'), 'verdict is not'),
    (_good(sure=''), 'sure is not'),
    (_good(reviewed_on='22.12.2026'), 'not a date'),
    (_good(reviewed_on='20261222'), 'not a date'),
    (_good(ticker='ABC '), 'spaces'),
    (_good(sources=_good()['sources'][:2]), 'at least 3'),
    (_good(sources=[_good()['sources'][0]] * 3), 'at least 3 different'),
    (_good(sources=_good()['sources'] + [{'title': 'x', 'url': 'javascript:alert(1)'}]), 'title and a link'),
    (_good(decision={'verdict': 'perhaps'}), 'decision is not'),
])
def test_each_rule_of_the_protocol_is_enforced(bad, says):
    assert any(says in p for p in pr.problems(bad)), pr.problems(bad)


def test_a_stop_with_the_verdict_no_is_a_valid_review():
    assert pr.problems({**_with('numbers', mark='stop'), 'verdict': 'no'}) == []


def test_a_review_may_end_at_a_stop_and_ai_risk_may_be_unknown():
    r = pr.blank('ABC')
    r.update(company='Abc', reviewed_on='2026-12-22', reviewer='Claude', summary='Wrong number.',
             verdict='no', sure='high', sources=_good()['sources'])
    r['checks']['numbers'].update(mark='stop', note='Not its real profit.')
    assert pr.problems(r) == [] and 'not done' in pr.page_html(r, DAY)
    assert pr.table_html({'ABC': r}, [], None, ['ABC'], DAY)
    assert any('no note' in p for p in pr.problems({**r, 'verdict': 'watch', 'open_question': 'Q'}))
    assert any('has a level' in p for p in pr.problems(_with('ai', mark='unknown')))


def test_half_a_character_is_named_and_never_reaches_the_deck(tmp_path):
    (tmp_path / pr.FOLDER).mkdir()
    (tmp_path / pr.FOLDER / 'a.json').write_text(json.dumps(_good(summary='x\ud83d')), encoding='utf-8')
    got, bad, ranking = pr.load(tmp_path)
    assert got == {} and bad[0][0] == 'a.json'


def test_every_company_page_carries_its_review():
    import inspect
    import generate_presentation as gp
    b = object.__new__(gp.PresentationBuilder)
    b.data = {'pick_reviews': ({'ABC': _good(summary='Shown here')}, [], None)}
    for name, _ in inspect.getmembers(gp.PresentationBuilder, inspect.isfunction):
        if name.startswith('section_'):
            setattr(b, name, lambda *a, **k: '')
    assert 'Shown here' in b.build_name_page('ABC', 1) and 'pick-review' not in b.build_name_page('XYZ', 2)


def test_the_newest_valid_review_is_used_and_a_broken_file_is_named(tmp_path):
    d = tmp_path / pr.FOLDER
    assert pr.load(tmp_path) == ({}, [], None)
    d.mkdir()
    for name, r in (('a', _good(summary='new')), ('b', _good(summary='old', reviewed_on='2026-01-01')),
                    ('c', _good(ticker='XYZ', verdict='maybe'))):
        (d / (name + '.json')).write_text(json.dumps(r), encoding='utf-8')
    (d / 'd.json').write_text('{', encoding='utf-8')
    got, bad, ranking = pr.load(tmp_path)
    assert list(got) == ['ABC'] and got['ABC']['summary'] == 'new'
    assert [f for f, _ in bad] == ['c.json', 'd.json']
    html = pr.table_html(got, bad, ranking, ['ABC', 'XYZ'], DAY)
    assert '1 of the 2 names' in html and 'not reviewed' in html and 'c.json' in html
    assert pr.main(['check', '--run-dir', str(tmp_path)]) == 1


def test_the_page_escapes_text_marks_old_reviews_and_keeps_the_decision_apart():
    assert pr.page_html(None) == '' and pr.table_html({}, [], None, ['ABC']) == ''
    r = _good(summary='<script>x</script>')
    r['checks']['moat']['note'] = '<script>y</script>'
    r['sources'][0]['url'] = 'https://x.test/"onclick="z'
    html = pr.page_html(r, DAY)
    assert '<script>' not in html and html.count('&lt;script&gt;') == 2 and '"onclick' not in html
    table = pr.table_html({'ABC': r}, [], None, ['XYZ'], DAY)
    assert 'reviewed: ABC' in table
    assert '<script>' not in pr.table_html({'ABC': r}, [], None, ['ABC'], DAY)
    assert 'OLD REVIEW' not in html and "decision: ____" in html
    assert 'OLD REVIEW (101 days)' in pr.page_html(r, DAY + dt.timedelta(days=101))
    assert 'OLD REVIEW' not in pr.page_html(r, DAY + dt.timedelta(days=100))
    assert all(name in html for name in list(pr.CHECKS.values()) + list(pr.AI_PARTS.values()))
    r2 = copy.deepcopy(r)
    r2['decision'] = {'verdict': 'no', 'note': 'Too dear', 'date': '2026-12-23'}
    assert 'Too dear' in pr.page_html(r2, DAY) and '____' not in pr.page_html(r2, DAY)


def test_the_scorer_never_reads_a_review():
    import pathlib
    here = pathlib.Path(pr.__file__).parent
    users = {p.name for p in here.glob('*.py') if 'pick_review' in p.read_text(encoding='utf-8', errors='replace')}
    assert users == {'pick_review.py', 'test_pick_review.py', 'generate_presentation.py'}


def _ranked(*names, **kw):
    return {'ranked_on': '2026-12-22', 'reviewer': 'Claude', 'basis': 'Safest first.',
            'order': [{'ticker': t, 'why': 'Why <%s>.' % t} for t in names], **kw}


def test_the_reviewers_ranking_stands_beside_the_filters_place(tmp_path):
    d = tmp_path / pr.FOLDER
    d.mkdir()
    no = {**_with('numbers', mark='stop'), 'verdict': 'no', 'ticker': 'C'}
    late = _good(ticker='D', reviewed_on='2026-12-23')
    for r in (_good(ticker='A'), _good(ticker='B'), no, late, _good(ticker='OFF')):
        (d / (r['ticker'] + '.json')).write_text(json.dumps(r), encoding='utf-8')
    #  older ones, by their own date and not by the file name, are neither used nor judged
    for name, k in (('ranking_2026-12-3', _ranked('C', 'A', ranked_on='2026-12-03')),
                    ('ranking_2026-12-22_old', _ranked('A', ranked_on='2026-12-21'))):
        (d / (name + '.json')).write_text(json.dumps(k), encoding='utf-8')
    (d / 'ranking_2026-12-22.json').write_text(json.dumps(_ranked('OFF', 'B', 'D', 'A', 'C')), encoding='utf-8')
    got, bad, ranking = pr.load(tmp_path)
    assert not bad and pr.main(['check', '--run-dir', str(tmp_path)]) == 0
    listed = ['A', 'B', 'C', 'D', 'E']
    place, notes = pr.places(ranking, got, listed)
    assert {t: x[0] for t, x in place.items()} == {'B': 1, 'D': 2, 'A': 3, 'C': 4}
    assert [t for t in place if place[t][2]] == ['D'] and len(notes) == 2
    assert notes[0].endswith('ranking: D.') and notes[1].endswith('moved up: OFF.')
    html = pr.table_html(got, bad, ranking, listed, DAY)
    assert '<td>1</td><td><strong>3</strong></td><td><a href="#A">' in html and '<td>5</td><td>-</td>' in html
    assert all(pr.escape(n) in html for n in notes) and '(filter: 2). Why &lt;B&gt;.' in html
    assert 'Reviewed but not ranked: B' in pr.places(_ranked('A'), got, listed)[1][0]
    gone = pr.table_html(got, bad, ranking, ['E'], DAY)
    assert 'not on this list' in gone and '<li>' not in gone.split('ranking</strong>')[1]
    assert '1. Why &lt;B&gt;.' in pr.page_html(got['B'], DAY, place['B'])
    assert 'Reviewed again after' in pr.page_html(late, DAY, place['D'])
    assert 'Reviewed again after' not in pr.page_html(got['B'], DAY, place['B'])
    assert "Reviewer's" not in pr.table_html(got, bad, None, listed, DAY) + pr.page_html(got['B'], DAY)


@pytest.mark.parametrize('k, says', [
    (_ranked('C', 'A'), 'A (buy) stands below a company with a worse verdict'),
    (_ranked('A', 'A'), 'ranked twice'), (_ranked('A', 'X'), 'without a valid review: X'),
    (_ranked('A', basis=''), 'basis is missing'), (_ranked('A', ranked_on='today'), 'not a date'),
    (_ranked(), 'not a list'), ([], 'one ranking')])
def test_a_ranking_that_breaks_a_rule_is_named_and_not_used(tmp_path, k, says):
    got = {'A': _good(ticker='A'), 'C': {**_with('numbers', mark='stop'), 'verdict': 'no', 'ticker': 'C'}}
    assert any(says in p for p in pr.ranking_problems(k, got)), pr.ranking_problems(k, got)
    (tmp_path / pr.FOLDER).mkdir()
    (tmp_path / pr.FOLDER / 'ranking_2026-12-22.json').write_text(json.dumps(k), encoding='utf-8')
    _, bad, ranking = pr.load(tmp_path)
    assert ranking is None and bad[0][0] == 'ranking_2026-12-22.json'


def test_the_deck_shows_both_places_in_the_table_and_on_the_page():
    import inspect
    import pandas as pd
    import generate_presentation as gp
    b = object.__new__(gp.PresentationBuilder)
    for name, _ in inspect.getmembers(gp.PresentationBuilder, inspect.isfunction):
        if name.startswith('section_'):
            setattr(b, name, lambda *a, **k: '')
    names = ['A', 'B']
    b.data = {'pick_reviews': ({t: _good(ticker=t) for t in names}, [], _ranked('B', 'A')),
              'postrank': pd.DataFrame({'source': names})}
    b._review_places = pr.places(b.data['pick_reviews'][2], b.data['pick_reviews'][0], names)[0]
    assert '1. Why &lt;B&gt;.' in b.build_name_page('B', 2) and '2. Why &lt;A&gt;.' in b.build_name_page('A', 1)
    src = inspect.getsource(gp.PresentationBuilder)
    assert src.index('self._review_places = pick_review.places(reviews[2], reviews[0], general_top20)[0]') < src.index(
        'pick_review.table_html(*reviews, general_top20)')
