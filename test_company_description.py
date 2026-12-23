"""What the company does (Stefán, 2026-12-23): a short text at the top of each company's page."""
import inspect

import pandas as pd
import pytest

import generate_presentation as gp

LONG = ('Snap-on Inc. makes tools for the U.S. Army and others. It was founded in 1920. It sells through St. Paul Co. Ltd. '
        'and other firms, under many brands. ' + 'The segment sells more things to more people in more places. ' * 8).strip()


@pytest.mark.parametrize('text, short', [
    ('One thing. Another thing.', 'One thing. Another thing.'), ('No full stop', 'No full stop'),
    ('A  b.\nC d.', 'A b. C d.'), ('Pays 3.5% a year. Yes.', 'Pays 3.5% a year. Yes.'),
    ('x' * 500 + '. Next one.', 'x' * 500 + '.'), ('x' * 5000, 'x' * 760 + '\u2026')])
def test_short_texts_stay_whole_and_the_first_sentence_is_never_cut(text, short):
    assert gp.short_description(text) == short


def test_a_long_text_ends_at_a_sentence_and_not_at_an_abbreviation():
    got = gp.short_description(LONG)
    assert LONG.startswith(got) and got.endswith('places.') and len(got) <= 380
    for most in range(1, 130):
        assert gp.short_description(LONG, most) in (
            'Snap-on Inc. makes tools for the U.S. Army and others.',
            'Snap-on Inc. makes tools for the U.S. Army and others. It was founded in 1920.')


def test_the_block_escapes_names_its_source_and_is_empty_without_a_text():
    html = gp.what_it_does_html({'description': LONG + ' <b>', 'companyName': 'A & B'})
    assert 'A &amp; B:' in html and '<b>' not in html and 'text: FMP profile' in html and '<details>' in html
    assert 'by hand' in gp.what_it_does_html({'description': 'Short.', 'by': 'by hand'})
    assert '<details>' not in gp.what_it_does_html({'description': 'Short.'})
    for nothing in (None, {}, {'description': ' '}, {'description': None}, {'description': float('nan')}, 'text'):
        assert gp.what_it_does_html(nothing) == ''


def test_half_a_character_and_a_strange_text_never_reach_or_slow_the_deck():
    import time
    html = gp.what_it_does_html({'description': 'Makes \ud83d chairs.', 'companyName': 'A\ud83d', 'by': '\ud83d'})
    html.encode('utf-8')
    assert 'Makes ? chairs.' in html
    start = time.time()
    html = gp.what_it_does_html({'description': 'A. ' * 20000})
    assert time.time() - start < 1 and len(html) < 13000


def test_every_company_page_starts_with_it_and_a_run_without_texts_still_builds():
    b = object.__new__(gp.PresentationBuilder)
    for name, _ in inspect.getmembers(gp.PresentationBuilder, inspect.isfunction):
        if name.startswith('section_'):
            setattr(b, name, lambda *a, **k: '')
    b.data = {'descriptions': {'ABC': {'description': 'Makes chairs.', 'companyName': 'Abc'}}}
    assert 'Makes chairs.' in b.build_name_page('ABC', 1) and 'what-it-does' not in b.build_name_page('XYZ', 2)
    b.data = {}
    assert 'what-it-does' not in b.build_name_page('ABC', 1)


def test_the_newest_file_of_the_run_folder_is_read(tmp_path):
    import consolidated_pairs as cp
    assert cp._newest_description_pickle('') == {}
    src = inspect.getsource(gp.load_run_data)
    assert "os.path.join(str(run_dir), consolidated_pairs.DESCRIPTION_PICKLE_GLOB)" in src
    pd.to_pickle({'ABC': {'description': 'Makes chairs.'}}, tmp_path / 'descriptiondic_fmp_2026-12-23.pickle')
    assert 'ABC' in cp._newest_description_pickle(str(tmp_path / 'descriptiondic_fmp_2026-12-23.pickle'))
