"""Section H "3y" flags must compare against the row three years back, not the oldest row
(defect found 2026-12-21: `shares[-1]` / `gm[-1]` of the whole history)."""
import numpy as np

import generate_presentation as gp


def test_quarterly_series_reads_twelve_rows_back_not_the_oldest():
    values = np.arange(40, dtype=float)          # newest-first: 0 is newest, 39 is oldest
    assert gp.three_years_back(values, 4) == 12.0


def test_semi_annual_series_reads_six_rows_back():
    values = np.arange(40, dtype=float)
    assert gp.three_years_back(values, 2) == 6.0


def test_series_shorter_than_three_years_gives_none():
    assert gp.three_years_back(np.arange(12, dtype=float), 4) is None   # exactly 12 rows: no row 3y back
    assert gp.three_years_back(np.arange(13, dtype=float), 4) == 12.0
    assert gp.three_years_back(np.array([]), 4) is None


def _builder(shares, gm, rpy=4, monkeypatch=None):
    """A PresentationBuilder holding one made-up company 'XX', rows supplied OLDEST-first so the
    builder's own newest-first sort is exercised."""
    import pandas as pd
    n = len(shares)
    step = 12 // rpy
    dates = pd.date_range('2000-03-31', periods=n, freq='%dME' % step)
    cdx = pd.DataFrame({'source': 'XX', 'date': dates,
                        'weightedAverageShsOut': shares, 'grossProfitMargin': gm,
                        'incomeQuality': 1.0})
    b = object.__new__(gp.PresentationBuilder)
    b.data = {'cdx_df': cdx, 'postrank_df': pd.DataFrame({'source': ['XX']})}
    monkeypatch.setattr(gp, '_RPY_BY_SOURCE', {'XX': rpy})
    return b


def test_old_jump_then_flat_three_years_fires_neither_flag(monkeypatch):
    shares = [100.0] * 20 + [200.0] * 20          # doubled five years ago, flat since
    gm = [0.60] * 20 + [0.40] * 20                # margin fell five years ago, flat since
    html = _builder(shares, gm, monkeypatch=monkeypatch).section_h_flags('XX')
    assert 'Dilution' not in html and 'Margin Erosion' not in html


def test_rise_inside_the_last_three_years_fires_both_flags(monkeypatch):
    shares = [100.0] * 34 + [120.0] * 6           # +20% six quarters ago
    gm = [0.60] * 34 + [0.50] * 6
    html = _builder(shares, gm, monkeypatch=monkeypatch).section_h_flags('XX')
    assert 'Dilution (shares +10% in 3y)' in html and 'Margin Erosion (GM down 3y)' in html


def test_semi_annual_filer_is_read_six_rows_back(monkeypatch):
    shares = [100.0] * 10 + [120.0] * 10          # the rise is 10 half-years (5 years) old
    gm = [0.60] * 20
    html = _builder(shares, gm, rpy=2, monkeypatch=monkeypatch).section_h_flags('XX')
    assert 'Dilution' not in html                 # 6 rows back is flat; 12 rows back (quarterly lag) would fire
    shares = [100.0] * 16 + [120.0] * 4           # rise two years ago: inside 6 rows, inside 12 rows
    shares2 = [100.0] * 12 + [120.0] * 8          # rise four years ago: outside 6 rows, INSIDE 12 rows
    assert 'Dilution' in _builder(shares, gm, rpy=2, monkeypatch=monkeypatch).section_h_flags('XX')
    assert 'Dilution' not in _builder(shares2, gm, rpy=2, monkeypatch=monkeypatch).section_h_flags('XX')


def test_page_rule_r6_uses_the_same_three_year_helper():
    """Review F1: `evaluate_page` carried a second copy of the oldest-row comparison."""
    import inspect
    src = inspect.getsource(gp.PresentationBuilder.evaluate_page)
    code = "\n".join(line.split('#')[0] for line in src.splitlines())
    assert 'sh[-1]' not in code
    assert 'three_years_back(sh, _rpy)' in code


def test_missing_share_or_margin_column_gives_no_flag_and_no_crash(monkeypatch):
    b = _builder([100.0] * 20, [0.5] * 20, monkeypatch=monkeypatch)
    b.data['cdx_df'] = b.data['cdx_df'].drop(columns=['weightedAverageShsOut', 'grossProfitMargin'])
    html = b.section_h_flags('XX')
    assert 'Dilution' not in html and 'Margin Erosion' not in html
