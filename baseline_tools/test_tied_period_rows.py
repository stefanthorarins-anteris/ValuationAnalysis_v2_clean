"""Two reports of one company can share a snapped `date`; the newer period must come first."""
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage2_pit as s2

#  SNA's own shape: the quarter that ended 1 July and the one that ended 30 September.
ROWS = pd.DataFrame({'source': ['SNA'] * 3 + ['A'],
                     'date': ['2023-04-01', '2023-07-01', '2023-07-01', '2023-07-01'],
                     'periodEndDate': ['2023-04-01', '2023-07-01', '2023-09-30', '2023-09-30'],
                     'marketCap': [13.1, 15.3, 13.5, 1.0]})


def test_a_tie_on_the_snapped_date_is_broken_by_the_period_end_whatever_the_input_order():
    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]):
        out = s2._sort_newest_first(ROWS.iloc[order])
        assert out['marketCap'].tolist() == [1.0, 13.5, 15.3, 13.1]
        assert list(out.columns) == list(ROWS.columns)


def test_a_frame_without_period_ends_keeps_its_stored_order_inside_a_tie():
    out = s2._sort_newest_first(ROWS.drop(columns='periodEndDate').iloc[[2, 1, 0, 3]])
    assert out['marketCap'].tolist() == [1.0, 13.5, 15.3, 13.1]
