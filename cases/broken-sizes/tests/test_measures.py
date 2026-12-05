"""`measures`: broken sizes (net, gross, narrow) and the slow-moving stock classes. Plain pandas/numpy; tested
with toy pairs, the test marked `data` checks the AW24 exploration counts of the published v4.

Ported from the Turkish `tests/test_olcu.py`.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from broken_sizes import measures, source


def _cells(*stocks, store="M1", option="O1") -> pd.DataFrame:
    """Five size rows per (store, option); each of `stocks` is one pair's 5-size stock."""
    rows = []
    for k, st in enumerate(stocks):
        for i, a in enumerate(st):
            rows.append((f"{store}{k}", f"{option}{k}", i + 1, a))
    return pd.DataFrame(rows, columns=["store_id", "option_id", "size_order", "stock"])


def test_user_example_net_gross():
    # The user's example: ratio 1-1-2-2-1, stock 1-0-0-1-1 -> net 2/5, gross 4/7
    c = measures.pair_table(_cells((1, 0, 0, 1, 1)), size_ratio=(1, 1, 2, 2, 1))
    r = c.iloc[0]
    assert r.broken_sizes == 2 and r.sizes == 5 and r.net == pytest.approx(2 / 5)
    assert r.missing_units == 4 and r.ratio_units == 7 and r.gross == pytest.approx(4 / 7)
    assert bool(r.broken) is True


def test_lumoda_size_ratio():
    c = measures.pair_table(_cells((1, 0, 0, 1, 1), (1, 1, 2, 1, 1)))
    a, b = c.iloc[0], c.iloc[1]
    assert a.gross == pytest.approx(4 / 7) and a.net == pytest.approx(2 / 5)
    # 1-1-2-1-1: below the ratio in the second size but not zero: net 0, gross 1/7, not broken
    assert b.net == 0 and b.gross == pytest.approx(1 / 7) and b.missing_units == 1
    assert bool(b.broken) is False and bool(b.narrow_broken) is False


def test_narrow_definition_end_sizes():
    # 0-1-1-1-1: the first size is zero -> broken; the middle sizes (2-4) are full -> not broken in the narrow sense
    c = measures.pair_table(_cells((0, 1, 1, 1, 1), (1, 1, 0, 1, 1), (1, 1, 1, 1, 0)))
    assert c.broken.tolist() == [True, True, True]
    assert c.narrow_broken.tolist() == [False, True, False]


def test_pair_without_stock_not_in_the_denominator():
    c = measures.pair_table(_cells((0, 0, 0, 0, 0), (1, 2, 2, 1, 1)))
    assert len(c) == 1 and c.iloc[0].store_id == "M11"
    assert c.iloc[0].stock == 7


def test_missing_size_row_counts_as_zero():
    h = _cells((1, 2, 2, 1, 1))
    h = h[h.size_order != 3]   # no row at all for the third size
    r = measures.pair_table(h).iloc[0]
    assert r.broken_sizes == 1 and r.missing_units == 2 and r.stock == 5


def test_summary_aggregate_rate():
    c = measures.pair_table(_cells((1, 0, 0, 1, 1), (1, 2, 2, 1, 1)))
    o = measures.summary(c)
    assert o["stocked_pairs"] == 2 and o["broken_pairs"] == 1 and o["narrow_broken_pairs"] == 1
    assert o["broken_sizes"] == 2 and o["sizes"] == 10
    assert o["net_rate"] == pytest.approx(2 / 10)          # Σ broken sizes ÷ Σ sizes (not the mean of the pair rates)
    assert o["missing_units"] == 4 and o["ratio_units"] == 14 and o["gross_rate"] == pytest.approx(4 / 14)
    assert o["broken_pair_rate"] == pytest.approx(1 / 2)


def test_summary_empty():
    o = measures.summary(measures.pair_table(_cells((0, 0, 0, 0, 0))))
    assert (o["stocked_pairs"] == 0 and o["net_rate"] == 0.0 and o["gross_rate"] == 0.0
            and o["broken_pair_rate"] == 0.0)


def test_slow_classes():
    sales = np.array([0, 2, 3, 0, 1])
    shelf = np.array([40, 40, 40, 20, 27])
    s = measures.slow_class(sales, shelf, threshold=2)
    assert s.tolist() == ["non_selling", "slow", "selling", "new", "new"]
    # threshold 1: 2 units is selling now
    assert measures.slow_class(sales, shelf, threshold=1).tolist() == ["non_selling", "selling", "selling", "new",
                                                                        "new"]
    # exactly 28 days on the shelf: not new
    assert measures.slow_class(np.array([0]), np.array([28]), threshold=2).tolist() == ["non_selling"]


def test_decision_module_import_lock():
    tree = ast.parse(Path(measures.__file__).read_text(encoding="utf-8"))
    taken = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            taken |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            taken.add(n.module or "")
            taken |= {f"{n.module}.{a.name}" for a in n.names}
    forbidden = ("perakende_veri", "initial_allocation", "broken_sizes.referee", "broken_sizes.simulation",
                 "broken_sizes.metrics", "broken_sizes.game")
    assert not [a for a in taken if any(a == y or a.startswith(y + ".") for y in forbidden)]


@pytest.mark.data
def test_exploration_broken_aw24(data_con):
    c = measures.pair_table(source.decision_input(data_con, "AW24").cells)
    o = measures.summary(c)
    assert o["stocked_pairs"] == 4051
    assert o["broken_pairs"] == 1873 and o["narrow_broken_pairs"] == 1407
    assert round(100 * o["net_rate"], 1) == 20.2 and round(100 * o["gross_rate"], 1) == 21.0
