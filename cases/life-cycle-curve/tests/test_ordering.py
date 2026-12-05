"""Every order-dependent spot of the package follows the Turkish edition's text order.

The Turkish case sorts ids and labels as text (`sorted`, `groupby(sort=True)`, SQL `order by`); some of its
numbers and outputs depend on that order (the cell numbering, the curve table's rows — which enter the run
key —, the coefficient dicts written to `game.json`, the float sums of the metrics, the scene's ties). The
English package sorts through `ordering` (the shared canonical keys). This file proves each use on a toy:
the toy is written in English labels and ids whose **English text order differs** from the Turkish one
(each test checks that, so it cannot pass by accident), and the expected order is the Turkish text order
read from the glossary and translated (`cases/markdown-calendar/tests/test_ordering.py`'s pattern; tests may
read the glossary, the package may not).

Covered: `records._cell_maps` (the store order that numbers the cells), `curve._build_curve` (group
rows), `curve._binned_links` (slopes and links), `curve._diff_links` / `curve._level_links` (coefficients
and links), `referee.true_curve` (group rows), `metrics._groups` / `_subcategories` and the `sub` dicts of
`metrics.accuracy` and `metrics.decompose`, `game._window_weight` (a float sum whose result depends on the
order), `story.scene_chart` (cell rows) and `story.sort_candidates` (id tie-breaks), and
`analysis.measure_records` (the `sub` breakdown).
"""

import math
import random

import duckdb
import numpy as np
import pandas as pd
import pytest
from markdown_calendar import learning
from retail_lab_data import glossary as gl

import analysis
from life_cycle_curve import curve, game, metrics, ordering, referee, story
from life_cycle_curve import records as records_module

G = gl.load()

# English labels whose English text order differs from the Turkish one (`Bag` is `Çanta`: last in Turkish,
# first in English; `Dresses & Jumpsuits` is `Elbise & Tulum`, after `Outerwear` = `Dış Giyim` in Turkish)
CATEGORY_OF = {"Bag": "Accessories", "Coat": "Outerwear", "Jumper": "Tops", "Blouse": "Tops",
               "Dress": "Dresses & Jumpsuits", "Trousers": "Bottoms"}
SUBS = list(CATEGORY_OF)
CATS = sorted(set(CATEGORY_OF.values()))
# The same model in two colours: `BYZ` (white) < `SYH` (black) in Turkish, `BLK` < `WHT` in English
OPTIONS_TR = ["MDL0001-BYZ", "MDL0001-SYH", "MDL0002-SYH"]
STORES_TR = ["M001", "M002", "M010", "ONL"]


def _turkish_order(domain: str) -> list[str]:
    return [G.lookup(domain, v) for v in sorted(G.domains[domain])]


def _expected(domain: str, values) -> list[str]:
    """`values` (English labels) in the Turkish text order of their domain."""
    values = set(values)
    return [v for v in _turkish_order(domain) if v in values]


def _expected_ids(kind: str, turkish: list[str]) -> list[str]:
    """Turkish ids sorted as text, then translated."""
    return [G.id(kind, v) for v in sorted(turkish)]


def _shuffled(values, seed: int = 7) -> list:
    out = list(values)
    random.Random(seed).shuffle(out)
    return out


def _not_text_order(expected: list) -> None:
    """The toy is not vacuous: the English text order is not the expected (Turkish) one."""
    assert sorted(expected) != list(expected), expected


def test_labels_and_toy_ids_differ_from_english_text_order():
    for domain, values in (("subcategory", SUBS), ("category", CATS)):
        assert ordering.sort_values(_shuffled(_turkish_order(domain)), domain) == _turkish_order(domain)
        expected = _expected(domain, values)
        _not_text_order(expected)
        assert ordering.sort_values(_shuffled(values), domain) == expected
    for kind, turkish in (("option_id", OPTIONS_TR), ("store_id", STORES_TR)):
        expected = _expected_ids(kind, turkish)
        _not_text_order(expected)
        assert ordering.sort_values(_shuffled(expected), kind) == expected


# ---------------------------------------------------------------------------
# records: the store order that numbers the cells
# ---------------------------------------------------------------------------


def test_records_cell_maps_store_order(monkeypatch):
    """`cell = store rank × product count + product rank`: the store rank is the Turkish id order (the
    Turkish code: `order by magaza_id`), so `ONL` comes after the `S…` stores, not before."""
    monkeypatch.setattr(learning, "_products", lambda con, seasons: pd.DataFrame({"product_id": []}))
    stores = _expected_ids("store_id", STORES_TR)
    con = duckdb.connect()
    con.execute("create table store (store_id varchar, type varchar)")
    con.executemany("insert into store values (?, ?)", [(s, "Store") for s in _shuffled(stores)])
    _products, got = records_module._cell_maps(con, ("SS23",))
    con.close()
    assert list(got["m"]) == stores


# ---------------------------------------------------------------------------
# curve: the group rows and the coefficient dicts
# ---------------------------------------------------------------------------


def _records(weeks: int = 3, cells_per_sub: int = 4) -> pd.DataFrame:
    """A record/exposure toy: per subcategory (in shuffled order) `cells_per_sub` cells, two exposure
    levels, the exposure drifting with the week (so the regressions have something to separate)."""
    rows, cell = [], 0
    for sub in _shuffled(SUBS):
        for i in range(cells_per_sub):
            base = 0.1 if i < cells_per_sub // 2 else 0.9
            for w in range(weeks):
                x = base + 0.05 * w * (i + 1)
                rows.append({"cell": cell, "store_id": "S001", "product_id": f"P{cell}", "week": w,
                             "A": 7.0 * (10 - w) * (1 - 0.3 * x) + i, "N": 7.0, "wave": 1,
                             "subcategory": sub, "category": CATEGORY_OF[sub], "exposure": x})
            cell += 1
    return pd.DataFrame(rows)


def _groups_of(y: pd.DataFrame, level: str) -> list[str]:
    return list(dict.fromkeys(y.loc[y["level"] == level, "group"]))


def test_build_curve_group_rows():
    """The curve table's rows follow the Turkish label order (they enter `Learnt.identity()`, so the run
    key)."""
    k = _records()
    layers = (("", {"line": {(curve.LINE, 1, 0): 0.9, (curve.LINE, 1, 1): 0.8}}),)
    y = curve._build_curve(k, "AW", layers)
    assert _groups_of(y, "subcategory") == _expected("subcategory", SUBS)
    assert _groups_of(y, "category") == _expected("category", CATS)


def test_binned_links_slope_and_link_order():
    """E2b's slopes (written to `game.json` through the curve's `attrs`) and links come in Turkish label
    order."""
    links, slopes, _info = curve._binned_links(_records(), bin_count=2, threshold=0)
    subs = list(dict.fromkeys(g for (level, g, _wv, _w) in slopes if level == "subcategory"))
    assert subs == _expected("subcategory", SUBS)
    cats = list(dict.fromkeys(g for (level, g, _wv, _w) in slopes if level == "category"))
    assert cats == _expected("category", CATS)
    assert list(dict.fromkeys(g for (g, _wv, _w) in links["subcategory"])) == _expected("subcategory", SUBS)


@pytest.mark.parametrize("fn", [curve._diff_links, curve._level_links], ids=["diff", "level"])
def test_regression_ablation_coefficient_order(fn):
    """The ablations' γ dicts (written to `game.json`) and links come in Turkish label order."""
    links, coefficient, _excluded = fn(_records(), threshold=0)
    subs = [g for (level, g, _wv) in coefficient if level == "subcategory"]
    assert subs == _expected("subcategory", SUBS)
    assert [g for (level, g, _wv) in coefficient if level == "category"] == _expected("category", CATS)
    assert list(dict.fromkeys(g for (g, _wv, _w) in links["subcategory"])) == _expected("subcategory", SUBS)


# ---------------------------------------------------------------------------
# referee and metrics
# ---------------------------------------------------------------------------


def _trend(weeks: int = 24, season: str = "AW24") -> referee.Trend:
    """A closed-form toy trend over `SUBS` (shuffled), one cell per subcategory, wave 1."""
    rows = []
    for no, sub in enumerate(_shuffled(SUBS)):
        for h in range(weeks):
            b = {name: 1.0 for name in referee.COMPONENTS}
            b["static"], b["life"] = 1.0 + no, (0.80 + 0.02 * no) ** h
            trend = 7 * math.prod(b[name] for name in referee.TREND_COMPONENTS)
            rows.append({"cell": no, "subcategory": sub, "category": CATEGORY_OF[sub], "wave": 1,
                         "week": h, "days": 7, "lam0_trend": trend, "lam0": trend, **b})
    return referee.Trend(pd.DataFrame(rows), {"season": season})


def test_true_curve_group_rows():
    y = referee.true_curve(_trend(), "AW")
    assert _groups_of(y, "subcategory") == _expected("subcategory", SUBS)
    assert _groups_of(y, "category") == _expected("category", CATS)


def test_metrics_groups_and_sub_dicts():
    """The groups are visited in Turkish label order (the WAPE and the pooled ratios are float sums in that
    order) and the `sub` dicts of `accuracy` and `decompose` are in that order."""
    e = _trend()
    c = referee.true_curve(e, "AW")
    groups = metrics._groups(c, e, None, None)
    assert [g.sub for g in groups] == _expected("subcategory", SUBS)
    assert metrics._subcategories(groups) == _expected("subcategory", SUBS)
    assert list(metrics.accuracy(c, e)["sub"]) == _expected("subcategory", SUBS)
    assert list(metrics.decompose(c, e)["sub"]) == _expected("subcategory", SUBS)


# ---------------------------------------------------------------------------
# game: a float sum whose result depends on the order
# ---------------------------------------------------------------------------


def test_window_weight_sums_in_turkish_order(monkeypatch):
    """`_window_weight`'s `lam0` total is a float sum over the groups; the values are chosen so that the
    Turkish order (Blouse, Trousers, Bag: `Bluz`, `Pantolon`, `Çanta`) and the English text order (Bag,
    Blouse, Trousers) give **different** floats. The result must be the Turkish one."""
    values = {("Blouse", "Tops", 1): 1.0, ("Trousers", "Bottoms", 1): 1.0, ("Bag", "Accessories", 1): 1e16}
    english = sorted(values)                                     # English text order of the keys
    weights = {k: np.array([values[k], 0.0, 0.0]) for k in english}
    monkeypatch.setattr(metrics, "_weights", lambda e: dict(weights))
    turkish = [k for s in _expected("subcategory", [k[0] for k in values]) for k in values if k[0] == s]
    _not_text_order([k[0] for k in turkish])

    def total(order):
        t = 0.0
        for k in order:
            t += float(weights[k].sum())
        return t

    assert total(turkish) != total(english), "the toy does not discriminate the two orders"
    phases = {1: metrics.Phases(window=(0, 1), phase1=(1, 2), phase2=(2, 3))}
    out = game._window_weight(None, phases)
    assert out["lam0"] == total(turkish)


# ---------------------------------------------------------------------------
# story: the chart's cell rows and the candidates' tie-breaks
# ---------------------------------------------------------------------------

_FALLING = {0: (7, 140.0, 70.0), 1: (7, 210.0, 70.0), 2: (7, 140.0, 70.0), 3: (7, 140.0, 70.0),
            4: (7, 70.0, 35.0), 5: (7, 28.0, 14.0), 6: (7, 14.0, 7.0)}


def test_scene_chart_cell_order():
    """The chart's rows follow the Turkish (option, store) id order (the Turkish code groups with
    `sort=True` on the Turkish ids)."""
    pairs = [(G.id("option_id", o), G.id("store_id", s)) for o in OPTIONS_TR for s in STORES_TR]
    rows = []
    for opt, store in _shuffled(pairs):
        for week, (days, lam0, trend) in _FALLING.items():
            rows.append({"option_id": opt, "store_id": store, "wave": 1, "subcategory": "Jumper",
                         "category": "Tops", "week": week, "days": days, "lam0": lam0, "lam0_trend": trend})
    e = referee.Trend(pd.DataFrame(rows), {"season": "AW24"})
    c = pd.DataFrame([{"season_type": "AW", "level": "subcategory", "group": "Jumper", "wave": 1, "week": h,
                       "multiplier": m, "source": "subcategory"}
                      for h, m in enumerate([1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.8])])
    phases = {1: metrics.Phases(window=(0, 2), phase1=(3, 4), phase2=(4, 7))}
    chart = story.scene_chart(e, c, phases=phases)
    expected = [(G.id("option_id", o), G.id("store_id", s)) for o, s in sorted(
        (o, s) for o in OPTIONS_TR for s in STORES_TR)]
    _not_text_order(expected)
    assert list(zip(chart["option_id"], chart["store_id"])) == expected


def test_sort_candidates_ties_break_in_turkish_id_order():
    """On an equal excess and equal units the candidates break ties by option, then store id, in Turkish
    order; `one_option` keeps the first cell of each option in that order."""
    pairs = [(G.id("option_id", o), G.id("store_id", s)) for o in OPTIONS_TR for s in STORES_TR]
    chart = pd.DataFrame([{"option_id": o, "store_id": s, "e1_ratio": 0.8, "actual_ratio": 0.3,
                           "excess": 0.5, "excess_expected_units": 10} for o, s in _shuffled(pairs)])
    expected = [(G.id("option_id", o), G.id("store_id", s)) for o, s in sorted(
        (o, s) for o in OPTIONS_TR for s in STORES_TR)]
    _not_text_order(expected)
    s = story.sort_candidates(chart, one_option=False)
    assert list(zip(s["option_id"], s["store_id"])) == expected
    first = story.sort_candidates(chart)
    expected_first = list(dict.fromkeys(o for o, _s in expected))
    assert list(first["option_id"]) == expected_first
    assert list(first["store_id"]) == [_expected_ids("store_id", STORES_TR)[0]] * len(expected_first)


# ---------------------------------------------------------------------------
# analysis: the subcategory breakdown
# ---------------------------------------------------------------------------


def test_measure_records_sub_order():
    d = analysis.measure_records(_records())
    assert list(d["sub"]) == _expected("subcategory", SUBS)
    assert sum(v["rows"] for v in d["sub"].values()) == d["rows"]
