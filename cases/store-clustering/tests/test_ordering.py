"""`store_clustering.ordering`: every key reproduces the Turkish order, proved against the glossary.

For each kind, the Turkish values (glossary/values.tsv, library.tsv kinds `sc_location`, `sc_segment`,
`sc_climate`, `sc_block`, `sc_scale`, columns.tsv) are sorted as the Turkish edition sorts them (as text) and translated; the
English values sorted with the key must come out in the same order. The feature key is proved on every column
name the feature blocks can produce, the K3 key on every region × grade label.
"""

from itertools import product

import numpy as np
import pandas as pd
import pytest
from retail_lab_data import glossary

from store_clustering import ordering

G = glossary.load()


def _library(kind: str) -> dict[str, str]:
    return {r["name_tr"]: r["name_en"] for r in G.rows("library.tsv") if r["kind"] == kind}




def _check(mapping: dict[str, str], kind: str) -> None:
    expected = [mapping[v] for v in sorted(mapping)]                  # the Turkish text order, in English
    assert ordering.sort_values(mapping.values(), kind) == expected
    assert list(ordering.LABELS.get(kind, expected)) == expected or kind not in ordering.LABELS


@pytest.mark.parametrize("kind, domain", [("region", "region"), ("fit", "fit"), ("size_set", "size_set"),
                                          ("subcategory", "subcategory"), ("price_segment", "price_segment"),
                                          ("city", "city"), ("store_type", "store_type"), ("category", "category")])
def test_value_kinds_in_the_turkish_order(kind, domain):
    _check(G.domains[domain], kind)


def test_location_in_the_turkish_order():
    loc = _library("sc_location")
    assert set(loc.values()) == set(ordering.LABELS["location"])
    _check(loc, "location")


def test_segment_and_climate_in_the_turkish_order():
    seg = _library("sc_segment")
    assert set(seg.values()) == set(ordering.LABELS["segment"])
    _check(seg, "segment")
    climate = _library("sc_climate")
    assert set(climate.values()) == set(ordering.LABELS["climate"])
    _check(climate, "climate")


def _turkish_feature_names():
    """Every feature column name the blocks can produce, Turkish → English (blocks library sc_block, attributes
    columns.tsv, values values.tsv, scale columns library sc_scale)."""
    block = _library("sc_block")
    scale = _library("sc_scale")
    attribute = {a: G.column("urun", a) for a in ("alt_kategori", "fiyat_segmenti", "kalip")}
    domain = {"alt_kategori": "subcategory", "fiyat_segmenti": "price_segment", "kalip": "fit"}
    names = {}
    for b in ("karisim", "karisim_stoklu"):
        for group, a in product(("Collection", "Basic+NOS"), attribute):
            for v_tr, v_en in G.domains[domain[a]].items():
                names[f"{b}/{group}/{a}/{v_tr}"] = f"{block[b]}/{group}/{attribute[a]}/{v_en}"
    for b in ("beden", "beden_stoklu"):
        for o in range(1, 6):
            names[f"{b}/{o}"] = f"{block[b]}/{o}"
    for b in ("mevsim", "mevsim_stoklu"):
        for m in range(1, 13):
            names[f"{b}/{m:02d}"] = f"{block[b]}/{m:02d}"
    for c_tr, c_en in scale.items():
        names[f"olcek/{c_tr}"] = f"{block['olcek']}/{c_en}"
    return names


def test_feature_key_reproduces_the_turkish_column_order():
    names = _turkish_feature_names()
    assert len(names) > 100
    expected = [names[c] for c in sorted(names)]
    assert sorted(names.values(), key=ordering.feature_key) == expected
    # the constants the key holds are the glossary's names in the Turkish order
    block = _library("sc_block")
    assert ordering.BLOCK_ORDER == tuple(block[b] for b in sorted(block))
    scale = _library("sc_scale")
    assert ordering.SCALE_ORDER == tuple(scale[c] for c in sorted(scale))
    attrs = ("alt_kategori", "fiyat_segmenti", "kalip")
    assert ordering.ATTRIBUTE_ORDER == tuple(G.column("urun", a) for a in sorted(attrs))


def test_feature_key_on_a_random_subset():
    """Any subset (a pivot's columns, one block's columns) sorts in the Turkish order too."""
    names = _turkish_feature_names()
    rng = np.random.default_rng(0)
    tr = list(names)
    for _ in range(20):
        pick = list(rng.choice(tr, size=15, replace=False))
        assert sorted((names[c] for c in pick), key=ordering.feature_key) == [names[c] for c in sorted(pick)]


def test_k3_labels_in_the_turkish_order():
    regions = G.domains["region"]
    grades = ("A", "B", "C", "AB", "BC", "AC", "ABC")
    names = {f"{r_tr}×{g}": f"{r_en}×{g}" for r_tr, r_en in regions.items() for g in grades}
    assert ordering.label_kind(names.values()) == "k3"
    assert ordering.label_sort(names.values()) == [names[c] for c in sorted(names)]


@pytest.mark.parametrize("domain, kind", [("region", "region"), ("city", "city"), ("store_type", "store_type")])
def test_label_sort_recognises_the_kind(domain, kind):
    d = G.domains[domain]
    assert ordering.label_kind(d.values()) == kind
    assert ordering.label_sort(d.values()) == [d[v] for v in sorted(d)]


def test_label_sort_locations_and_segments():
    loc = _library("sc_location")
    assert ordering.label_sort(loc.values()) == [loc[v] for v in sorted(loc)]
    # a set with warm_coast and a segment-only label is a segment set; with a location-only label a location set
    assert ordering.label_kind(["warm_coast", "anatolian_family"]) == "segment"
    assert ordering.label_kind(["warm_coast", "metro"]) == "location"
    assert ordering.label_sort(["warm_coast", "anatolian_family", "cold_climate"]) == [
        "anatolian_family", "warm_coast", "cold_climate"]         # anadolu_aile < sicak_sahil < soguk_iklim


def test_label_sort_numbers_and_text():
    assert ordering.label_sort([10, 2, 1]) == [1, 2, 10]                       # cluster numbers
    assert ordering.label_sort([np.int64(3), np.int64(0)]) == [0, 3]
    assert ordering.label_sort(["10", "2", "1"]) == ["1", "10", "2"]           # numbers as text: as text in both
    assert ordering.label_sort(["C", "A", "B"]) == ["A", "B", "C"]             # grades


def test_codes_and_crosstab():
    seg = ["warm_coast", "anatolian_family", "metro_young", "warm_coast"]
    assert ordering.codes(seg).tolist() == [2, 0, 1, 2]
    t = ordering.crosstab(["Marmara", "Aegean", "Central Anatolia", "Marmara"], seg)
    assert list(t.index) == ["Aegean", "Marmara", "Central Anatolia"]
    assert list(t.columns) == ["anatolian_family", "metro_young", "warm_coast"]


def test_store_ids_canonical():
    """`ONL` sorts after every store id (Turkish `ONL` after `M…`)."""
    assert ordering.sort_values(["ONL", "S002", "S001"], "store_id") == ["S001", "S002", "ONL"]
    s = pd.Series([1, 2, 3], index=["ONL", "S002", "S001"])
    assert list(ordering.sort_index(s, "store_id").index) == ["S001", "S002", "ONL"]


def test_unknown_values_after_the_known_ones():
    assert ordering.sort_values(["upper", "mid", "entry"], "price_segment") == ["entry", "mid", "upper"]
    assert ordering.feature_key("mix/Collection/fit/new") > ordering.feature_key("mix/Collection/fit/slim")
