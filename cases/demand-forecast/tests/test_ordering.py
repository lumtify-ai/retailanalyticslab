"""The lists of `ordering` hold the English labels in the order of their Turkish ones (the glossary is the proof), and the constants
of the case are the generator's where they repeat it."""

import numpy as np
import pandas as pd
from retail_lab_data import glossary

from demand_forecast import constants as c
from demand_forecast import ordering

G = glossary.load()
DOMAIN = {"colour": "colour", "fabric": "fabric", "fit": "fit", "pattern": "pattern", "gender": "product_gender"}


def test_each_list_is_the_turkish_sort_order():
    for kind, known in ordering.LABELS.items():
        domain = G.domains[DOMAIN[kind]]                                   # Turkish label → English label
        assert tuple(domain[tr] for tr in sorted(domain)) == known, kind


def test_codes_are_the_turkish_category_codes():
    """What `astype("category").cat.codes` gives on the Turkish labels: the rank among the labels present."""
    for kind, column in (("colour", "renk"), ("fabric", "kumas"), ("fit", "kalip"), ("pattern", "desen"), ("gender", "cinsiyet"),
                         ("subcategory", "alt_kategori"), ("line", "line"), ("segment", "fiyat_segmenti")):
        domain = G.domains[{"segment": "price_segment"}.get(kind, DOMAIN.get(kind, kind))]
        tr = pd.Series(list(domain)[::2] + list(domain)[::3] + list(domain)[1:2])
        en = tr.map(lambda v: G.value("urun", column, v))
        assert np.array_equal(tr.astype("category").cat.codes.to_numpy(), ordering.codes(kind, en)), kind


def test_sort_total_and_arrange_follow_the_turkish_order():
    assert ordering.sort("subcategory", ["Skirt", "Shirt", None, "Coat", "Skirt"]) == ["Skirt", "Shirt", "Coat"]     # Etek, Gömlek, Mont
    assert ordering.sort("option_id", ["MDL0002-WHT", "MDL0001-WHT"]) == ["MDL0001-WHT", "MDL0002-WHT"]
    d = pd.DataFrame({"subcategory": ["Coat", "Skirt", "Coat", "Shirt"], "store": ["S002", "ONL", "S001", "S001"], "x": [1.0, 2.0, 4.0, 8.0]})
    assert ordering.total(d, "subcategory", "x").to_dict() == {"Skirt": 2.0, "Shirt": 8.0, "Coat": 5.0}
    assert list(ordering.total(d, "subcategory", "x").index) == ["Skirt", "Shirt", "Coat"]
    assert ordering.arrange(d, ["subcategory", "store"])["x"].tolist() == [2.0, 8.0, 4.0, 1.0]
    assert ordering.arrange(d, ["store"])["x"].tolist() == [4.0, 8.0, 1.0, 2.0]                                      # the online channel last


def test_the_constants_repeat_the_generators():
    from perakende_veri.v4 import sabitler as v4
    assert c.CONTINUITY == G.value("urun", "sezon_kodu", "DEVAMLI") and c.ONLINE == G.value("magaza", "magaza_id", "ONL")
    assert c.DEMAND_SEED_BASE == 20261019 and str(v4.BASLANGIC)[:10] == "2023-01-01"
