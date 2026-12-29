"""The lists of `ordering` hold the English labels in the order of their Turkish ones (the glossary is the proof), and the constants
of the case are the Turkish edition's, relabelled."""

import pandas as pd
from retail_lab_data import glossary

from supplier_performance import constants as c
from supplier_performance import ordering

G = glossary.load()


def test_each_list_is_the_turkish_sort_order():
    for kind, known in ordering.KINDS.items():
        domain = G.domains[kind]                                           # Turkish label → English label
        assert tuple(domain[tr] for tr in sorted(domain)) == known, kind


def test_sort_and_groups_follow_the_lists():
    assert ordering.sort("origin", ["Domestic", "Far East", None, "Nearshore", "Domestic"]) == ["Far East", "Nearshore", "Domestic"]
    assert ordering.sort("subcategory", ["T-shirt", "Dress", "Bag", "Mystery"]) == ["Dress", "T-shirt", "Bag", "Mystery"]
    d = pd.DataFrame({"origin": ["Domestic", "Far East", "Domestic", "Nearshore"], "wave": [2, 1, 1, 3], "x": [1, 2, 3, 4]})
    assert [(k, g["x"].tolist()) for k, g in ordering.groups(d, ["origin", "wave"])] == [
        (("Far East", 1), [2]), (("Nearshore", 3), [4]), (("Domestic", 1), [3]), (("Domestic", 2), [1])]
    assert [k for k, _ in ordering.groups(d, ["origin"])] == ["Far East", "Nearshore", "Domestic"]


def test_the_specialisms_are_the_generators():
    from perakende_veri.v4 import sabitler as v4
    fields, subcategories = G.domains["specialism"], G.domains["subcategory"]
    assert c.FIELD == {subcategories[sub]: fields[field] for sub, field in v4.ALT_KATEGORI_ALAN.items()}
    assert c.DELIVERY_LEAD == v4.PLANLANAN_TESLIM_ONCE_GUN
