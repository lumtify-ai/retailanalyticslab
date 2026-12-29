"""The order of labels is the Turkish edition's (the glossary is the proof), and the report and the demo name every cell the run holds."""

import duckdb
import numpy as np
import pandas as pd
from retail_lab_data import glossary

import report
import scenarios
from lifetime_value import analysis, constants as c, data, methods, ordering

G = glossary.load()


def in_turkish_order(domain: str) -> list[str]:
    return [G.domains[domain][tr] for tr in sorted(G.domains[domain])]


def test_genders_and_archetypes_are_in_the_turkish_sort_order():
    from customer_churn.referee_build import ARCHETYPE
    assert tuple(in_turkish_order("customer_gender")) == ordering.GENDERS
    assert tuple(ARCHETYPE[tr] for tr in sorted(ARCHETYPE)) == ordering.ARCHETYPES
    assert set(report.TYPE_NAME) == set(ordering.ARCHETYPES)


def test_labels_sort_as_their_turkish_names():
    for column, domain in (("category", "category"), ("line", "line"), ("segment", "price_segment"), ("gender", "customer_gender")):
        english = in_turkish_order(domain)
        assert ordering.labels(column, reversed(english)) == english, column
    turkish = ["M001", "M084", "ONL", "M020"]
    assert ordering.labels("store", [G.id("store_id", x) for x in turkish]) == [G.id("store_id", x) for x in sorted(turkish)]
    assert ordering.labels("age", ["55+", "18-24", "35-44"]) == ["18-24", "35-44", "55+"]           # the same text in both editions
    assert ordering.labels("archetype", reversed(ordering.ARCHETYPES)) == list(ordering.ARCHETYPES)
    assert tuple(c.SEGMENTS) == tuple(in_turkish_order("price_segment"))


def test_the_tree_sees_the_turkish_codes():
    """Tops is Üst Giyim, the last label in Turkish; Female is Kadın, after Erkek. The codes follow."""
    learning = pd.DataFrame({"category": ["Tops", "Accessories", "Bottoms"], "gender": ["Female", "Male", "Female"], "amount": [1.0, 2.0, 3.0]})
    d = pd.DataFrame({"category": ["Bottoms", "Tops", "Outerwear"], "gender": ["Male", "Female", "Female"], "amount": [4.0, 5.0, 6.0]})
    x, y = methods._numeric(learning, d, ["category", "gender", "amount"])
    assert x.tolist() == [[2, 1, 1], [0, 0, 2], [1, 1, 3]]
    assert y[:2].tolist() == [[1, 0, 4], [2, 1, 5]] and np.isnan(y[2, 0]) and y[2, 1:].tolist() == [1, 6]


def test_a_tie_in_the_first_basket_goes_as_in_turkish():
    """Two halves of a first basket of the same size: the part whose Turkish label sorts later names it (Tops, Üst Giyim, over
    Outerwear, Dış Giyim; alphabetically it would be the other way round). Two receipts on the first day: the smaller Turkish store id
    (a store before the online channel, M… before ONL; alphabetically ONL comes before S…)."""
    con = duckdb.connect()
    receipts = pd.DataFrame([("R1", "2024-07-01", "C1", "store", "sale", "S002"), ("R2", "2024-07-01", "C1", "online", "sale", "ONL")],
                            columns=["receipt_id", "date", "customer_id", "channel", "receipt_type", "store_id"])
    lines = pd.DataFrame([("R1", "A", 1, 100, 0), ("R2", "B", 1, 100, 0)], columns=["receipt_id", "product_id", "units", "revenue", "discount_amount"])
    customers = pd.DataFrame([("C1", "2024-07-01", "25-34", "Female")], columns=["customer_id", "signup_date", "age_group", "gender"])
    products = pd.DataFrame([("A", "mid", 40, "Tops", "Basic"), ("B", "entry", 40, "Outerwear", "NOS")],
                            columns=["product_id", "price_segment", "cost_price", "category", "line"])
    for name, d in (("receipt", receipts), ("receipt_line", lines), ("customer", customers), ("product", products)):
        con.register(name, d)
    data.build_tables(con)
    k = data.table(con, ("2024-07-01", "2024-07-31")).iloc[0]
    assert (k.category, k.line, k.segment, k.store) == ("Tops", "NOS", "mid", "S002")


def test_every_arm_cell_and_state_has_a_name():
    assert set(report.SEGMENT_NAME) == set(c.SEGMENTS) and set(report.CHANNEL_NAME) == set(scenarios.CHANNELS)
    assert set(report.STATUS_NAME) == set(scenarios.STATUSES)
    assert set(scenarios.BASKET) == {f"{s}-{d}" for s in c.SEGMENTS for d in ("full", "discounted")}
    assert {"dice", "basket", "basket_contribution", "pieces", "dearest", "premium", "table", "tree", "spend", "table_came"} <= set(report.NAME)
    assert callable(analysis.main)
