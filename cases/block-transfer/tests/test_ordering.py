"""The case's canonical order (`block_transfer.ordering`) puts English ids in the Turkish
edition's order, the order the Turkish case sorted and grouped by."""

import pandas as pd
import pytest
from retail_lab_data import glossary

from block_transfer import ordering

G = glossary.load()

# Turkish ids whose text order differs once translated: colour codes (YSL → GRN sorts
# before IND in English text), sizes inside SKU ids, and store ids around ONL.
TR_OPTIONS = ["MDL0544-IND", "MDL0544-YSL", "MDL0551-EKR", "MDL0551-HAK", "MDL0554-BRD",
              "MDL0557-SYH", "MDL0603-YSL", "MDL0603-BEJ"]
TR_PRODUCTS = ["MDL0673-HAK-L", "MDL0673-HAK-M", "MDL0673-HAK-S", "MDL0673-HAK-XL",
               "MDL0673-HAK-XXL", "MDL0673-SYH-S", "MDL0673-BEJ-M"]
TR_STORES = ["M001", "M018", "M071", "M084", "ONL"]


def _en(kind, values):
    return [G.id(kind, v) for v in values]


@pytest.mark.parametrize("kind, values", [("option_id", TR_OPTIONS),
                                          ("product_id", TR_PRODUCTS),
                                          ("store_id", TR_STORES)])
def test_sorted_ids_follow_the_turkish_text_order(kind, values):
    column = {"store_id": "donor"}.get(kind, kind)
    english = ordering.sorted_ids(column, _en(kind, values))
    assert english == _en(kind, sorted(values))
    # and the English text order would not
    if kind != "store_id":
        assert sorted(_en(kind, values)) != english


def test_sort_frame_ids_canonical_other_columns_by_value():
    tr = pd.DataFrame({"donor": ["M018", "M001", "M018", "M001"],
                       "option_id": ["MDL0544-YSL", "MDL0544-IND", "MDL0544-IND", "MDL0544-YSL"],
                       "w": [1.0, 2.0, 2.0, 1.0]})
    en = tr.assign(donor=_en("store_id", tr.donor), option_id=_en("option_id", tr.option_id))
    expected = tr.sort_values(["w", "donor", "option_id"], ascending=[False, True, True])
    got = ordering.sort(en, ["w", "donor", "option_id"], ascending=[False, True, True])
    assert list(got.index) == list(expected.index)


def test_sort_handles_categoricals_and_is_stable():
    df = pd.DataFrame({"receiver": pd.Categorical(["S002", "S001", "S002"],
                                                  categories=["S002", "S001"]),
                       "k": [1, 2, 3]})
    got = ordering.sort(df, "receiver")
    assert list(got.k) == [2, 1, 3]      # canonical, not category order; ties keep row order


def test_groups_in_canonical_order_rows_in_original_order():
    df = pd.DataFrame({"donor": ["S002", "S001", "S002", "S001"],
                       "option_id": ["MDL0544-GRN", "MDL0544-GRN", "MDL0544-IND", "MDL0544-IND"],
                       "v": [0, 1, 2, 3]})
    keys = [k for k, _ in ordering.groups(df, ["donor", "option_id"])]
    assert keys == [("S001", "MDL0544-IND"), ("S001", "MDL0544-GRN"),
                    ("S002", "MDL0544-IND"), ("S002", "MDL0544-GRN")]
    single = ordering.groups(df, "donor")
    assert [k for k, _ in single] == ["S001", "S002"]
    assert list(single[0][1].v) == [1, 3]


def test_groups_observed_only_for_categoricals():
    df = pd.DataFrame({"receiver": pd.Categorical(["S001"], categories=["S001", "S002"]),
                       "v": [1]})
    assert [k for k, _ in ordering.groups(df, "receiver")] == ["S001"]
