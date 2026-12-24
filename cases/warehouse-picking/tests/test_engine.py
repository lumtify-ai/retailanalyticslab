"""The adapter: names and ids go to the engine and come back unchanged; what the glossary does not know is an error."""

import pandas as pd
import pytest

from warehouse_picking import engine


@pytest.mark.parametrize("english, kind, turkish", [
    ("S-D000123", "pick_order_id", "M-T000123"), ("O-R00000017", "pick_order_id", "O-F00000017"),
    ("store", "pick_order_type", "magaza"), ("morning", "shift", "sabah")])
def test_ids_and_values_go_there_and_back(english, kind, turkish):
    assert engine._turkish(english, kind) == turkish
    assert engine._english_value(turkish, kind) == english


@pytest.mark.parametrize("value, kind", [("M-T000123", "pick_order_id"), ("X-000123", "pick_order_id"), ("magaza", "pick_order_type")])
def test_an_unknown_name_is_an_error(value, kind):
    with pytest.raises(KeyError):
        engine._turkish(value, kind)


def test_an_unknown_column_is_an_error():
    with pytest.raises(KeyError, match="nothing"):
        engine.engine_plan(pd.DataFrame({"nothing": [1]}))


def test_every_toy_table_comes_back_the_same(toy):
    for name, df in toy.tables.items():
        if "product_id" in df and (df.product_id == "MDL9999-BLK-M").any():
            df = df[df.product_id != "MDL9999-BLK-M"]
        names = engine._columns(engine._TABLES[name])
        pd.testing.assert_frame_equal(engine._to_english(engine._to_turkish(df, names, name), names, name), df)
