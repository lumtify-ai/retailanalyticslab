"""The scorecard and the selection do not see the hidden profile; a record after the decision does not change what is known."""

import subprocess
import sys

import duckdb
import pandas as pd
import pytest


def test_the_selection_does_not_see_the_referee():
    code = ("import sys, supplier_performance.data, supplier_performance.scorecard, supplier_performance.selection;"
            "print([m for m in sys.modules if m in ('supplier_performance.referee', 'supplier_performance.engine') or m.startswith(('perakende_veri', 'initial_allocation'))])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


@pytest.mark.data
def test_what_comes_after_the_decision_does_not_change_what_is_known():
    from supplier_performance import constants as c
    from supplier_performance import data, selection

    main = data.connect()
    path = main.execute("SELECT path FROM duckdb_databases() WHERE path IS NOT NULL LIMIT 1").fetchone()[0]
    con = duckdb.connect()
    con.execute(f"ATTACH '{path}' AS v (READ_ONLY)")
    for t in ("supplier", "product", "season", "sales", "purchase_order", "quality_control"):
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM v.{t}")
    a = selection.learn(con)
    T = c.DECISION_DATE
    con.execute(f"UPDATE sales SET units = units * 3, revenue = revenue * 2 WHERE date >= DATE '{T}'")
    con.execute(f"UPDATE quality_control SET defective = defective + 100 WHERE delivery_date >= DATE '{T}'")
    con.execute(f"""UPDATE purchase_order SET actual_delivery = actual_delivery + INTERVAL 5 DAY, units = units * 2
                    WHERE order_date >= DATE '{T}'""")
    con.execute(f"""UPDATE product SET cost_price = cost_price * 2 WHERE option_id NOT IN
                    (SELECT option_id FROM v.purchase_order WHERE order_date < DATE '{T}')""")
    b = selection.learn(con)
    pd.testing.assert_frame_equal(a.scorecard, b.scorecard)
    pd.testing.assert_frame_equal(a.models, b.models)
    pd.testing.assert_frame_equal(a.speed, b.speed)
    assert a.late == pytest.approx(b.late, rel=1e-12) and (a.price.index == b.price.index).all()
