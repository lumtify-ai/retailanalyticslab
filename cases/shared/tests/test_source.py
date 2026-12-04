"""source.py: read-only connection, duplicate removal, assortment cells."""

import pytest

from retail_analytics import source


def test_connect_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="lumoda-v4.duckdb"):
        source.connect(tmp_path / "missing.duckdb")


def test_duplicated_sale_is_dropped(toy_con):
    # the toy sales table holds (2025-01-07, S001, MDL0001-BLK-M, 2, ...) twice
    raw = toy_con.execute(
        "select count(*) from sales where date='2025-01-07' and store_id='S001' "
        "and product_id='MDL0001-BLK-M' and units>0").fetchone()[0]
    assert raw == 2
    name = source.clean_sales(toy_con)
    n = toy_con.execute(f"select count(*) from {name} where date='2025-01-07' "
                        "and store_id='S001' and product_id='MDL0001-BLK-M' and units>0"
                        ).fetchone()[0]
    assert n == 1


def test_clean_sales_leaves_other_rows_alone(toy_con):
    name = source.clean_sales(toy_con)
    raw = toy_con.execute("select count(*) from sales").fetchone()[0]
    clean = toy_con.execute(f"select count(*) from {name}").fetchone()[0]
    assert raw - clean == 1


def test_phantom_stock_not_in_assortment(toy_con):
    # S002 × MDL0001-BLK-L: a stock row, never a shipment
    present = toy_con.execute(
        "select count(*) from stock where store_id='S002' and product_id='MDL0001-BLK-L'"
    ).fetchone()[0]
    assert present > 0
    name = source.assortment_cells(toy_con)
    assert ("S002", "MDL0001-BLK-L") not in set(
        toy_con.execute(f"select store_id, product_id from {name}").fetchall())


def test_assortment_real_cells_and_online(toy_con):
    name = source.assortment_cells(toy_con)
    cells = set(toy_con.execute(f"select store_id, product_id from {name}").fetchall())
    assert ("S001", "MDL0001-BLK-M") in cells
    # ONL for every SKU
    for s in ("S", "M", "L"):
        assert ("ONL", f"MDL0001-BLK-{s}") in cells
    # a shipment to the DC (destination DC) makes no assortment cell
    assert not any(m == "DC" for m, _ in cells)


def test_assortment_cells_without_arrival_or_sale(toy_con):
    """Cells without an arrival or a sale: only a single snapshot with units > 0 is a
    phantom. The cells are in S003 (the base scenario is untouched)."""
    toy_con.execute("""
        insert into stock values
          ('2025-01-06', 'S003', 'MDL0001-BLK-S', 2, 7),   -- (a) two Mondays, units > 0
          ('2025-01-13', 'S003', 'MDL0001-BLK-S', 2, 7),
          ('2025-01-06', 'S003', 'MDL0001-BLK-M', 0, 0),   -- (b) one snapshot, units 0
          ('2025-01-06', 'S003', 'MDL0001-BLK-L', 3, 7),   -- (c) one snapshot, units > 0 + a sale
          ('2025-01-06', 'S003', 'MDL0001-BLK-XL', 3, 7);  -- (d) phantom: one snapshot, units > 0
        insert into sales values ('2025-01-08', 'S003', 'MDL0001-BLK-L', 1, 250, 0, NULL)""")
    assert toy_con.execute(
        "select count(*) from shipment where destination = 'S003'").fetchone()[0] == 0
    name = source.assortment_cells(toy_con)
    cells = set(toy_con.execute(f"select store_id, product_id from {name}").fetchall())
    assert ("S003", "MDL0001-BLK-S") in cells        # (a) several snapshots: real
    assert ("S003", "MDL0001-BLK-M") in cells        # (b) units 0: cannot be a phantom
    assert ("S003", "MDL0001-BLK-L") in cells        # (c) it has a sale: real
    assert ("S003", "MDL0001-BLK-XL") not in cells   # (d) phantom
    assert ("S002", "MDL0001-BLK-L") not in cells    # the base scenario's phantom


def test_assortment_ignores_shipments_that_never_arrived(toy_con):
    # a shipment with an empty arrival_date (one-sided transfer / in transit) does not
    # put the cell in the assortment
    toy_con.execute(
        "insert into shipment values ('2025-01-08', NULL, 'S001', 'S002', 'MDL0001-BLK-L', 1, "
        "'manual_transfer', NULL)")
    name = source.assortment_cells(toy_con)
    assert ("S002", "MDL0001-BLK-L") not in set(
        toy_con.execute(f"select store_id, product_id from {name}").fetchall())


@pytest.mark.data
def test_real_v4_duplicate_count(v4_con):
    # README: 200 duplicated sales rows
    raw = v4_con.execute("select count(*) from sales").fetchone()[0]
    clean = v4_con.execute(f"select count(*) from {source.clean_sales(v4_con)}").fetchone()[0]
    assert raw - clean == 200


@pytest.mark.data
def test_real_v4_phantom_stock_not_in_assortment(v4_con):
    # README: 150 phantom stock rows (Monday stock on a SKU outside the assortment)
    name = source.assortment_cells(v4_con)
    n = v4_con.execute(
        f"select count(*) from stock s anti join {name} c "
        "on s.store_id::varchar = c.store_id and s.product_id::varchar = c.product_id"
    ).fetchone()[0]
    assert n == 150
