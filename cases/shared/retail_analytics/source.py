"""Reads the published Lumoda v4 data and builds views that drop the dirty records.

The estimators read only the published tables (the English `lumoda-v4.duckdb`; the
environment variable `LUMODA_V4_DB` overrides the path). They never touch the hidden
truth (`perakende_veri`, the generator); that is the referee's job alone.

Two views resolve two dirty records (v4 README, "Dirty records"):

    clean_sales  duplicated sales row (the second copy of an identical row is
                 dropped; the engine writes one sales row per cell-day)
    assortment   phantom stock (Monday stock on a SKU outside the store's
                 assortment): assortment = destinations of arrived shipments + cells
                 with sales + `stock` cells − phantom + `ONL` for every SKU;
                 phantom = a cell with no arrival, no sale, a single Monday snapshot
                 and units > 0 (details in `assortment_cells`)

Free-of-charge sales (`revenue` 0) are not dropped here: the units are real; only a
price analysis needs care with them.
"""

import os
from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = Path(
    os.environ.get("LUMODA_V4_DB") or REPO_ROOT / "data" / "output" / "en" / "lumoda-v4.duckdb")

BUILD = "cd data && python -m retail_lab_data.build_tr && python -m retail_lab_data.relabel"


def connect(path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Read-only connection to the v4 DuckDB file."""
    path = Path(path) if path is not None else DEFAULT_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Build the English dataset ({BUILD}) "
            "or point LUMODA_V4_DB at an English lumoda-v4.duckdb."
        )
    return duckdb.connect(str(path), read_only=True)


def clean_sales(con: duckdb.DuckDBPyConnection) -> str:
    """Creates the `clean_sales` view and returns its name.

    The second copy of identical rows is dropped. Return rows (negative units) and
    free-of-charge sales stay."""
    con.execute("create or replace temp view clean_sales as select distinct * from sales")
    return "clean_sales"


def assortment_cells(con: duckdb.DuckDBPyConnection) -> str:
    """Creates the `assortment` view and returns its name.

    Columns: `store_id`, `product_id` (both VARCHAR). The assortment is the union of:

    1. Store × SKU pairs that received at least one shipment to that store with an
       arrival date (shipments still in transit and one-sided transfers do not count).
    2. Physical store × SKU pairs with sales. Continuity stock allocated before the
       window (its shipment is not in the window) enters here; in the real v4 that is
       9,460 cells, 39,903 units.
    3. Pairs seen in `stock`, PHANTOM stock excluded.
    4. `ONL` for every SKU (online sells the whole catalogue).

    Phantom stock: a single Monday snapshot with units > 0 in a cell that never had
    an arrival or a sale (README: 1-3 units, `in_stock_days` 7). In the real v4 this
    signature holds exactly 150 cells, the README's 150; real cells left over from
    before the window that never sell show on more than one Monday, so they do not
    collide."""
    con.execute("""
        create or replace temp view assortment as
        with arrived as (
            select distinct destination::varchar as store_id, product_id::varchar as product_id
            from shipment
            where arrival_date is not null and destination::varchar <> 'DC'),
        sold as (
            select distinct store_id::varchar as store_id, product_id::varchar as product_id
            from sales where store_id::varchar <> 'ONL'),
        snapshots as (
            select store_id::varchar as store_id, product_id::varchar as product_id,
                   count(*) as n, max(units) as most
            from stock group by 1, 2),
        phantom as (
            select f.store_id, f.product_id from snapshots f
            where f.n = 1 and f.most > 0
              and not exists (select 1 from arrived v
                              where v.store_id = f.store_id and v.product_id = f.product_id)
              and not exists (select 1 from sold s
                              where s.store_id = f.store_id and s.product_id = f.product_id))
        select store_id, product_id from arrived
        union select store_id, product_id from sold
        union select f.store_id, f.product_id from snapshots f
              where not exists (select 1 from phantom h
                                where h.store_id = f.store_id and h.product_id = f.product_id)
        union select 'ONL', product_id::varchar from product
    """)
    return "assortment"
