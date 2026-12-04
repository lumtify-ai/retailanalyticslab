"""Every dataset figure in the two Foundations articles, computed from Lumoda v4.

The Turkish articles (`temeller/perakende-analitigi-nedir.mdx`,
`temeller/urun-hiyerarsisi.mdx`) state their figures in the text; the Turkish repo
has no script behind them. This module writes down what each figure counts and
computes it from the English dataset, so every number in the English articles comes
from a run in this repo. `tests/test_report.py` shows each one equals the number
printed in the Turkish article and the same SQL gives the same number on the Turkish
dataset.

    python report.py                  # writes output/report.json
    LUMODA_V4_DB=<path> python report.py

The SQL uses the English table, column and value names (glossary/). The few values a
query filters on are parameters (`Codes`), so the test can run the same SQL on the
Turkish tables with the Turkish values.

What the figures count
----------------------

"What is retail analytics?" (`what_is`) looks at the latest spring-summer season
(SS25):

    season window       first wave's launch_date .. exit_date (2025-02-10 .. 2025-08-25)
    season_options      options with product.season_code = SS25                 250
    season_skus         SKUs with product.season_code = SS25                    1,166
    stores_open         physical stores open through the whole window:
                        opening_date <= window start, no closing_date before
                        window end (S005 closed and S044 had not opened)          79
    season_mondays      stock snapshots (every Monday) inside the window,
                        both ends included                                        29
    monday_*            one ordinary Monday in mid-season: every product the
                        stores hold (this season's, continuity lines and
                        earlier seasons' leftovers), raw `stock` table
                          store-option pairs with units > 0                     14,457
                          store-SKU pairs with units > 0                        59,794
    season_store_options  the same store-option count summed over the
                        season's 29 Mondays                                     350,414
    sales_rows          rows of `sales` ("about 18 million")              17,960,852

The Monday is the author's pick, not a rule: the Turkish text says "an ordinary
Monday morning in mid-season" and gives its counts, and 2025-05-05 is the one Monday
of the season with exactly those counts (the 13th of 29; the test checks it is the
only one). It is a fixed date here, `MID_SEASON_MONDAY`.

"Product hierarchy" (`hierarchy`) looks at what is on sale in the current season,
AW25 (the latest season; the stock data end in it): products with season_code AW25
plus the continuity lines (season_code CONTINUITY: Basic and NOS).

    models, options, skus   148, 370, 1,678
    colours_per_model       options / models = 2.5
    five_size_options       options with five sizes (327); one_size_options: 43
    physical_stores         stores other than the online channel: 84
    sku_cells               skus x physical_stores = 140,952
    option_cells            options x physical_stores = 31,080
    size_sets               every size set with more than one size: 6, and its
                            sizes in size_order (1 = smallest .. 5)
    example                 the SKU the article reads, MDL0012-BLK-M

Broken pairs: the Turkish product hierarchy article says 528 (store, option) pairs
are broken in "today's stock snapshot". That figure was written for the v2 dataset
(Turkish commit 392fa5b, 2026-08-28, together with the v2 dataset page that gave the
same 528) and was not updated when the article moved to v4 (commit 0bf7d97). The
v2 query run on v4 (last snapshot, total units > 0, any of size orders 2-4 at zero)
gives 2,991 on both the English and the Turkish v4 data, and the English article
prints 2,991 (`broken_pairs`): the Turkish run's number on the dataset both
editions use. The Turkish article is stale, not the data.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_DB = REPO_ROOT / "data" / "output" / "en" / "lumoda-v4.duckdb"
OUTPUT = HERE / "output" / "report.json"

# "An ordinary Monday morning in mid-season" (see the module docstring).
MID_SEASON_MONDAY = date(2025, 5, 5)


@dataclass(frozen=True)
class Codes:
    """Values the queries filter on, in the language of the dataset being read."""

    online_store: str      # store.store_id of the online channel
    continuity: str        # product.season_code of the Basic and NOS lines
    example_sku: str       # the SKU the product hierarchy article reads


EN = Codes(online_store="ONL", continuity="CONTINUITY", example_sku="MDL0012-BLK-M")


def db_path() -> Path:
    return Path(os.environ.get("LUMODA_V4_DB") or DEFAULT_DB)


def connect(path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    path = Path(path) if path is not None else db_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Build the English dataset (cd data && "
            "python -m retail_lab_data.build_tr && python -m retail_lab_data.relabel) "
            "or point LUMODA_V4_DB at an English lumoda-v4.duckdb."
        )
    return duckdb.connect(str(path), read_only=True)


def _one(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None):
    row = con.execute(sql, params or []).fetchone()
    return row[0] if len(row) == 1 else row


def _day(value) -> date:
    return value.date() if hasattr(value, "date") else value


# --- What is retail analytics? ----------------------------------------------------


def latest_spring_summer(con) -> tuple[str, date, date]:
    """The latest SS season: its code, first launch and exit date."""
    code, start, end = con.execute(
        """
        select season_code, min(launch_date), max(exit_date)
        from season
        where season_code like 'SS%'
        group by season_code
        order by min(launch_date) desc
        limit 1
        """
    ).fetchone()
    return code, _day(start), _day(end)


def what_is(con, codes: Codes) -> dict:
    code, start, end = latest_spring_summer(con)
    options, skus = _one(
        con,
        "select count(distinct option_id), count(*) from product where season_code = ?",
        [code],
    )
    stores_open = _one(
        con,
        """
        select count(*) from store
        where store_id <> ?
          and opening_date <= ?
          and (closing_date is null or closing_date > ?)
        """,
        [codes.online_store, start, end],
    )
    # One row per Monday in the window: stocked store-option and store-SKU pairs.
    weekly = con.execute(
        """
        with option_level as (
            select s.date, s.store_id, p.option_id
            from stock s join product p using (product_id)
            where s.date between ? and ?
            group by all
            having sum(s.units) > 0
        ),
        options as (select date, count(*) as pairs from option_level group by date),
        skus as (
            select date, count(*) filter (where units > 0) as pairs
            from stock where date between ? and ? group by date
        )
        select o.date, o.pairs, k.pairs
        from options o join skus k using (date)
        order by o.date
        """,
        [start, end, start, end],
    ).fetchall()
    weekly = [(_day(d), o, k) for d, o, k in weekly]
    mondays = [d for d, _, _ in weekly]
    monday = {d: (o, k) for d, o, k in weekly}
    if MID_SEASON_MONDAY not in monday:
        raise ValueError(f"{MID_SEASON_MONDAY} is not a stock Monday of {code}")
    sales_rows = _one(con, "select count(*) from sales")
    return {
        "season_code": code,
        "season_start": start.isoformat(),
        "season_end": end.isoformat(),
        "season_options": options,
        "season_skus": skus,
        "stores_open": stores_open,
        "season_mondays": len(mondays),
        "mid_season_monday": MID_SEASON_MONDAY.isoformat(),
        "mid_season_monday_number": mondays.index(MID_SEASON_MONDAY) + 1,
        "monday_store_options": monday[MID_SEASON_MONDAY][0],
        "monday_store_skus": monday[MID_SEASON_MONDAY][1],
        "season_store_options": sum(o for _, o, _ in weekly),
        "sales_rows": sales_rows,
        "sales_rows_millions": round(sales_rows / 1_000_000),
        # Every Monday's counts, so the test can show the mid-season Monday is the
        # only one with the article's figures. Not printed in an article.
        "weekly": {d.isoformat(): [o, k] for d, o, k in weekly},
    }


# --- Product hierarchy ------------------------------------------------------------


def current_season(con) -> str:
    """The season whose first wave launched last (AW25)."""
    return _one(
        con,
        "select season_code from season group by season_code order by min(launch_date) desc limit 1",
    )


def hierarchy(con, codes: Codes) -> dict:
    season = current_season(con)
    on_sale = [season, codes.continuity]
    models, options, skus = _one(
        con,
        """
        select count(distinct model_code), count(distinct option_id), count(*)
        from product where season_code in (?, ?)
        """,
        on_sale,
    )
    size_counts = dict(
        con.execute(
            """
            select sizes, count(*) from (
                select option_id, count(*) as sizes
                from product where season_code in (?, ?) group by option_id)
            group by sizes
            """,
            on_sale,
        ).fetchall()
    )
    physical_stores = _one(con, "select count(*) from store where store_id <> ?", [codes.online_store])
    size_sets = {
        name: sizes
        for name, sizes in con.execute(
            """
            select size_set, list(size order by size_order)
            from (select distinct size_set, size, size_order from product)
            group by size_set
            having count(*) > 1
            order by size_set
            """
        ).fetchall()
    }
    size_orders = sorted(
        r[0]
        for r in con.execute(
            "select distinct size_order from product where size_set in (select unnest(?))",
            [list(size_sets)],
        ).fetchall()
    )
    example = con.execute(
        """
        select product_id, option_id, model_code, model_name, gender, category,
               subcategory, line, colour, size, size_set, size_order
        from product where product_id = ?
        """,
        [codes.example_sku],
    ).fetchone()
    if example is None:
        raise ValueError(f"{codes.example_sku} is not in product")
    example_keys = ["product_id", "option_id", "model_code", "model_name", "gender", "category",
                    "subcategory", "line", "colour", "size", "size_set", "size_order"]
    # A label that sits in several size sets at different places (1 = smallest).
    shared_labels = {}
    for name, sizes in size_sets.items():
        for i, size in enumerate(sizes, start=1):
            shared_labels.setdefault(size, {})[name] = i
    return {
        "season_code": season,
        "models": models,
        "options": options,
        "skus": skus,
        "colours_per_model": options / models,
        "five_size_options": size_counts.get(5, 0),
        "one_size_options": size_counts.get(1, 0),
        "physical_stores": physical_stores,
        "sku_cells": skus * physical_stores,
        "option_cells": options * physical_stores,
        "size_set_count": len(size_sets),
        "size_sets": size_sets,
        "size_orders": size_orders,
        "labels_in_several_sets": {
            label: where for label, where in shared_labels.items()
            if len({tuple(size_sets[s]) for s in where}) > 1
        },
        "example": dict(zip(example_keys, example)),
        "broken_pairs": broken_pairs(con),
    }


def broken_pairs(con) -> dict:
    """The Turkish article's broken-pair query (v2 dataset page) run on v4.

    The Turkish article's 528 came from v2; on v4 the same query gives the number
    the English article prints (see the module docstring)."""
    last = _day(_one(con, "select max(date) from stock"))
    pairs = _one(
        con,
        """
        select count(*) from (
            select s.store_id, p.option_id
            from stock s join product p using (product_id)
            where s.date = ?
            group by 1, 2
            having sum(s.units) > 0
               and count(*) filter (where s.units = 0 and p.size_order in (2, 3, 4)) > 0)
        """,
        [last],
    )
    return {"date": last.isoformat(), "pairs": pairs, "turkish_article_v2_figure": 528}


def report(con, codes: Codes = EN) -> dict:
    return {"what_is": what_is(con, codes), "hierarchy": hierarchy(con, codes)}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else None
    con = connect(path)
    result = report(con)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    w, h = result["what_is"], result["hierarchy"]
    print(f"what_is   {w['season_code']}: {w['season_options']:,} options, {w['season_skus']:,} SKUs, "
          f"{w['stores_open']} stores open, {w['season_mondays']} Mondays; "
          f"{w['mid_season_monday']}: {w['monday_store_options']:,} / {w['monday_store_skus']:,}; "
          f"season {w['season_store_options']:,}; sales rows {w['sales_rows']:,}")
    print(f"hierarchy {h['season_code']}+continuity: {h['models']} models, {h['options']} options, "
          f"{h['skus']:,} SKUs; {h['sku_cells']:,} / {h['option_cells']:,} cells; "
          f"{h['size_set_count']} size sets; broken pairs {h['broken_pairs']['pairs']:,}")
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
