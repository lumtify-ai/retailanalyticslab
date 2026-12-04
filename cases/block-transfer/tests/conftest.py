"""Mini Lumoda (v4 schema): 5 universe stores + 3 outside the universe + ONL, 3 options,
8 weeks of history + the decision-day snapshot.

The lost_sales table is deliberately ABSENT — the core cannot touch it (spec §2).
The fixture calls `views(c, DECISION)` and returns: tests can read the raw tables
(`stock`, `sales`...) as well as the clean `bt_*` views.
Expected values (the task 4-7 tests are locked to these numbers; the same as the v2
fixture's):
  rate:  SA-OPT1 0.5 · SB-OPT1 4.0 (returns netted) · SC-OPT1 1.0 (4 in-stock weeks)
         SD-OPT1 0.125 · SB-OPT2 3.0 · SC-OPT2 2.0 · SA-OPT2 rate 0.0 (in stock, no sales)
         · SD-OPT2 no row (phantom drops)
  decision-day stock: SA-OPT1 12 · SB-OPT1 5 (broken) · SD-OPT1 10 · SA-OPT2 8
         SB-OPT2 1 (broken) · SC-* 0
  broken: (SB,OPT1) and (SB,OPT2)
  STR:   SA-OPT1 0.25 · SB-OPT1 0.8 · SC-OPT1 1.0 · SA-OPT2 0.0 · SC-OPT2 1.0
  cooling: (SD,OPT1) — the 2025-12-22 shipment
  SE-OPT1 rate 2.0 · decision-day stock 5 · cover 2.5 · full set
Added with v4 (they do not change the v2 numbers):
  SA-OPT3    single size (`One Size`, order 1): stock 4, rate 0.25
  ONL        online sales rows (outside the universe; `store_id = 'ONL'`)
  SF         closed (`closing_date` < DECISION) · SG not open yet
  SH         being refurbished at the decision date (`store_event`); SE's refurbishment
             has ended, it stays in the universe
  duplicate  an exact copy of the 2025-11-03 sales row of SA-OPT1-3 → rate still 0.5
  phantom    SD-OPT2-3: a single Monday (2025-12-15), 2 units, no arrival, no sale
  capacity gap (peak − decision-day stock; peak = the largest store total of the 8
  weekly snapshots, universe and assortment filtered):
         SA peak 24 (12+8+4) · stock 24 → 0     SB peak 11 (5+6) · stock 6 → 5
         SC peak 8 (OPT1 3 + OPT2 5, first 4 weeks) · stock 0 → 8
         SD peak 10 (12 if the phantom 2 counted) · stock 10 → 0
         SE peak 5 · stock 5 → 0
  So that legitimate cells are not taken for phantom stock (assortment: a single
  snapshot + units > 0 = phantom), every SKU seen only on the decision day gets a
  0-unit row in WEEKS[0]; option totals do not change.

The Turkish edition's fixture (`vakalar/blok-transfer/tests/conftest.py`) with the
English schema and English labels; store ids MA..MH become SA..SH (store id prefix
M → S, glossary/codes.tsv).
"""
from datetime import date

import duckdb
import pytest

from block_transfer.core.data import views

DECISION = "2025-12-29"
WEEKS = ["2025-11-03", "2025-11-10", "2025-11-17", "2025-11-24",
         "2025-12-01", "2025-12-08", "2025-12-15", "2025-12-22"]


def _tables(c):
    c.execute("""create table store (store_id varchar, name varchar, city varchar, type varchar,
                 capacity bigint, opening_date timestamp, closing_date timestamp)""")
    c.execute("""create table store_event (store_id varchar, event varchar,
                 decision_date timestamp, event_date timestamp, event_end_date timestamp)""")
    c.execute("""create table product (product_id varchar, option_id varchar, model_name varchar,
                 subcategory varchar, line varchar, season_code varchar, size_set varchar,
                 size varchar, size_order bigint, list_price double, cost_price double)""")
    c.execute("create table sales (date timestamp, store_id varchar, product_id varchar, units bigint)")
    c.execute("create table stock (date timestamp, store_id varchar, product_id varchar, units bigint)")
    c.execute("""create table shipment (date timestamp, arrival_date timestamp, source varchar,
                 destination varchar, product_id varchar, units bigint, type varchar)""")


def _ship(c, day, destination, product_id, units):
    """Replenishment from the DC to `destination`; arrival date = date."""
    c.execute("insert into shipment values (?, ?, 'DC', ?, ?, ?, 'replenishment')",
              [day, day, destination, product_id, units])


def _build():
    c = duckdb.connect()
    _tables(c)

    c.execute("""insert into store values
        ('SA', 'Store A', 'Istanbul', 'High Street', 1000, '2020-01-01', NULL),
        ('SB', 'Store B', 'Istanbul', 'High Street', 1000, '2020-01-01', NULL),
        ('SC', 'Store C', 'Ankara', 'Outlet', 5000, '2020-01-01', NULL),
        ('SD', 'Store D', 'Ankara', 'High Street', 1000, '2020-01-01', NULL),
        ('SE', 'Store E', 'Izmir', 'High Street', 1000, '2020-01-01', NULL),
        ('SF', 'Store F', 'Izmir', 'High Street', 1000, '2020-01-01', '2025-12-01'),
        ('SG', 'Store G', 'Bursa', 'High Street', 1000, '2026-01-12', NULL),
        ('SH', 'Store H', 'Bursa', 'High Street', 1000, '2020-01-01', NULL),
        ('ONL', 'Online', NULL, 'Online', 0, '2020-01-01', NULL)""")
    c.execute("""insert into store_event values
        ('SF', 'closure', '2025-10-20', '2025-12-01', NULL),
        ('SG', 'opening', '2025-11-20', '2026-01-12', NULL),
        ('SH', 'refurbishment', '2025-11-24', '2025-12-15', '2026-01-19'),
        ('SE', 'refurbishment', '2025-05-05', '2025-06-02', '2025-07-07')""")

    # (option, line, size_set, number of sizes)
    for opt, line, set_, n in [("OPT1", "Basic", "Women's Alpha", 5),
                               ("OPT2", "Outlet", "Women's Alpha", 5),
                               ("OPT3", "Basic", "One Size", 1)]:
        for order in range(1, n + 1):
            size = "OS" if set_ == "One Size" else ["XS", "S", "M", "L", "XL"][order - 1]
            c.execute("insert into product values (?, ?, ?, 'T-shirt', ?, 'AW25', ?, ?, ?, 100.0, 40.0)",
                      [f"{opt}-{order}", opt, f"Model {opt}", line, set_, size, order])

    # --- the decision-day stock snapshot (SKU level; zero rows included) ---
    decision_stock = {
        ("SA", "OPT1"): [3, 2, 3, 2, 2],   # full set, 12
        ("SB", "OPT1"): [2, 0, 0, 0, 3],   # broken, 5
        ("SC", "OPT1"): [0, 0, 0, 0, 0],
        ("SD", "OPT1"): [2, 2, 2, 2, 2],   # full set, 10
        ("SA", "OPT2"): [2, 1, 2, 1, 2],   # full set, 8
        ("SB", "OPT2"): [1, 0, 0, 0, 0],   # broken, 1
        ("SC", "OPT2"): [0, 0, 0, 0, 0],
        ("SE", "OPT1"): [1, 1, 1, 1, 1],   # full set, 5 — sells fast, cover 2.5
        ("SA", "OPT3"): [4],               # single size, 4
        ("SH", "OPT1"): [2, 2, 2, 2, 2],   # being refurbished: outside the universe
    }
    for (m, opt), units in decision_stock.items():
        for order, n in enumerate(units, start=1):
            c.execute("insert into stock values (?, ?, ?, ?)", [DECISION, m, f"{opt}-{order}", n])
            if order > 1:
                # a legitimate cell must not count as phantom: a 0-unit row in an early
                # week (2 snapshots), the option total does not change
                c.execute("insert into stock values (?, ?, ?, 0)", [WEEKS[0], m, f"{opt}-{order}"])

    # --- the stock snapshots of the past 8 weeks (the option total on one SKU) ---
    past_stock = {("SA", "OPT1"): 12, ("SB", "OPT1"): 5, ("SD", "OPT1"): 10,
                  ("SA", "OPT2"): 8, ("SB", "OPT2"): 6, ("SC", "OPT2"): 5,
                  ("SE", "OPT1"): 5, ("SA", "OPT3"): 4, ("SH", "OPT1"): 10}
    for week in WEEKS:
        for (m, opt), n in past_stock.items():
            c.execute("insert into stock values (?, ?, ?, ?)", [week, m, f"{opt}-1", n])
        # SC-OPT1 in stock in the first 4 weeks only
        sc1 = 3 if week in WEEKS[:4] else 0
        c.execute("insert into stock values (?, ?, 'OPT1-1', ?)", [week, "SC", sc1])

    # --- stock of the stores outside the universe (SF closed, SG not open yet) ---
    for week in WEEKS[:4]:
        c.execute("insert into stock values (?, 'SF', 'OPT1-1', 6)", [week])
    c.execute("insert into stock values (?, 'SG', 'OPT1-1', 10)", [DECISION])

    # --- phantom: a SKU outside SD's assortment, a single Monday, 2 units, no arrival, no sale ---
    c.execute("insert into stock values ('2025-12-15', 'SD', 'OPT2-3', 2)")

    # --- sales (dated on the week's Monday) ---
    for week in ["2025-11-03", "2025-11-17", "2025-12-01", "2025-12-15"]:
        c.execute("insert into sales values (?, 'SA', 'OPT1-3', 1)", [week])   # rate 0.5
    # duplicate record: an exact copy of the 2025-11-03 row (clean_sales drops it)
    c.execute("insert into sales values ('2025-11-03', 'SA', 'OPT1-3', 1)")
    for week in WEEKS:                                                         # SB-OPT1: 4/week
        if week == "2025-12-08":
            c.execute("insert into sales values (?, 'SB', 'OPT1-3', 5)", [week])
            c.execute("insert into sales values (?, 'SB', 'OPT1-3', -1)", [week])  # return
        else:
            c.execute("insert into sales values (?, 'SB', 'OPT1-3', 4)", [week])
    for week in WEEKS[:4]:                                                     # SC-OPT1: 1 in each of 4 in-stock weeks
        c.execute("insert into sales values (?, 'SC', 'OPT1-2', 1)", [week])
    c.execute("insert into sales values ('2025-11-03', 'SD', 'OPT1-1', 1)")    # rate 0.125
    for week in WEEKS:
        c.execute("insert into sales values (?, 'SB', 'OPT2-1', 3)", [week])  # rate 3
        c.execute("insert into sales values (?, 'SC', 'OPT2-1', 2)", [week])  # rate 2
        c.execute("insert into sales values (?, 'SE', 'OPT1-2', 2)", [week])  # rate 2.0
    for week in ["2025-11-03", "2025-12-01"]:
        c.execute("insert into sales values (?, 'SA', 'OPT3-1', 1)", [week])  # rate 0.25
    # outside the universe: online (sells every SKU), closed SF, refurbishing SH
    for week in WEEKS:
        c.execute("insert into sales values (?, 'ONL', 'OPT1-3', 7)", [week])
        c.execute("insert into sales values (?, 'ONL', 'OPT2-1', 5)", [week])
    c.execute("insert into sales values ('2025-11-10', 'SF', 'OPT1-1', 2)")
    c.execute("insert into sales values ('2025-12-08', 'SH', 'OPT1-1', 3)")

    # --- shipments (STR denominators + cooling); arrival date = date ---
    _ship(c, "2025-10-06", "SA", "OPT1-1", 16)   # STR 4/16
    _ship(c, "2025-10-06", "SB", "OPT1-1", 40)   # STR 32/40
    _ship(c, "2025-10-06", "SC", "OPT1-1", 4)    # STR 4/4
    _ship(c, "2025-10-06", "SA", "OPT2-1", 8)    # STR 0/8
    _ship(c, "2025-10-06", "SC", "OPT2-1", 16)   # STR 16/16
    _ship(c, "2025-12-22", "SD", "OPT1-1", 5)    # COOLING
    _ship(c, "2025-10-06", "SE", "OPT1-1", 20)   # STR 16/20
    _ship(c, "2025-10-06", "SA", "OPT3-1", 8)
    # shipments to stores outside the universe
    _ship(c, "2025-10-06", "SF", "OPT1-1", 12)
    _ship(c, "2025-12-22", "SG", "OPT1-1", 10)
    _ship(c, "2025-10-06", "SH", "OPT1-1", 10)

    views(c, date.fromisoformat(DECISION))
    return c


@pytest.fixture
def con():
    return _build()


@pytest.fixture
def con_later():
    """`con` + sales, arrivals and a stock snapshot after the decision (decision + 1 week).

    A SEPARATE connection (not the same object as `con`): to lock that the core does
    not look past the decision date (task 4), the outputs of the two connections are
    compared. The views put no date limit; these rows show in `bt_*`. An arrival after
    the decision reaches the donor (SA-OPT1) itself too: an unbounded cooling query
    would drop it as a donor."""
    con = _build()
    later = "2026-01-05"
    con.execute("insert into shipment values (?, ?, 'DC', 'SA', 'OPT1-1', 6, 'replenishment')",
                [later, later])
    con.execute("insert into sales values (?, 'SA', 'OPT1-3', 9)", [later])
    con.execute("insert into sales values (?, 'SB', 'OPT1-3', 9)", [later])
    con.execute("insert into shipment values (?, ?, 'DC', 'SB', 'OPT1-1', 20, 'replenishment')",
                [later, later])
    for opt in ("OPT1", "OPT2"):
        for order in range(1, 6):
            con.execute("insert into stock values (?, 'SB', ?, 4)", [later, f"{opt}-{order}"])
    return con


@pytest.fixture
def con_with_loss(con):
    """`con` + a lost_sales table.

    The core fixture (`con`) deliberately LACKS this table: that is how the core's not
    touching it is locked (spec §2). The evaluation layer must read it; the yardstick
    comes from there. The two fixtures keep this separation.
    """
    con.execute(
        "create table lost_sales (date timestamp, store_id varchar, "
        "product_id varchar, lost_units bigint)"
    )
    con.execute("insert into lost_sales values ('2025-12-01', 'SB', 'OPT1-3', 12)")
    con.execute("insert into lost_sales values ('2025-12-01', 'SC', 'OPT2-2', 6)")
    con.execute("insert into lost_sales values ('2025-12-01', 'SD', 'OPT2-1', 2)")
    return con
