"""`story` tests: a small v4 world built by hand.

The world has one known candidate (OA) and one cheap miss for each of the six
criteria; each miss fails a single criterion only. The daily and loss tables (`daily`,
`loss`) and the DuckDB tables (`store`, `product`, `purchase_order`) are built from this
dictionary; the `choice()` tests write the same world to parquet + a DuckDB file.

Day T = 2025-03-10 (the story day), E = 2025-03-05 (a loss day inside the period).
Every SKU's last in-stock day at the DC is E - 1 (period E .. T - 1, 5 days); the DC
is empty on T - 1 and full on T. A separate loss row on 2025-01-04 (before the period)
carries the "old" loss.
"""

import duckdb
import pandas as pd
import pytest
from conftest import shared_fixture, write_tables

from stockout import story

T = pd.Timestamp("2025-03-10")
E = pd.Timestamp("2025-03-05")
DAY = pd.Timedelta(days=1)

FIXTURE = shared_fixture()

# store_id -> (city, type)
# S1, S3 in Veli's region (outside Istanbul); S2 in Istanbul (Ali's region, criterion 2 fails)
STORES = {"S1": ("Ankara", "Mall"), "S3": ("Izmir", "High Street"), "S2": ("Istanbul", "Mall"),
          "ONL": ("Istanbul", "Online")}
SIZES = (("S", 1), ("M", 2), ("L", 3))


OLD_DAY = pd.Timestamp("2025-01-04")


def _option(name, *, gender="Men", store="S1", oos=("S", "M"), order="late_yesterday",
            cause="supply", loss_t=1.5, earlier=10.0, earlier_day=E, old=0.0,
            last_stock=None, line="Basic"):
    """An option's part of the world.

    oos          sizes `out_of_stock` on day T (the others `in_stock`)
    order        late_yesterday (late on T-1) | late_day_before (late on T-2) |
                 on_time (on T-1 on the planned day) | none
    cause        the cause of size `S` only among the `out_of_stock` sizes; `M` always supply
    loss_t       every `out_of_stock` size's loss on day T (may be 0)
    earlier      this option's one-row loss in S2 on `earlier_day` (inside the period)
    old          the same option's loss in S2 on 2025-01-04 (long before the period)
    last_stock   {size: last in-stock day at the DC}; by default all E - 1
    """
    last_stock = {b: E - DAY for b, _ in SIZES} | (last_stock or {})
    return dict(name=name, gender=gender, store=store, oos=oos, order=order,
                cause=cause, loss_t=loss_t, earlier=earlier, earlier_day=earlier_day,
                old=old, last_stock=last_stock, line=line)


# The known candidate (cumulative 10) and the second (cumulative 2): the order is tested.
OA = _option("OA", line="Collection")
OB = _option("OB", gender="Unisex", store="S3", earlier=2.0)
# Those that miss a single criterion only
WOMEN = _option("WOMEN", gender="Women")                         # 1
IST = _option("IST", store="S2")                                 # 2 (Ali's region)
ONLINE = _option("ONLINE", store="ONL")                          # 2 (online is not physical)
SINGLE = _option("SINGLE", oos=("S",))                           # 3
EARLIER = _option("EARLIER", order="late_day_before")            # 4
ON_TIME = _option("ONTIME", order="on_time")                     # 4
PLANNING = _option("PLANNING", cause="planning")                 # 5
ZERO = _option("ZERO", loss_t=0.0)                               # 5 (no loss)
NOT_YET = _option("NOTYET", earlier=0.4, loss_t=50.0)            # 6 (day T does not count)
OLD_BIG = _option("OLDBIG", earlier=0.4, old=5000.0)             # 6 (the old loss does not count)
ALL_MISSES = [WOMEN, IST, ONLINE, SINGLE, EARLIER, ON_TIME, PLANNING, ZERO, NOT_YET, OLD_BIG]


def _product_id(name, size):
    return f"{name}-{size}"


def world(options):
    """(table dictionary, daily, loss) — daily/loss in the same form as in parquet."""
    products, orders, daily, loss, dc = [], [], [], [], []
    for s in options:
        name = s["name"]
        for size, rank in SIZES:
            u = _product_id(name, size)
            products.append((u, name, f"M-{name}", f"Model {name}", f"{name} {size}", "Lumoda",
                             s["gender"], "Tops", "Shirt", s["line"], "AW24", 1, "Black",
                             "BLK", "Men's Alpha", size, rank, "cotton", "regular", "plain",
                             "collar", "neckline", "mid", 100.0, 250.0, "2024-11-04", None, "SUP01"))
            if size in s["oos"]:
                daily.append((T, s["store"], u, name, "out_of_stock"))
                cause = s["cause"] if size == "S" else "supply"
                loss.append((T, s["store"], u, name, "out_of_stock", s["loss_t"], cause))
            else:
                daily.append((T, s["store"], u, name, "in_stock"))
            # an earlier loss (elsewhere in the chain): one row per option
            if size == "S":
                loss.append((s["earlier_day"], "S2", u, name, "out_of_stock", s["earlier"], "allocation"))
                daily.append((s["earlier_day"], "S2", u, name, "out_of_stock"))
                if s["old"]:
                    loss.append((OLD_DAY, "S2", u, name, "out_of_stock", s["old"], "allocation"))
            # DC: empty after the last in-stock day, goods delivered on T
            ds = s["last_stock"][size]
            dc += [(ds - 10 * DAY, u, 5), (ds, u, 5), (T, u, 100)]
            dc += [(g, u, 0) for g in pd.date_range(ds + DAY, T - DAY, freq="D")]
            # orders: on the same dates for every size
            if s["order"] != "none":
                if s["order"] == "late_day_before":
                    planned, actual = T - 5 * DAY, T - 2 * DAY
                elif s["order"] == "on_time":
                    planned, actual = T - DAY, T - DAY
                else:
                    planned, actual = T - 3 * DAY, T - DAY
                orders.append((f"PO-{u}", "repeat", name, u, "SUP01", T - 40 * DAY, planned,
                               actual, 100))
    tables = {name: FIXTURE.empty(name) for name in FIXTURE._SCHEMA}
    tables["store"] = FIXTURE.fill("store", [
        (m, f"Store {m}", city, "Marmara", 41.0, 29.0, kind, 400, 1, 5000, "2015-01-01", None)
        for m, (city, kind) in STORES.items()])
    tables["product"] = FIXTURE.fill("product", products)
    tables["purchase_order"] = FIXTURE.fill("purchase_order", orders)
    tables["dc_stock"] = FIXTURE.fill("dc_stock", dc)

    def frame(rows, columns):
        df = pd.DataFrame(rows, columns=columns)
        for c in ("store_id", "product_id", "option_id", "day_state"):
            df[c] = df[c].astype("category")
        return df

    daily = frame(daily, ["date", "store_id", "product_id", "option_id", "day_state"])
    loss = frame(loss, ["date", "store_id", "product_id", "option_id", "day_state", "lost_sales",
                        "cause"])
    loss["cause"] = loss["cause"].astype("category")
    return tables, daily, loss


@pytest.fixture
def build():
    """build(options) -> (con, daily, loss); the connections close at the end of the test."""
    open_ = []

    def _build(options):
        tables, daily, loss = world(options)
        con = FIXTURE.toy_connect(tables)
        open_.append(con)
        return con, daily, loss

    yield _build
    for con in open_:
        con.close()


def _files(tmp_path, options):
    """An output directory + a DuckDB file for `choice()`."""
    tables, daily, loss = world(options)
    output = tmp_path / "output"
    output.mkdir()
    daily.to_parquet(output / "daily.parquet", index=False)
    loss.to_parquet(output / "lost_sales_simple.parquet", index=False)
    db = tmp_path / "lumoda-v4.duckdb"
    write_tables(tables, db)
    return output, db


# ---------------------------------------------------------------- criteria

def test_criteria_met(build):
    con, daily, loss = build([OB, *ALL_MISSES, OA])
    a = story.candidates(con, daily, loss)
    # only two candidates: the known one first because its period loss is larger
    assert list(a["option_id"]) == ["OA", "OB"]
    first = a.iloc[0]
    assert first["store_id"] == "S1" and first["date"] == T
    assert (first["product_id_ali"], first["product_id_veli"]) == ("OA-S", "OA-M")   # smaller size_order → Ali
    assert first["period_loss"] == pytest.approx(10.0)                               # day T does not count
    assert first["cumulative_loss"] == pytest.approx(10.0)
    assert first["period_start"] == E and first["period_days"] == 5                  # E .. T-1
    assert (first["line"], first["model_name"], first["colour"]) == ("Collection", "Model OA", "Black")
    assert first["dc_arrival"] == T - DAY
    assert first["actual_delivery_ali"] == T - DAY
    assert first["planned_delivery_ali"] == T - 3 * DAY
    assert first["actual_delivery_veli"] == T - DAY
    assert a.iloc[1]["period_loss"] == pytest.approx(2.0)
    assert a.iloc[1]["store_id"] == "S3"


@pytest.mark.parametrize("miss", ALL_MISSES, ids=lambda s: s["name"])
def test_each_miss_fails_one_criterion(build, miss):
    """On its own every option other than OA is not a candidate of the strict search."""
    con, daily, loss = build([miss])
    assert story.candidates(con, daily, loss).empty


@pytest.mark.parametrize("miss, dropped", [
    (WOMEN, 1), (IST, 2), (ONLINE, 2), (SINGLE, 3), (EARLIER, 4), (ON_TIME, 4),
    (PLANNING, 5), (ZERO, 5), (NOT_YET, 6), (OLD_BIG, 6)],
    ids=lambda x: x["name"] if isinstance(x, dict) else x)
def test_miss_is_a_candidate_only_when_its_criterion_is_relaxed(build, miss, dropped):
    con, daily, loss = build([miss])
    a = story.candidates(con, daily, loss, relax=(dropped,))
    assert list(a["option_id"]) == [miss["name"]]


def test_big_old_loss_but_small_period_sorts_lower(build):
    """An option with a very large lifetime loss but 3 units lost in this period sorts
    below one that lost 10 units in this period (the old cumulative loss does not enter
    the order)."""
    small = _option("BIGOLD", old=5000.0, earlier=3.0, earlier_day=T - 2 * DAY,
                    last_stock={b: T - 3 * DAY for b, _ in SIZES})
    con, daily, loss = build([small, OB, OA])
    a = story.candidates(con, daily, loss)
    assert list(a["option_id"]) == ["OA", "BIGOLD", "OB"]
    k = a[a["option_id"] == "BIGOLD"].iloc[0]
    assert k["cumulative_loss"] == pytest.approx(5003.0)    # the old criterion would put BIGOLD first
    assert k["period_loss"] == pytest.approx(3.0)
    assert (k["period_start"], k["period_days"]) == (T - 2 * DAY, 2)


def test_period_starts_with_the_later_in_stock_day_of_the_two_skus(build):
    """S's last in-stock day at the DC is T-3, M's E-1: the period starts on T-2; the 10
    units on E fall outside it, and with a period loss of 0 criterion 6 fails."""
    mixed = _option("MIXED", last_stock={"S": T - 3 * DAY, "M": E - DAY})
    con, daily, loss = build([mixed])
    assert story.candidates(con, daily, loss).empty
    a = story.candidates(con, daily, loss, relax=(6,))
    assert a.iloc[0]["period_start"] == T - 2 * DAY and a.iloc[0]["period_days"] == 2
    assert a.iloc[0]["period_loss"] == pytest.approx(0.0)
    assert a.iloc[0]["cumulative_loss"] == pytest.approx(10.0)


def test_no_dc_stock_starts_the_period_at_the_dc_records_start(build):
    """For SKUs never in stock the period starts on the DC record's first day."""
    never = _option("NOSTOCK", earlier=3.0)
    con, daily, loss = build([never, OA])
    con.execute("update dc_stock set units = 0 where product_id like 'NOSTOCK-%'")
    a = story.candidates(con, daily, loss)
    first_dc = pd.Timestamp(con.execute("select min(date) from dc_stock").fetchall()[0][0])
    h = a[a["option_id"] == "NOSTOCK"].iloc[0]
    assert h["period_start"] == first_dc and h["period_days"] == (T - first_dc).days


def test_by_line_top_three_per_option():
    row = lambda o, l, k: (o, l, k)  # noqa: E731
    candidate = pd.DataFrame([
        row("C1", "Collection", 9), row("C1", "Collection", 9), row("C2", "Collection", 8),
        row("B1", "Basic", 7), row("C3", "Collection", 6), row("C4", "Collection", 5),
        row("N1", "NOS", 4), row("X1", "New", 3)], columns=["option_id", "line", "period_loss"])
    s = story.by_line(candidate)
    assert list(zip(s["line"], s["option_id"])) == [
        ("Collection", "C1"), ("Collection", "C2"), ("Collection", "C3"), ("Basic", "B1"),
        ("NOS", "N1"), ("New", "X1")]                   # no Outlet; C4 is fourth


def test_sku_without_an_order_is_not_a_candidate(build):
    con, daily, loss = build([_option("NOORDER", order="none")])
    assert story.candidates(con, daily, loss).empty


def test_three_empty_sizes_take_the_two_smallest(build):
    con, daily, loss = build([_option("THREE", oos=("S", "M", "L"))])
    a = story.candidates(con, daily, loss)
    assert (a.iloc[0]["product_id_ali"], a.iloc[0]["product_id_veli"]) == ("THREE-S", "THREE-M")


def test_two_sizes_relaxed_one_sku_for_ali_and_veli(build):
    con, daily, loss = build([SINGLE])
    a = story.candidates(con, daily, loss, relax=(3,))
    assert a.iloc[0]["product_id_ali"] == a.iloc[0]["product_id_veli"] == "SINGLE-S"


# ----------------------------------------------------------------- relaxing

def test_relaxing_is_reported(build):
    """If nothing in Veli's region holds, only 'veli_region' is relaxed."""
    con, daily, loss = build([IST, WOMEN])         # Women drops two criteria; IST one
    candidate, relaxed = story.search(con, daily, loss)
    assert relaxed == ["veli_region"]
    assert list(candidate["option_id"]) == ["IST"]


def test_relax_order_from_the_last(build):
    """6 and 2 both give a candidate when dropped alone; 6 comes first (from the last)."""
    con, daily, loss = build([NOT_YET, IST, WOMEN])
    candidate, relaxed = story.search(con, daily, loss)
    assert relaxed == ["period_loss"]
    assert list(candidate["option_id"]) == ["NOTYET"]


def test_relaxing_a_pair_when_needed(build):
    """An option failing both 5 and 6 is no candidate with one criterion dropped; a pair is
    relaxed (written in criterion order)."""
    con, daily, loss = build([_option("PAIR", cause="planning", earlier=0.4)])
    candidate, relaxed = story.search(con, daily, loss)
    assert relaxed == ["supply", "period_loss"]
    assert list(candidate["option_id"]) == ["PAIR"]


def test_no_relaxing_empty_list_when_strict(build):
    con, daily, loss = build([OA, IST])
    candidate, relaxed = story.search(con, daily, loss)
    assert relaxed == [] and list(candidate["option_id"]) == ["OA"]


def test_error_when_no_relaxation_gives_a_candidate(tmp_path):
    # Women + Istanbul (S2) + no order: three criteria must drop; pairs give no candidate either
    output, db = _files(tmp_path, [_option("TRIPLE", gender="Women", store="S2", order="none")])
    with pytest.raises(LookupError, match="candidate"):
        story.choice(output=output, db=db)


# -------------------------------------------------------------------- choice

def test_choice_dictionary(tmp_path):
    output, db = _files(tmp_path, [OB, OA, IST])
    s = story.choice(output=output, db=db)
    assert s == {
        "option_id": "OA", "product_id_ali": "OA-S", "product_id_veli": "OA-M", "store_id": "S1",
        "date": T.date(), "dc_arrival": (T - DAY).date(),
        "planned_delivery": (T - 3 * DAY).date(), "actual_delivery": (T - DAY).date(),
        "period_start": E.date(), "period_days": 5, "period_loss": 10.0, "relaxed": []}


def test_choice_veli_keys_when_the_skus_deliveries_differ(tmp_path):
    output, db = _files(tmp_path, [OA])
    # Veli's SKU's order carries another planned day
    con = duckdb.connect(str(db))
    con.execute("update purchase_order set planned_delivery = ? where product_id = 'OA-M'",
                [T - 2 * DAY])
    con.close()
    s = story.choice(output=output, db=db)
    assert s["planned_delivery"] == (T - 3 * DAY).date()
    assert s["planned_delivery_veli"] == (T - 2 * DAY).date()
    assert s["actual_delivery_veli"] == (T - DAY).date()


def test_deterministic(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    output, db = _files(tmp_path / "a", [OB, *ALL_MISSES, OA])
    first = story.choice(output=output, db=db)
    assert story.choice(output=output, db=db) == first
    # the order in which the options are written to file does not change the result
    output2, db2 = _files(tmp_path / "b", [OA, *reversed(ALL_MISSES), OB])
    assert story.choice(output=output2, db=db2) == first


def test_candidates_same_input_same_table(build):
    con, daily, loss = build([OB, OA])
    a1 = story.candidates(con, daily, loss)
    a2 = story.candidates(con, daily.sample(frac=1.0, random_state=1),
                          loss.sample(frac=1.0, random_state=2))
    pd.testing.assert_frame_equal(a1, a2)


# ------------------------------------------------------- choice + candidates, check

def test_choice_and_candidates_same_as_choice(tmp_path):
    output, db = _files(tmp_path, [OB, *ALL_MISSES, OA])
    chosen, candidate, relaxed = story.choice_and_candidates(output=output, db=db)
    assert chosen == story.choice(output=output, db=db)
    assert relaxed == []
    tables, daily, loss = world([OB, *ALL_MISSES, OA])
    con = FIXTURE.toy_connect(tables)
    try:
        expected, _ = story.search(con, daily, loss)
    finally:
        con.close()
    pd.testing.assert_frame_equal(candidate, expected)


@pytest.mark.parametrize("option, missed", [
    (OA, []), (IST, ["veli_region"]), (WOMEN, ["gender"]), (PLANNING, ["supply"]),
    (_option("PAIR", cause="planning", earlier=0.4), ["supply", "period_loss"])],
    ids=lambda x: x["name"] if isinstance(x, dict) else str(x))
def test_check_names_the_criteria_not_met(build, option, missed):
    con, daily, loss = build([OA, option] if option is not OA else [OA])
    row, relaxed = story.check(con, daily, loss, option["name"], option["store"], T)
    assert relaxed == missed
    assert len(row) == 1 and row.iloc[0]["option_id"] == option["name"]


def test_check_error_without_an_empty_size(build):
    con, daily, loss = build([OA])
    with pytest.raises(LookupError, match="no out_of_stock size"):
        story.check(con, daily, loss, "OA", "S3", T)


def test_choice_and_candidates_story_by_hand(tmp_path):
    output, db = _files(tmp_path, [OA, IST])
    chosen, candidate, relaxed = story.choice_and_candidates(output=output, db=db,
                                                             story=("IST", "S2", T))
    assert chosen["option_id"] == "IST" and chosen["store_id"] == "S2"
    assert chosen["relaxed"] == ["veli_region"] and chosen["manual"] is True
    assert list(candidate["option_id"]) == ["OA"] and relaxed == []


# ------------------------------------------------------------- canonical order

def test_ties_break_in_canonical_order(build):
    """Two candidates with the same period loss: the option order is canonical (the
    Turkish text order), not the English text order. BLK sorts after BUR in the Turkish
    order (SYH > BRD), before it as English text."""
    black = _option("MDL0001-BLK")
    burgundy = _option("MDL0001-BUR")
    con, daily, loss = build([black, burgundy])
    a = story.candidates(con, daily, loss)
    assert list(a["option_id"].astype(str)) == ["MDL0001-BUR", "MDL0001-BLK"]
    assert list(a["option_id"].cat.categories) == ["MDL0001-BUR", "MDL0001-BLK"]


def test_codes_follow_the_canonical_order(build):
    """The integer codes behind every sort and tie-break: stores with ONL last (Turkish
    `M…` < `ONL`; English `ONL` < `S…`), SKUs and options by the Turkish colour order."""
    con, daily, loss = build([_option("MDL0001-BLK"), _option("MDL0001-BUR")])
    h = story._Prepared(con, daily, loss)
    assert list(h.stores) == ["S1", "S2", "S3", "ONL"]
    assert list(h.options) == ["MDL0001-BUR", "MDL0001-BLK"]
    assert list(h.products) == ["MDL0001-BUR-L", "MDL0001-BUR-M", "MDL0001-BUR-S",
                                "MDL0001-BLK-L", "MDL0001-BLK-M", "MDL0001-BLK-S"]
