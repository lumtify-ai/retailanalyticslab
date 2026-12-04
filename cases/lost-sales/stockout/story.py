"""The product of article 1's opening story: a deterministic search (spec §6.2, §7.1).

`python -m stockout.story` prints the first 10 candidates and the chosen one (with
the criteria relaxed). The story: Ali and Veli ask for the same product and neither
finds their size; the product is at the central warehouse, where it arrived the night
before (a supplier order that came late). So the loss belongs to supply / buying, not
to allocation.

Criteria (the numbers are used in relaxing and in `relaxed`):

    1 gender                        the product's `gender` is Men or Unisex
    2 veli_region                   Veli's region: a physical store, `store.city != "Istanbul"`
                                    (R27: the story store is Veli's; while Veli was on
                                    sick leave Ali ran Veli's stores; in the warehouse-to-
                                    store series Istanbul is Ali's, Anatolia Veli's).
                                    `type == Online` is dropped
    3 two_sizes                     two different sizes (SKUs) of the same option are
                                    `out_of_stock` in that store on that day
    4 late_delivery_previous_night  both SKUs have an order delivered on `date - 1 day`
                                    and later than planned (`actual_delivery >
                                    planned_delivery`); that day is the DC arrival
    5 supply                        both SKUs' loss that day (Simple) is positive and
                                    `cause == "supply"`; a row with no loss put down to
                                    supply does not carry the story, so `lost_sales > 0`
                                    is part of the criterion
    6 period_loss                   the option's chain loss in THIS stock-out period
                                    (Simple `lost_sales`, every store and ONL,
                                    `out_of_stock` and `sold_out` days) >= 1 unit (R23)

Period (R23): d* is the last day one of the two SKUs was in stock at the DC
(`dc_stock.units > 0`; at the latest `date - 1`); the period is d* + 1 .. `date - 1`
(both ends included). If neither has ever been in stock at the DC, the period starts on
the first day of the `dc_stock` record. `period_days` = `date - start` (days),
`period_loss` = the option's loss in that span (all of its sizes, not just the two
SKUs). The old criterion (everything accumulated up to the date) stays only as context
in the `cumulative_loss` column: the lifetime loss of a very old, fast-selling option
does not tell the story's "the loss has started to build".

A candidate = (option, store, day). In a group, the two SKUs meeting the criteria
with the smallest `size_order` are taken: the smaller is Ali's, the larger Veli's.
Order: period loss descending, then option_id, date, store_id (canonical order,
`retail_analytics.order`: the Turkish edition's).

Relaxing (R21): if the strict search has no candidate, ONE criterion is dropped, in
the order 6, 5, 4, 3, 2, 1; the first that gives a candidate is taken. If none does,
pairs are tried with the same priority (6-5, 6-4, 6-3, 6-2, 6-1, 5-4, ...). If
criterion 3 drops, a single `out_of_stock` SKU is enough and `product_id_ali ==
product_id_veli`. `relaxed` is the list of short names (in ascending criterion number).

Choice by hand (R24): `check` says which criteria a given (option, store, day)
candidate does not meet (the smallest relaxation that gives the candidate);
`choice_and_candidates(..., story=...)` turns the choice into that candidate.
`report.py --story` uses it.

Order: every id is encoded as its rank in the canonical order (stores, SKUs and
options through `retail_analytics.order`), so the integer codes, the sorts on them and
the tie-breaks equal the Turkish edition's, which sorts the ids as text.

Memory: from the daily table only the `out_of_stock` rows and four columns, from the
loss table seven columns are read (pyarrow filter); inside, ids are converted to
integer codes. The hidden truth (`referee`) is not touched.
"""

import argparse
import copy
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from retail_analytics import order, source

from stockout import ordering

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "output"

CRITERIA = {1: "gender", 2: "veli_region", 3: "two_sizes", 4: "late_delivery_previous_night",
            5: "supply", 6: "period_loss"}
RELAX_ORDER = (6, 5, 4, 3, 2, 1)             # from the last to the first
GENDERS = ("Men", "Unisex")
ALI_CITY = "Istanbul"                        # Ali's region; Veli's is everywhere else
MIN_PERIOD_LOSS = 1.0                        # units
LINES = ("Collection", "Basic", "NOS", "Outlet")
_K = 1 << 20                                 # day multiplier for an integer (id, day) key

CANDIDATE_COLUMNS = ["option_id", "model_name", "colour", "line", "store_id", "date",
                     "product_id_ali", "product_id_veli", "period_start", "period_days",
                     "period_loss", "cumulative_loss", "dc_arrival", "planned_delivery_ali",
                     "actual_delivery_ali", "planned_delivery_veli", "actual_delivery_veli"]
# candidate column -> kind of canonical order of its categories
_CATEGORICAL = {"option_id": "option_id", "store_id": "store_id", "product_id_ali": "product_id",
                "product_id_veli": "product_id", "line": "line"}


# ----------------------------------------------------------------- helpers

def _day(series: pd.Series) -> np.ndarray:
    """datetime64 series -> days since 1970 (int64)."""
    return pd.to_datetime(series).to_numpy().astype("datetime64[D]").astype("int64")


def _date(day: np.ndarray) -> pd.Series:
    return pd.Series(day.astype("datetime64[D]").astype("datetime64[ns]"))


def _encode(series: pd.Series, universe: pd.Index, name: str) -> np.ndarray:
    """Id series -> position in `universe` (int64); an id not in the universe raises."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        mapping = universe.get_indexer(series.cat.categories.astype(str))
        code = series.cat.codes.to_numpy()
        out = np.where(code >= 0, mapping[np.maximum(code, 0)], -1)
    else:
        out = universe.get_indexer(series.astype(str))
    if (out < 0).any():
        raise ValueError(f"{name}: an id not in the dimension table")
    return out.astype("int64")


class _Prepared:
    """The fixed inputs of a search: integer-coded `out_of_stock` rows, the keys of
    criteria 4 and 5, the cumulative loss table."""

    def __init__(self, con, daily: pd.DataFrame, loss: pd.DataFrame):
        product = con.execute("select product_id, option_id, gender, size_order, model_name, "
                              "colour, line from product "
                              f"order by {order.sql('product_id', 'product_id')}").df()
        store = con.execute("select store_id, city, type from store "
                            f"order by {order.sql('store_id', 'store_id')}").df()
        late = con.execute("select order_id, product_id, planned_delivery, actual_delivery "
                           "from purchase_order where actual_delivery > planned_delivery").df()

        self.products = pd.Index(product["product_id"].astype(str))
        self.stores = pd.Index(store["store_id"].astype(str))
        self.options = pd.Index(order.sort("option_id", product["option_id"].astype(str)),
                                dtype=object)
        self.sku_option = self.options.get_indexer(product["option_id"].astype(str))
        self.con = con
        self.sku_order = product["size_order"].to_numpy("int64")
        self.sku_info = product[["model_name", "colour", "line"]].reset_index(drop=True)
        # the DC record's first day: the period of a SKU never in stock starts here
        first = con.execute("select min(date) from dc_stock").fetchall()[0][0]
        self.dc_first = int(_day(pd.Series([first]))[0]) if first is not None else 0
        self.sku_gender = product["gender"].isin(GENDERS).to_numpy()
        self.store_veli = ((store["city"] != ALI_CITY) & (store["type"] != "Online")).to_numpy()
        nu, nm = len(self.products), len(self.stores)
        self._nu, self._nm = nu, nm

        # --- out-of-stock SKU-days
        if "day_state" in daily.columns:
            daily = daily[daily["day_state"] == "out_of_stock"]
        self.day = _day(daily["date"])
        self.store = _encode(daily["store_id"], self.stores, "daily.store_id")
        self.sku = _encode(daily["product_id"], self.products, "daily.product_id")
        self.opt = self.sku_option[self.sku]

        # --- criterion 4: (SKU, delivery day) key; on one key the order that came latest
        late = late.dropna(subset=["actual_delivery"]).copy()
        late["sku"] = _encode(late["product_id"], self.products, "purchase_order.product_id")
        late["actual"] = _day(late["actual_delivery"])
        late["delay"] = late["actual"] - _day(late["planned_delivery"])
        # order ids share one prefix (PO, Turkish SP): their text order is the Turkish one
        late = late.sort_values(["sku", "actual", "delay", "order_id"],
                                ascending=[True, True, False, True], kind="stable")
        late = late.drop_duplicates(["sku", "actual"]).reset_index(drop=True)
        late["key"] = late["sku"] * _K + late["actual"]
        self.late = late                                   # sorted by key
        self.f4 = np.isin(self.sku * _K + (self.day - 1), late["key"].to_numpy())

        # --- criterion 5: (day, store, SKU) with cause supply and a positive loss
        sup = loss[(loss["cause"] == "supply") & (loss["lost_sales"] > 0)]
        key5 = self._key(_day(sup["date"]),
                         _encode(sup["store_id"], self.stores, "loss.store_id"),
                         _encode(sup["product_id"], self.products, "loss.product_id"))
        self.f5 = np.isin(self._key(self.day, self.store, self.sku), key5)

        # --- criterion 6: daily loss total per option and its running total
        opt_l = self.sku_option[_encode(loss["product_id"], self.products, "loss.product_id")]
        day_l = _day(loss["date"])
        total = loss["lost_sales"].fillna(0.0).to_numpy("float64")
        daily_loss = pd.Series(total).groupby(opt_l * _K + day_l).sum().sort_index()
        self.running_key = daily_loss.index.to_numpy("int64")
        self.running = daily_loss.groupby(self.running_key // _K).cumsum().to_numpy()

    def narrow(self, option_id: str, store_id: str, date_) -> "_Prepared":
        """A copy holding only one (option, store, day)'s `out_of_stock` rows (for `check`)."""
        o = self.options.get_indexer([str(option_id)])[0]
        m = self.stores.get_indexer([str(store_id)])[0]
        if o < 0 or m < 0:
            raise LookupError(f"unknown option or store: {option_id}, {store_id}")
        g = int(_day(pd.Series([pd.Timestamp(date_)]))[0])
        mask = (self.opt == o) & (self.store == m) & (self.day == g)
        narrow = copy.copy(self)
        for name in ("day", "store", "sku", "opt", "f4", "f5"):
            setattr(narrow, name, getattr(self, name)[mask])
        return narrow

    def _key(self, day, store, sku):
        return (day * self._nm + store) * self._nu + sku

    def cumulative_before(self, opt: np.ndarray, day: np.ndarray) -> np.ndarray:
        """The option's running loss over the days BEFORE `day` (the day itself excluded)."""
        pos = np.searchsorted(self.running_key, opt * _K + day, side="left") - 1
        valid = (pos >= 0) & (self.running_key[np.maximum(pos, 0)] // _K == opt)
        return np.where(valid, self.running[np.maximum(pos, 0)], 0.0)

    def last_stocked_day(self, sku: np.ndarray, day: np.ndarray) -> np.ndarray:
        """For each (SKU, day), the latest DC in-stock day (units > 0) before `day`;
        if there is none, the day before the DC record's first day."""
        given = pd.DataFrame({"product_id": self.products[sku].to_numpy(), "date": _date(day)})
        self.con.register("_candidate_dc", given.drop_duplicates())
        try:
            last = self.con.execute(
                "select c.product_id, c.date, max(d.date) as last from _candidate_dc c "
                "left join dc_stock d on d.product_id = c.product_id and d.date < c.date "
                "and d.units > 0 group by c.product_id, c.date").df()
        finally:
            self.con.unregister("_candidate_dc")
        last = given.merge(last, on=["product_id", "date"], how="left")["last"]
        return np.where(last.notna(), _day(last.fillna(pd.Timestamp("1970-01-01"))),
                        self.dc_first - 1)

    def delivery(self, sku: np.ndarray, day: np.ndarray) -> tuple[pd.Series, pd.Series]:
        """The planned and actual date of the (late) order delivered on `day - 1` (may be NaT)."""
        key = self.late["key"].to_numpy()
        if len(key) == 0:
            empty = pd.Series(pd.NaT, index=range(len(sku)), dtype="datetime64[ns]")
            return empty, empty.copy()
        wanted = sku * _K + (day - 1)
        pos = np.minimum(np.searchsorted(key, wanted), len(key) - 1)
        found = key[pos] == wanted
        planned = self.late["planned_delivery"].to_numpy("datetime64[ns]")[pos]
        actual = self.late["actual_delivery"].to_numpy("datetime64[ns]")[pos]
        nat = np.datetime64("NaT", "ns")
        return (pd.Series(np.where(found, planned, nat), dtype="datetime64[ns]"),
                pd.Series(np.where(found, actual, nat), dtype="datetime64[ns]"))


# ----------------------------------------------------------------------- search

def _candidates(h: _Prepared, relax: frozenset[int]) -> pd.DataFrame:
    """The candidate table with the `relax` criteria dropped (sorted)."""
    mask = np.ones(len(h.day), bool)
    if 1 not in relax:
        mask &= h.sku_gender[h.sku]
    if 2 not in relax:
        mask &= h.store_veli[h.store]
    if 4 not in relax:
        mask &= h.f4
    if 5 not in relax:
        mask &= h.f5

    e = pd.DataFrame({"opt": h.opt[mask], "store": h.store[mask], "day": h.day[mask],
                      "sku": h.sku[mask]})
    e["size_order"] = h.sku_order[e["sku"]]
    key = ["opt", "store", "day"]
    e = e.sort_values(key + ["size_order", "sku"], kind="stable")
    e["no"] = e.groupby(key, sort=False).cumcount()
    first = e[e["no"] == 0].drop(columns=["size_order", "no"]).rename(columns={"sku": "sku_ali"})
    second = e[e["no"] == 1][key + ["sku"]].rename(columns={"sku": "sku_veli"})
    a = first.merge(second, on=key, how="left")
    if 3 not in relax:
        a = a[a["sku_veli"].notna()]
    a["sku_veli"] = a["sku_veli"].fillna(a["sku_ali"]).astype("int64")

    a = a.reset_index(drop=True)
    opt, day = a["opt"].to_numpy(), a["day"].to_numpy()
    if len(a):
        last = np.maximum(h.last_stocked_day(a["sku_ali"].to_numpy(), day),
                          h.last_stocked_day(a["sku_veli"].to_numpy(), day))
    else:
        last = np.zeros(0, "int64")
    start = last + 1
    a["start"] = start
    a["cumulative_loss"] = h.cumulative_before(opt, day)
    a["period_loss"] = a["cumulative_loss"] - h.cumulative_before(opt, start)
    if 6 not in relax:
        a = a[a["period_loss"] >= MIN_PERIOD_LOSS - 1e-9]
    # period loss descending, then option, day, store, Ali's SKU; the codes are canonical
    # ranks (the Turkish text order), so this is the Turkish sort
    a = a.sort_values(["period_loss", "opt", "day", "store", "sku_ali"],
                      ascending=[False, True, True, True, True], kind="stable")
    a = a.reset_index(drop=True)

    day = a["day"].to_numpy()
    pl_a, ac_a = h.delivery(a["sku_ali"].to_numpy(), day)
    pl_v, ac_v = h.delivery(a["sku_veli"].to_numpy(), day)
    # DC arrival: the night before, if either of the two received a late delivery then
    dc_arrival = _date(day - 1).where(ac_a.notna() | ac_v.notna())
    info = h.sku_info.iloc[a["sku_ali"].to_numpy()].reset_index(drop=True)
    out = pd.DataFrame({
        "option_id": h.options[a["opt"]].to_numpy(),
        "model_name": info["model_name"], "colour": info["colour"], "line": info["line"],
        "store_id": h.stores[a["store"]].to_numpy(),
        "date": _date(day),
        "product_id_ali": h.products[a["sku_ali"]].to_numpy(),
        "product_id_veli": h.products[a["sku_veli"]].to_numpy(),
        "period_start": _date(a["start"].to_numpy()),
        "period_days": (day - a["start"].to_numpy()).astype("int32"),
        "period_loss": a["period_loss"].to_numpy(),
        "cumulative_loss": a["cumulative_loss"].to_numpy(),
        "dc_arrival": dc_arrival,
        "planned_delivery_ali": pl_a, "actual_delivery_ali": ac_a,
        "planned_delivery_veli": pl_v, "actual_delivery_veli": ac_v})[CANDIDATE_COLUMNS]
    for c, kind in _CATEGORICAL.items():
        out[c] = order.categorical(kind, out[c])
    return out


def candidates(con, daily: pd.DataFrame, loss: pd.DataFrame,
               relax: tuple[int, ...] = ()) -> pd.DataFrame:
    """The sorted candidate table; `relax` the criterion numbers to drop (default: all hold).

    `daily`: date, store_id, product_id (+ only `out_of_stock` rows are taken if
    `day_state` is there); `loss`: date, store_id, product_id, lost_sales, cause
    (out_of_stock and sold_out rows). Columns: `CANDIDATE_COLUMNS`. The delivery columns
    are those of the late order of that SKU delivered on `date - 1` (else NaT)."""
    return _candidates(_Prepared(con, daily, loss), frozenset(relax))


def relax_order() -> list[tuple[int, ...]]:
    """The relaxations to try: strict, single ones (6..1), then pairs with the same priority."""
    return [(), *[(n,) for n in RELAX_ORDER], *combinations(RELAX_ORDER, 2)]


def search(con, daily: pd.DataFrame, loss: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The candidate table of the first relaxation that gives a candidate and the short
    names `relaxed`.

    `LookupError` if no candidate comes even with two criteria relaxed."""
    return _search(_Prepared(con, daily, loss))


def _search(h: _Prepared) -> tuple[pd.DataFrame, list[str]]:
    for relax in relax_order():
        a = _candidates(h, frozenset(relax))
        if len(a):
            return a, [CRITERIA[n] for n in sorted(relax)]
    raise LookupError("no candidate for the story: even with at most two criteria relaxed "
                      "no option-store-day meets the criteria")


def _check(h: _Prepared, option_id: str, store_id: str, date_) -> tuple[pd.DataFrame, list[str]]:
    narrow = h.narrow(option_id, store_id, date_)
    for n in range(len(CRITERIA) + 1):
        for relax in combinations(RELAX_ORDER, n):
            a = _candidates(narrow, frozenset(relax))
            if len(a):
                return a.head(1).reset_index(drop=True), [CRITERIA[k] for k in sorted(relax)]
    raise LookupError(f"{option_id}, {store_id}, {pd.Timestamp(date_).date()}: the option has "
                      "no out_of_stock size in that store on that day (a candidate under no "
                      "relaxation)")


def check(con, daily: pd.DataFrame, loss: pd.DataFrame, option_id: str, store_id: str,
          date_) -> tuple[pd.DataFrame, list[str]]:
    """The criteria a given (option, store, day) candidate does not meet.

    Returns: that candidate's row (`CANDIDATE_COLUMNS`, one row) and the short names of
    the criteria it does not meet (empty: it is a candidate of the strict search). Those
    are the SMALLEST relaxation set that gives the candidate (by size, then by
    `RELAX_ORDER` priority within a size). If criterion 3 drops Ali and Veli can be the
    same SKU. If the option has no `out_of_stock` size in that store on that day,
    `LookupError`."""
    return _check(_Prepared(con, daily, loss), option_id, store_id, date_)


# ----------------------------------------------------------------------- choice

def _read(output: Path):
    d = pd.read_parquet(output / "daily.parquet", columns=["date", "store_id", "product_id"],
                        filters=[("day_state", "in", ["out_of_stock"])])
    loss = pd.read_parquet(output / "lost_sales_simple.parquet",
                           columns=["date", "store_id", "product_id", "lost_sales", "cause"])
    return d, loss


def choice_and_candidates(output: Path | str = DEFAULT_OUTPUT, db: Path | str | None = None,
                          story: tuple[str, str, object] | None = None
                          ) -> tuple[dict, pd.DataFrame, list[str] | None]:
    """(choice, candidate table, criteria the search relaxed); the search runs once.

    The candidate table and the relaxed criteria are `search`'s. Without `story` the
    choice is the table's first candidate (the same dictionary as `choice()`). With
    `story = (option_id, store_id, date)` the choice is that candidate (`check`); the
    dictionary's `relaxed` holds the criteria that candidate does NOT meet and
    `manual: True` is added. In a choice by hand, if the search gives no candidate the
    table is empty and the relaxed criteria None; without a choice, `LookupError`."""
    con = source.connect(db)
    try:
        h = _Prepared(con, *_read(Path(output)))
        try:
            candidate, relaxed = _search(h)
        except LookupError:
            if story is None:
                raise
            candidate, relaxed = pd.DataFrame(columns=CANDIDATE_COLUMNS), None
        if story is None:
            return _as_dict(candidate, relaxed), candidate, relaxed
        row, missed = _check(h, *story)
        return {**_as_dict(row, missed), "manual": True}, candidate, relaxed
    finally:
        con.close()


def _day_of(x) -> date | None:
    return None if pd.isna(x) else pd.Timestamp(x).date()


def choice(output: Path | str = DEFAULT_OUTPUT, db: Path | str | None = None) -> dict:
    """Chooses the story product: `search`'s first candidate.

    Keys: option_id, product_id_ali (smaller size_order), product_id_veli (larger),
    store_id, date, dc_arrival, planned_delivery, actual_delivery, period_start,
    period_days, period_loss (the R23 period, see the module docstring), relaxed (list
    of short names; empty in the strict search). Dates are `datetime.date`.

    `planned_delivery` / `actual_delivery` are those of the late order of Ali's SKU
    delivered on `date - 1` (may be None if criterion 4 was relaxed). If Veli's SKU's
    differ (or only one of them has one), `planned_delivery_veli` and
    `actual_delivery_veli` are added."""
    return choice_and_candidates(output, db)[0]


def _as_dict(candidate: pd.DataFrame, relaxed: list[str]) -> dict:
    """The first candidate of a `search` result as a `choice` dictionary."""
    s = candidate.iloc[0]
    out = {"option_id": str(s["option_id"]), "product_id_ali": str(s["product_id_ali"]),
           "product_id_veli": str(s["product_id_veli"]), "store_id": str(s["store_id"]),
           "date": _day_of(s["date"]), "dc_arrival": _day_of(s["dc_arrival"]),
           "planned_delivery": _day_of(s["planned_delivery_ali"]),
           "actual_delivery": _day_of(s["actual_delivery_ali"]),
           "period_start": _day_of(s["period_start"]), "period_days": int(s["period_days"]),
           "period_loss": float(s["period_loss"]), "relaxed": relaxed}
    veli = (_day_of(s["planned_delivery_veli"]), _day_of(s["actual_delivery_veli"]))
    if veli != (out["planned_delivery"], out["actual_delivery"]):
        out["planned_delivery_veli"], out["actual_delivery_veli"] = veli
    return out


# ------------------------------------------------------------------------- CLI

SHOW = ["option_id", "model_name", "colour", "line", "store_id", "date", "planned_delivery_ali",
        "actual_delivery_ali", "period_days", "period_loss", "cumulative_loss"]


def by_line(candidate: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """The best `n` options of each `line` (each option's top row).

    The candidate table's order is kept; lines in `LINES` order, then the other lines
    that appear in the table in canonical order. The user chooses from this table."""
    first = candidate.drop_duplicates("option_id", keep="first")
    lines = ordering.lines(first["line"].astype(str), LINES)
    parts = [first[first["line"].astype(str) == h].head(n) for h in lines]
    return pd.concat(parts, ignore_index=True) if parts else first.head(0)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(prog="python -m stockout.story",
                                description=__doc__.split("\n")[0])
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help=f"prep outputs (default {DEFAULT_OUTPUT})")
    p.add_argument("--db", type=Path, default=None,
                   help=f"v4 DuckDB file (default {source.DEFAULT_PATH})")
    a = p.parse_args(argv)
    chosen, candidate, relaxed = choice_and_candidates(a.output, a.db)
    print(f"relaxed: {relaxed if relaxed else 'none (every criterion met)'}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"candidates: {len(candidate)}; first 10:")
        print(candidate.head(10)[SHOW].to_string())
        print("the best 3 options of each line (each option's top row):")
        print(by_line(candidate)[SHOW].to_string())
    print("chosen:")
    for name, value in chosen.items():
        print(f"  {name}: {value}")
    return chosen


if __name__ == "__main__":
    main()
