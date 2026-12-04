"""Article 1's scene: picking the story from the reference plan (spec §5).

`python -m block_transfer.story [--story OPTION:RECEIVER:DONOR] [--candidates]` prints
the scene at the decision date. By default the scene is the one the owner chose,
`USER_CHOICE` (below): in a receiving store in Istanbul the core sizes of a jumper
have sold out, while a donor in another region holds the full set and sells little;
both greedy and the MIP move this block from the donor to the receiver.

The criteria ladder below searches for the exact story spec §5 asks for (a Trabzon
donor, a high-street receiver, S-M-L all at 0). At the decision date that
combination is not in the data; the ladder therefore does two jobs: it works out
which criteria the chosen scene misses (`relaxed`) and, with `--candidates`, lists the
nearest scenes. It does not decide the choice.

The criteria (with the short names used while relaxing and in `relaxed`):

    product            season `AW25`, line Collection or NOS, 5 sizes      (never relaxed)
    subcategory        a tops subcategory; priority Jumper > Sweatshirt > other tops
    receiver_istanbul  receiver `city = Istanbul`                          (never relaxed)
    high_street        receiver `type = High Street`
    receiver_broken    (receiver, option) total stock > 0 and S-M-L (size order 2-4)
                       all 0                                               (never relaxed)
    trabzon            donor `city = Trabzon`; relaxed, any store outside Istanbul
    donor_full_set     every one of the 5 sizes > 0 at the donor           (never relaxed)
    greedy_move        the greedy plan has the (donor, receiver, option) move (never relaxed)

Order: first the subcategory priority (Jumper, Sweatshirt, other tops; non-tops last,
only when `subcategory` is relaxed), then the receiver cell's loss in the measurement
window (Simple, option total) from high to low, on ties option_id, receiver, the
plan's move value (`w`) from high to low, donor. Ids sort in canonical order
(`ordering`), the Turkish edition's order.

Relaxing: if the strict search finds no candidate, ONE criterion (in order
`subcategory`, `high_street`, `trabzon`), then pairs (subcategory+high_street,
subcategory+trabzon, high_street+trabzon). The first relaxation that gives a candidate
is taken; `relaxed` lists the criteria the candidate really misses. If none gives one,
`LookupError`. The criteria that are never relaxed are the story itself: without a
broken receiver, a donor with the full set and a block the plan moves there is no scene.

The owner's scene: the full story combination (jumper + S-M-L all 0 + Trabzon + high
street) is not in the data at the decision date (the funnel below is printed in the
`LookupError` message). The owner chose one of the ladder's nearest scenes:
`USER_CHOICE`. `pick` and the CLI use it unless `force` is given; if neither the greedy
NOR the MIP plan moves this block any more it fails loudly (no silent fallback). The
ladder works out `relaxed` (the criteria the chosen scene misses) and, with
`--candidates`, lists the nearest scenes.

Side roles (loose):

    second_receiver  among the candidate set's other receivers for the SAME (donor,
                     option) block, the best with `w > 0` (any region);
                     `rival_receiver_count` is the number of those other receivers with
                     `w > 0` (a network problem: the same goods are a candidate for
                     several receivers; loss-making candidates do not count). Order: `w`
                     (rounded to the kuruş) from high to low; on ties the receiver's
                     window loss in that option from high to low (the receiver that
                     misses the goods more); then the receiver id
    counter_donor    in the same option, among stores with cover < the donor cover floor
                     (6), the store with the most stock (any region). If none, among the
                     other AW25 options of the same subcategory, the Istanbul store with
                     the most stock and cover < floor; `counter_option_id` then says
                     which option, and `counter_donor_other_option` is added to `relaxed`

If not found (also when the second receiver has no candidate with `w > 0`): `None`;
`no_second_receiver` / `no_counter_donor` is added to `relaxed`.

`--story OPTION:RECEIVER:DONOR` overrides the choice; `relaxed` lists every criterion
that candidate misses (the never-relaxed ones included). Plans are read from the
`output/plans` cache.
"""

import argparse
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from pathlib import Path

import pandas as pd

from . import measure, ordering, prep
from .core import candidates as candidates_mod
from .core import data, metrics, weighting
from .core.parameters import Parameters
from .evaluation import pipeline

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "output"

SEASON = "AW25"
LINES = ("Collection", "NOS")
SIZE_COUNT = 5
CATEGORY_PRIORITY = ("Jumper", "Sweatshirt")
TOPS = ("Jumper", "Sweatshirt", "Coat", "Jacket", "Shirt", "Blouse", "T-shirt", "Trench Coat")
RECEIVER_CITY = "Istanbul"
DONOR_CITY = "Trabzon"
RECEIVER_TYPE = "High Street"
CORE_SIZES = (2, 3, 4)            # S-M-L
LOOSE_CRITERIA = ("subcategory", "high_street", "trabzon")     # relaxing order
FIXED = ("product", "receiver_istanbul", "receiver_broken", "donor_region", "donor_full_set",
         "greedy_move")
# The scene the owner chose (2026-10-08, Turkish edition): the full story combination is
# not in the data at the decision date; the owner chose this one among the ladder's
# nearest scenes (a jumper, a Malatya donor; both greedy and the MIP move the block).
# (option_id, receiver, donor); the Turkish ids MDL0673-HAK, M018, M071 through the
# glossary (`tests/test_story.py` checks it).
USER_CHOICE = ("MDL0673-KHK", "S018", "S071")


@dataclass
class Story:
    option_id: str
    model_name: str
    receiver: str
    donor: str
    second_receiver: str | None
    counter_donor: str | None
    mip_moves_too: bool
    relaxed: list[str]
    rival_receiver_count: int = 0             # other receivers for the same (donor, option) block
    counter_option_id: str | None = None      # the counter donor's option (usually option_id)


# ------------------------------------------------------------- pure criteria logic

def _category_rank(subcategory: pd.Series) -> pd.Series:
    """Jumper 0, Sweatshirt 1, other tops 2, not tops 3."""
    rank = {k: i for i, k in enumerate(CATEGORY_PRIORITY)}
    other = len(CATEGORY_PRIORITY)
    rank.update({k: other for k in TOPS if k not in rank})
    return subcategory.map(rank).fillna(other + 1).astype(int)


def _cells(stock: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Stock summary per (store, option): total, full (every size > 0), core_zero
    (S-M-L all 0), core_missing (one of S-M-L 0). A size without a row is 0."""
    if not len(stock):
        return pd.DataFrame(columns=["store_id", "option_id", "total", "full", "core_zero",
                                     "core_missing"])
    p = stock.pivot_table(index=["store_id", "option_id"], columns="size_order", values="units",
                          aggfunc="sum", fill_value=0)
    core = p.reindex(columns=list(CORE_SIZES), fill_value=0)
    h = pd.DataFrame({"total": p.sum(axis=1), "positive": (p > 0).sum(axis=1),
                      "core_zero": (core == 0).all(axis=1), "core_missing": (core == 0).any(axis=1)})
    h = h.reset_index().merge(products[["option_id", "size_count"]], on="option_id", how="left")
    h["full"] = h["positive"] == h["size_count"]
    return h.drop(columns=["positive", "size_count"])


def _assess(blocks: pd.DataFrame, products, stores, cells, loss, greedy, mip) -> pd.DataFrame:
    """Adds attributes and criteria flags to the `blocks` (donor, receiver, option_id) rows."""
    a = blocks[["donor", "receiver", "option_id"]].drop_duplicates().astype(str)
    a = a.merge(products[["option_id", "model_name", "subcategory", "line", "season_code",
                          "size_count"]], on="option_id", how="left")
    m = stores[["store_id", "city", "type"]]
    a = a.merge(m.rename(columns={"store_id": "receiver", "city": "receiver_city",
                                  "type": "receiver_type"}), on="receiver", how="left")
    a = a.merge(m.rename(columns={"store_id": "donor", "city": "donor_city",
                                  "type": "donor_type"}), on="donor", how="left")
    rc = cells[["store_id", "option_id", "core_zero", "total"]].rename(
        columns={"store_id": "receiver", "core_zero": "receiver_core_zero",
                 "total": "receiver_total"})
    dc = cells[["store_id", "option_id", "full"]].rename(
        columns={"store_id": "donor", "full": "donor_full"})
    a = a.merge(rc, on=["receiver", "option_id"], how="left")
    a = a.merge(dc, on=["donor", "option_id"], how="left")
    a = a.merge(loss.rename(columns={"store_id": "receiver"}), on=["receiver", "option_id"],
                how="left")
    a["lost_sales"] = a["lost_sales"].fillna(0.0)
    w = greedy[["donor", "receiver", "option_id", "w"]].astype({"donor": str, "receiver": str,
                                                                "option_id": str})
    a = a.merge(w.groupby(["donor", "receiver", "option_id"], as_index=False)["w"].sum(),
                on=["donor", "receiver", "option_id"], how="left")
    a["in_greedy"] = a["w"].notna()
    a["w"] = a["w"].fillna(0.0)
    mip_keys = set(zip(mip["donor"].astype(str), mip["receiver"].astype(str),
                       mip["option_id"].astype(str)))
    a["in_mip"] = [(v, r, o) in mip_keys for v, r, o in zip(a.donor, a.receiver, a.option_id)]
    a["category_rank"] = _category_rank(a["subcategory"])

    a["ok_product"] = (a["season_code"] == SEASON) & a["line"].isin(LINES) & (a["size_count"] == SIZE_COUNT)
    a["ok_subcategory"] = a["subcategory"].isin(TOPS)
    a["ok_receiver_istanbul"] = a["receiver_city"] == RECEIVER_CITY
    a["ok_high_street"] = a["receiver_type"] == RECEIVER_TYPE
    a["ok_receiver_broken"] = (a["receiver_core_zero"].eq(True)
                               & (a["receiver_total"].fillna(0) > 0))
    a["ok_trabzon"] = a["donor_city"] == DONOR_CITY
    a["ok_donor_region"] = a["donor_city"].notna() & (a["donor_city"] != RECEIVER_CITY)
    a["ok_donor_full_set"] = a["donor_full"].eq(True)
    a["ok_greedy_move"] = a["in_greedy"]
    return a


def _missed(row: pd.Series) -> list[str]:
    """The criteria the candidate misses: the loose ones in order, then the fixed ones (`FIXED` order)."""
    return [name for name in (*LOOSE_CRITERIA, *FIXED) if not row[f"ok_{name}"]]


def _funnel(table: pd.DataFrame) -> list[tuple[str, int]]:
    """How many of the plan's blocks remain as the criteria apply in turn (a diagnosis
    for a search that finds nothing)."""
    left = pd.Series(True, index=table.index)
    result = [("plan_blocks", int(len(table)))]
    for name in ("product", "receiver_istanbul", "receiver_broken", "donor_region",
                 "donor_full_set", *LOOSE_CRITERIA):
        left &= table[f"ok_{name}"]
        result.append((name, int(left.sum())))
    return result


def _funnel_text(funnel: list[tuple[str, int]]) -> str:
    return " > ".join(f"{name} {n}" for name, n in funnel)


def _side_roles(a: pd.Series, products, cells, loss, cover, w, cover_floor: float) -> dict:
    """The loose side roles (module docstring): second receiver, rival count, counter donor."""
    opt, receiver, donor = a["option_id"], a["receiver"], a["donor"]

    # second receiver: the best of the other receivers with w > 0 for the same (donor,
    # option) block. Order: w (kuruş) descending, the receiver's window loss in the
    # option descending, receiver id.
    rival = w[(w["donor"] == donor) & (w["option_id"] == opt) & (w["receiver"] != receiver)
              & (w["w"] > 0)]
    rival = rival.groupby("receiver", as_index=False)["w"].max()
    k = loss[loss["option_id"] == opt].groupby("store_id")["lost_sales"].sum()
    rival = rival.assign(w=rival["w"].astype(float).round(2),
                         lost_sales=rival["receiver"].map(k).fillna(0.0))
    second = (ordering.sort(rival, ["w", "lost_sales", "receiver"], ascending=[False, False, True])
              .iloc[0]["receiver"] if len(rival) else None)

    # counter donor: cover < floor, the most stock; first the same option, else the same subcategory
    c = cover.set_index(["store_id", "option_id"])["cover"]
    hh = cells[cells["total"].gt(0)].copy()
    hh["cover"] = [c.get((m, o)) for m, o in zip(hh["store_id"], hh["option_id"])]
    hh = hh[hh["cover"].lt(cover_floor) & ~hh["store_id"].isin([receiver, donor, second])]

    def most(df):
        return (ordering.sort(df, ["total", "store_id", "option_id"],
                              ascending=[False, True, True]).iloc[0]) if len(df) else None

    counter = most(hh[hh["option_id"] == opt])
    other = False
    if counter is None:
        u = products.set_index("option_id")
        same = set(u.index[(u["subcategory"] == u.loc[opt, "subcategory"])
                           & (u["season_code"] == SEASON)]) - {opt}
        counter = most(hh[hh["option_id"].isin(same) & hh["store_id"].isin(a["istanbul"])])
        other = counter is not None
    return {"second": second, "rival_count": int(len(rival)),
            "counter": None if counter is None else str(counter["store_id"]),
            "counter_option": None if counter is None else str(counter["option_id"]),
            "counter_other_option": other}


def _pick_inner(products, stores, stock, greedy, mip, loss, cover, w, force=None,
                cover_floor: float = 6.0) -> tuple[Story, pd.DataFrame]:
    """(story, the ordered candidate table of the relaxation that applied). The table
    is one row when `force` is given."""
    products = products.astype({"option_id": str})
    stores = stores.astype({"store_id": str})
    stock = stock.astype({"store_id": str, "option_id": str})
    loss = loss.astype({"store_id": str, "option_id": str})
    cover = cover.astype({"store_id": str, "option_id": str})
    w = w.astype({"donor": str, "receiver": str, "option_id": str})
    cells = _cells(stock, products)

    if force is not None:
        opt, receiver, donor = (str(x) for x in force)
        if opt not in set(products["option_id"]):
            raise LookupError(f"--story: unknown option {opt}")
        for m in (receiver, donor):
            if m not in set(stores["store_id"]):
                raise LookupError(f"--story: unknown store {m}")
        block = pd.DataFrame([(donor, receiver, opt)], columns=["donor", "receiver", "option_id"])
        table = _assess(block, products, stores, cells, loss, greedy, mip)
        row = table.iloc[0]
        relaxed = _missed(row)
    else:
        table = table_all = _assess(greedy, products, stores, cells, loss, greedy, mip)
        fixed = table[["ok_product", "ok_receiver_istanbul", "ok_receiver_broken",
                       "ok_donor_region", "ok_donor_full_set", "ok_greedy_move"]].all(axis=1)
        table = table[fixed]
        relaxations = [(), *[(g,) for g in LOOSE_CRITERIA], *combinations(LOOSE_CRITERIA, 2)]
        chosen = None
        for relax in relaxations:
            ok = pd.Series(True, index=table.index)
            for name in LOOSE_CRITERIA:
                if name not in relax:
                    ok &= table[f"ok_{name}"]
            if ok.any():
                chosen = ordering.sort(
                    table[ok],
                    ["category_rank", "lost_sales", "option_id", "receiver", "w", "donor"],
                    ascending=[True, False, True, True, False, True])
                break
        if chosen is None:
            raise LookupError(
                "no candidate for the story: even with up to two criteria relaxed "
                "(subcategory, high_street, trabzon) no block the plan moves builds the scene. "
                "Blocks left as the criteria apply in turn: " + _funnel_text(_funnel(table_all)))
        table, row = chosen, chosen.iloc[0]
        relaxed = _missed(row)

    row = row.copy()
    row["istanbul"] = set(stores.loc[stores["city"] == RECEIVER_CITY, "store_id"])
    s = _side_roles(row, products, cells, loss, cover, w, cover_floor)
    if s["second"] is None:
        relaxed.append("no_second_receiver")
    if s["counter"] is None:
        relaxed.append("no_counter_donor")
    elif s["counter_other_option"]:
        relaxed.append("counter_donor_other_option")
    h = Story(option_id=str(row["option_id"]), model_name=str(row["model_name"]),
              receiver=str(row["receiver"]), donor=str(row["donor"]),
              second_receiver=s["second"], counter_donor=s["counter"],
              mip_moves_too=bool(row["in_mip"]), relaxed=relaxed,
              rival_receiver_count=s["rival_count"], counter_option_id=s["counter_option"])
    return h, table


def pick_from_tables(products: pd.DataFrame, stores: pd.DataFrame, stock: pd.DataFrame,
                     greedy: pd.DataFrame, mip: pd.DataFrame, loss: pd.DataFrame,
                     cover: pd.DataFrame, w: pd.DataFrame,
                     force: tuple[str, str, str] | None = None,
                     cover_floor: float = 6.0) -> Story:
    """The criteria logic, with DataFrame inputs only (`pick` gathers them from the data).

    products  option_id, model_name, subcategory, line, season_code, size_count
    stores    store_id, name, city, type (universe stores)
    stock     the decision-day SKU stock: store_id, option_id, product_id, size_order, units
    greedy    the greedy plan's moves: donor, receiver, option_id, units, w
    mip       the MIP plan's moves (same columns)
    loss      the receiver cell's window loss: store_id, option_id, lost_sales (option total)
    cover     store_id, option_id, cover
    w         the candidates' net value: donor, receiver, option_id, w
    force     (option_id, receiver, donor): overrides the choice"""
    return _pick_inner(products, stores, stock, greedy, mip, loss, cover, w, force, cover_floor)[0]


# ----------------------------------------------------------------- gathering the data

def _inputs(con, decision: date, p: Parameters, loss: pd.DataFrame) -> dict:
    """The data-dependent inputs of `pick_from_tables` (plans excluded)."""
    data.views(con, decision)
    products = con.execute(
        "select option_id, any_value(model_name) as model_name, any_value(subcategory) as "
        "subcategory, any_value(line) as line, any_value(season_code) as season_code, "
        "count(*) as size_count from product group by 1").df()
    stores = con.execute(
        "select m.store_id, m.name, m.city, m.type from store m join bt_store b using (store_id)"
    ).df()
    stock = con.execute(
        "select s.store_id, u.option_id, s.product_id, u.size_order, s.units "
        "from bt_stock s join product u using (product_id) where s.date = ?", [decision]).df()
    return {
        "products": products, "stores": stores, "stock": stock,
        "loss": _window_loss(con, loss, decision, p, set(stores["store_id"])),
        "cover": metrics.covers(con, decision, p)[["store_id", "option_id", "rate", "cover"]],
        "w": weighting.weigh(candidates_mod.generate(con, decision, p), p)[
            ["donor", "receiver", "option_id", "w"]],
    }


def _window_loss(con, loss: pd.DataFrame, decision: date, p: Parameters,
                 universe: set[str]) -> pd.DataFrame:
    """The cell loss inside the window from the raw `lost_sales_simple` rows, option
    total: `[store_id, option_id, lost_sales]`."""
    t = measure.loss_table(loss, decision, p.measure_weeks, universe, "lost_sales")
    mapping = con.execute("select product_id, option_id from product").df().astype(str)
    t = t.astype({"product_id": str}).merge(mapping, on="product_id", how="left")
    g = t.groupby(["store_id", "option_id"], as_index=False, sort=False)["lost_sales"].sum()
    return ordering.sort(g, ["store_id", "option_id"]).reset_index(drop=True).astype(
        {"store_id": str})


def default_choice(greedy: pd.DataFrame, mip: pd.DataFrame) -> tuple[str, str, str]:
    """`USER_CHOICE`; `LookupError` if greedy AND the MIP no longer move the block (no fallback)."""
    opt, receiver, donor = USER_CHOICE
    missing = [name for name, plan in (("greedy", greedy), ("mip", mip))
               if not ((plan["donor"].astype(str) == donor)
                       & (plan["receiver"].astype(str) == receiver)
                       & (plan["option_id"].astype(str) == opt)).any()]
    if missing:
        raise LookupError(f"USER_CHOICE {USER_CHOICE} is no longer moved in these plans: "
                          f"{', '.join(missing)}. The code or the data changed; --candidates "
                          "lists the nearest scenes, --story picks another scene.")
    return USER_CHOICE


def nearest_candidates(products, stores, stock, greedy, mip, loss, n: int = 10) -> pd.DataFrame:
    """Orders the plan's blocks by the number of criteria they miss (the nearest scenes):
    count ascending, category priority, loss descending, option_id. `missed` lists the
    criteria names."""
    products = products.astype({"option_id": str})
    stores = stores.astype({"store_id": str})
    cells = _cells(stock.astype({"store_id": str, "option_id": str}), products)
    t = _assess(greedy, products, stores, cells,
                loss.astype({"store_id": str, "option_id": str}), greedy, mip)
    tm = t.apply(_missed, axis=1)
    t = t.assign(missed=tm.map(", ".join), n_missed=tm.map(len))
    t = ordering.sort(t, ["n_missed", "category_rank", "lost_sales", "option_id", "receiver",
                          "donor"], ascending=[True, True, False, True, True, True])
    return t.head(n)[["option_id", "subcategory", "receiver", "donor", "lost_sales", "w",
                      "in_mip", "n_missed", "missed"]].reset_index(drop=True)


def pick(con, decision: date, greedy, mip, loss: pd.DataFrame,
         force: tuple[str, str, str] | None = None, p: Parameters | None = None) -> Story:
    """Picks the story from the data. `greedy` and `mip` are `pipeline`'s `Plan`s;
    `loss` is the output of `prep.read_loss` (the raw Simple rows). `p` the default
    model constants. Without `force`, `USER_CHOICE` (`default_choice` checks it)."""
    p = p or Parameters()
    if force is None:
        force = default_choice(greedy.moves, mip.moves)
    g = _inputs(con, decision, p, loss)
    return pick_from_tables(greedy=greedy.moves, mip=mip.moves, force=force,
                            cover_floor=p.donor_cover_floor, **g)


# ------------------------------------------------------------------------ summary

def _plain(v):
    """numpy/pandas scalars to plain Python."""
    if hasattr(v, "item"):
        return v.item()
    return v


def summary(con, decision: date, h: Story, loss: pd.DataFrame, greedy=None, mip=None,
            p: Parameters | None = None, inputs: dict | None = None) -> dict:
    """The scene's numbers for the report.

    `option`: id and product attributes; for each role (`receiver`, `donor`,
    `second_receiver`, `counter_donor`): store name/city/type, stock size by size,
    total, 8-week rate, cover, STR, the window loss (total and size by size). `moves`:
    the units and `w` the plans give this block and the second receiver (if the plans
    are given). `inputs`: `_inputs`'s output (gathered if not given; the data queries
    are expensive, the CLI reuses the same)."""
    p = p or Parameters()
    g = inputs if inputs is not None else _inputs(con, decision, p, loss)
    str_all = metrics.sell_through(con, decision)
    universe = set(g["stores"]["store_id"])
    kt = measure.loss_table(loss, decision, p.measure_weeks, universe, "lost_sales").astype(
        {"store_id": str, "product_id": str})
    store = g["stores"].set_index("store_id")
    product_cache: dict[str, pd.DataFrame] = {}

    def products_of(opt):
        if opt not in product_cache:
            product_cache[opt] = con.execute(
                "select u.product_id, u.size, u.size_order, u.colour, u.list_price from product u "
                "where u.option_id = ? order by u.size_order", [opt]).df()
        return product_cache[opt]

    def role(m, opt):
        product = products_of(opt)
        stock = g["stock"][(g["stock"]["option_id"] == opt) & (g["stock"]["store_id"] == m)]
        cv = g["cover"][(g["cover"]["option_id"] == opt) & (g["cover"]["store_id"] == m)]
        st = str_all[(str_all["option_id"] == opt) & (str_all["store_id"] == m)]
        s = stock.merge(product[["product_id", "size"]], on="product_id")
        units = dict(zip(s["size"], s["units"].astype(int)))
        k = kt.merge(product[["product_id", "size"]].astype(str), on="product_id", how="inner")
        k = k[k["store_id"] == m]
        return {
            "store_id": m, "option_id": opt, "name": store.loc[m, "name"],
            "city": store.loc[m, "city"], "type": store.loc[m, "type"],
            "sizes": {b: units.get(b, 0) for b in product["size"]},
            "total": int(sum(units.values())),
            "rate_8w": _plain(cv["rate"].iloc[0]) if len(cv) else None,   # none for a cell without stock
            "cover": _plain(cv["cover"].iloc[0]) if len(cv) else p.large_cover,
            "sell_through": _plain(st["sell_through"].iloc[0]) if len(st) else None,
            "window_loss": float(k["lost_sales"].sum()),        # fractional; rounded when printed
            "loss_by_size": {b: float(x) for b, x in zip(k["size"], k["lost_sales"])},
        }

    product = products_of(h.option_id)
    chosen = g["products"].set_index("option_id").loc[h.option_id]
    result = {
        "option": {"option_id": h.option_id, "model_name": h.model_name,
                   "subcategory": chosen["subcategory"], "line": chosen["line"],
                   "season_code": chosen["season_code"], "colour": product["colour"].iloc[0],
                   "list_price": _plain(product["list_price"].iloc[0]),
                   "sizes": list(product["size"])},
        "decision_date": decision.isoformat(), "mip_moves_too": h.mip_moves_too,
        "relaxed": h.relaxed, "rival_receiver_count": h.rival_receiver_count,
        "receiver": role(h.receiver, h.option_id), "donor": role(h.donor, h.option_id),
        "second_receiver": role(h.second_receiver, h.option_id) if h.second_receiver else None,
        "counter_donor": (role(h.counter_donor, h.counter_option_id or h.option_id)
                          if h.counter_donor else None),
    }
    if greedy is not None and mip is not None:
        def move(plan, donor, receiver):
            r = plan.moves
            r = r[(r["donor"].astype(str) == donor) & (r["receiver"].astype(str) == receiver)
                  & (r["option_id"].astype(str) == h.option_id)]
            return ({"units": int(r["units"].sum()), "w": float(r["w"].sum())} if len(r) else None)
        result["block_moves"] = {
            "greedy": move(greedy, h.donor, h.receiver), "mip": move(mip, h.donor, h.receiver),
            "greedy_second": move(greedy, h.donor, h.second_receiver) if h.second_receiver else None,
            "mip_second": move(mip, h.donor, h.second_receiver) if h.second_receiver else None}
        # the candidate receivers for the same (donor, option) block, in w order (the
        # network problem's evidence)
        w = g["w"][(g["w"]["donor"] == h.donor) & (g["w"]["option_id"] == h.option_id)]
        w = ordering.sort(w, ["w", "receiver"], ascending=[False, True]).head(5)
        result["block_receiver_candidates"] = [{"receiver": r_, "w": float(x)}
                                               for r_, x in zip(w["receiver"], w["w"])]
    return result


# ------------------------------------------------------------------------- CLI

def parse_story(text: str) -> tuple[str, str, str]:
    """`OPTION:RECEIVER:DONOR` → (option_id, receiver, donor)."""
    parts = text.split(":")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"--story must be OPTION:RECEIVER:DONOR, got: {text!r}")
    return parts[0], parts[1], parts[2]


def _print(o: dict) -> None:
    op = o["option"]
    print(f"option: {op['option_id']}  {op['model_name']}  ({op['subcategory']}, {op['line']}, "
          f"{op['season_code']}, {op['colour']}, list {op['list_price']:.0f} TRY)")
    print(f"decision date: {o['decision_date']}  |  MIP moves it too: {o['mip_moves_too']}  |  "
          f"relaxed: {o['relaxed'] or 'none (every criterion met)'}")
    sizes = op["sizes"]
    print("block moves:", o.get("block_moves"))
    for name in ("receiver", "donor", "second_receiver", "counter_donor"):
        r = o[name]
        if r is None:
            print(f"\n{name}: none")
            continue
        size_text = "  ".join(f"{b}:{r['sizes'][b]}" for b in sizes)
        str_ = f"{r['sell_through']:.2f}" if r["sell_through"] is not None else "-"
        print(f"\n{name}: {r['name']} ({r['store_id']}, {r['city']}, {r['type']})  "
              f"option {r['option_id']}")
        print(f"  stock: {size_text}  total {r['total']}")
        rate = f"{r['rate_8w']:.2f}" if r["rate_8w"] is not None else "-"
        print(f"  rate (8 weeks): {rate}/week  cover: {r['cover']:.1f}  STR: {str_}")
        kb = "  ".join(f"{b}:{x:.0f}" for b, x in r["loss_by_size"].items()) or "-"
        print(f"  window loss (Simple): {r['window_loss']:.0f}  size by size: {kb}")
    print(f"\nrival receivers (the other candidates for the same donor+option block): "
          f"{o['rival_receiver_count']}")
    if o.get("block_receiver_candidates"):
        print("the block's candidate receivers (w):",
              [(a["receiver"], round(a["w"], 1)) for a in o["block_receiver_candidates"]])


def main(argv: list[str] | None = None) -> dict:
    a = argparse.ArgumentParser(prog="python -m block_transfer.story",
                                description=__doc__.split("\n")[0])
    a.add_argument("--story", metavar="OPTION:RECEIVER:DONOR", default=None,
                   help=f"overrides the choice (default USER_CHOICE {USER_CHOICE})")
    a.add_argument("--candidates", action="store_true",
                   help="list the scenes nearest the criteria ladder")
    a.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help=f"prep outputs (default {DEFAULT_OUTPUT})")
    a.add_argument("--db", type=Path, default=None, help="v4 DuckDB file (default: the shared path)")
    args = a.parse_args(argv)
    force = parse_story(args.story) if args.story else None

    con = data.connect(args.db)
    p = Parameters()
    decision = data.decision_date(con)
    data.views(con, decision)
    greedy, _ = pipeline(con, decision, p, "greedy", cache=args.output / "plans")
    mip, _ = pipeline(con, decision, p, "mip", cache=args.output / "plans")
    loss = prep.read_loss(args.output, con, decision, p.measure_weeks)

    inputs = _inputs(con, decision, p, loss)
    if force is None:
        force = default_choice(greedy.moves, mip.moves)
    if args.candidates:
        nc = nearest_candidates(inputs["products"], inputs["stores"], inputs["stock"],
                                greedy.moves, mip.moves, inputs["loss"])
        print("the scenes nearest the criteria ladder (by the number of criteria missed):")
        with pd.option_context("display.width", 220, "display.max_columns", 20):
            print(nc.to_string(index=False))
        print()
    h, _ = _pick_inner(greedy=greedy.moves, mip=mip.moves, force=force,
                       cover_floor=p.donor_cover_floor, **inputs)
    o = summary(con, decision, h, loss, greedy=greedy, mip=mip, p=p, inputs=inputs)
    _print(o)
    return o


if __name__ == "__main__":
    main()
