"""The referee: the measurement window and the oracle inputs that come from the hidden truth (measurement only;
spec §4, §5; Ruling R-PF2, R15).

    start, end = window(k, season)    # the season + outlet transfer window [start, end): the case's one window
    true_demand(lum, season)          # option_id → total demand in the window (units), from the path's Lumoda run
    true_share()                      # the engine's substitution share, in the `transfer_share` schema (source "truth")
    moq_excess(lum, season, w)        # option_id → the units the MOQ floor added to Lumoda's initial buy

This module is on the measurement side (`tests/test_leak.py` `MEASURE_MODULES`; `simulation.RUN_EXCLUDED`).
The decision modules do not import it; the oracle arms (Task 7) take the hidden input from here and give it
to `model.build_inputs` as an **argument**.

**The window** (`window`). From the earliest launch of the game season's (`constants.GAME_SEASONS`)
Collection options to `OUTLET_TRANSFER_DAYS` (84) days after the latest exit: `[min launch, max exit +
84)`. The 84 days after the exit are v4's outlet transfer window (`perakende_veri.v4.cesit`); the same as
the Markdown calendar's side-effect window. AW24 [2024-08-19, 2025-05-19), SS25 [2025-02-10, 2025-11-17);
`end` is a Monday (the store stock snapshot day). The dates are read from the run's own `product` table.
`metrics` and `true_demand` use this window; no other window is defined anywhere.

**True demand** (`true_demand`; R-PF2, R15). For every Collection option of the game season the window's
`truth.demand` total (every store and ONL; met + unmet, SKU → option), **from the given Lumoda run**: the
path's customer stream and the demand on Lumoda's price path (markdown included), not the λ at list price.
So it changes from path to path; it is the same quantity as the `model`'s own estimate. An option with no
demand row is 0. A run that cuts raises `ValueError` (a multiplier or a cut in `meta`).

**True share** (`true_share`). `perakende_veri.v4.sabitler.IKAME_PAYI` (the dictionary the engine's
substitution step reads), with the columns `subcategory, share, event_count, source`: `event_count` 0,
`source` "truth"; in `subcategory` order. The generator keys it by its own (Turkish) subcategory labels; they
are translated through the glossary (`values.tsv`). The input of the `oracle_share` arm and of
`metrics.transfer_error`.

**MOQ excess** (`moq_excess`). Lumoda's initial buy is `max(MOQ, round up to 10(forecast))`, then clipped
by the supplier's capacity (`perakende_veri.v4.plan.ilk_alim`). `forecast` is the pre-MOQ demand forecast
from Lumoda's plan λ (`plan.talep_tahmini(w.plan_ozeti, w.optionlar)`; not published). The excess per
option = `max(0, initial order units − round up to 10(forecast))`: 0 if the MOQ does not bind, 0 if the
capacity clipped, MOQ − the rounded forecast if the MOQ binds. The initial order units from `lum`'s
`purchase_order` table (type `initial`). `w` is the Lumoda world (`initial_allocation.engine.world`; the plan
is the same across arms); its options frame lists the world's options in the generator's row order, under
English ids.

**Order.** The option lists are in canonical order (`ordering`), the true share's subcategories too.
"""

import numpy as np
import pandas as pd
from perakende_veri.v4 import sabitler as v4_constants
from perakende_veri.v4.cesit import OUTLET_AKISI_GUN as OUTLET_TRANSFER_DAYS
from perakende_veri.v4.plan import moq_yuvarla as round_to_moq
from perakende_veri.v4.plan import talep_tahmini as demand_forecast
from retail_lab_data import glossary as _glossary

from sku_rationalisation import constants, ordering
from sku_rationalisation.demand_transfer import COLUMNS as SHARE_COLUMNS

_G = _glossary.load()
LINE = "Collection"
INITIAL = "initial"                       # purchase_order.type of an initial order (values.tsv: ilk)
PRODUCT = ["product_id", "option_id", "line", "season_code", "subcategory", "price_segment", "cost_price",
           "launch_date", "exit_date"]


# ---------------------------------------------------------------------------
# Scope and window
# ---------------------------------------------------------------------------


def game_season(season: str) -> str:
    if season not in constants.GAME_SEASONS:
        raise ValueError(f"the season must be one of {constants.GAME_SEASONS}: {season!r}")
    return season


def product_table(k) -> pd.DataFrame:
    """The run's `product` table (the `PRODUCT` columns; ids and labels str)."""
    u = k.table("product", PRODUCT)
    for c in ("product_id", "option_id", "line", "season_code", "subcategory", "price_segment"):
        u[c] = u[c].astype(str)
    return u


def scope(product: pd.DataFrame, season: str) -> pd.DataFrame:
    """The game season's Collection SKUs (`product_table` rows)."""
    game_season(season)
    u = product[(product["line"] == LINE) & (product["season_code"] == season)]
    if u.empty:
        raise ValueError(f"no {season} Collection option in the run's product table")
    return u


def window(k, season: str, product: pd.DataFrame | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The season + outlet transfer window `[start, end)` (module note). `product`: the run's
    `product_table` (not read again)."""
    u = scope(product_table(k) if product is None else product, season)
    start = pd.Timestamp(u["launch_date"].min()).normalize()
    end = pd.Timestamp(u["exit_date"].max()).normalize() + pd.Timedelta(days=OUTLET_TRANSFER_DAYS)
    if end.dayofweek != 0:
        raise ValueError(f"the window's end is not a Monday (no store stock snapshot): {end.date()}")
    return start, end


def in_window(date: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    t = pd.to_datetime(date)
    return ((t >= start) & (t < end)).to_numpy()


# ---------------------------------------------------------------------------
# Oracle inputs
# ---------------------------------------------------------------------------


def is_lumoda(k) -> bool:
    return k.meta.get("initial_buy_multiplier") is None and not k.meta.get("cut")


def _options(scoped: pd.DataFrame) -> pd.Index:
    return pd.Index(ordering.sort_values(scoped["option_id"].unique(), "option_id"), name="option_id")


def true_demand(lum, season: str) -> pd.Series:
    """option_id → total demand in the window, units (module note); in `option_id` order, named "demand"."""
    if not is_lumoda(lum):
        raise ValueError("true_demand is read from the path's Lumoda run (a run with no multiplier and no cut)")
    u = product_table(lum)
    sc = scope(u, season)
    start, end = window(lum, season, u)
    g = lum.table("truth", ["date", "product_id", "demand"], products=sc["product_id"])
    g = g[in_window(g["date"], start, end)]
    sku_option = sc.set_index("product_id")["option_id"]
    t = g["demand"].astype(np.int64).groupby(g["product_id"].astype(str).map(sku_option)).sum()
    return t.reindex(_options(sc), fill_value=0).astype(np.int64).rename("demand")


def true_share() -> pd.DataFrame:
    """The engine's `IKAME_PAYI` in the `transfer_share` schema (module note)."""
    p = {_G.value("urun", "alt_kategori", k): float(v) for k, v in v4_constants.IKAME_PAYI.items()}
    sub = ordering.sort_values(p, "subcategory")
    return pd.DataFrame({"subcategory": sub, "share": [p[a] for a in sub],
                         "event_count": np.zeros(len(sub), dtype=np.int64), "source": "truth"})[SHARE_COLUMNS]


def initial_buy(k, season: str | None = None) -> pd.Series:
    """option_id → the initial order units in the run's `purchase_order` table (type `initial`, the SKUs'
    total); with `season` only its Collection options (0 without an order)."""
    po = k.table("purchase_order", ["type", "option_id", "units"])
    po = po[po["type"].astype(str) == INITIAL]
    a = po["units"].astype(np.int64).groupby(po["option_id"].astype(str)).sum()
    if season is None:
        return a.reindex(ordering.sort_values(a.index, "option_id")).rename("units")
    opt = _options(scope(product_table(k), season))
    return a.reindex(opt, fill_value=0).astype(np.int64).rename("units")


def moq_excess(lum, season: str, w) -> pd.Series:
    """option_id → the units the MOQ floor added to Lumoda's initial buy (module note)."""
    units = initial_buy(lum, season)
    forecast = pd.Series(demand_forecast(w.native.plan_ozeti, w.native.optionlar),
                         index=w.options["option_id"].astype(str).to_numpy())
    rounded = round_to_moq(forecast.reindex(units.index).to_numpy(dtype=float), 0)
    return pd.Series(np.maximum(units.to_numpy() - rounded, 0).astype(np.int64), index=units.index,
                     name="moq_excess")
