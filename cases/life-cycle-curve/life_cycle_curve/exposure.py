"""Sibling stock-out exposure (spec §3.2): the published trace of the unseen cause of substitution flow.

Substitution does not show in the published sales, but its cause does: when sibling options sell out,
unmet demand flows to the options in stock and inflates their observed rate. This module measures that
cause; correcting the curve is `curve`'s job.

    sibling_set(product)                      -> per option (subcategory, price_segment, continuity)
    exposure_table(con, records, end)         -> exposure, siblings, continuity_siblings per record row
    exposure_bin(exposure, n)                 -> 0 = the lowest exposure

A decision module: it imports neither `markdown_calendar.game`, nor `perakende_veri`, nor the engine;
`con` is an open DuckDB connection showing the published tables (`stock`, `sales`, `product`). To read the
engine's substitution group `perakende_veri/v4/motor/satis.py:_ikame_yapisi` was inspected (not
imported): group = (store, subcategory, price segment) at **option** level, across lines and seasons; the
category substitution picks the receiver among "other options" (the source itself and its own sizes
excluded).

**Sibling set.** The same (`store_id`, `subcategory`, `price_segment`), every line and season, the option
itself excluded. CONTINUITY items (`season_code = 'CONTINUITY'`: Basic and NOS; the engine's continuity
rule) are in the set but also counted as `continuity_siblings`: they rarely sell out, so they dilute the
exposure.

**Calendar alignment.** The `week` of `Records.records` counts from the option's launch; a `stock` row is
written on Monday and carries the **previous** week's in-stock days (`motor/dongu.py`: `stoklu_gun` =
d−7…d−1). The option's week w from launch (days [launch+7w, launch+7w+7)) therefore matches the row
`date = launch + 7(w+1)`; the siblings are read on the same `date` (even an option of another season).

**Active sibling-week.** A sibling counts if that week's window meets its [launch, exit): out-of-stock
days before the launch and after the exit raise no demand (λ = 0 in the engine) and are not stock-outs.
An option the store does not carry has no `stock` row at all; siblings are only what the store carries.

**Weight.** The sibling's in-stock day rate in its base window: Σ gross sales units ÷ Σ in-stock cell-days
over `BASE_WEEKS` weeks from the sibling's first in-stock week for (store, option). A **size** proxy (a
fast seller's stock-out feeds more substitution flow); not a demand proxy, demand is not observed. The
base window is tied to the sibling's own launch because the life cycle itself lowers the rate of sale:
the mean over the whole history would always show an ageing option as small. Exposure is weighted at
cell-day level: Σ w·out-of-stock cell-days ÷ Σ w·cell-days (w = rate).

**Limit.** The stock-out of the option's **own** sizes does not enter the exposure: it is that cell's own
censoring and E1 already handles it by using in-stock cell-days only; but this leaves outside the exposure
the demand that flows to a neighbouring size when its own size sells out (5% size substitution in the
engine).

End cut: every query filters `< end` (the `stock` row `date < end`; the base window's sales at most up to
the week of the last stock row used). A record row whose week row falls on or after `end` has an
**unmeasurable** exposure: `NaN` (not 0; so as not to slip it silently into the most reliable bin) and
`exposure_bin` makes it −1.

**Monday cut (measured).** In fact `end` is a Monday (`LEARNING_END`) and the `in_stock_days` of that
date's `stock` row describe the days [end−7, end); but the same row's stock **level** is the photograph of
the end morning (`learning`: unseen). So the row is not read at all (`<`, not `<=`). Nothing is lost by
it: in path 0's AW24 `Records.records` (358,957 rows, learnt season AW23) the latest record week matches
`date = 2024-02-26`; no row falls on the `end` (2024-11-11) row or later, the NaN and `exposure_bin == −1`
counts are 0. The learnt seasons are closed (exit + 84 days < end), so this is structural. If needed
(`<=`) only `in_stock_days` could be used without reading the level; not needed so far, so not opened.
"""

from datetime import date

import numpy as np
import pandas as pd

from life_cycle_curve import constants

# The window whose rate is the weight: weeks from the sibling's first in-stock week
BASE_WEEKS = 4

_CONTINUITY_SEASON = "CONTINUITY"


def sibling_set(product: pd.DataFrame) -> pd.DataFrame:
    """The sibling-set key per option: `option_id, subcategory, price_segment, continuity`.

    Options carrying the same (`subcategory`, `price_segment`) key (the store match is done in the query)
    are one set; line and season do not enter the key. `product` is the SKU-level `product` table
    (`option_id`, `subcategory`, `price_segment`, `season_code`)."""
    k = product[["option_id", "subcategory", "price_segment"]].astype(str).copy()
    k["continuity"] = (product["season_code"].astype(str) == _CONTINUITY_SEASON).to_numpy()
    k = k.drop_duplicates("option_id").reset_index(drop=True)
    return k


def _product_table(con) -> pd.DataFrame:
    return con.execute("""
        select product_id::varchar as product_id, option_id::varchar as option_id,
               subcategory::varchar as subcategory, price_segment::varchar as price_segment,
               season_code::varchar as season_code,
               launch_date::date as launch, coalesce(exit_date::date, date '9999-12-31') as exit
        from product""").df()


# The query skeleton. `ur` (SKU: option, key, continuity, launch, exit) and `k` (record row: seq,
# store_id, product_id, week) are registered Python tables. Date comparisons by column type; `$end` and
# `$base` are parameters.
_QUERY = """
with
mg as (select distinct store_id from k),
-- active sibling-week: stock row (the previous week's in-stock days) + meeting the option window
sk as (
    select s.store_id::varchar as m, u.option_id, u.subcategory as sub, u.price_segment as seg,
           u.continuity, s.date::date as t, s.in_stock_days::int as g
    from stock s
    join ur u on s.product_id::varchar = u.product_id
    where s.date < $end
      and s.store_id::varchar in (select store_id from mg)
      and s.date::date > u.launch
      and s.date::date - 7 < u.exit
),
-- base window: BASE_WEEKS rows from the first in-stock week for (store, option)
first_week as (select m, option_id, min(t) as fw from sk where g > 0 group by 1, 2),
win as (
    select sk.m, sk.option_id, first_week.fw, max(sk.t) as last_t, sum(sk.g) as days
    from sk join first_week using (m, option_id)
    where sk.t >= first_week.fw and sk.t < first_week.fw + to_days(7 * $base)
    group by 1, 2, 3
),
sold as (
    select s.store_id::varchar as m, u.option_id, sum(s.units) as a
    from sales s
    join ur u on s.product_id::varchar = u.product_id
    join win p on p.m = s.store_id::varchar and p.option_id = u.option_id
    where s.units > 0 and s.date < $end
      and s.date::date >= p.fw - 7 and s.date::date < p.last_t
      and s.store_id::varchar in (select store_id from mg)
    group by 1, 2
),
sibling_weight as (
    select p.m, p.option_id, case when p.days > 0 then coalesce(a.a, 0) / p.days else 0 end as w
    from win p left join sold a using (m, option_id)
),
-- option × week: out-of-stock cell-days and cell-days (unweighted)
ow as (
    select m, option_id, sub, seg, continuity, t,
           sum(7 - g) as out_of_stock, 7 * count(*) as days
    from sk group by 1, 2, 3, 4, 5, 6
),
oww as (
    select ow.*, coalesce(a.w, 0) as w
    from ow left join sibling_weight a using (m, option_id)
),
-- (store, subcategory, price segment) × week totals
gr as (
    select m, sub, seg, t, sum(w * out_of_stock) as ws, sum(w * days) as wg,
           count(*) as n, sum(continuity::int) as nc
    from oww group by 1, 2, 3, 4
)
select ko.seq,
       case when ko.t >= $end then null
            when g.wg is null then 0.0
            when g.wg - coalesce(o.w * o.days, 0) > 1e-9 * g.wg
                 then least(greatest((g.ws - coalesce(o.w * o.out_of_stock, 0))
                                     / (g.wg - coalesce(o.w * o.days, 0)), 0.0), 1.0)
            else 0.0 end as exposure,
       case when ko.t >= $end or g.n is null then 0
            else g.n - (o.option_id is not null)::int end as siblings,
       case when ko.t >= $end or g.n is null then 0
            else g.nc - coalesce(o.continuity::int, 0) end as continuity_siblings
from (select k.seq, k.store_id, u.option_id, u.subcategory as sub, u.price_segment as seg,
             u.launch + to_days(7 * (k.week + 1)::int) as t
      from k join ur u on u.product_id = k.product_id) ko
left join gr g on g.m = ko.store_id and g.sub = ko.sub and g.seg = ko.seg and g.t = ko.t
left join oww o on o.m = ko.store_id and o.option_id = ko.option_id and o.t = ko.t
order by ko.seq
"""


def exposure_table(con, records: pd.DataFrame, end: date) -> pd.DataFrame:
    """Adds `exposure` (0–1; NaN if unmeasurable), `siblings` and `continuity_siblings` to every
    (cell, week) row of `records`. `records` carries the columns `store_id`, `product_id`, `week`
    (`Records.records`); the row order and the other columns are kept. The definition is in the module
    docstring."""
    # the sibling-set key is made in one place (sibling_set); the query uses it
    product = _product_table(con)
    ur = product.merge(sibling_set(product), on=["option_id", "subcategory", "price_segment"], how="left")
    k = pd.DataFrame({"seq": np.arange(len(records), dtype=np.int64),
                      "store_id": records["store_id"].astype(str).to_numpy(),
                      "product_id": records["product_id"].astype(str).to_numpy(),
                      "week": records["week"].to_numpy(np.int64)})
    con.register("ur", ur)
    con.register("k", k)
    try:
        r = con.execute(_QUERY, {"end": pd.Timestamp(end), "base": BASE_WEEKS}).df()
    finally:
        con.unregister("ur")
        con.unregister("k")
    out = records.copy()
    out["exposure"] = r["exposure"].to_numpy(np.float64)
    out["siblings"] = r["siblings"].to_numpy(np.int64)
    out["continuity_siblings"] = r["continuity_siblings"].to_numpy(np.int64)
    return out


def exposure_bin(exposure: pd.Series, n: int = constants.EXPOSURE_BINS) -> pd.Series:
    """Splits the exposure into `n` bins of equal mass; 0 = the lowest. Equal values share a bin (if all
    are zero all are in bin 0). A value equal to a bin edge stays in the lower bin, so some bins can stay
    empty. NaN (unmeasurable) is −1."""
    if n < 1:
        raise ValueError(f"the number of bins must be at least 1: {n}")
    v = exposure.to_numpy(np.float64)
    known = ~np.isnan(v)
    d = np.full(len(v), -1, dtype=np.int64)
    if known.any():
        edges = np.quantile(v[known], np.arange(1, n) / n)
        d[known] = np.searchsorted(edges, v[known], side="left")
    return pd.Series(d, index=exposure.index, name="bin")
