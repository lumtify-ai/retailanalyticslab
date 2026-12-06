"""The `model` arm (spec §4): for every option it compares two worlds and cuts it if the expected net value is
negative.

    share = demand_transfer.transfer_share(source.group_states(con, t), source.daily_sales(con, t))
    g = build_inputs(con, "AW24", share=share)  # decision-moment data; demand=None → its own estimate
    d = value(g)                                # option_id, expected_carry, expected_cut, net, cut
    c = multipliers(g, d)                       # {option_id: multiplier} → simulation.run(multipliers=c)

The oracle arms are not separate modules: `oracle_demand` is `build_inputs(..., demand=<from the referee>)`,
`oracle_share` is `build_inputs(share=<from the referee>)`; both call `value` (Task 7). Hidden input comes
here only as an argument.

**Two worlds.** Option `i`: planned units `q` (Lumoda's initial order units), cost `a`, its group's
(subcategory, price segment) unit gross profit `m`, its subcategory's transfer share `p`, season demand `D`
(units; met + unmet, on Lumoda's price path; Ruling R-PF2), expected sales `S = E[min(D, q)]`.

    carry  = S × (a + m) − a × q            # every unit sold leaves the group's unit gross profit;
                                            # every unit not sold is written off at cost (end-of-season leftover)
    cut    = p × S × m                      # p of the demand the option itself would meet moves to the
                                            # group's other options, at their margin
    net    = carry − cut = m × S − a × (q − S) − p × m × S;   cut if net < 0

The two worlds are counted as consistent (Ruling R14): the demand the option cannot meet (`D − S`, once the
plan runs out) moves with the same `p` in both worlds and cancels in the difference; only the `S` units the
option would meet from its own plan tell the two worlds apart. Carrying gains the margin of the part of
those units the transfer would not win anyway; its cost is the cost price of the units not sold. The unit
revenue `a + m` was chosen (instead of the option's own list price × the realisation rate): in both worlds a
unit sold is weighted with the same margin, and the decision looks only at units. Goods not sold are taken
as not sold in the outlet transfers either (the leftover is worth 0; the same as spec §5's contribution).

**Demand uncertainty** (`demand=None`; `ratio_table`). The plan × the past's realised ÷ plan ratio: `D = q ×
R`, `R` the empirical distribution of the `sales_units_t ÷ plan_units` ratios of the subcategory's Collection
options **closed** before the decision moment with a known plan (seen since launch; the `plan_units` of a
season before the window such as AW22 is NA and is filtered; Ruling R12). With fewer than
`DEMAND_RATIO_MIN` rows in the subcategory, all of the chain's rows. So `E[D] = q × mean(R)`,
`S = q × mean(min(R, 1))`: options that sold above plan in the past (with RPT's extra buy) count as plan,
those below as that fraction of the plan. An open season is not counted (its ratio is not a season total).
If `demand` is given (the oracle) the distribution is a single point: `S = min(D, q)`.

**Known biases.**

- Realised sales are a lower bound of demand (the stock-out loss is not seen): `R` and `S` down.
- The distribution does not depend on the plan's size, so net is proportional to `q`; the cut decision
  depends not on the planned units but on the option's group and prices (the oracle demand arm separates
  this).
- Sales above plan (RPT's extra buy) are not counted on the carry side: it only makes carrying look small.
- On the cut side the leftover risk of the extra units given to the others is ignored (the extra units
  always sell): it leans towards cutting.

**The margin** (`margin_table`; `build_inputs` builds it). Per (subcategory, price segment) the past options'
unit gross profit up to the decision moment: `Σ(revenue − sales × cost) ÷ Σ sales`, from the rows with a
known plan (seen since launch); an open season counts as it stood that day (part of its markdown is not there
yet; the margin a little up). With fewer than `MARGIN_MIN` rows in the group (a new or sparse group): the
chain's price realisation rate (`Σ revenue ÷ Σ sales × list`) × the group candidates' mean list price − mean
cost.

**The share** (Ruling R11). The `transfer_share` output as it is, by `subcategory`: the subcategory share at
≥200 events, below that the chain share (the `source` column says which). The share must be in [0, 1] (NaN
raises).

**Planned units 0**: a candidate with them raises `ValueError`: cutting it changes nothing, nor does carrying
it; there is none in the real data (the smallest plan AW24 630, SS25 400).

**The multiplier.** A cut option gets 0 (it stays in the range and buys no goods; spec §2). In a group
(subcategory, price segment) with a cut, the options kept get `1 + Σ cut (p × S) ÷ Σ kept plan`: the demand
expected to move from the cut ones is spread over the kept ones by their plan shares (`Σ (multiplier − 1) ×
q = Σ p × S`; R14). A group without a cut does not enter the map; a group cut entirely has nowhere for the
demand to go (only 0s). The increase can be clipped at the supplier's capacity (Ruling R1, in the core);
requested ↔ given is reported in Task 7.

**Order.** The candidates come sorted by option id and the history by (launch, option id), both in
canonical order (`source`); the margin table lists the groups and the multiplier map the option ids in
canonical order (`ordering`), so the float sums and the row orders are the Turkish edition's.

A decision module: it imports neither `perakende_veri` nor the measurement modules and reads no name of the
hidden truth. Only `build_inputs` touches the connection (through the `source` door); the others are pure
over tables.
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from sku_rationalisation import ordering, source
from sku_rationalisation.constants import DEMAND_RATIO_MIN, MARGIN_MIN

GROUP = ["subcategory", "price_segment"]
_GROUP_KINDS = [("subcategory", "subcategory"), ("price_segment", "price_segment")]
VALUE_COLUMNS = ["option_id", "expected_carry", "expected_cut", "net", "cut"]


@dataclass(frozen=True, eq=False, kw_only=True)
class Inputs:
    """The decision inputs of an arm run (one game season).

    candidates  `source.candidates` (the season's Collection options, planned units)
    history     `source.history(con, t)` (with the price columns)
    share       the `demand_transfer.transfer_share` schema: `subcategory, share, event_count, source`
    demand      option_id → season demand units (R-PF2); None → plan × the past's ratio distribution
    margin      (subcategory, price_segment) → unit gross profit (TRY)
    """

    candidates: pd.DataFrame
    history: pd.DataFrame
    share: pd.DataFrame
    demand: pd.Series | None = None
    margin: pd.Series


# ---------------------------------------------------------------------------
# What is read from the past
# ---------------------------------------------------------------------------


def ratio_table(history: pd.DataFrame, subcategories) -> pd.DataFrame:
    """Per subcategory the two means of the realised ÷ plan distribution: `subcategory, sales_ratio`
    (mean min(R, 1)), `demand_ratio` (mean R), `n` (rows), `source` (`subcategory` | `chain`). Only closed
    rows with a known plan > 0 (module note)."""
    k = history[history["closed"].astype(bool) & history["plan_units"].notna()]
    k = k[k["plan_units"].astype("float64") > 0]
    r = (k["sales_units_t"].astype("float64").clip(lower=0) / k["plan_units"].astype("float64")).to_numpy()
    sc_ = k["subcategory"].astype(str).to_numpy()
    rows = []
    for sc in dict.fromkeys(str(x) for x in subcategories):
        own = r[sc_ == sc]
        x, src = (own, "subcategory") if len(own) >= DEMAND_RATIO_MIN else (r, "chain")
        empty = len(x) == 0
        rows.append((sc, np.nan if empty else float(np.minimum(x, 1.0).mean()),
                     np.nan if empty else float(x.mean()), len(x), src))
    return pd.DataFrame(rows, columns=["subcategory", "sales_ratio", "demand_ratio", "n", "source"])


def margin_table(history: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """The unit gross profit of every (subcategory, price segment) group of the candidates: `subcategory,
    price_segment, margin, n, source` (`history` | `chain`; module note)."""
    h = history[history["plan_units"].notna() & (history["sales_units_t"] > 0)]
    s = h["sales_units_t"].astype("float64")
    h = h.assign(_s=s, _profit=h["revenue_t"] - s * h["cost_price"], _list=s * h["list_price"])
    totals = h.groupby(GROUP)[["_s", "_profit"]].sum().join(h.groupby(GROUP).size().rename("n"))
    rho = float(h["revenue_t"].sum() / h["_list"].sum()) if len(h) else np.nan
    gr = candidates.groupby(GROUP, sort=False).agg(list=("list_price", "mean"), cost=("cost_price", "mean"))
    gr = ordering.sort_frame(gr.reset_index(), _GROUP_KINDS).set_index(GROUP)
    rows = []
    for (sc, ps), r in gr.iterrows():
        n = int(totals.loc[(sc, ps), "n"]) if (sc, ps) in totals.index else 0
        if n >= MARGIN_MIN:
            rows.append((sc, ps, float(totals.loc[(sc, ps), "_profit"] / totals.loc[(sc, ps), "_s"]), n, "history"))
        else:
            if not np.isfinite(rho):
                raise ValueError(f"margin: not enough history for {sc}/{ps} and no chain price realisation")
            rows.append((sc, ps, rho * float(r["list"]) - float(r["cost"]), n, "chain"))
    return pd.DataFrame(rows, columns=GROUP + ["margin", "n", "source"])


def build_inputs(con: duckdb.DuckDBPyConnection, season: str, *, share: pd.DataFrame,
                 demand: pd.Series | None = None) -> Inputs:
    """`Inputs` from the decision-moment (`source.decision_day`) data: candidates, history through the door,
    margin. `share` and `demand` from the caller (model: `transfer_share`, demand None; the oracles from the
    referee)."""
    t = source.decision_day(con, season)
    candidates = source.candidates(con, season)
    history = source.history(con, t)
    margin = margin_table(history, candidates).set_index(GROUP)["margin"]
    return Inputs(candidates=candidates, history=history, share=share, demand=demand, margin=margin)


# ---------------------------------------------------------------------------
# Valuation and multiplier
# ---------------------------------------------------------------------------


def expected(g: Inputs) -> pd.DataFrame:
    """Per option the decision quantities: `option_id, subcategory, price_segment, plan_units, cost_price,
    expected_demand, expected_sales, share, margin` (in the candidates' order)."""
    a = g.candidates[["option_id"] + GROUP + ["plan_units", "cost_price"]].copy()
    a["option_id"] = a["option_id"].astype(str)
    if not a["option_id"].is_unique:
        raise ValueError("a repeated option_id in the candidates")
    p = g.share.assign(subcategory=g.share["subcategory"].astype(str)).set_index("subcategory")["share"]
    if not p.index.is_unique:
        raise ValueError("a repeated subcategory in the share table")
    missing = ordering.sort_values(set(a["subcategory"].astype(str)) - set(p.index), "subcategory")
    if missing:
        raise ValueError(f"no subcategory in the share table: {missing}")
    pa = a["subcategory"].astype(str).map(p).astype("float64")
    bad = ordering.sort_values(set(a.loc[~pa.between(0.0, 1.0), "subcategory"].astype(str)), "subcategory")
    if bad:                                                         # NaN drops here too
        raise ValueError(f"the share must be in [0, 1] (it cannot be NaN): {bad}")
    m = g.margin.reindex(pd.MultiIndex.from_frame(a[GROUP]))
    if m.isna().any():
        raise ValueError(f"no margin: {sorted(set(m.index[m.isna().to_numpy()]))}")
    q = a["plan_units"].astype("float64").to_numpy()
    if not (q > 0).all():
        raise ValueError(f"a candidate with 0 planned units (cutting it changes nothing): "
                         f"{list(a.loc[~(q > 0), 'option_id'])[:5]}")
    if g.demand is None:
        o = ratio_table(g.history, a["subcategory"]).set_index("subcategory")
        if o[["sales_ratio", "demand_ratio"]].isna().any().any():
            raise ValueError("demand ratio: no closed past option with a known plan")
        demand = q * a["subcategory"].astype(str).map(o["demand_ratio"]).to_numpy()
        sales = q * a["subcategory"].astype(str).map(o["sales_ratio"]).to_numpy()
    else:
        d = pd.Series(g.demand, dtype="float64")
        d.index = d.index.astype(str)
        d = d.reindex(a["option_id"])
        if d.isna().any():
            raise ValueError(f"missing demand: {list(d.index[d.isna().to_numpy()])[:5]}")
        demand = d.to_numpy()
        if (demand < 0).any():
            raise ValueError("demand cannot be negative")
        sales = np.minimum(demand, q)
    a["expected_demand"] = demand
    a["expected_sales"] = sales
    a["share"] = pa.to_numpy()
    a["margin"] = m.to_numpy(dtype="float64")
    return a.reset_index(drop=True)


def value(g: Inputs) -> pd.DataFrame:
    """`option_id, expected_carry, expected_cut, net, cut` (module note: two worlds)."""
    b = expected(g)
    cost = b["cost_price"].astype("float64")
    carry = b["expected_sales"] * (cost + b["margin"]) - cost * b["plan_units"].astype("float64")
    cut = b["share"] * b["expected_sales"] * b["margin"]          # R14: D − S moves in both worlds
    net = carry - cut
    return pd.DataFrame({"option_id": b["option_id"], "expected_carry": carry, "expected_cut": cut,
                         "net": net, "cut": (net < 0).astype(bool)})[VALUE_COLUMNS]


def multipliers(g: Inputs, d: pd.DataFrame) -> dict[str, float]:
    """The initial buy multiplier map from the `value` output (module note: the multiplier). An arm that
    cuts nothing → `{}` (Lumoda's world)."""
    b = expected(g)
    k = d.assign(option_id=d["option_id"].astype(str)).set_index("option_id")["cut"]
    if not k.index.is_unique or set(k.index) != set(b["option_id"]):
        raise ValueError("the value output does not match the Inputs' candidates")
    b["cut"] = b["option_id"].map(k).astype(bool).to_numpy()
    b["moved"] = b["share"] * b["expected_sales"]               # R14
    result: dict[str, float] = {}
    for _, grp in b.groupby(GROUP, sort=False):
        if not grp["cut"].any():
            continue
        result.update({o: 0.0 for o in grp.loc[grp["cut"], "option_id"]})
        kept = grp[~grp["cut"] & (grp["plan_units"] > 0)]
        moved = float(grp.loc[grp["cut"], "moved"].sum())
        total = float(kept["plan_units"].sum())
        if total > 0 and moved > 0:
            result.update({o: 1.0 + moved / total for o in kept["option_id"]})
    return ordering.sorted_dict(result, "option_id")
