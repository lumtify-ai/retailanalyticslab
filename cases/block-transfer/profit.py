"""Computes a transfer's money return (spec 2026-08-28).

The model DOES NOT change. This file reads the plan `evaluation.pipeline` produces
and runs a benefit calculation on top; it never touches the core. The reason: the
series' six articles answered "which goods go where"; this calculation answers "what
is that move worth in money" in a separate layer.
"""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import scenarios
from block_transfer import evaluation
from block_transfer.core.parameters import Parameters
from block_transfer.measure import Measurement


@dataclass(frozen=True)
class CostPackage:
    """A transfer's unit costs.

    Picking and carriage are assumptions (no counterpart in the data; the reader picks
    them on the dial). The wear rate is a field calibration: a product loses about 5%
    of its cost value at every transfer.
    """
    picking_unit_try: float
    carriage_route_try: float
    wear_rate: float            # share of the cost value


COST_PACKAGES = {
    "low": CostPackage(5.0, 300.0, 0.03),
    "medium": CostPackage(10.0, 500.0, 0.05),
    "high": CostPackage(20.0, 900.0, 0.08),
}

RECEIVER_BASE = [50, 60, 70, 80]
DONOR_BASE = [0, 5, 10, 20]
STEP = 5          # the measured value is rounded to a 5-point step


def measured_point(pct: float) -> int:
    """Where the measured percentage sits on the dial: rounded to a 5-point step (`5 · round(pct/5)`)."""
    return STEP * round(pct / STEP)


def value_set(measured_pct: float, base: list[int]) -> list[int]:
    """The dial values: `base` + the measured percentage rounded to 5 points
    (`measured_point`), sorted and distinct. If the measured value falls outside the
    base, the set widens to include it (spec §8): the reader can find the point
    measured on their data on the dial."""
    return sorted({*base, measured_point(measured_pct)})


def parameters(p_receiver: float, p_donor: float) -> list[dict]:
    """The demo dials. `p_receiver` and `p_donor` are `Measurement`'s 0-1 ratios (the
    reference plan's realised ratios); the dial is in per cent, so they are ×100 and
    given to `value_set`."""
    return [
        {
            "name": "receiver_probability",
            "label": "Chance it sells at the receiving store (%)",
            "values": value_set(p_receiver * 100, RECEIVER_BASE),
        },
        {
            "name": "donor_probability",
            "label": "Chance it would have sold had it stayed (%)",
            "values": value_set(p_donor * 100, DONOR_BASE),
        },
        {
            "name": "cost_package",
            "label": "Picking + carriage + wear",
            "values": ["low", "medium", "high"],
            "value_labels": {"low": "low", "medium": "medium", "high": "high"},
        },
    ]


TARGET = (
    Path(__file__).resolve().parents[2]
    / "site" / "src" / "data" / "scenarios" / "transfer-profit.json"
)


def compute(
    moves: pd.DataFrame, package: CostPackage, receiver_probability: float,
    donor_probability: float
) -> dict[str, float]:
    """The plan's return: probability difference × gross profit − costs.

    The probabilities come from the dial, the units and prices from the real plan.
    So the dial does not revalue a made-up example; it revalues the published plan
    itself.
    """
    if not len(moves):
        raise ValueError("Cannot compute the return: the move list is empty.")

    units = moves.units
    gross_profit = float((units * (moves.list_price - moves.cost_price)).sum())
    revenue = float((units * moves.list_price).sum())
    cost_value = float((units * moves.cost_price).sum())
    route_count = len(moves.groupby(["donor", "receiver"], observed=True))

    cost = (
        package.picking_unit_try * int(units.sum())
        + package.carriage_route_try * route_count
        + package.wear_rate * cost_value
    )
    gap = (receiver_probability - donor_probability) / 100.0
    net = gap * gross_profit - cost

    return {
        "net_profit_try": round(net, 2),
        "revenue_effect_try": round(gap * revenue, 2),
        "profit_per_move_try": round(net / len(moves), 2),
        # Two separate break-even numbers, kept apart so they are not confused.
        #
        # Gap: how many points better than the donor the receiver must be to cover
        # the cost. It depends on the cost package only; it is independent of both
        # probability dials. This is the management rule.
        "breakeven_gap_pts": round(cost / gross_profit * 100.0, 1),
        # Probability: the same threshold in absolute terms, i.e. on top of the
        # chosen donor probability. If the receiver probability the reader picks
        # clears this bar, the cell is profitable. It shifts as the donor dial turns.
        "breakeven_probability_pct": round(donor_probability + cost / gross_profit * 100.0, 1),
    }


def moves_with_prices(con, decision) -> pd.DataFrame:
    """The reference plan's moves with their prices.

    Cost and list prices come from the `product` table; both are measured numbers, so
    the gross profit is not made up.
    """
    plan, _ = evaluation.pipeline(con, decision, Parameters(), "greedy")
    prices = con.execute(
        "select option_id, any_value(list_price) as list_price, "
        "any_value(cost_price) as cost_price from product group by 1"
    ).df()
    rich = plan.moves[["donor", "receiver", "option_id", "units"]].merge(
        prices, on="option_id", how="left"
    )
    # `how="left"` silently turns an option without a price into NaN; the gross profit
    # becomes NaN, checks like `net_profit_try <= 0` pass silently on NaN, and the
    # published number breaks unnoticed. Fail early and clearly.
    missing = rich[rich.list_price.isna() | rich.cost_price.isna()]
    if len(missing):
        sample = sorted(set(missing.option_id))[:5]
        raise ValueError(
            f"no price for {len(missing)} moves (no counterpart in the product table): "
            f"option {sample}"
        )
    return rich


def build(con, decision, measured: Measurement) -> dict:
    """The reference plan's return dial. `measured`: the reference plan's
    forward-looking measurement (`scenarios.reference_measurement`); its realised
    ratios are added to the dial values and `measured` records which dial value they
    fall on (Demo does not show it; the report and the tests read it)."""
    moves = moves_with_prices(con, decision)
    dials = parameters(measured.p_receiver, measured.p_donor)
    receiver_values, donor_values, packages = (k["values"] for k in dials)
    results = {}
    for receiver in receiver_values:
        for donor in donor_values:
            for package_name in packages:
                summary = compute(
                    moves, COST_PACKAGES[package_name], float(receiver), float(donor)
                )
                results[f"{receiver}|{donor}|{package_name}"] = {
                    "summary": summary,
                    "rows": [],
                }
    return {
        "version": scenarios._version(),
        "parameters": dials,
        "measured": {
            "receiver_probability": measured_point(measured.p_receiver * 100),
            "donor_probability": measured_point(measured.p_donor * 100),
        },
        "results": results,
    }


if __name__ == "__main__":
    from block_transfer import prep
    from block_transfer.core import data

    con = data.connect()
    decision = data.decision_date(con)
    loss = prep.read_loss(scenarios.OUTPUT, con, decision, scenarios.MEASURE_WEEKS)
    measured = scenarios.reference_measurement(con, decision, loss)
    scenarios.write(build(con, decision, measured), TARGET)
    print(f"written: {TARGET}")
