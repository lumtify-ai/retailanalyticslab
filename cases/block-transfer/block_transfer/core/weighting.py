import numpy as np
import pandas as pd

from .parameters import Parameters


def weigh(candidates: pd.DataFrame, p: Parameters, value: str = "revenue") -> pd.DataFrame:
    """Net value `w` per candidate (spec §4, §3.6).

    value  "revenue": value per unit = list price
           "margin":  value per unit = list price − cost price
    The transport cost is the same in both cases (units × unit_cost_try)."""
    if value == "revenue":
        unit = candidates.list_price
    elif value == "margin":
        unit = candidates.list_price - candidates.cost_price
    else:
        raise ValueError(f"value must be 'revenue' or 'margin', got: {value!r}")
    df = candidates.copy()
    H = p.horizon_weeks
    df["gain"] = np.minimum(df.units, df.receiver_rate * H) * unit
    df["donor_loss"] = np.minimum(df.units, df.donor_rate * H) * unit
    df["transport_cost"] = p.unit_cost_try * df.units
    df["w"] = df.gain - df.donor_loss - df.transport_cost
    return df
