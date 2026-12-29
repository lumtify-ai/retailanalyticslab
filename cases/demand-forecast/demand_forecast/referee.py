"""The referee: the generator's hidden demand. Only the measure and the oracle arms read it; the forecast modules do not import it."""

from functools import lru_cache
from pathlib import Path

import pandas as pd

from demand_forecast import ordering

OUTPUT = Path(__file__).resolve().parents[1] / "output"


@lru_cache(maxsize=1)
def true_demand() -> pd.DataFrame:
    """Per option, the true expected demand in the full-price period (`engine.hidden_demand`; kept in a file once made)."""
    place = OUTPUT / "hidden_demand_promotions.parquet"
    if not place.exists():
        from demand_forecast import engine
        place.parent.mkdir(parents=True, exist_ok=True)
        engine.hidden_demand().to_parquet(place, index=False)
    return pd.read_parquet(place)


def category(season: str, column: str = "true_demand") -> pd.Series:
    d = true_demand()
    return ordering.total(d[d["season"] == season], "subcategory", column)
