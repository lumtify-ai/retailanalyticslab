"""Arms × customer streams.

    python -m demand_forecast.game assign                    # the buys only (no run), prints a summary
    python -m demand_forecast.game run [--arm bias] [--path 0]
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from demand_forecast import constants as c
from demand_forecast import data, engine, forecast, referee

OUTPUT = Path(__file__).resolve().parents[1] / "output"


def buys_file() -> Path:
    return OUTPUT / "buys.json"


def write_buys() -> dict:
    """The category buys of every arm; worked out once, the same on every path."""
    con = data.connect()
    d = {}
    for season in c.DECISION:
        b = forecast.learn(con, season)
        g = referee.category(season)
        for arm in forecast.ARMS:
            d.setdefault(arm, {})[season] = {k: float(v) for k, v in forecast.buy(arm, b, g if arm in forecast.ORACLES else None).items()}
    buys_file().parent.mkdir(parents=True, exist_ok=True)
    buys_file().write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return d


@lru_cache(maxsize=1)
def buys() -> dict:
    return json.loads(buys_file().read_text(encoding="utf-8")) if buys_file().exists() else write_buys()


def multiplier(arm: str) -> dict[str, float] | None:
    if arm == "lumoda":
        return None
    a = buys()
    il = data.initial_buy(data.connect(), list(c.DECISION))
    cat = il.groupby(["season", "subcategory"])["initial"].sum()
    return {o: a[arm][s][k] / cat[s, k] for o, s, k in il[["option_id", "season", "subcategory"]].itertuples(index=False)}


def run(arm: str, path: int) -> pd.DataFrame:
    return engine.run(arm, multiplier(arm), path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("assign", "run"))
    p.add_argument("--arm", action="append")
    p.add_argument("--path", type=int, action="append")
    a = p.parse_args()
    if a.job == "assign":
        d = write_buys()
        t = pd.DataFrame({k: {s: sum(v.values()) for s, v in x.items()} for k, x in d.items()}).T
        print((t / t.loc["lumoda"]).round(3).to_string())
        for s in c.DECISION:
            g = referee.category(s)
            print(s, "error % (against the hidden demand)",
                  {k: round(100 * float((pd.Series(d[k][s]) / (1 if k.startswith("last_") else c.BUY_RATIO) - g).abs().sum() / g.sum()), 1) for k in d})
        return
    for y in a.path or c.PATHS:
        for arm in a.arm or forecast.ARMS:
            run(arm, y)


if __name__ == "__main__":
    main()
