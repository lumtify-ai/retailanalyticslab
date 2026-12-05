r"""The English side of the SMALL-world parity (`small_tr.py` is the Turkish side).

The same piece of the grid on the generator's SMALL world, with this case's English code: the
equivalence block, then each run spec with `run_one`; every run's metrics and a digest of its
initial-allocation log. The run names, metric names and log columns are the English ones; the
numbers, the store and option indexes of the log, and therefore its digest must equal the
Turkish file's (`tests/test_parity.py::test_small_world_runs_equal_the_turkish_ones`).

    ..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en.json
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

RUNS = ("share_equal", "share_lookalike_capped", "share_lookalike_uncapped", "share_forecast_capped",
        "share_forecast_uncapped", "share_oracle", "hold_lumoda_t15_ros", "hold_best_t30", "fixed_equal",
        "fixed_forecast", "uncertainty")
CAL = {"min_count": 80, "forecast_parameters": {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 400,
                                                "min_child_samples": 100},
       "cap": True, "gamma": 2.0, "uncertainty_measure": "lookalike_forecast_divergence",
       "uncertainty_spearman": 0.107, "tbar": 0.3}
CHOICE = {"arm": "forecast", "cap": False, "name": "share_forecast_uncapped"}
LOG = ("day", "arg0", "index", "value")


def log_digest(df) -> dict:
    """The initial-allocation log's rows and the SHA-256 of its four core int64 columns."""
    h = hashlib.sha256()
    for c in LOG:
        h.update(np.ascontiguousarray(df[c].to_numpy(dtype=np.int64)).tobytes())
    return {"rows": int(len(df)), "value_total": int(df["value"].sum()), "digest": h.hexdigest()}


def main(out: str) -> None:
    from initial_allocation import game  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        setup = game.Setup(scale="small", cache=d / "runs", output=d / "output", progress=False)
        game.run_all("equivalence", setup, CAL)
        G = game.Inputs(0, setup, CAL)
        every = game.all_run_specs()
        runs = {"lumoda": {"metrics": json.loads(setup.game_path.read_text(encoding="utf-8"))
                           ["runs"]["lumoda"]["metrics"],
                           "log": log_digest(G.lumoda.logs["initial_allocation"])}}
        for name in RUNS:
            k, e = game.run_one(every[name], G, CAL, CHOICE)
            runs[name] = {"metrics": e["metrics"], "log": log_digest(k.logs["initial_allocation"])}
            print(name, flush=True)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runs": runs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {path}")


if __name__ == "__main__":
    main(sys.argv[1])
