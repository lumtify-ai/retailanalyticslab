"""Run-free exploratory analysis: the measurements of the report's DISCOVERY section from the published data
(`output/analysis.json`).

    cd cases\\life-cycle-curve
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python analysis.py              # path 0, both test seasons
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python analysis.py --path 1     # from the path's Lumoda run

On the measurement side (outside the package, at the case root; like `report.py`). No number is set by
hand: every one is measured from the record table and the exposure table. It runs no simulation; on path 0
the source is the published v4 DuckDB, on path p > 0 the published form of the path's Lumoda run (that run
must be in the cache). The hidden truth is **not read**: this file does not import `referee`.

**What is measured.** All three are rows of the report's DISCOVERY section:

    records     rows, cells, options, stores, subcategories, the latest week, Σ in-stock days (`N`),
                Σ adjusted sales (`A`) and the subcategory breakdown (the breakdown sums to the whole)
    raw         the same cell × week, raw gross sales including the out-of-stock days (E0's input)
    exposure    rows, the unmeasurable (NaN) count and share, the mean, p10/p50/p90, the bin edges, rows per
                bin (−1 = unmeasurable), the sibling count and the CONTINUITY sibling mean, rows without
                siblings

`code`: the digest of the code that fixes the analysis (this file, `records.py`, `exposure.py`,
`constants.py`); the report rejects an old `analysis.json` (an old discovery number must not reach the
article).

**Why `game.json` is not enough.** The grid record carries only five numbers per path (`PathInput.info`:
rows, cells, raw rows, the exposure's mean and NaN share). The articles' discovery section will print the bin
edges, the sibling counts and the subcategory breakdown too. The report reads the two **across**: if the
five shared numbers are not the same in both sources a conservation check fails.

**Order.** The subcategory breakdown is in the canonical (Turkish) order of the labels (`ordering`).
"""

import argparse
import gc
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from markdown_calendar import game as md_game
from markdown_calendar import learning

from life_cycle_curve import constants, ordering
from life_cycle_curve import environment as environment_module
from life_cycle_curve import exposure as exposure_module
from life_cycle_curve import records as records_module

ROOT = Path(__file__).resolve().parent
VERSION = 1
# The code that fixes the discovery numbers (the report rejects an analysis.json whose digest does not match)
CODE_FILES = (Path(__file__), Path(records_module.__file__), Path(exposure_module.__file__),
              Path(constants.__file__))


def code_digest(files=CODE_FILES) -> str:
    """The digest of the code that fixes the analysis (line ends normalised: Windows ↔ Unix the same digest)."""
    h = hashlib.sha256()
    for d in files:
        h.update(Path(d).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Measurements (pure: take a DataFrame, return a dict — no connection needed)
# ---------------------------------------------------------------------------


def measure_records(records: pd.DataFrame) -> dict:
    """The record table's numbers and the subcategory breakdown (the breakdown sums to the whole)."""
    sub = {}
    groups = dict(list(records.groupby(records["subcategory"].astype(str), sort=True)))
    for name in ordering.sort_values(groups, "subcategory"):
        x = groups[name]
        sub[str(name)] = {"rows": int(len(x)), "in_stock_days": float(x["N"].sum()),
                          "adjusted_sales": float(x["A"].sum())}
    return {"rows": int(len(records)), "cells": int(records["cell"].nunique()),
            "options": int(records["product_id"].nunique()), "stores": int(records["store_id"].nunique()),
            "subcategories": len(sub), "max_week": int(records["week"].max()),
            "in_stock_days": float(records["N"].sum()), "adjusted_sales": float(records["A"].sum()),
            "sub": sub}


def measure_raw(raw: pd.DataFrame) -> dict:
    """The raw table's numbers (E0's input: out-of-stock days included)."""
    return {"rows": int(len(raw)), "cells": int(raw["cell"].nunique()),
            "gross_sales": float(raw["A"].sum()), "days": float(raw["N"].sum())}


def measure_exposure(m: pd.DataFrame, bin_count: int = constants.EXPOSURE_BINS) -> dict:
    """The exposure table's spread, bins and sibling counts.

    The bin is computed with `exposure.exposure_bin` itself (the report prints the bin rows; a second
    binning code would make two definitions). The edges are the same rule's percentiles."""
    v = m["exposure"].to_numpy(np.float64)
    known = v[~np.isnan(v)]
    d = exposure_module.exposure_bin(m["exposure"], bin_count)
    counts = d.value_counts().to_dict()
    edges = (np.quantile(known, np.arange(1, bin_count) / bin_count).tolist()
             if len(known) else [])
    unmeasurable = int(len(v) - len(known))
    return {"rows": int(len(m)), "unmeasurable": unmeasurable,
            "unmeasurable_share": (unmeasurable / len(m)) if len(m) else 0.0,
            "mean": float(known.mean()) if len(known) else float("nan"),
            "p10": float(np.quantile(known, 0.10)) if len(known) else float("nan"),
            "p50": float(np.quantile(known, 0.50)) if len(known) else float("nan"),
            "p90": float(np.quantile(known, 0.90)) if len(known) else float("nan"),
            "bin_edges": edges,
            "bin_rows": {str(int(i)): int(counts.get(i, 0))
                         for i in (-1, *range(bin_count))},
            "siblings_mean": float(m["siblings"].mean()),
            "siblings_min": int(m["siblings"].min()), "siblings_max": int(m["siblings"].max()),
            "rows_without_siblings": int((m["siblings"] == 0).sum()),
            "continuity_mean": float(m["continuity_siblings"].mean()),
            "continuity_max": int(m["continuity_siblings"].max())}


def measure_season(k, m: pd.DataFrame) -> dict:
    """A season's block: `k` a `datatypes.Records`, `m` its exposure table."""
    return {"records": measure_records(k.records), "raw": measure_raw(k.raw), "exposure": measure_exposure(m),
            "learnt": k.learnt.identity(), "end": str(k.end)}


# ---------------------------------------------------------------------------
# The source (one connection) and writing
# ---------------------------------------------------------------------------


def measure(path: int = 0, seasons=constants.TEST_SEASONS, setup=None) -> dict:
    """Measures the path's record and exposure tables on **one** published connection (the same door as
    `game.path_input`, but it writes no grid record)."""
    setup = setup or environment_module.setup()
    P = md_game.GamePath(int(path), setup)
    season_block = {}
    with tempfile.TemporaryDirectory(prefix="life_cycle_curve_analysis_") as temp:
        con, identity = P._connection(Path(temp))
        try:
            if identity is None:
                identity = learning.find_source_identity(con)
            for season in seasons:
                k = records_module.build_records(con, int(path), season, setup.learning, identity)
                m = exposure_module.exposure_table(con, k.records, k.end)
                season_block[season] = measure_season(k, m)
                del k, m
                gc.collect()
        finally:
            con.close()
            gc.collect()
    return {"version": VERSION, "scale": setup.scale, "code": code_digest(), "path": int(path),
            "source": P.source_name, "seasons": season_block}


def write(path: int = 0, seasons=constants.TEST_SEASONS, setup=None) -> dict:
    """Writes `measure`'s output to `output/analysis.json` (first to a temporary file, then by replacing)."""
    setup = setup or environment_module.setup()
    content = measure(path, seasons, setup)
    target = Path(setup.output) / "analysis.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".json.writing")
    temp.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(target)
    return content


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="analysis.py", description=__doc__.split("\n")[0])
    p.add_argument("--path", type=int, default=0, help="the demand path (0 = the published v4)")
    p.add_argument("--scale", default="full", help="FULL or SMALL")
    p.add_argument("--season", action="append", help="a season to measure (repeatable)")
    a = p.parse_args(argv)
    setup = environment_module.setup(a.scale.lower())
    content = write(a.path, tuple(a.season) if a.season else constants.TEST_SEASONS, setup)
    for season, block in content["seasons"].items():
        print(f"{season}: records {block['records']['rows']} rows, {block['records']['cells']} cells; "
              f"exposure mean {block['exposure']['mean']:.4f}, "
              f"unmeasurable {block['exposure']['unmeasurable']}")
    print(f"{Path(setup.output) / 'analysis.json'} written (code {content['code']})")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
