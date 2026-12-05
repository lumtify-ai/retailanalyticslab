r"""The proof behind the parity test's one tolerance: the exposure table is not bit-stable between two runs of
the same code (either edition).

`exposure._QUERY` sums float sibling weights in DuckDB (`sum(w * out_of_stock)`, `sum(w * days)`); DuckDB's
parallel hash aggregation adds in an order that changes from run to run, so the last bit of `exposure` can
change. `E2b` (and its ablations) take exposure as a continuous variable, so its curves inherit the wobble;
`E0`, `E1`, `E2a` (exposure only through bins) and `E3` do not. This script builds the path's record table once
and the exposure table and the E2b curves REPEATS times with the same code in the same process, and prints how
many values differ between the repeats.

    ..\..\.venv\Scripts\python tests\parity\exposure_repeat.py output\parity\exposure_repeat.json [SMALL|FULL] [repeats]
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]


def main(out: str, scale: str = "SMALL", repeats: int = 5) -> None:
    from markdown_calendar import game as md_game  # noqa: PLC0415
    from markdown_calendar import learning  # noqa: PLC0415

    from life_cycle_curve import curve, exposure, records  # noqa: PLC0415

    result = {}
    with tempfile.TemporaryDirectory(prefix="exposure_repeat_") as d:
        setup = md_game.Setup(scale=scale.lower(), cache=Path(d) / "runs", output=Path(d) / "output",
                              learning=Path(d) / "learning", progress=False)
        P = md_game.GamePath(0, setup)
        con, identity = P._connection(Path(d))
        try:
            identity = identity or learning.find_source_identity(con)
            for season in ("AW24", "SS25"):
                k = records.build_records(con, 0, season, setup.learning, identity)
                tables = [exposure.exposure_table(con, k.records, k.end) for _ in range(int(repeats))]
                curves = [curve.e2b_regression(k, m) for m in tables]
                first = tables[0]["exposure"].to_numpy(np.float64)
                c0 = curves[0]["multiplier"].to_numpy(np.float64)
                result[season] = {
                    "rows": int(len(first)),
                    "exposure_rows_differing_from_the_first": [
                        int((~((t["exposure"].to_numpy(np.float64) == first)
                               | (np.isnan(first) & np.isnan(t["exposure"].to_numpy(np.float64))))).sum())
                        for t in tables[1:]],
                    "e2b_values_differing_from_the_first": [
                        int((c["multiplier"].to_numpy(np.float64) != c0).sum()) for c in curves[1:]],
                    "e2b_clipped_links": [int(c.attrs.get("clipped_links", -1)) for c in curves],
                    "e2b_max_relative_gap": max(
                        (float(np.max(np.abs(c["multiplier"].to_numpy(np.float64) - c0) / np.abs(c0)))
                         for c in curves[1:]), default=0.0)}
                print(season, result[season], flush=True)
        finally:
            con.close()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
