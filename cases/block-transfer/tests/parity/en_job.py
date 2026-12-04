"""Block-transfer parity job, English side: the mirror of `tr_job.py`.

Run with this repository's venv python. It reads the English plan cache
(`cases/block-transfer/output/plans`, filled by `scenarios.py` and `report.py`) and,
with --mps, writes the model this package builds for every MIP cell, as CBC receives
it (`writeMPS(rename=1)`); no solve.

    python en_job.py OUT [--mps] [--only LABEL ...]

    OUT/index.json             label → key, found, the cached metadata
    OUT/plans/<label>.parquet  the cached moves
    OUT/mps/<label>.mps        with --mps
"""

import argparse
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells  # noqa: E402

from block_transfer import evaluation  # noqa: E402
from block_transfer.core import candidates, data, weighting  # noqa: E402
from block_transfer.core.parameters import Parameters  # noqa: E402
from block_transfer.solvers import mip  # noqa: E402

EN_CACHE = evaluation.PACKAGE_ROOT.parent / "output" / "plans"


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--mps", action="store_true")
    a.add_argument("--only", action="append", default=None, help="only these labels (a smoke check)")
    args = a.parse_args()
    out: Path = args.out
    (out / "plans").mkdir(parents=True, exist_ok=True)
    (out / "mps").mkdir(parents=True, exist_ok=True)

    con = data.connect()
    decision = data.decision_date(con)
    data.views(con, decision)
    index = {}
    for floor, cap, method, value in cells.cells():
        label = cells.label(floor, cap, method, value)
        if args.only and label not in args.only:
            continue
        p = replace(Parameters(), donor_cover_floor=float(floor), receiver_cover_cap=float(cap))
        key = evaluation.cache_key(con, decision, p, method, value)
        meta, moves = EN_CACHE / f"{key}.json", EN_CACHE / f"{key}.parquet"
        found = meta.exists() and moves.exists()
        entry = {"key": key, "found": found}
        if found:
            entry.update(json.loads(meta.read_text(encoding="utf-8")))
            shutil.copyfile(moves, out / "plans" / f"{cells.file_name(label)}.parquet")
        index[label] = entry
        if args.mps and method == "mip":
            data.views(con, decision)
            df = weighting.weigh(candidates.generate(con, decision, p), p, value=value)
            capacity = candidates.capacity_gap(con, decision, peak_weeks=p.peak_weeks)
            model, _, _ = mip.build(df, capacity, p)
            model.writeMPS(str(out / "mps" / f"{cells.file_name(label)}.mps"), rename=1)
    index["_decision_date"] = decision.isoformat()
    (out / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False),
                                    encoding="utf-8")
    (out / "done.json").write_text("{}", encoding="utf-8")


if __name__ == "__main__":
    main()
