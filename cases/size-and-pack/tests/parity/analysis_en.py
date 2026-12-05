r"""The English side of the SMALL-world `analysis.json` parity (after `small_en.py`, whose run cache
in `output/parity/en_tmp/` it reads; the analysis starts no simulation).

    ..\..\.venv\Scripts\python tests\parity\analysis_en.py output\parity\analysis_en.json
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1]
TMP = CASE / "output" / "parity" / "en_tmp"


def main(out: str) -> None:
    sys.path.insert(0, str(CASE))
    import analysis  # noqa: PLC0415 — the case root
    from size_and_pack import game  # noqa: PLC0415

    setup = game.Setup(scale="small", cache=TMP / "runs", output=TMP / "output", progress=False)
    result = analysis._jsonable(analysis.build(setup))
    path = Path(out)
    path.write_text(json.dumps({"analysis": result}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {path}")


if __name__ == "__main__":
    main(sys.argv[1])
