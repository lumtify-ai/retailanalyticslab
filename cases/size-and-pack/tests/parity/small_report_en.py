r"""The English side of the SMALL-world report parity (after `small_en.py` and `analysis_en.py`;
`small_report_tr.py` is the Turkish side).

The English report in its SMALL draft mode on the English SMALL outputs: `output/parity/en_tmp/`
(game.json, the run cache), `analysis_en.json` copied to `en_tmp/output/analysis.json`, a SMALL demo
file built from those two by `scenarios.build_content` (`en_tmp/size-and-pack.json`), and the Store
clustering case's tracked `clusters.json` (the report's default).

    ..\..\.venv\Scripts\python tests\parity\small_report_en.py output\parity\small_report_en.txt
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1]
PARITY = CASE / "output" / "parity"
TMP = PARITY / "en_tmp"


def render() -> str:
    sys.path.insert(0, str(CASE))
    import report  # noqa: PLC0415 — the case root
    import scenarios  # noqa: PLC0415

    analysis = json.loads((PARITY / "analysis_en.json").read_text(encoding="utf-8"))["analysis"]
    (TMP / "output" / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=1) + "\n",
                                                  encoding="utf-8")
    game = json.loads((TMP / "output" / "game.json").read_text(encoding="utf-8"))
    demo = scenarios.write(scenarios.build_content(game, analysis), TMP / "size-and-pack.json")
    v = report.prepare(small=True, draft=True, output=TMP / "output", demo_path=demo, cache=TMP / "runs")
    code, text = report.buffered(lambda: report.body(v))
    if code:
        raise SystemExit("the English SMALL report broke its conservation checks")
    return text


def main(out: str) -> None:
    text = render()
    path = Path(out)
    path.write_text(text, encoding="utf-8")
    print(f"written: {path} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main(sys.argv[1])
