r"""The English fake report (`tests/fake_report.py`) printed to a file, for a look by hand and for the parity
test (which prints it itself).

    ..\..\.venv\Scripts\python tests\parity\en_fake_report.py output\parity\en_fake_report.txt
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


def render() -> str:
    from markdown_calendar import game as md_game  # noqa: PLC0415

    import analysis  # noqa: PLC0415
    import fake_report  # noqa: PLC0415
    import report  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as d:
        setup = md_game.Setup(scale="full", cache=Path(d) / "runs", output=Path(d) / "output",
                              learning=Path(d) / "learning")
        fake_report.write(Path(setup.output), analysis_code=analysis.code_digest())
        v = report.prepare(setup)
        code, text = report.buffered(lambda: report.body(v))
    if code:
        raise SystemExit("the English fake report broke its conservation checks")
    return text


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    text = render()
    path.write_text(text, encoding="utf-8")
    print(f"written: {path} ({len(text.splitlines())} lines)")
