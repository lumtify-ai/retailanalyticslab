r"""The English fake report (`tests/fake_report.py`) rendered to a file, for the line-by-line comparison with the
Turkish one (`tests/parity/tr_fake_report.py`, `tests/parity/lines.py`) and for a look by hand.

    cd cases\broken-sizes
    ..\..\.venv\Scripts\python tests\parity\en_fake_report.py output\parity\en_fake_report.txt
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


def render() -> str:
    import fake_report  # noqa: PLC0415
    import report  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as d:
        v = report.prepare(**fake_report.write(Path(d)))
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
