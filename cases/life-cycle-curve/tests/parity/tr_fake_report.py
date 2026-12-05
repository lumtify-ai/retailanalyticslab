r"""The Turkish side of the fake-report parity (run with a Turkish venv, never with this repo's).

The Turkish case prints its report from its own fake inputs (`tests/sahte_rapor.py`, written to a temporary
folder) and writes it out; `tests/test_parity.py::test_fake_report_equals_turkish_line_by_line` (marker
`parity`) compares the English report of `tests/fake_report.py` (the same numbers, ids and labels in English)
with it, line by line (`tests/parity/lines.py`). No data, no runs: seconds.

    cd C:\Claude\perakendeanalitigi\vakalar\yasam-egrisi
    set PYTHONIOENCODING=utf-8
    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\yasam-egrisi;C:\Claude\perakendeanalitigi\vakalar\markdown;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python ^
        C:\Claude\retailanalyticslab\cases\life-cycle-curve\tests\parity\tr_fake_report.py ^
        C:\Claude\retailanalyticslab\cases\life-cycle-curve\output\parity\tr_fake_report.txt

(the case packages come from PYTHONPATH, so nothing is installed into the Turkish venv.)
"""

import sys
import tempfile
from pathlib import Path

CASE = Path.cwd()                                 # the Turkish case directory
sys.path[:0] = [str(CASE), str(CASE / "tests")]   # rapor.py, analiz.py; sahte_rapor.py


def main(out: str) -> None:
    from markdown import oyun as md_oyun  # noqa: PLC0415 — the Turkish cases, from PYTHONPATH

    import analiz  # noqa: PLC0415
    import rapor  # noqa: PLC0415
    import sahte_rapor  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as d:
        ortam = md_oyun.Ortam(olcek="tam", onbellek=Path(d) / "kosular", cikti=Path(d) / "cikti",
                              ogrenme=Path(d) / "ogrenme")
        sahte_rapor.yaz(Path(ortam.cikti), analiz_kodu=analiz.kod_ozeti())
        v = rapor.hazirla(ortam)
        code, text = rapor.tamponla(lambda: rapor.govde(v))
    if code:
        raise SystemExit("the Turkish fake report broke its conservation checks")
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"written: {path} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main(sys.argv[1])
