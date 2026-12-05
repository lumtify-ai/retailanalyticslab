r"""The Turkish side of the fake-report parity (run with a Turkish venv, never with this repo's).

The Turkish case renders its report from its own fake inputs (`tests/sahte_rapor.py`) and writes it
out; `tests/test_report.py::test_fake_report_equals_turkish_line_by_line` (marker `parity`) compares
the English report of `tests/fake_report.py` (the same numbers, ids and labels in English) with it,
line by line (`tests/parity/lines.py`). No data, no runs: seconds.

    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
    C:\Claude\perakendeanalitigi\vakalar\ortak\.venv\Scripts\python tests\parity\tr_fake_report.py ^
        output\parity\tr_fake_report.txt

(any Turkish venv with `perakende_analitik` and `perakende_veri` installed; the Turkish allocation and
kumeleme packages come from PYTHONPATH, so nothing is installed into the Turkish venv.)
"""

import sys
from pathlib import Path


def main(out: str) -> None:
    import rapor  # noqa: PLC0415 — the Turkish case's report, from PYTHONPATH
    from tests import sahte_rapor  # noqa: PLC0415

    code, text = rapor.tamponla(lambda: rapor.govde(sahte_rapor.tam_veri()))
    if code:
        raise SystemExit("the Turkish fake report broke its conservation checks")
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"written: {path} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main(sys.argv[1])
