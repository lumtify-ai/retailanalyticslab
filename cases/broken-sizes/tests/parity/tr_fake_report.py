r"""The Turkish side of the fake-report parity (run with a Turkish venv, never with this repo's).

The Turkish case renders its report from its own fake inputs (`tests/sahte_rapor.py`) and writes it out;
`tests/parity/en_fake_report.py` renders the English report of `tests/fake_report.py` (the same numbers, ids and
labels in English), and the two are compared line by line (`tests/parity/lines.py`: every line's numbers and ids
in the same order). No data, no runs: seconds.

    cd C:\Claude\perakendeanalitigi\vakalar\kiriklik
    set PYTHONIOENCODING=utf-8
    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\kiriklik;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme;C:\Claude\perakendeanalitigi\vakalar\markdown;C:\Claude\perakendeanalitigi\vakalar\ortak;<a folder with PuLP 3.3.2 only>
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python ^
        C:\Claude\retailanalyticslab\cases\broken-sizes\tests\parity\tr_fake_report.py ^
        C:\Claude\retailanalyticslab\cases\broken-sizes\output\parity\tr_fake_report.txt

(The Turkish venv `vakalar/replenishment/.venv` has the library versions the Turkish README pins; the case
packages come from PYTHONPATH and PuLP from a folder holding only PuLP 3.3.2, so nothing is installed into the
venv. The plan cache's `pulp` field is the PuLP version both sides see: 3.3.2.)
"""

import sys
import tempfile
from pathlib import Path


def main(out: str) -> None:
    import rapor  # noqa: PLC0415 — the Turkish case's report, from PYTHONPATH
    from tests import sahte_rapor  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as d:
        v = rapor.hazirla(**sahte_rapor.yaz(Path(d)))
        code, text = rapor.tamponla(lambda: rapor.govde(v))
    if code:
        raise SystemExit("the Turkish fake report broke its conservation checks")
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"written: {path} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main(sys.argv[1])
