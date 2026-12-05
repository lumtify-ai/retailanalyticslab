r"""The Turkish side of the fake-report parity (run with a Turkish venv, never with this repo's).

The Turkish case renders its report from its own fake result (`tests/sahte_sonuc.py`) and writes it out;
`tests/test_parity.py::test_fake_report_equals_the_turkish_line_by_line` compares the English report of
`tests/fake_result.py` (the same numbers, ids and labels in English) with it, line by line
(`tests/parity/lines.py`). No data, no runs: seconds.

    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\kumeleme
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\tr_fake_report.py ^
        output\parity\tr_fake_report.txt

(any Turkish venv with `perakende_analitik` and scikit-learn; the Turkish kumeleme case comes from PYTHONPATH,
so nothing is installed into the Turkish venv.)
"""

import sys
from pathlib import Path


def main(out: str) -> None:
    import rapor  # noqa: PLC0415 — the Turkish case's report, from PYTHONPATH
    import senaryolar  # noqa: PLC0415
    from kumeleme import oyun  # noqa: PLC0415
    from tests import sahte_sonuc  # noqa: PLC0415

    s = sahte_sonuc.sonuc()
    demo = senaryolar.uret(s)
    v = rapor.Veri(sonuc=s, kumeler=oyun.kumeler_kaydi(s), demo_dosya=demo,
                   demo_bayt=len((senaryolar.metin(demo) + "\n").encode("utf-8")))
    code, text = rapor.tamponla(lambda: rapor.govde(v))
    if code:
        raise SystemExit("the Turkish fake report broke its conservation checks")
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"written: {path} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main(sys.argv[1])
