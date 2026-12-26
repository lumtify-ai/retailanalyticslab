"""The Turkish edition's full run, put in this case's names.

    ..\\..\\.venv\\Scripts\\python turkish_run.py     # writes output/turkish_run/
    ..\\..\\.venv\\Scripts\\python report.py --run output/turkish_run/run.json

The English edition makes no full run of this case (about seven and a half hours); its numbers are the Turkish full run's (CLAUDE.md, "Source of truth").
This script reads that run's outputs (the Turkish case's `cikti/`; `LUMODA_TR_ND_CASE` overrides the case folder) and writes them again with English keys,
arm names, cities and store ids, in the folders where the runners of this package would have put them. No number is touched. `report.py` and
`scenarios.py` then read them as they would read a run of their own, conservation checks included.

The names come from the glossary: `library.tsv`, kinds `nd_key` and `nd_value`, and the city and store codes. A key whose English depends on where it
stands has a row of its own: `parent/key` (the key right above it) or `key+sibling` (another key of the same record). A name with no English stops the
script.

The freshness keys are this code's own: the parity tests show that the two editions compute the same numbers, so the run is what this code would have
written. The digests that name a sales run (`identity`) stay the Turkish ones.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

from retail_lab_data import glossary

from network_design import runner, same_goods_runner, story
from network_design.engine import data_identity
from network_design.sales_engine import ORDER_FIELDS

CASE = Path(__file__).resolve().parent
TR_CASE = Path(os.environ.get("LUMODA_TR_ND_CASE") or CASE.parents[2] / "perakendeanalitigi" / "vakalar" / "ag-tasarimi")
TARGET = CASE / "output" / "turkish_run"
# strings that are the same in both editions: facility ids, arm codes, dates, digests
VERBATIM = re.compile(r"[A-Z][A-Z0-9]*(_\d+)?|i?[0-9a-f]{12}|[0-9a-f]{16}|\d{4}-\d\d-\d\d")

_G = glossary.load()
_NAMES: dict[str, dict[str, str]] = {"nd_key": {}, "nd_value": {}}
for _r in _G.rows("library.tsv"):
    if _r["kind"] in _NAMES:
        _NAMES[_r["kind"]][_r["name_tr"]] = _r["name_en"]


def value(tr: str) -> str:
    """A text of the run in English; `MissingEnglish` if the glossary has none."""
    if tr in _NAMES["nd_value"]:
        return _NAMES["nd_value"][tr]
    if tr in _G.domains["city"]:
        return _G.domains["city"][tr]
    if re.fullmatch(r"M\d{3}", tr):
        return _G.id("store_id", tr)
    if re.fullmatch(r"MDL\d{4}-[A-Z]{3}", tr):
        return _G.id("option_id", tr)
    if m := re.fullmatch(r"(\w+)_y(\d+)", tr):  # a run: arm and path
        return f"{value(m[1])}_p{m[2]}"
    if "|" in tr:
        return "|".join(map(value, tr.split("|")))
    if not VERBATIM.fullmatch(tr):
        raise glossary.MissingEnglish(f"network design run: {tr!r}")
    return tr


def key(tr: str, parent: str, siblings: Mapping) -> str:
    names = _NAMES["nd_key"]
    if f"{parent}/{tr}" in names:
        return names[f"{parent}/{tr}"]
    for sibling in siblings:
        if f"{tr}+{sibling}" in names:
            return names[f"{tr}+{sibling}"]
    return names[tr] if tr in names else tr if re.fullmatch(r"\d+(\.\d+)?", tr) else value(tr)


def translate(x, parent: str = ""):
    """A JSON value of the Turkish run in English names; numbers stay as they are."""
    if isinstance(x, dict):
        out = {key(k, parent, x): translate(v, k) for k, v in x.items()}
        if len(out) != len(x):
            raise ValueError(f"two keys became one under {parent!r}: {sorted(x)}")
        return out
    if isinstance(x, list):
        return [translate(v, parent) for v in x]
    return value(x) if isinstance(x, str) else x


def record_name(tr: str) -> str:
    """The file of a same-goods run: `bir_gun_1a2b3c4d5e6f_y0.json` → `one_day_1a2b3c4d5e6f_p0.json`."""
    run, path = tr.removesuffix(".json").rsplit("_y", 1)
    arm, digest = run.rsplit("_", 1)
    return f"{value(arm)}_{digest}_p{path}.json"


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(x, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(x, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")


def record(x: Mapping) -> dict:
    """A same-goods run. Its fingerprint (`iz`) compares the engine's raw tables within one edition; it is left out."""
    orders = {"orders": [{en: y[tr] for tr, en in ORDER_FIELDS.items()} for y in x["siparis"]]} if "siparis" in x else {}
    return translate({k: v for k, v in x.items() if k not in ("iz", "siparis")}) | orders


def convert(source: Path, target: Path, data_key: str | None = None) -> Path:
    """The outputs `report.py` reads, from the Turkish run's folder `source` to `target`; returns the path of `run.json`."""
    k, h = _read(source / "kosu.json"), _read(source / "hikaye.json")
    now = runner.keys(data_key)
    run, story_ = translate(k), translate(h) | {"key": story.key(data_key)}
    run["keys"], run["key"], run["calibration"]["key"] = now, now["run"], now["calibration"]
    _write(run, target / "run.json")
    _write(story_, target / "story.json")
    headline = target / "measurement" / now["measurement"] / "headline"
    for y in sorted((source / "olcum" / k["anahtarlar"]["olcum"] / "manset").glob("*.json")):
        if not re.search(r"_[th][\d.]+\.json$", y.name):  # the tariff and volume runs are in run.json
            x = translate(_read(y))
            _write(x, headline / runner.network_job(x["name"], x["path"], run["calibration"]["chosen"]).file)
    if (source / "ayni_mal.json").exists():
        a = _read(source / "ayni_mal.json")
        k_ = SimpleNamespace(keys=now)
        end = a["kapsam"]["pencere"][1]
        [records] = [d for d in (source / "ayni_mal").glob(f"*/{end}") if any(d.glob("*.json"))]
        _write(translate(a) | {"key": same_goods_runner.result_key(k_), "run_key": now["run"]}, target / "same_goods.json")
        for y in sorted(records.glob("*.json")):
            _write(record(_read(y)), target / "same_goods" / same_goods_runner.key(k_) / end / record_name(y.name))
    return target / "run.json"


def main() -> int:
    if not (TR_CASE / "cikti" / "kosu.json").exists():
        print(f"Missing: no Turkish run at {TR_CASE / 'cikti'} (LUMODA_TR_ND_CASE)", file=sys.stderr)
        return 1
    print(f"written: {convert(TR_CASE / 'cikti', TARGET, data_identity())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
