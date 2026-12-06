"""Every name of the port is decided once, in the glossary (CLAUDE.md "Glossary").

The Turkish and English modules hold the same top-level names in the same order (constants, functions, classes,
their fields and methods); the English modules add a few English-only helpers (`ENGLISH_ONLY`: the glossary
plumbing, the canonical-order hooks, the Turkish-id bridge of the multiplier identity). Pairing the two lists in
order, every English name that differs from its Turkish name must be the `name_en` of that Turkish name in one of
the case's kinds of `glossary/library.tsv` (`sr_*`; in snake case, without a leading underscore). The modules
themselves are kind `sr_module`.

Skips without the Turkish checkout (`LUMODA_TR_SR_CASE`).
"""

import ast
import os
import re
from pathlib import Path

import pytest
from retail_lab_data import glossary as gl

CASE = Path(__file__).resolve().parents[1]
TR_CASE = Path(os.environ.get("LUMODA_TR_SR_CASE", r"C:\Claude\perakendeanalitigi\vakalar\rasyonalizasyon"))

PAIRS = [("rasyonalizasyon/sabitler.py", "sku_rationalisation/constants.py"),
         ("rasyonalizasyon/kaynak.py", "sku_rationalisation/source.py"),
         ("rasyonalizasyon/gecis.py", "sku_rationalisation/demand_transfer.py"),
         ("rasyonalizasyon/kural.py", "sku_rationalisation/rule.py"),
         ("rasyonalizasyon/model.py", "sku_rationalisation/model.py"),
         ("rasyonalizasyon/hakem.py", "sku_rationalisation/referee.py"),
         ("rasyonalizasyon/sarmalayici.py", "sku_rationalisation/wrapper.py"),
         ("rasyonalizasyon/simulasyon.py", "sku_rationalisation/simulation.py"),
         ("rasyonalizasyon/olcutler.py", "sku_rationalisation/metrics.py"),
         ("rasyonalizasyon/oyun.py", "sku_rationalisation/game.py"),
         ("rasyonalizasyon/hikaye.py", "sku_rationalisation/story.py"),
         ("analiz.py", "analysis.py"), ("rapor.py", "report.py"), ("senaryolar.py", "scenarios.py"),
         ("tests/oyuncak.py", "tests/toy.py"), ("tests/oyuncak_kosu.py", "tests/toy_run.py")]
ENGLISH_ONLY = {
    "source": {"_OPTION"}, "demand_transfer": {"_index"}, "model": {"_GROUP_KINDS"},
    "referee": {"_G", "INITIAL", "_options"},
    "simulation": {"LINE", "_G", "_COLOUR_TR", "_MODEL_PREFIXES", "turkish_option_id", "turkish_multipliers",
                   "multiplier_identity"},
    "metrics": {"RECALL"}, "analysis": {"write"}, "scenarios": {"arm_parameter_label"},
}

G = gl.load()
LIBRARY: dict[str, set[tuple[str, str]]] = {}
for _r in G.rows("library.tsv"):
    if _r["kind"].startswith("sr_"):
        LIBRARY.setdefault(_r["name_tr"], set()).add((_r["kind"], _r["name_en"]))


def _names(path: Path) -> list[tuple[str, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(("function", n.name))
        elif isinstance(n, ast.ClassDef):
            out.append(("class", n.name))
            for m in n.body:
                if isinstance(m, ast.FunctionDef):
                    out.append(("method", m.name))
                elif isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name):
                    out.append(("field", m.target.id))
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out.append(("constant", t.id))
                elif isinstance(t, ast.Tuple):
                    out += [("constant", e.id) for e in t.elts if isinstance(e, ast.Name)]
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out.append(("constant", n.target.id))
    return out


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name.lstrip("_")).lower()


@pytest.mark.parametrize(("tr", "en"), PAIRS, ids=[Path(e).stem for _, e in PAIRS])
def test_every_name_is_the_glossary_name(tr, en):
    tr_path = TR_CASE / tr
    if not tr_path.is_file():
        pytest.skip(f"missing: {tr_path}")
    module = Path(en).stem
    a = _names(tr_path)
    b = [x for x in _names(CASE / en) if x[1] not in ENGLISH_ONLY.get(module, set())]
    assert [k for k, _ in a] == [k for k, _ in b], f"{en}: the names are not in the Turkish order"
    problems = []
    for (_, name_tr), (_, name_en) in zip(a, b):
        if name_tr.startswith("__") or _snake(name_tr) == _snake(name_en):
            continue
        if not any(e == _snake(name_en) for _, e in LIBRARY.get(name_tr, ())):
            problems.append(f"{name_tr} → {name_en}: no sr_* row ({sorted(LIBRARY.get(name_tr, ()))})")
    assert not problems, f"{en}:\n" + "\n".join(problems)


def test_modules_are_glossary_names():
    modules = {r["name_tr"]: r["name_en"] for r in G.rows("library.tsv") if r["kind"] == "sr_module"}
    for tr, en in PAIRS:
        assert modules[Path(tr).stem] == Path(en).stem
    assert modules["rasyonalizasyon"] == "sku_rationalisation"
    tests = {p.stem for p in (CASE / "tests").glob("test_*.py")}
    ported = {v for k, v in modules.items() if k.startswith("test_")}
    assert ported <= tests, sorted(ported - tests)
