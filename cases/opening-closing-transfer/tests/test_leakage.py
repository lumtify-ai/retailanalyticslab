"""The decisions read only what is known that morning.

Two locks. The static one: only `engine.py` imports the generator and the glossary package, and no decision module opens the two
doors behind which the raw generator objects stay (`World.native`, `View.raw`) or reads the one hidden field the English world
carries (`rpt_deviation`). The behavioural one: in a proxy world that raises when a door or a hidden field is touched, every
decision gives the same answer as in the real one.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

import opening_closing
from helpers import view_at
from opening_closing import closure, controls, delivery, engine, fill, opening
from opening_closing import constants as c
from opening_closing import simulation as sim

PACKAGE = Path(opening_closing.__file__).resolve().parent
DECISION_MODULES = ("constants", "forecast", "optimiser", "opening", "closure", "controls", "fill", "delivery", "replay")
OTHER_MODULES = ("engine", "simulation", "metrics", "game", "analysis", "other_end")
GENERATOR = ("perakende_veri", "retail_lab_data")
FORBIDDEN = ("native", "raw", "rpt_deviation")
JOURNEY = engine.journey_rule()


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def _attributes(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    return names | {n.args[1].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "getattr"
                    and len(n.args) > 1 and isinstance(n.args[1], ast.Constant)}


def test_every_module_is_classified():
    assert {p.stem for p in PACKAGE.glob("*.py")} - {"__init__"} == set(DECISION_MODULES) | set(OTHER_MODULES)


def test_only_the_engine_imports_the_generator():
    for p in [*PACKAGE.glob("*.py"), *PACKAGE.parent.glob("*.py")]:
        used = {n for n in _imports(p) if n.split(".")[0] in GENERATOR}
        assert not used or p.name in ("engine.py", "turkish_run.py"), (p.name, used)
    assert not any(n.startswith("perakende_veri") for n in _imports(PACKAGE.parent / "turkish_run.py"))


@pytest.mark.parametrize("module", DECISION_MODULES)
def test_no_decision_module_opens_a_door(module):
    assert not _attributes(PACKAGE / f"{module}.py") & set(FORBIDDEN)


class Proxy:
    def __init__(self, w):
        object.__setattr__(self, "_w", w)

    def __getattr__(self, name):
        if name in FORBIDDEN:
            raise AssertionError(f"a hidden field was read: {name}")
        return getattr(self._w, name)


def _same(a, b):
    if hasattr(a, "units"):
        for s in ("source", "destination", "sku", "units"):
            np.testing.assert_array_equal(getattr(a, s), getattr(b, s))
    else:
        np.testing.assert_array_equal(a, b)


def test_the_proxy_catches_the_hidden(w):
    for name in FORBIDDEN:
        with pytest.raises(AssertionError):
            getattr(Proxy(w), name)


@pytest.mark.parametrize("store", ["S037", "S006"])
def test_the_decisions_do_not_read_the_hidden(w, store):
    view, m = view_at(w, store)
    guarded = engine.View(view.raw, Proxy(w))
    if c.EVENTS[store].kind == c.OPENING:
        r = opening.Reserve(m, sim.decision_day(w, c.EVENTS[store]))
        for p in (opening.SimilarDC(), opening.Rule(route_threshold=5), opening.Opt(), controls.SeasonRule(),
                  controls.ValuedOpening(), fill.FillCapped(28), delivery.Delivery(opening.Rule(route_threshold=5)), r):
            _same(p(view, m), p(guarded, m))
            engine.restore_journey_rule(JOURNEY)          # called without the engine, the wait of `Delivery` stays in place
        _same(r.replenishment(view), r.replenishment(guarded))
    else:
        for p in (closure.Distribute(route_threshold=5), closure.DistributeOpt(), controls.ValuedDistribute()):
            _same(p(view, m), p(guarded, m))
        for mode in ("cut", "reduce"):
            r = closure.Replenishment(mode, m)
            _same(r(view), r(guarded))
    assert engine.journey_rule() is JOURNEY
