"""The leakage lock: the modules that decide (the transport rule, the assignment) use only what is known that morning.

`transport` and `assignment`:

- import nothing from the generator, `route_optimisation` or `warehouse_picking`; from this package only `engine`, and `assignment` also `transport`. A module
  that measures or runs sales (`measure`, `sales`, `mondays`, `sales_engine`) would let the outcome in by the back door;
- take from `engine` only the names in `FREE`: Lumoda's plan, the default assignment, the days, the tariffs, constants;
- use no dynamic import;
- do not name the hidden truth, what happened on the road or the measurement, as a name, an attribute, an argument or a word of a string.

What the lock does not catch (a string put together from parts, `exec`) is left to review.
"""

import ast
import re
from pathlib import Path

import pytest

import network_design

PACKAGE = Path(network_design.__file__).resolve().parent
NAME = "network_design"
MODULES = {"transport": {"engine"}, "assignment": {"engine", "transport"}}
FREE = {"DC", "PART_LOAD", "Rule", "driving_time", "lumoda_plan", "part_load_cost", "CROSS_DOCK", "GEBZE", "LINEHAUL_VEHICLE", "LogisticsData", "facility_node",
        "fast_assignment"}
OUTSIDE = ("perakende_veri", "route_optimisation", "warehouse_picking")
FORBIDDEN = re.compile(r"\w*hidden\w*|HiddenTruth|gizli\w*|measure\w*|\w*Measurement|\w*actual\w*|lumoda_route_(stop|cost)\w*|importlib|import_module|__import__", re.IGNORECASE)
# what the text may say about the engine's own measurement
PROSE = {"measure_network"}


def violations(code: str, module: str = "assignment") -> set[str]:
    tree, out, engine_names = ast.parse(code), set(), set()
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            out |= {f"import {a.name}" for a in d.names if a.name.split(".")[0] in (*OUTSIDE, NAME)}
        elif isinstance(d, ast.ImportFrom):
            base = ".".join(x for x in (NAME if d.level else "", d.module or "") if x)
            if d.level > 1 or base.split(".")[0] in OUTSIDE:
                out.add(f"import {'.' * d.level}{base}")
            elif base == NAME:
                out |= {f"import {a.name}" for a in d.names if a.name not in MODULES[module]}
                engine_names |= {a.asname or a.name for a in d.names if a.name == "engine"}
            elif base.startswith(NAME + "."):
                source = base.split(".")[1]
                if source not in MODULES[module]:
                    out.add(f"import {source}")
                if source == "engine":
                    out |= {f"engine.{a.name}" for a in d.names if a.name not in FREE}
    for d in ast.walk(tree):
        if isinstance(d, ast.Attribute) and isinstance(d.value, ast.Name) and d.value.id in engine_names and d.attr not in FREE:
            out.add(f"engine.{d.attr}")
        texts = [getattr(d, field, None) for field in ("id", "attr", "arg", "name", "asname", "module")] + [d.value if isinstance(d, ast.Constant) else None]
        for t in texts:
            if isinstance(t, str):
                out |= {f"name {w}" for w in re.findall(r"\w+", t) if FORBIDDEN.fullmatch(w) and w not in PROSE}
    return out


@pytest.mark.parametrize("module", MODULES)
def test_the_deciding_modules_see_only_the_morning(module):
    assert violations((PACKAGE / f"{module}.py").read_text(encoding="utf-8"), module) == set()


@pytest.mark.parametrize("code, expected", [
    ("from perakende_veri.lojistik.olc import ag_olc\n", "import perakende_veri.lojistik.olc"),
    ("from route_optimisation import engine\n", "import route_optimisation"),
    ("import network_design.sales\n", "import network_design.sales"),
    ("from . import sales, transport\n", "import sales"),
    ("from .mondays import plan\n", "import mondays"),
    ("from network_design.measure import measure\n", "import measure"),
    ("def f():\n    from . import inputs\n", "import inputs"),
    ("from .engine import measure_network\n", "engine.measure_network"),
    ("from . import engine as e\nx = e.measure_network\n", "engine.measure_network"),
    ("x = d.actual_arrival_min\n", "name actual_arrival_min"),
    ("x = data.tables['lumoda_route_cost']\n", "name lumoda_route_cost"),
    ("def f():\n    '''reads the hidden_truth.'''\n", "name hidden_truth"),
    ("m = __import__('numpy')\n", "name __import__"),
])
def test_the_lock_catches_what_it_forbids(code, expected):
    assert expected in violations(code)


def test_the_lock_lets_the_allowed_through():
    assert violations("import numpy as np\nfrom . import engine as e, transport\nfrom .engine import DC, driving_time\n"
                      "x = (e.fast_assignment, transport.lumoda, data.tables['distance'])\n") == set()
