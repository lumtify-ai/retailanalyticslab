"""Shared fixtures: the SMALL v4 world (20 stores + online) and, for the parity tests, the Turkish case next to this repo."""

import os
import sys
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1]
TR_CASE = Path(os.environ.get("LUMODA_TR_OC_CASE") or CASE.parents[2] / "perakendeanalitigi" / "vakalar" / "acma-kapama")
for folder in (CASE, CASE / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture(scope="session")
def w():
    from opening_closing import engine
    return engine.world(engine.SMALL)


@pytest.fixture(scope="session")
def root(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


@pytest.fixture(scope="session")
def base(w, root):
    """The path-0 base run on the SMALL world, once per session."""
    from opening_closing import engine
    from opening_closing import simulation as sim
    return sim.base(0, engine.SMALL, root / "en")


@pytest.fixture(scope="session")
def turkish_case() -> Path:
    """The Turkish case folder, put on the path after this case's own."""
    if not (TR_CASE / "acma_kapama").is_dir():
        pytest.skip(f"no Turkish case at {TR_CASE} (LUMODA_TR_OC_CASE)")
    for folder in (TR_CASE, TR_CASE / "tests"):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    return TR_CASE
