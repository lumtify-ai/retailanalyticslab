"""Shared fixtures: the case on the path and, for the parity tests, the Turkish case next to this repo and the SMALL world."""

import os
import sys
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1]
TR_CASE = Path(os.environ.get("LUMODA_TR_SUP_CASE") or CASE.parents[2] / "perakendeanalitigi" / "vakalar" / "tedarikci-performans")
for folder in (CASE, CASE / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture(scope="session")
def turkish_case() -> Path:
    """The Turkish case folder and the Turkish shared library, put on the path after this case's own. Python is told not to write
    byte code, so that importing the Turkish code leaves no file in the Turkish repository."""
    if not (TR_CASE / "tedarikci_performans").is_dir():
        pytest.skip(f"no Turkish case at {TR_CASE} (LUMODA_TR_SUP_CASE)")
    sys.dont_write_bytecode = True
    for folder in (TR_CASE, TR_CASE.parent / "ortak"):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    return TR_CASE


@pytest.fixture(scope="session")
def small(turkish_case, tmp_path_factory) -> dict:
    """The published tables of the SMALL world in both editions' names (about half a minute)."""
    import small_world
    return small_world.build(tmp_path_factory.mktemp("small"))
