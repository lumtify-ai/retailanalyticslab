"""Shared fixtures: the toy network (English) and, for the parity tests, the Turkish case next to this repo."""

import os
import sys
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1]
TR_CASES = CASE.parents[2] / "perakendeanalitigi" / "vakalar"
# the Turkish case and the one it builds on; both have a `rapor.py`: this case's comes first
TR_CASE = Path(os.environ.get("LUMODA_TR_ND_CASE") or TR_CASES / "ag-tasarimi")
TR_ROUTE = Path(os.environ.get("LUMODA_TR_RO_CASE") or TR_CASES / "rota-optimizasyonu")
for folder in (CASE, CASE / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture(scope="session")
def toy_world():
    from toy import toy_data
    return toy_data()


@pytest.fixture(scope="session")
def turkish_case() -> Path:
    """The Turkish case folder, put on the path with the Turkish case it builds on."""
    for folder, package in ((TR_CASE, "ag_opt"), (TR_ROUTE, "rota_opt")):
        if not (folder / package).is_dir():
            pytest.skip(f"no Turkish case at {folder} (LUMODA_TR_ND_CASE, LUMODA_TR_RO_CASE)")
    for folder in (TR_CASE, TR_CASE / "tests", TR_ROUTE, TR_CASES / "ortak"):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    return TR_CASE
