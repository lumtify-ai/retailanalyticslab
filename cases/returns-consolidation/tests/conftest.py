"""Shared fixtures: the toy warehouse (English) and, for the parity tests, the Turkish case next to this repo."""

import os
import sys
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1]
TR_CASES = CASE.parents[2] / "perakendeanalitigi" / "vakalar"
# the Turkish case and the two it builds on; every one of them has a `rapor.py`: this case's comes first
TR_CASE = Path(os.environ.get("LUMODA_TR_RC_CASE") or TR_CASES / "iade-kolileme")
TR_SLOTTING = Path(os.environ.get("LUMODA_TR_WS_CASE") or TR_CASES / "depo-yerlesimi")
TR_PICKING = Path(os.environ.get("LUMODA_TR_WP_CASE") or TR_CASES / "depo-toplama")
for folder in (CASE, CASE / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture(scope="session")
def toy_world():
    from toy import toy_data
    return toy_data()


@pytest.fixture(scope="session")
def turkish_case() -> Path:
    """The Turkish case folder, put on the path with the two Turkish cases it builds on."""
    for folder, package in ((TR_CASE, "iade_opt"), (TR_SLOTTING, "yerlesim_opt"), (TR_PICKING, "toplama_opt")):
        if not (folder / package).is_dir():
            pytest.skip(f"no Turkish case at {folder} (LUMODA_TR_RC_CASE, LUMODA_TR_WS_CASE, LUMODA_TR_WP_CASE)")
    for folder in (TR_CASE, TR_CASE / "tests", TR_SLOTTING, TR_PICKING):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    return TR_CASE
