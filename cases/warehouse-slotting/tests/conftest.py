"""Shared fixtures: the toy warehouse (English) and, for the parity tests, the Turkish case next to this repo."""

import os
import sys
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1]
TR_CASES = CASE.parents[2] / "perakendeanalitigi" / "vakalar"
TR_CASE = Path(os.environ.get("LUMODA_TR_WS_CASE") or TR_CASES / "depo-yerlesimi")
TR_PICKING = Path(os.environ.get("LUMODA_TR_WP_CASE") or TR_CASES / "depo-toplama")
for folder in (CASE, CASE / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture(scope="session")
def long_toy():
    from toy import long_data
    return long_data()


@pytest.fixture(scope="session")
def turkish_case() -> Path:
    """The Turkish case folder, put on the path with the Turkish picking case it builds on. Both have a `rapor.py`: this case's comes first."""
    for folder, package in ((TR_CASE, "yerlesim_opt"), (TR_PICKING, "toplama_opt")):
        if not (folder / package).is_dir():
            pytest.skip(f"no Turkish case at {folder} (LUMODA_TR_WS_CASE, LUMODA_TR_WP_CASE)")
    for folder in (TR_CASE, TR_CASE / "tests", TR_PICKING):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    return TR_CASE
