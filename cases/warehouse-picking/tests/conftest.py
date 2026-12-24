"""Shared fixtures: the toy warehouse (English) and, for the parity tests, the Turkish case next to this repo."""

import os
import sys
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1]
TR_CASE = Path(os.environ.get("LUMODA_TR_WP_CASE") or CASE.parents[2] / "perakendeanalitigi" / "vakalar" / "depo-toplama")
for folder in (CASE, CASE / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture(scope="session")
def toy():
    from toy import toy_data
    return toy_data()


@pytest.fixture(scope="session")
def turkish_case() -> Path:
    """The Turkish case folder, put on the path (its modules have Turkish names; none clashes with an English one)."""
    if not (TR_CASE / "toplama_opt").is_dir():
        pytest.skip(f"no Turkish case at {TR_CASE} (LUMODA_TR_WP_CASE)")
    for folder in (TR_CASE, TR_CASE / "tests"):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    return TR_CASE
