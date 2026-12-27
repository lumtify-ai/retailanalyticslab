"""Shared fixtures: the case on the path and, for the parity tests, the Turkish case next to this repo and the SMALL world."""

import os
import sys
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1]
TR_CASE = Path(os.environ.get("LUMODA_TR_CC_CASE") or CASE.parents[2] / "perakendeanalitigi" / "vakalar" / "musteri-terk")
for folder in (CASE, CASE / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture(scope="session")
def turkish_case() -> Path:
    """The Turkish case folder, put on the path after this case's own."""
    if not (TR_CASE / "musteri_terk").is_dir():
        pytest.skip(f"no Turkish case at {TR_CASE} (LUMODA_TR_CC_CASE)")
    if str(TR_CASE) not in sys.path:
        sys.path.append(str(TR_CASE))
    return TR_CASE


@pytest.fixture(scope="session")
def small(turkish_case, tmp_path_factory) -> dict:
    """The SMALL world in both editions' names, with both referee extracts (about two minutes)."""
    import small_world
    return small_world.build(tmp_path_factory.mktemp("small"), log=lambda *_: None)
