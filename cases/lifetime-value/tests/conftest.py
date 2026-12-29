"""Shared fixtures: the case on the path and, for the parity tests, the Turkish case and the SMALL world.

The Turkish case is `LUMODA_TR_LTV_CASE`. Its default is `../perakendeanalitigi/vakalar/ltv` next to this repo; where that checkout
holds no run (`cikti/` is not committed), the Turkish worktree the run was made in (`../pa-ltv`) is taken instead. The Turkish
Customer Churn case, whose `hakem_uret` writes the Turkish hidden record of the SMALL world, is its neighbour `musteri-terk`.
"""

import os
import sys
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1]
for folder in (CASE, CASE / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import turkish_run  # noqa: E402

TR_CASE = turkish_run.TR_CASE


@pytest.fixture(scope="session")
def turkish_case() -> Path:
    """The Turkish case folder, put on the path after this case's own, and the Turkish Customer Churn case after it. Python is told
    not to write byte code, so that importing the Turkish code leaves no file in the Turkish repository."""
    if not (TR_CASE / "ltv").is_dir():
        pytest.skip(f"no Turkish case at {TR_CASE} (LUMODA_TR_LTV_CASE)")
    sys.dont_write_bytecode = True
    for folder in (TR_CASE, TR_CASE.parent / "musteri-terk"):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    return TR_CASE


@pytest.fixture(scope="session")
def small(turkish_case, tmp_path_factory) -> dict:
    """The SMALL world in both editions' names, with both hidden records (some minutes; `LUMODA_LTV_PARITY_WORK` keeps it in a folder
    of your own for the next session). The Turkish case reads its folders from the environment when it is first imported, so they
    are set here, before anything imports it (its output folder has no variable: the parity tests point it there); this case is
    pointed at its folders by the parity tests themselves."""
    import small_world
    work = os.environ.get("LUMODA_LTV_PARITY_WORK")
    root = Path(work) if work else tmp_path_factory.mktemp("small")
    out = small_world.folders(root)
    if "ltv.sabitler" in sys.modules:
        pytest.skip("the Turkish case was imported before the SMALL world could be named to it")
    os.environ.update(PERAKENDE_CRM=str(out["tr"] / "crm"), PERAKENDE_V4_PARQUET=str(out["tr"] / "retail"),
                      PERAKENDE_HAKEM=str(out["tr_referee"]))
    return small_world.build(root, log=lambda *_: None)
