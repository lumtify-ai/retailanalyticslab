"""Shared fixtures: the case on the path and, for the parity tests, the Turkish case and the SMALL world.

The Turkish case is `LUMODA_TR_PR_CASE`. Its default is `../perakendeanalitigi/vakalar/urun-siralama` next to this repo; where that
checkout holds no run (`cikti/` is not committed), the Turkish worktree the run was made in (`../pa-siralama`) is taken instead.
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
    """The Turkish case folder, put on the path after this case's own. Python is told not to write byte code, so that importing the
    Turkish code leaves no file in the Turkish repository."""
    if not (TR_CASE / "urun_siralama").is_dir():
        pytest.skip(f"no Turkish case at {TR_CASE} (LUMODA_TR_PR_CASE)")
    sys.dont_write_bytecode = True
    if str(TR_CASE) not in sys.path:
        sys.path.append(str(TR_CASE))
    return TR_CASE


@pytest.fixture(scope="session")
def small(turkish_case, tmp_path_factory) -> dict:
    """The SMALL world in both editions' names, with both world records (some minutes; `LUMODA_PR_PARITY_WORK` keeps it in a folder
    of your own for the next session). The Turkish case reads its folders from the environment when it is first imported, so they
    are set here, before anything imports it; this case is pointed at its folders by the parity tests themselves."""
    import small_world
    work = os.environ.get("LUMODA_PR_PARITY_WORK")
    root = Path(work) if work else tmp_path_factory.mktemp("small")
    out = small_world.folders(root)
    if "urun_siralama.sabitler" in sys.modules:
        pytest.skip("the Turkish case was imported before the SMALL world could be named to it")
    os.environ.update(SIRALAMA_CIKTI=str(out["tr_output"]), PERAKENDE_CRM=str(out["tr"] / "crm"), PERAKENDE_V4_PARQUET=str(out["tr"] / "retail"))
    os.environ.pop("SIRALAMA_DENEME", None)
    return small_world.build(root, log=lambda *_: None)
