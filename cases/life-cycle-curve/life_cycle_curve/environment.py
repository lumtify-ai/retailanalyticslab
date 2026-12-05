"""The run setup and taking over Markdown calendar's cache.

This case writes to its own cache (`output/runs`); Markdown calendar's `output/` is read only. The
path-Lumoda runs and the learning cache are **copied** from Markdown calendar (the key carries the digest
of Markdown calendar's code; if the code has not changed the copy is valid, if it has `in_cache` returns
False and the run is simulated again).
"""

import logging
import shutil
from pathlib import Path

from markdown_calendar import game, simulation

from life_cycle_curve import constants

LOG = logging.getLogger(__name__)

PACKAGE_ROOT = Path(__file__).resolve().parent
OUTPUT = PACKAGE_ROOT.parent / "output"


def setup(scale: str = "full", n_days: int | None = None) -> game.Setup:
    """This case's run setup: cache, output and learning under `output/` (apart from Markdown calendar's)."""
    return game.Setup(scale=scale, cache=OUTPUT / "runs", output=OUTPUT, learning=OUTPUT / "learning",
                      n_days=n_days)


def markdown_output() -> Path:
    """Markdown calendar's `output/` folder (read only; nothing is written there)."""
    return Path(game.OUTPUT)


def _lumoda_folders(root: Path, path: int) -> list[Path]:
    """The path's Lumoda run folders under `root` (`<name>_<key>`; half-written `.writing-*` excluded)."""
    if not root.is_dir():
        return []
    prefix = simulation.lumoda_name(path) + "_"
    return sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith(prefix))


def _copy_if_missing(src: str, dst: str):
    """For `copytree`: a file already at the target is left alone (skipped), a missing one is copied."""
    if not Path(dst).exists():
        shutil.copy2(src, dst)


def inherit_cache(paths=constants.PATHS) -> dict[int, bool]:
    """Copies Markdown calendar's path-Lumoda runs, learning cache and `calibration.json` into this case's
    cache (a file at the target is not touched, only the missing ones are added; a missing source is
    reported, not an error). For every path returns whether the path's Lumoda run is in the cache after
    the copy.

    If the source folder does not exist (the Markdown calendar grid not run or cleaned up) a warning is
    logged, nothing is copied and only this case's own cache is counted."""
    s = setup()
    src = markdown_output()
    if not src.is_dir():
        LOG.warning("no Markdown calendar output (%s): no cache to take over; run the Markdown calendar "
                    "grid first", src)
    else:
        s.cache.mkdir(parents=True, exist_ok=True)
        for path in paths:
            for d in _lumoda_folders(src / "runs", path):
                shutil.copytree(d, s.cache / d.name, dirs_exist_ok=True, copy_function=_copy_if_missing)
        if (src / "learning").is_dir():
            shutil.copytree(src / "learning", s.learning, dirs_exist_ok=True, copy_function=_copy_if_missing)
        else:
            LOG.warning("no Markdown calendar learning cache (%s)", src / "learning")
        if s.calibration_path.exists():
            pass    # this case's own calibration (Task 7) is not overwritten by Markdown calendar's
        elif (src / "calibration.json").is_file():
            s.output.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "calibration.json", s.calibration_path)
        else:
            LOG.warning("no Markdown calendar calibration.json (%s)", src / "calibration.json")
    result = {}
    for path in paths:
        # No folder, no need to compute the key (building the world): the run cannot be cached
        if not _lumoda_folders(s.cache, path):
            result[path] = False
            continue
        spec = game.RunSpec(name=simulation.lumoda_name(path), path=path, arm=game.LUMODA, season=None)
        result[path] = game.GamePath(path, s).in_cache(spec, None)
    return result
