"""The run setup and taking over Markdown calendar's cache.

Ported from the Turkish `tests/test_ortam.py`."""

import logging

import pytest
from markdown_calendar import game, simulation

from life_cycle_curve import constants, environment, metrics


def test_setup_has_its_own_cache():
    s = environment.setup()
    assert not s.cache.resolve().is_relative_to(simulation.RUN_DIR.resolve())
    assert s.cache == environment.OUTPUT / "runs" and s.output == environment.OUTPUT
    assert s.learning == environment.OUTPUT / "learning"


def test_nothing_written_to_the_markdown_cache():
    source = (environment.markdown_output() / "runs").resolve()
    s = environment.setup()
    for path in (s.cache, s.learning, s.output):
        path = path.resolve()
        assert not path.is_relative_to(source) and not source.is_relative_to(path)


def test_setup_parameters():
    s = environment.setup("small", 30)
    assert (s.scale, s.n_days) == ("small", 30)


def test_constants():
    """The constants' **exact** values (plan Task 1 interface, spec §8 R5): internal consistency is not
    enough, the value itself is pinned — if a constant drifts silently the whole grid measures something
    else."""
    assert constants.TEST_SEASONS == ("AW24", "SS25")
    assert constants.ARMS == ("E0", "E1", "E2a", "E2b", "E3")
    assert constants.MONEY_ARMS == ("E1", "E2a", "E2b", "E3")          # R5: the two E2s together
    assert (constants.CONSUMER, constants.CONTROL) == ("opt", "rule")
    assert constants.PATHS == (0, 1, 2, 3, 4)
    assert (constants.EXPOSURE_BINS, constants.EXPOSURE_THRESHOLD) == (4, 200)
    # The money arms are a subset of the accuracy arms (the same curves measured and run), E0 outside
    assert set(constants.MONEY_ARMS) < set(constants.ARMS) and "E0" not in constants.MONEY_ARMS


def test_money_arms_single_source():
    """`metrics.ARMS` is not a separate list, it is `constants.MONEY_ARMS` itself: written in two places
    one would change and the other stay, and `cost` would ask for an arm that was not run."""
    assert metrics.ARMS is constants.MONEY_ARMS


def test_nothing_to_take_over_is_reported(tmp_path, monkeypatch, caplog):
    """If the source folder does not exist there is no error: every path False and a warning in the log."""
    monkeypatch.setattr(environment, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(environment, "markdown_output", lambda: tmp_path / "missing")
    with caplog.at_level(logging.WARNING, logger=environment.LOG.name):
        result = environment.inherit_cache()
    assert result == {path: False for path in constants.PATHS}
    assert any("no cache to take over" in m for m in caplog.messages)
    assert not (tmp_path / "output").exists()    # nothing was written


def test_takeover_copies_only_the_path_lumoda(tmp_path, monkeypatch):
    """Only the requested paths' Lumoda folders, the learning and the calibration are copied; not the arm
    runs."""
    source = tmp_path / "md"
    for name in ("lumoda_aaa", "p1_lumoda_bbb", "p2_lumoda_ccc", "p1_opt_AW24_ddd"):
        (source / "runs" / name).mkdir(parents=True)
        (source / "runs" / name / "meta.json").write_text("{}", encoding="utf-8")
    (source / "learning").mkdir()
    (source / "learning" / "x.json").write_text("{}", encoding="utf-8")
    (source / "calibration.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(environment, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(environment, "markdown_output", lambda: source)
    asked = []

    class FakePath:     # the key builds the v4 world (data); here only which paths are asked matters
        def __init__(self, path, s):
            self.path = path

        def in_cache(self, spec, cal):
            asked.append((self.path, spec.arm))
            return self.path == 1

    monkeypatch.setattr(environment.game, "GamePath", FakePath)
    result = environment.inherit_cache(paths=(0, 1))
    assert result == {0: False, 1: True}
    assert asked == [(0, game.LUMODA), (1, game.LUMODA)]
    runs = sorted(p.name for p in (tmp_path / "output" / "runs").iterdir())
    assert runs == ["lumoda_aaa", "p1_lumoda_bbb"]
    assert (tmp_path / "output" / "learning" / "x.json").exists()
    assert (tmp_path / "output" / "calibration.json").exists()


def test_second_takeover_does_not_overwrite_the_target(tmp_path, monkeypatch):
    """The takeover runs twice; the files changed at the target in between (calibration, learning, run)
    are kept."""
    source = tmp_path / "md"
    (source / "runs" / "lumoda_aaa").mkdir(parents=True)
    (source / "runs" / "lumoda_aaa" / "meta.json").write_text("source", encoding="utf-8")
    (source / "learning").mkdir()
    (source / "learning" / "x.json").write_text("source", encoding="utf-8")
    (source / "calibration.json").write_text("source", encoding="utf-8")
    monkeypatch.setattr(environment, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(environment, "markdown_output", lambda: source)

    class FakePath:
        def __init__(self, path, s):
            pass

        def in_cache(self, spec, cal):
            return True

    monkeypatch.setattr(environment.game, "GamePath", FakePath)
    environment.inherit_cache(paths=(0,))
    target = tmp_path / "output"
    files = (target / "runs" / "lumoda_aaa" / "meta.json", target / "learning" / "x.json",
             target / "calibration.json")
    assert [f.read_text(encoding="utf-8") for f in files] == ["source"] * 3
    for f in files:
        f.write_text("own", encoding="utf-8")
    (source / "learning" / "new.json").write_text("source", encoding="utf-8")
    environment.inherit_cache(paths=(0,))
    assert [f.read_text(encoding="utf-8") for f in files] == ["own"] * 3
    assert (target / "learning" / "new.json").exists()     # a missing one is added


@pytest.mark.data
def test_copied_lumoda_in_cache(markdown_cache):
    result = environment.inherit_cache()
    assert result == {path: True for path in constants.PATHS}


@pytest.mark.data
def test_calibration_copied(markdown_cache):
    environment.inherit_cache()
    own = game.read_calibration(environment.setup())
    markdown = game.read_calibration(game.Setup(output=markdown_cache))
    assert own["rule"] == markdown["rule"]
