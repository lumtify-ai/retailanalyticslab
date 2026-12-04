"""The skeleton of the v4 move: the temporary v2 skip list only shrinks."""

from pathlib import Path

from conftest import TEMP_V2, TEMP_V2_INITIAL


def test_temp_v2_only_shrinks():
    assert set(TEMP_V2) <= TEMP_V2_INITIAL


def test_temp_v2_modules_exist_as_files():
    # a module still on the list has its old test on disk (when it moves, both the row and
    # the skip in the file go)
    for name in TEMP_V2:
        assert (Path(__file__).parent / f"{name}.py").exists(), name
