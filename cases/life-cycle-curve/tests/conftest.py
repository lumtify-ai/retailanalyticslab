"""Shared fixtures. `data` tests read the real v4 data (`PERAKENDE_V4_DB` or
`veri/cikti/v4/perakende.duckdb`); if there is no Markdown calendar cache to take over the tests that need
it are skipped.

Ported from the Turkish `tests/conftest.py`."""

import pytest

from life_cycle_curve import environment


@pytest.fixture
def markdown_cache():
    """Markdown calendar's `output/` folder; the test is skipped without it (the cache may have been cleaned)."""
    root = environment.markdown_output()
    if not (root / "runs").is_dir():
        pytest.skip(f"no Markdown calendar cache ({root}): run the Markdown calendar grid first")
    return root
