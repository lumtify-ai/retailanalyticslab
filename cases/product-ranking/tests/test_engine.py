"""The engine on the world record (`pytest -m data`; needs `output/world.pkl` and the published English tables)."""

import numpy as np
import pytest

from product_ranking import constants as c
from product_ranking import data
from product_ranking.referee import Oracle

pytestmark = [pytest.mark.data, pytest.mark.skipif(not (c.OUTPUT / "world.pkl").exists(), reason="no output/world.pkl (world_build)")]


def test_the_engine_rebuilds_the_published_list():
    from product_ranking.engine import load_world, verify
    k = data.list_record("2023-01-01", "2023-03-31")
    r = verify(load_world(), k, int(k.day.max()))
    assert r["rows"] == len(k) and r["difference"] == 0


def test_the_ranking_by_hidden_interest_is_beaten_on_no_day_in_no_list():
    """The ceiling is a ceiling: neither a random ranking nor Lumoda's gets more expected clicks than the oracle's, in any list."""
    from product_ranking.engine import load_world
    world, r = load_world(), np.random.default_rng(0)

    def total(cells):
        m = world.measured[cells.list]
        return np.bincount(cells.list[m], world.click_probability(cells.position[m], cells.interest[cells.option[m]]), len(world.lists))

    for d in range(data.day("2024-01-01"), data.day("2025-12-31"), 45):
        oracle = Oracle(world).score(d, None, None)

        def by(score):
            return lambda view, lists: {l: (x[np.argsort(-score[x], kind="stable")] if world.measured[l] else x) for l, x in lists.items()}

        best = total(world.cells(d, by(oracle)))
        for cells in (world.lumoda(d), world.cells(d, by(r.random(world.options)))):
            assert (total(cells) <= best + 1e-9).all()
