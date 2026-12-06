"""Shared fixtures: the SMALL v4 world and the case's SMALL runs in a temporary cache.

The SMALL world (20 stores + ONL, 357 options): a full-window run takes ~6–7 s. Once per session: the path 0
Lumoda run (`multipliers=None`) and a run cutting a single AW24 Collection option (`multipliers={o: 0}`). The
cut option is the AW24 Collection option that sells most in the Lumoda run: the goods the cut tests are goods
that really sell.

Ported from the Turkish `tests/conftest.py` (the same world, the same runs; names in English).
"""

import numpy as np
import pytest
from initial_allocation import engine

from sku_rationalisation import simulation

SMALL = {"scale": "small"}
CUT_SEASON = "AW24"


@pytest.fixture(scope="session")
def w():
    return engine.world("small")


@pytest.fixture(scope="session")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


@pytest.fixture(scope="session")
def lumoda(cache):
    return simulation.run("lumoda", path=0, multipliers=None, parameters={}, cache=cache, **SMALL)


@pytest.fixture(scope="session")
def cut_option(w, lumoda) -> tuple[int, str]:
    """(option index, option_id): the AW24 Collection option that sells most in the Lumoda run."""
    opt = w.options
    candidates = np.flatnonzero(((opt["season_code"] == CUT_SEASON) & (opt["line"] == "Collection")).to_numpy())
    assert candidates.size > 0
    sku_opt = w.products.set_index("product_id")["option_id"]
    sales = lumoda.table("sales", ["product_id", "units"])
    units = sales.assign(option_id=sales["product_id"].astype(str).map(sku_opt)).groupby("option_id")["units"].sum()
    ids = opt["option_id"].astype(str).to_numpy()
    o = int(candidates[np.argmax([units.get(ids[i], 0) for i in candidates])])
    assert units.get(ids[o], 0) > 0 and w.initial_buy[o] > 0
    return o, ids[o]


@pytest.fixture(scope="session")
def cut_run(cut_option, cache):
    """The path 0 run that cuts a single option (multiplier 0)."""
    return simulation.run("cut_one", path=0, multipliers={cut_option[1]: 0.0}, parameters={"season": CUT_SEASON},
                          cache=cache, **SMALL)
