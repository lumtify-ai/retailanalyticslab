"""`referee`: the oracle input (K8 `oracle`, K22). The only non-decision module that reads the world's hidden
fields.

The world is `engine.world("small")` (~5 s), the schedule a toy `Schedule`: the path's Lumoda run is not needed.
The expected values are computed independently by a plain replay of the engine's daily loop (day by day: on a
call day refresh the state from the record, price multiplier, demand); `referee` finds the same result by
another route (the last call day).

Ported from the Turkish `vakalar/kiriklik/tests/test_hakem.py`: the same tests and assertions; names in
English. The generator's hidden fields (`lam`, `esneklik_hucre`, `kampanya_takvimi`) are read through the
English engine's `World.native` door, as `referee` reads them."""

import ast
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from initial_allocation import engine
from test_forecast import _input, _learnt

from broken_sizes import constants, forecast, referee, source

RETURNS = 0.04
PACKAGE = Path(__file__).resolve().parents[1] / "broken_sizes"
DAY_ZERO = date(2022, 7, 4)


def _date(day: int) -> date:
    return DAY_ZERO + timedelta(days=int(day))


@pytest.fixture(scope="module")
def w():
    return engine.world("small")


def _plan(w):
    """A seasonal option's (markdown_day, exit) days and physical cells; the cells, at most 6, with the largest
    demand in the window (if demand is zero the price weighting is not tested)."""
    opt = w.options
    seasonal = np.flatnonzero(opt["seasonal"].to_numpy(dtype=bool))
    type_ = w.stores["type"].astype(str).to_numpy()[np.asarray(w.cell_store)]
    physical = np.isin(type_, ("Mall", "High Street")) & ~np.asarray(w.cell_outlet_transfer, dtype=bool)
    lam = w.native.lam
    for o in seasonal:
        md, ex = int(opt["markdown_day"].iloc[o]), int(opt["exit_day"].iloc[o])
        if not (60 < md < ex < lam.gun_sayisi - 1):
            continue
        cell = np.flatnonzero((np.asarray(w.cell_option) == o) & physical)
        if len(cell) < 6:
            continue
        total = sum(lam.gun(d)[cell] for d in range(md, min(ex, md + 30)))
        chosen = cell[np.argsort(-total)[:6]]
        if total[np.argsort(-total)[:6]].min() > 0:
            return int(o), md, ex, chosen
    pytest.skip("no suitable seasonal option in the SMALL world")


@pytest.fixture(scope="module")
def scene(w):
    o, md, ex, cell = _plan(w)
    decision = md - 28
    g = source.DecisionInput(season="AW24", decision=_date(decision), markdown=_date(md), exit=_date(ex),
                             cells=pd.DataFrame(), sales=pd.DataFrame(), in_stock=pd.DataFrame(),
                             stores=pd.DataFrame(), options=pd.DataFrame(), calendar=pd.DataFrame(),
                             promotions=pd.DataFrame())
    cells = pd.DataFrame({"store_id": w.stores["store_id"].astype(str).to_numpy()[np.asarray(w.cell_store)[cell]],
                          "product_id": w.products["product_id"].astype(str).to_numpy()[np.asarray(w.cell_sku)[cell]]})
    return {"o": o, "md": md, "ex": ex, "decision": decision, "cell": cell, "g": g, "cells": cells}


def _is_monday(w, day: int) -> bool:
    return pd.Timestamp(w.calendar["date"].iloc[day]).dayofweek == 0


def _schedule(w, scene, records: dict[int, float]) -> engine.Schedule:
    """`records`: day → the option's mainline rate (a zero rate = a day without a record)."""
    O = len(w.options)
    md = {}
    for day, rate in records.items():
        if rate:
            m = np.zeros((O, 3))
            m[scene["o"], 0] = rate
            md[day] = m
    return engine.Schedule(rpt={}, markdown=md, option_count=O)


def _expect(w, scene, sc, returns=RETURNS):
    """A plain replay of the engine's daily loop: the state is refreshed from the record on call days (a Monday
    or a seasonal option's markdown day); rate = max(state, promotion); demand = λ · (1 − rate)^(−ε)."""
    opt = w.options
    call = set(int(x) for x in opt["markdown_day"].to_numpy()[opt["seasonal"].to_numpy(dtype=bool)])
    cell, o = scene["cell"], scene["o"]
    hm, eps = np.asarray(w.cell_store)[cell], np.asarray(w.native.esneklik_hucre, dtype=float)[cell]
    list_price = w.products["list_price"].to_numpy(dtype=float)[np.asarray(w.cell_sku)[cell]]
    state = np.zeros((len(opt), 3))
    phases = {"full": [], "markdown": []}
    for d in range(0, scene["ex"]):
        if _is_monday(w, d) or d in call:
            state = sc.markdown_on(d)
        phase = ("full" if scene["decision"] + constants.ARRIVAL_DAYS <= d < scene["md"]
                 else "markdown" if scene["md"] <= d < scene["ex"] else None)
        if phase is None:
            continue
        rate = np.maximum(state[o, 0], w.native.kampanya_takvimi(d)[hm, o])
        demand = w.native.lam.gun(d)[cell] * (1.0 - rate) ** (-eps)
        phases[phase].append((demand, list_price * (1.0 - rate)))
    result = {}
    for phase, days in phases.items():
        demand = np.array([t for t, _ in days])
        price = np.array([f for _, f in days])
        result[f"mu_{phase}"] = demand.sum(axis=0)
        result[f"price_{phase}"] = (demand * price).sum(axis=0) / demand.sum(axis=0) * (1.0 - returns)
    return pd.DataFrame(result)


def _compute(w, scene, sc, returns=RETURNS):
    return referee.oracle_input(w, sc, scene["g"], scene["cells"], returns)


# ---------------------------------------------------------------- schema


@pytest.mark.data
def test_oracle_schema_same_as_forecast(w, scene):
    t = referee.oracle_input(w, _schedule(w, scene, {}), scene["g"], scene["cells"], RETURNS)
    forecast_output = forecast.horizon_demand(_input(["A", "B"], [("A", 1, 10, 3)], []), _learnt())
    assert list(t.columns) == forecast.COLUMNS == list(forecast_output.columns)
    assert t.dtypes.to_dict() == forecast_output.dtypes.to_dict()
    assert len(t) == len(scene["cells"])
    pd.testing.assert_frame_equal(t[["store_id", "product_id"]], scene["cells"], check_dtype=False)


@pytest.mark.data
def test_oracle_row_order_is_the_cells(w, scene):
    reverse = scene["cells"].iloc[::-1].reset_index(drop=True)
    t = referee.oracle_input(w, _schedule(w, scene, {}), scene["g"], reverse, RETURNS)
    a = referee.oracle_input(w, _schedule(w, scene, {}), scene["g"], scene["cells"], RETURNS)
    pd.testing.assert_frame_equal(t, a.iloc[::-1].reset_index(drop=True))


# ---------------------------------------------------------------- price path from the record


@pytest.mark.data
def test_oracle_price_path_from_the_record(w, scene):
    """40% on the markdown day, a Monday two weeks later without a record (= back to zero): `price_markdown` is
    the demand-weighted mean of the two regimes, equal to the plain replay; `price_full` without markdown."""
    md = scene["md"]
    back = next(d for d in range(md + 14, md + 28) if _is_monday(w, d))
    sc = _schedule(w, scene, {md: 0.4, back: 0.0})
    t = _compute(w, scene, sc)
    b = _expect(w, scene, sc)
    for k in ("mu_full", "mu_markdown", "price_full", "price_markdown"):
        np.testing.assert_allclose(t[k].to_numpy(), b[k].to_numpy(), rtol=1e-9, err_msg=k)
    list_price = w.products["list_price"].to_numpy(dtype=float)[np.asarray(w.cell_sku)[scene["cell"]]]
    assert (t["price_markdown"] < list_price * (1 - RETURNS) - 1e-9).all()        # there are marked-down days
    assert (t["price_markdown"] > list_price * 0.6 * (1 - RETURNS) + 1e-9).all()  # but not the whole phase


@pytest.mark.data
def test_oracle_permanent_forty_percent_list_times_sixty(w, scene):
    """If the 40% markdown lasts from the day to the exit (in the cells whose promotion does not exceed 40%)
    `price_markdown` = list × 0.6 × (1 − returns) and `mu_markdown` = Σ λ · 0.6^(−ε)."""
    cell, md, ex = scene["cell"], scene["md"], scene["ex"]
    hm = np.asarray(w.cell_store)[cell]
    promo = np.max([w.native.kampanya_takvimi(d)[hm, scene["o"]] for d in range(md, ex)], axis=0)
    ok = promo <= 0.4
    if not ok.any():
        pytest.skip("every chosen cell has a promotion above 40%")
    # the same record on every Monday after the markdown day: the state stays at 40%
    sc = _schedule(w, scene, {d: 0.4 for d in range(md, ex) if d == md or _is_monday(w, d)})
    t = _compute(w, scene, sc)
    list_price = w.products["list_price"].to_numpy(dtype=float)[np.asarray(w.cell_sku)[cell]]
    np.testing.assert_allclose(t["price_markdown"].to_numpy()[ok], (list_price * 0.6 * (1 - RETURNS))[ok], rtol=1e-12)
    eps = np.asarray(w.native.esneklik_hucre, dtype=float)[cell]
    lam = sum(w.native.lam.gun(d)[cell] for d in range(md, ex))
    np.testing.assert_allclose(t["mu_markdown"].to_numpy()[ok], (lam * 0.6 ** (-eps))[ok], rtol=1e-9)


@pytest.mark.data
def test_oracle_schedule_without_records_full_price(w, scene):
    """Without a markdown record the price is the list price (without promotions) and the returns share; the
    returns parameter multiplies directly."""
    sc = _schedule(w, scene, {})
    t0, t1 = _compute(w, scene, sc, 0.0), _compute(w, scene, sc, 0.10)
    np.testing.assert_allclose(t1["price_full"].to_numpy(), t0["price_full"].to_numpy() * 0.9, rtol=1e-12)
    np.testing.assert_allclose(t1["mu_full"].to_numpy(), t0["mu_full"].to_numpy())   # returns do not change demand
    b = _expect(w, scene, sc, 0.0)
    np.testing.assert_allclose(t0["price_markdown"].to_numpy(), b["price_markdown"].to_numpy(), rtol=1e-9)


@pytest.mark.data
def test_oracle_schedule_built_from_the_run(w, scene, monkeypatch):
    """If `lumoda_run` is not a `Schedule` it is built with `engine.schedule(run, w)`."""
    sc = _schedule(w, scene, {scene["md"]: 0.4})
    calls = []
    monkeypatch.setattr(engine, "schedule", lambda run, w=None: calls.append((run, w)) or sc)
    fake = object()
    t = referee.oracle_input(w, fake, scene["g"], scene["cells"], RETURNS)
    assert calls == [(fake, w)]
    pd.testing.assert_frame_equal(t, _compute(w, scene, sc))


# ---------------------------------------------------------------- input validation


@pytest.mark.data
def test_oracle_cell_not_in_the_world_raises(w, scene):
    h = scene["cells"].copy()
    h.loc[0, "product_id"] = "NONE-1"
    with pytest.raises(ValueError, match="without a cell in the world"):
        referee.oracle_input(w, _schedule(w, scene, {}), scene["g"], h, RETURNS)


@pytest.mark.data
def test_oracle_online_cell_raises(w, scene):
    onl = np.flatnonzero((w.stores["type"].astype(str).to_numpy()[np.asarray(w.cell_store)] == "Online")
                         & (np.asarray(w.cell_option) == scene["o"]))
    assert len(onl)
    h = pd.DataFrame({"store_id": w.stores["store_id"].astype(str).to_numpy()[np.asarray(w.cell_store)[onl[:1]]],
                      "product_id": w.products["product_id"].astype(str).to_numpy()[np.asarray(w.cell_sku)[onl[:1]]]})
    with pytest.raises(ValueError, match="physical"):
        referee.oracle_input(w, _schedule(w, scene, {}), scene["g"], h, RETURNS)


@pytest.mark.data
def test_oracle_outside_the_world_s_days_raises(w, scene):
    g = source.DecisionInput(**{**scene["g"].__dict__, "exit": date(2031, 1, 1)})
    with pytest.raises(ValueError, match="outside the world's days"):
        referee.oracle_input(w, _schedule(w, scene, {}), g, scene["cells"], RETURNS)


def test_oracle_empty_cells_empty_output():
    """Without cells, the empty schema without touching the world at all (w is not used)."""
    g = source.DecisionInput(season="AW24", decision=date(2024, 12, 9), markdown=date(2025, 1, 2),
                             exit=date(2025, 2, 24), cells=pd.DataFrame(), sales=pd.DataFrame(),
                             in_stock=pd.DataFrame(), stores=pd.DataFrame(), options=pd.DataFrame(),
                             calendar=pd.DataFrame(), promotions=pd.DataFrame())
    t = referee.oracle_input(None, None, g, pd.DataFrame({"store_id": [], "product_id": []}), RETURNS)
    assert list(t.columns) == forecast.COLUMNS and len(t) == 0


# ---------------------------------------------------------------- the measurement boundary


def test_decision_modules_do_not_import_the_referee():
    """Only measurement touches the hidden truth: the decision modules do not import `referee` (the AST lock
    of task 8 makes this permanent for every decision module)."""
    decision_modules = ("rule", "model", "forecast", "eligibility", "source", "measures", "plan", "constants")
    for name in decision_modules:
        path = PACKAGE / f"{name}.py"
        if not path.exists():
            continue        # not written yet (model: task 7)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            else:
                continue
            assert not any(a == "referee" or a.endswith(".referee") or a.startswith("broken_sizes.referee")
                           for a in names), f"{name}.py imports the referee"
