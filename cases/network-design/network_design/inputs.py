"""The tables a network measurement reads, and their changed copies.

`cross_dock_ankara`, `tariff` and `volume` do not touch the data they are given; they return a `LogisticsData` in which only the
changed table is new.
"""

from __future__ import annotations

import dataclasses

import pandas as pd

from . import constants as c
from .engine import LogisticsData, cartonise, read_layer

read = read_layer


def _replace(data: LogisticsData, name: str, table: pd.DataFrame) -> LogisticsData:
    return dataclasses.replace(data, tables=data.tables | {name: table})


def cross_dock_ankara(data: LogisticsData) -> LogisticsData:
    """Ankara is a cross-dock instead of a DC with stock (`constants.ANKARA_CROSS_DOCK`). Its id and place do not change."""
    a = data.tables["candidate_facility"].copy()
    a.loc[a.facility_id == "ANKARA", list(c.ANKARA_CROSS_DOCK)] = list(c.ANKARA_CROSS_DOCK.values())
    return _replace(data, "candidate_facility", a)


def tariff(data: LogisticsData, k: float) -> LogisticsData:
    """The part-load tariff × k."""
    p = data.tables["part_load_tariff"]
    return _replace(data, "part_load_tariff", p.assign(cost_per_pallet_try=p.cost_per_pallet_try * k))


def volume(data: LogisticsData, k: int) -> LogisticsData:
    """k times the goods: units, volume and weight are multiplied, cartons and pallets counted again by Lumoda's rule."""
    t = data.tables["delivery"]
    t = t.assign(**{x: t[x] * k for x in t.columns if x.startswith("units") or x in ("volume_dm3", "weight_kg")})
    t["cartons"], t["pallets"] = cartonise(t.volume_dm3.to_numpy(), t.weight_kg.to_numpy())
    return _replace(data, "delivery", t)
