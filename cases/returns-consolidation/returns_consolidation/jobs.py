"""The jobs that run in a worker process: read the layer, prepare the input to be measured, measure and write the file.

Every line here decides the stored result, so the module is in the freshness key of both the measurements and the S2 slotting (`runner.keys`). Which jobs run
and how the results are added up is `runner`'s business.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from warehouse_picking.chunk import put_in_place, write_json

from . import arms, inputs, measure, slotting_s2
from . import constants as s
from .arms import ARMS
from .engine import EN_LAYER, LogisticsData, read_layer

WINDOWS = {"cal": s.CAL, "headline": s.HEADLINE}
TABLES = ("return_arrival", "product_dimensions", "carton_type", "dc_location", "slotting")  # what the arms and the engine read


def read(folder: Path = EN_LAYER) -> LogisticsData:
    """Only `TABLES` of the published layer."""
    return read_layer(TABLES, folder)


@functools.lru_cache(maxsize=1)
def _inputs(read: Callable[[], LogisticsData], window: tuple[str, str], slotting: Path | None) -> tuple[LogisticsData, inputs.Inputs, pd.DatetimeIndex]:
    """The tables, the returns from the start of the data to the end of the window, the days to measure. The returns after the window are dropped here."""
    days = pd.date_range(*window)
    data = read()
    arrival = data.tables["return_arrival"]
    arrival = arrival[arrival.date <= days[-1]].reset_index(drop=True)
    data = dataclasses.replace(data, tables=data.tables | {"return_arrival": arrival})
    g = inputs.prepare(data, pd.date_range(arrival.date.min(), days[-1]), None if slotting is None else pd.read_parquet(slotting))
    return data, g, days


def measurement_job(read, window, slotting: Path | None, arm: str, K: int | None, destination: Path) -> None:
    data, g, days = _inputs(read, window, slotting)
    write_json(dataclasses.asdict(measure.measure(ARMS[arm], data, g, K, days)), destination)


def processing_job(read, window, destination: Path) -> None:
    """Path -> hours of checking and packing. They do not depend on the plan (`measure.processing_by_path`); measured with the plan of R2."""
    data, g, days = _inputs(read, window, None)
    g = dataclasses.replace(g, returns=g.returns[g.returns.date >= days[0]].reset_index(drop=True))
    write_json(measure.processing_by_path(data, arms.plan(ARMS["R2"], g), days), destination)


def s2_job(build, read, window, destination: Path) -> None:
    """The table of the slotting (`.parquet`) and its record (`.json`, written last: if it is there, the job is done)."""
    d, record = build(window)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    slotting_s2.extend(read().tables["slotting"], d).to_parquet(temporary, index=False)
    put_in_place(temporary, destination)
    write_json(record, destination.with_suffix(".json"))
