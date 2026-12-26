"""Two small worlds, so that the quick tests run without reading the FULL layer.

`toy_data`: Gebze, three candidate facilities and ten stores in seven cities; the tables come from the layer's own builders. The measured
days (`DAYS`) are two weeks from Monday 2023-01-02. S004 in Ankara receives 40 pallets on one day (it does not fit on a rigid, it is split
over three trips); the vehicle of the last part also takes S005. Erzurum and Adana are beyond 830 km. Izmir and Bursa have no delivery in
`DAYS`: Izmir's start later (a new store), Bursa has none.

`report_data`: the same network with goods in both years of the headline, for the runs the report is printed from.

`made_up_sales` and `made_up_job` stand in for the sales simulation.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
from network_design import engine, infrastructure, runner
from network_design.engine import DC, LAYER_SEED, LogisticsData
from network_design.sales_job import Vector
from network_design.same_goods import GROUPS

DAYS = pd.date_range("2023-01-02", "2023-01-15")
LATER = pd.Timestamp("2023-03-06")

STORE = pd.DataFrame([
    ("S001", "Istanbul", "Marmara", 41.016, 28.980), ("S002", "Istanbul", "Marmara", 41.043, 29.010),
    ("S003", "Eskisehir", "Central Anatolia", 39.777, 30.520), ("S004", "Ankara", "Central Anatolia", 39.925, 32.855),
    ("S005", "Ankara", "Central Anatolia", 39.890, 32.800), ("S006", "Kayseri", "Central Anatolia", 38.722, 35.487),
    ("S007", "Erzurum", "Eastern Anatolia", 39.905, 41.265), ("S008", "Adana", "Mediterranean", 37.000, 35.321),
    ("S009", "Izmir", "Aegean", 38.423, 27.143), ("S010", "Bursa", "Marmara", 40.195, 29.060),
], columns=["store_id", "city", "region", "latitude", "longitude"])

# max_vehicle_type; window, unloading and dock are the same for all
_VEHICLE = dict(zip(STORE.store_id, ("rigid", "van", "rigid", "rigid", "rigid", "artic", "artic", "rigid", "rigid", "artic")))

MONDAY1, TUESDAY, SATURDAY, MONDAY2 = (pd.Timestamp(x) for x in ("2023-01-02", "2023-01-03", "2023-01-07", "2023-01-09"))
LOAD = {  # day -> store -> pallets
    MONDAY1: {"S001": 3, "S002": 2, "S003": 2, "S004": 40, "S005": 3, "S006": 2, "S007": 2, "S008": 3},
    TUESDAY: {"S001": 1, "S004": 2},
    SATURDAY: {"S006": 9, "S007": 6},
    MONDAY2: {"S001": 2, "S003": 1, "S004": 4, "S005": 2, "S006": 1, "S007": 1, "S008": 22},
    LATER: {"S001": 2, "S004": 3, "S009": 28},
}
WEDNESDAY = {pd.Timestamp("2023-01-04"): {"S001": 1, "S002": 4}}  # the one-pallet trip moves to part load, the four-pallet one stays

SHORT = {"cal": ("2023-01-02", "2023-01-15"), "headline": ("2023-03-06", "2023-03-12")}
WINDOWS = {"cal": ("2023-01-02", "2023-01-15"), "headline": ("2023-03-06", "2025-03-02")}  # the headline is two times 52 weeks
PATHS = (0, 1, 2)


def delivery_table(load: dict, distance: pd.DataFrame) -> pd.DataFrame:
    """The delivery table from a day -> store -> pallets dictionary. 40 units, 700 dm³, 100 kg per pallet. Saturday's goods are the initial
    allocation, the other days' replenishment."""
    air = distance[distance.source == DC].set_index("destination").straight_km
    d = pd.DataFrame([(day, m, p) for day, x in load.items() for m, p in x.items()], columns=["date", "destination", "pallets"])
    d["date"] = d.date.astype("datetime64[ns]")
    units, first = 40 * d.pallets, d.date.dt.weekday == 5
    return pd.DataFrame({
        "delivery_id": [f"D{i:06d}" for i in range(len(d))], "date": d.date,
        "arrival_date": d.date + pd.to_timedelta(engine.transit_days(air[d.destination].to_numpy()), unit="D"),
        "arrival_published": True, "destination": d.destination, "units_replenishment": units.where(~first, 0),
        "units_initial_allocation": units.where(first, 0), "units_opening_transfer": 0, "units_outlet_transfer": 0, "units": units,
        "lines": 3 * d.pallets, "volume_dm3": 700.0 * d.pallets, "weight_kg": 100.0 * d.pallets, "cartons": 9 * d.pallets,
        "pallets": d.pallets,
    })


def toy_data() -> LogisticsData:
    receiving = pd.DataFrame([(m, 420, 780, 20, 10.0, True, a) for m, a in _VEHICLE.items()], columns=[
        "store_id", "window_start_min", "window_end_min", "unload_fixed_min", "unload_per_pallet_min", "has_dock", "max_vehicle_type"])
    t = engine.toy_tables(STORE)
    return LogisticsData(t | {"store_receiving": receiving, "delivery": delivery_table(LOAD, t["distance"])}, LAYER_SEED)


def few_vehicles(tables: dict) -> pd.DataFrame:
    """One own vehicle of each type."""
    return tables["fleet"].drop_duplicates("vehicle_type")


def report_data(toy: LogisticsData) -> LogisticsData:
    """The toy network; two weeks of goods in each year of the headline too. One own vehicle of each type: in A2 there are trips that slip
    from a hired vehicle to an own one."""
    load = {g: x for g, x in LOAD.items() if g < LATER} | WEDNESDAY
    for start in (LATER, LATER + pd.Timedelta(364, "D")):
        for g, x in sorted(load.items())[:5]:
            load[start + (g - pd.Timestamp("2023-01-02"))] = x | {"S009": 5}
    t = toy.tables
    return dataclasses.replace(toy, tables=t | {"delivery": delivery_table(load, t["distance"]), "fleet": few_vehicles(t)})


def made_up_sales(v: Vector, last: str, path: int) -> dict:
    """Every store-day of delay loses TRY 100; the two channels add up to about 10 thousand TRY a day."""
    late = sum(g for _, g in v.days) + 2 * sum(g for _, g in v.late)
    date = pd.date_range("2023-01-01", last).strftime("%Y-%m-%d")
    n = len(date)
    return {"signature": "i" + v.identity, "path": path,
            "daily": {"date": np.repeat(date, 2).tolist(), "channel": ["store", "online"] * n, "revenue": [9000.0 - 100 * late + 10 * path, 1000.0] * n,
                      "units": [100, 10] * n, "cost": [3000.0, 300.0] * n, "lost_units": [late, 0] * n, "shipped_units": [500, 0] * n},
            "store": {"store_id": [m for m, _ in v.days], "year": [2023] * len(v.days), "days": [n] * len(v.days),
                      "gross_profit": [-100.0 * g for _, g in v.days]}}


def made_up_job(a0_gap: float):
    """The same-goods run: with the engine's rule the sales of `made_up_sales`; with the continuous orders given, two thirds of the loss of the
    continuous goods. `a0_gap`: the difference of A0's loss under the two rules."""
    def job(v, last_day, path, slices, target, a0=None, equal=False, recorded=None):
        late, date = sum(g for _, g in v.days) + 2 * sum(g for _, g in v.late), pd.date_range("2023-01-01", last_day)
        n, d = len(date), 9000.0 - (75 if a0 is None else 50) * late + 10 * path + (0 if a0 is None else a0_gap)
        option = {f"gross_profit_{i}": [(d - 3000) * share * ((pd.Timestamp(b) - pd.Timestamp(a)).days + 1) for share in (0.75, 0.25)] for i, (a, b) in enumerate(slices)}
        infrastructure.write_json({"signature": v.identity, "path": path, "daily": {
            "date": np.repeat(date.strftime("%Y-%m-%d"), 2).tolist(), "group": list(GROUPS) * n, "revenue": [d, 1000.0 - 25 * late] * n, "units": [100, 10] * n,
            "cost": [3000.0, 300.0] * n, "lost_units": [late, 0] * n, "shipped_units": [500, 100] * n},
            "continuous_option": {"option_id": ["X", "Y"], **option}, "orders": [{"actual_day": 5, "quantities": [2, 3 + path]}]}, target)
    return job


def make_runner(data: LogisticsData, folder, windows=SHORT, **extra) -> runner.Runner:
    return runner.Runner(folder, **dict(workers=0, read=lambda: data, sales_run=made_up_sales, published_=None, data_key="x", windows=windows) | extra)
