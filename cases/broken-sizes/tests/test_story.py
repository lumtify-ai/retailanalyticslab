"""`broken_sizes.story`: the scene's new measures (Ruling R38) on toy tables: the arrival day per donor, the
Lumoda sales of the size given at the donor, the scene budget, the routes' carriage; the candidate filter and
the level loosening. The end-to-end scene by hand with SMALL runs (`python -m broken_sizes.story --scale
SMALL`), FULL in the checker.

Ported from the Turkish `tests/test_hikaye.py`: the same tests and numbers. Toy store ids: donors `D1`…`D3`
(Turkish `V1`…`V3`), receivers single letters as in the Turkish toy.
"""

from datetime import date

import pandas as pd
import pytest

from broken_sizes import story

DECISION = date(2024, 12, 9)
ROW = ["store_id", "product_id", "date", "units", "revenue"]


def _sales(*rows) -> pd.DataFrame:
    df = pd.DataFrame(list(rows), columns=ROW)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_arrival_days_per_donor():
    """For each donor the earliest arrival of its rows to this receiver in this option's SKUs (days from the
    decision); a row to another receiver or another SKU does not count."""
    manual = pd.DataFrame([("D1", "A", "U-L", "2024-12-10"), ("D1", "A", "U-M", "2024-12-11"),
                           ("D2", "A", "U-L", "2024-12-13"), ("D2", "B", "U-L", "2024-12-10"),
                           ("D3", "A", "X-L", "2024-12-10")],
                          columns=["source", "destination", "product_id", "arrival_date"])
    manual["arrival_date"] = pd.to_datetime(manual["arrival_date"])
    assert story.arrival_days(manual, "A", ["U-L", "U-M"], DECISION) == {"D1": 1, "D2": 4}


def test_lumoda_first_sale():
    """The size the donor gave, in Lumoda: the positive sales units, the first sale's day from the decision and
    its unit price (from that day's positive rows). A return does not enter the units; with no sales units 0,
    day and price None."""
    t = _sales(("D1", "U-L", "2024-12-20", 1, 900.0), ("D1", "U-L", "2024-12-12", 2, 3259.98),
               ("D1", "U-L", "2024-12-15", -1, -1629.99), ("D1", "U-M", "2024-12-10", 5, 5000.0),
               ("D2", "U-L", "2024-12-10", 7, 7000.0))
    assert story.lumoda_first_sale(t, "D1", "U-L", DECISION) == {
        "units": 3, "first_day": 3, "first_price": pytest.approx(1629.99)}
    assert story.lumoda_first_sale(t, "D3", "U-L", DECISION) == {"units": 0, "first_day": None, "first_price": None}


def test_scene_budget_same_cells():
    """Arm − Lumoda, net units and TRY (returns included), only the given cells: receiver +5 / +8,150, donors
    −5 / −6,683, net 0 / +1,467; rows outside the cells do not enter."""
    arm = _sales(("A", "U-L", "2024-12-10", 3, 4890.0), ("A", "U-XL", "2024-12-11", 2, 3260.0),
                 ("A", "U-S", "2024-12-11", 9, 9000.0), ("D1", "U-M", "2024-12-11", 9, 9000.0))
    lum = _sales(("D1", "U-L", "2024-12-12", 3, 3683.0), ("D2", "U-XL", "2024-12-13", 2, 3000.0),
                 ("A", "U-S", "2024-12-11", 1, 1000.0))
    receiver = pd.DataFrame([("A", "U-L"), ("A", "U-XL")], columns=["store_id", "product_id"])
    donor = pd.DataFrame([("D1", "U-L"), ("D2", "U-XL")], columns=["store_id", "product_id"])
    assert story.scene_budget(arm, lum, receiver, donor) == {
        "receiver": {"units": 5, "try": 8150.0}, "donors": {"units": -5, "try": -6683.0},
        "net": {"units": 0, "try": 1467.0}}


def test_route_carriage():
    """Route count × carriage per route: low and medium cost (`constants.COST_PACKAGES`)."""
    assert story.route_carriage(5) == {"low": 1500.0, "medium": 2500.0}


def _candidate(receiver, city, outside_istanbul, outside_city, dc_empty=True, lumoda_broken=True, option="O1",
               received=5) -> dict:
    return {"receiver": receiver, "option_id": option, "received": received, "city": city, "donors": 3,
            "donors_outside_istanbul": outside_istanbul, "donors_outside_city": outside_city, "broken_sizes": 2,
            "dc_empty": dc_empty, "lumoda_broken": lumoda_broken}


def test_filter_conditions():
    """Nothing in the DC and broken in Lumoda too are required; the `istanbul` filter counts a receiver in
    Istanbul + donors outside Istanbul, the `city` filter counts donors outside the receiver's city."""
    t = pd.DataFrame([_candidate("A", "Istanbul", 3, 3), _candidate("B", "Istanbul", 3, 3, dc_empty=False),
                      _candidate("C", "Istanbul", 3, 3, lumoda_broken=False), _candidate("D", "Istanbul", 2, 3),
                      _candidate("E", "Ankara", 3, 3), _candidate("F", "Ankara", 1, 1)])
    assert list(story.apply_filter(t, ("full", 3, "istanbul"))["receiver"]) == ["A"]
    assert list(story.apply_filter(t, ("two_donors", 2, "istanbul"))["receiver"]) == ["A", "D"]
    assert list(story.apply_filter(t, ("out_of_city", 2, "city"))["receiver"]) == ["A", "D", "E"]
    assert story.apply_filter(t.iloc[:0], ("full", 3, "istanbul")).empty


@pytest.mark.parametrize("rows, level, receiver", [
    ([_candidate("A", "Istanbul", 3, 3), _candidate("B", "Istanbul", 2, 2)], "full", ["A"]),
    ([_candidate("B", "Istanbul", 2, 2), _candidate("C", "Ankara", 2, 2)], "two_donors", ["B"]),
    ([_candidate("C", "Ankara", 2, 2), _candidate("D", "Istanbul", 1, 1)], "out_of_city", ["C"]),
])
def test_choose_first_non_empty_level(rows, level, receiver):
    """A level loosens only if the ones above it are empty."""
    name, a = story.choose(pd.DataFrame(rows))
    assert name == level and list(a["receiver"]) == receiver


def test_choose_no_candidate_missing_small_fallback_only_in_small():
    """In FULL, if no level holds: `Missing` (no scene is made up); the single-donor fallback only at the SMALL
    scale."""
    t = pd.DataFrame([_candidate("D", "Ankara", 1, 1)])
    with pytest.raises(story.Missing):
        story.choose(t)
    name, a = story.choose(t, "small")
    assert name == "small_fallback" and list(a["receiver"]) == ["D"]
