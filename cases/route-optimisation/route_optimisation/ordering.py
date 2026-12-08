"""Canonical order for the case: sorting labels like the Turkish edition.

The Turkish case sorts some labels as text, and a few of its results depend on that order:

    exact    the routes of the exact model are listed by (members, vehicle type): the model's column order;
             the hired-route variables are named by vehicle type, and PuLP hands its variables to CBC in name
             order; the samples are the (date, region) sets in sorted order before the seeded shuffle; a
             sample's label joins its regions in sorted order
    runner   the exact block's in-range sets by region; the demo's part-load cities
    story    the cities at the driving limit (median planned driving, ties by city), the city Lumoda is
             latest in (ties by city), the city pair (ties by city), the cities' tours, the vehicle counts
    report   the distance-to-optimum regions; the common cities and tours (ties by name)

English labels sort differently (`Akdeniz` sorts first in Turkish, `Mediterranean` does not; `kamyon` before
`tir`, `rigid` after `artic`), so every such sort goes through the keys below, which rank the English labels in
the order of their Turkish labels. The city order is the shared library's (`retail_analytics.order`). Ids
(delivery_id, store_id, DC) keep their order in English: the glossary changes only their prefix (T → D, M → S,
DEPO → DC; `DC` sorts before `S…` as `DEPO` before `M…`). A value the keys do not know sorts after the known
ones, by its text.

It is an arm module (`exact` imports it); it reads no data.
"""

from __future__ import annotations

from collections.abc import Iterable

from retail_analytics import order as _order

# Labels in the order of their Turkish labels (glossary/values.tsv domains `region` and `vehicle_type`).
LABELS: dict[str, tuple[str, ...]] = {
    # Akdeniz, Doğu Anadolu, Ege, Güneydoğu Anadolu, Karadeniz, Marmara, İç Anadolu
    "region": ("Mediterranean", "Eastern Anatolia", "Aegean", "Southeastern Anatolia", "Black Sea", "Marmara",
               "Central Anatolia"),
    # kamyon, kamyonet, parsiyel, tir
    "vehicle_type": ("rigid", "van", "part_load", "artic"),
    "city": _order.LABELS["city"],
}
TOUR_SEPARATOR = "→"


def key(kind: str, value) -> tuple:
    """Sort key of one label of `kind` (`region`, `vehicle_type`, `city`, or `tour`: cities joined by `→`)."""
    v = str(value)
    if kind == "tour":
        return tuple(key("city", c) for c in v.split(TOUR_SEPARATOR))
    known = LABELS[kind]
    return (known.index(v), v) if v in known else (len(known), v)


def rank(kind: str, value) -> int:
    """The position of a known label in the Turkish order (`ValueError` for an unknown one)."""
    return LABELS[kind].index(str(value))


def sort_values(values: Iterable, kind: str) -> list:
    """Distinct values in canonical order (`sorted(set(values))` of the Turkish code)."""
    return sorted({v for v in values if v is not None and v == v}, key=lambda v: key(kind, v))


def joined(values: Iterable, kind: str, separator: str = "/") -> str:
    """`separator.join(sorted(set(values)))` of the Turkish code, in canonical order."""
    return separator.join(map(str, sort_values(values, kind)))
