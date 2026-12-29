"""The order of ids and list names that keeps this edition's numbers equal to the Turkish edition's.

The Turkish code sorts option ids and list names as Turkish text: in a pandas group-by, in the keys of a dictionary it then walks.
English ids and names sort differently (the colour code of black is BLK here and sorts before BUR, SYH there and sorts after BRD;
`category:` comes before `search:`, `kategori:` after `arama:`; Women after Unisex, Kadın before it). Wherever that order reaches a
number (the order in which a floating-point sum runs, which of two equal values comes first) or the order of the lines of the report
and of the choices of the demo, this edition goes through the functions below. Option ids, categories and subcategories sort through
the shared library (`retail_analytics.order`); `tests/test_ordering.py` proves the rest against the glossary.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from retail_analytics import order

#: The genders in the order of their Turkish labels (Erkek, Kadın, Unisex).
GENDERS = ("Men", "Women", "Unisex")
#: The kinds of list in the order of their Turkish names (arama, indirim, kategori, yeni_gelenler).
KINDS = ("search", "sale", "category", "new_in")


def list_key(name: str) -> tuple:
    """The sort key of a published list name: `category:<category>:<gender>`, `search:<subcategory>`, `new_in` or `sale`."""
    kind, _, rest = str(name).partition(":")
    if kind == "category":
        category, _, gender = rest.partition(":")
        return (KINDS.index(kind), order.key("category", category), GENDERS.index(gender))
    return (KINDS.index(kind), order.key("subcategory", rest) if rest else ())


def lists(names: Iterable) -> list:
    """The distinct list names in the Turkish edition's order."""
    return sorted(set(names), key=list_key)


def options(ids: Iterable) -> list:
    """The distinct option ids in the Turkish edition's order."""
    return order.sort("option_id", ids)


def _ranks(values: pd.Series, ordered: list) -> np.ndarray:
    place = {v: i for i, v in enumerate(ordered)}
    return values.map(place).to_numpy()


def arrange(d: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The rows of `d` sorted by `columns` (`list_name`, `option_id`) as the Turkish edition's group-by sorts its keys."""
    key = {"list_name": lists, "option_id": options}
    return d.iloc[np.lexsort([_ranks(d[c], key[c](d[c])) for c in reversed(columns)])]
