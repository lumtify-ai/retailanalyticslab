"""Canonical order of ids and labels.

Some of the library's numbers depend on the order in which ids and labels sort:

    - the daily table is sorted by (date, store, SKU), and the ML estimator draws its
      training sample by row position;
    - categorical codes follow the sorted labels, and floating-point sums run in code
      order (cumulative sums over (store, option) groups, sums over the store axis,
      the size share of each SKU within its option);
    - ties break by id (the promotion that sets a cell's promotion rate when two
      promotions offer the same discount);
    - LightGBM bins categorical features by their codes.

The Turkish edition sorts ids and labels as text. The English labels sort
differently: colour codes (black is SYH in Turkish, after BRD; BLK in English, before
BUR), store ids (`ONL` sorts after `M084` but before `S001`), promotion prefixes (the
second-item prefix IKI sorts before KAT; SI sorts after CAT) and category labels
(Üst Giyim sorts last, Tops does not). Sorting the English text would change those
numbers, so every sort in this library goes through the keys below. They put English
ids and labels in the order of the Turkish edition, which keeps every number equal to
it. The keys hold English codes only; `tests/test_order.py` proves, against the
glossary, that each one reproduces the Turkish order exactly.

A value the keys do not know (synthetic test data) sorts after the known ones, by its
text.
"""

from collections.abc import Iterable

import pandas as pd

ONLINE = "ONL"

# Colour codes, sizes and promotion prefixes in the order of their Turkish codes.
COLOUR_CODES = ("BGE", "BUR", "WHT", "ECR", "GRM", "KHK", "IND", "TER", "NVY", "BLS", "BLK",
                "GRN")
SIZES = ("30", "32", "34", "36", "38", "40", "42", "L", "M", "S", "OS", "XL", "XS", "XXL")
PROMOTION_PREFIXES = ("BF", "SI", "CAT")

# Labels used as categories, in the order of their Turkish labels.
LABELS: dict[str, tuple[str, ...]] = {
    "category": ("Accessories", "Bottoms", "Outerwear", "Dresses & Jumpsuits", "Tops"),
    "subcategory": ("Blouse", "Jacket", "Dress", "Skirt", "Shirt", "Jeans", "Jumper", "Belt",
                    "Coat", "Trousers", "Sweatshirt", "T-shirt", "Trench Coat", "Jumpsuit", "Bag",
                    "Scarf", "Shorts"),
    "line": ("Basic", "Collection", "NOS", "Outlet"),
    "price_segment": ("entry", "mid", "premium"),
    "store_type": ("Mall", "High Street", "Online", "Outlet"),
    "city": ("Adana", "Alanya", "Ankara", "Antalya", "Bodrum", "Bursa", "Denizli", "Diyarbakir",
             "Erzurum", "Eskisehir", "Fethiye", "Gaziantep", "Gebze", "Kars", "Kayseri", "Kemer",
             "Kocaeli", "Konya", "Malatya", "Mersin", "Samsun", "Sivas", "Trabzon", "Van",
             "Istanbul", "Izmir"),
}

# Kinds of id with a canonical order; labels take the LABELS domain names.
ID_KINDS = ("store_id", "product_id", "option_id", "promotion_id")
# The categorical columns of the library and the order each one takes.
COLUMN_KIND = {
    "store_id": "store_id", "product_id": "product_id", "option_id": "option_id",
    "promotion_id": "promotion_id", "category": "category", "subcategory": "subcategory",
    "line": "line", "price_segment": "price_segment", "store_type": "store_type",
    "city": "city",
}

_UNKNOWN = 99


def _rank(values: tuple[str, ...], v: str) -> int:
    try:
        return values.index(v)
    except ValueError:
        return _UNKNOWN + len(values)


def _id_parts(v: str) -> tuple[str, str, str]:
    model, _, rest = v.partition("-")
    colour, _, size = rest.partition("-")
    return model, colour, size


def key(kind: str, value: str) -> tuple:
    """Sort key of one id or label (`kind`: an id kind or a LABELS domain)."""
    v = str(value)
    if kind == "store_id":
        return (v == ONLINE, v)
    if kind in ("product_id", "option_id"):
        model, colour, size = _id_parts(v)
        return (model, _rank(COLOUR_CODES, colour), colour, _rank(SIZES, size), size)
    if kind == "promotion_id":
        prefix = v[:len(v) - len(v.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))]
        return (_rank(PROMOTION_PREFIXES, prefix), prefix, v)
    if kind in LABELS:
        return (_rank(LABELS[kind], v), v)
    raise ValueError(f"no canonical order for {kind!r}")


def sort(kind: str, values: Iterable) -> list:
    """Distinct values in canonical order (None and NaN dropped)."""
    distinct = {v for v in values if v is not None and v == v}
    return sorted(distinct, key=lambda v: key(kind, v))


def categories(kind: str, values: Iterable) -> pd.Index:
    """Distinct values as a categories index in canonical order."""
    return pd.Index(sort(kind, values), dtype=object)


def categorical(kind: str, values) -> pd.Categorical:
    """`values` as a categorical whose categories are in canonical order."""
    values = pd.Series(values) if not isinstance(values, pd.Series) else values
    if isinstance(values.dtype, pd.CategoricalDtype):
        cats = values.cat.categories
    else:
        cats = pd.unique(values.to_numpy(dtype=object))
    return pd.Categorical(values, categories=categories(kind, cats))


def _sql_list(values: tuple[str, ...]) -> str:
    return "[" + ", ".join("'" + v.replace("'", "''") + "'" for v in values) + "]"


def _sql_rank(values: tuple[str, ...], expr: str) -> str:
    return f"coalesce(list_position({_sql_list(values)}, {expr}), {_UNKNOWN + len(values)})"


def sql(kind: str, expr: str) -> str:
    """ORDER BY list (comma-separated SQL expressions) sorting `expr` canonically."""
    if kind == "store_id":
        return f"({expr} = '{ONLINE}'), {expr}"
    if kind in ("product_id", "option_id"):
        model, colour, size = (f"split_part({expr}, '-', {i})" for i in (1, 2, 3))
        return (f"{model}, {_sql_rank(COLOUR_CODES, colour)}, {colour}, "
                f"{_sql_rank(SIZES, size)}, {size}")
    if kind == "promotion_id":
        prefix = f"regexp_extract({expr}, '^[A-Z]*')"
        return f"{_sql_rank(PROMOTION_PREFIXES, prefix)}, {prefix}, {expr}"
    if kind in LABELS:
        return f"{_sql_rank(LABELS[kind], expr)}, {expr}"
    raise ValueError(f"no canonical order for {kind!r}")
