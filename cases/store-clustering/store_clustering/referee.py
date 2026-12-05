"""Referee: the only door to the hidden segment (measurement only).

`perakende_veri` (the v4 generator, installed pinned from the Turkish repository) and
`retail_lab_data` (the glossary) are imported in this module of the package alone; the decision
modules import this module neither directly nor indirectly (AST lock, `tests/test_leak.py`). The
hidden segment (the generator's `gizli_magaza.segment`: anatolian_family, metro_young,
metro_premium, warm_coast, cold_climate, outlet, online) is in no published table; the v4 world is
rebuilt with the published data's seed (`dunya_kur(Olcek.TAM)`, the default seed) and the table is
read from it. Building takes ~20–35 s; the world is built once per process (`functools.cache`). No
simulation runs: the store table and the hidden axes are fixed when the world is built.

**The boundary.** The generator speaks Turkish: its hidden store table crosses into English here,
row by row and in its row order: store ids through `glossary/codes.tsv` (`Glossary.id`), the table's
own names, the segments and the climate values through `glossary/library.tsv` (kinds `sc_hidden`,
`sc_segment`, `sc_climate`; not `hidden.tsv`, whose English names other cases' leak tests treat as
hidden fields of their worlds, and `outlet` is a plain store flag there). A value the glossary does not
know is an error (`MissingEnglish`), never passed through.

The referee does not enter decisions; `metrics` and the report measure the clusters' and the
assignments' correctness with it.
"""

import functools

import pandas as pd
from perakende_veri.v4.dunya import dunya_kur
from perakende_veri.v4.magaza import Olcek
from retail_lab_data import glossary

from store_clustering import ordering

_G = glossary.load()


def _library(kind: str) -> dict[str, str]:
    return {r["name_tr"]: r["name_en"] for r in _G.rows("library.tsv") if r["kind"] == kind}


_NAMES = _library("sc_hidden")
_SEGMENTS = _library("sc_segment")
_CLIMATES = _library("sc_climate")

# The generator's hidden store table and its columns (Turkish, as the generator speaks).
_TABLE_TR = "gizli_magaza"
_ID_TR, _SEGMENT_TR, _CLIMATE_TR = "magaza_id", "segment", "iklim"
HIDDEN_TABLE = _NAMES[_TABLE_TR]
SEGMENT = _NAMES[_SEGMENT_TR]
CLIMATE = _NAMES[_CLIMATE_TR]
_COLUMNS = ("store_id", SEGMENT)


@functools.cache
def _world():
    return dunya_kur(Olcek.TAM)


def world():
    """The published v4 world (FULL, the default seed; an in-process cache). The generator's own
    object (Turkish): read it only through `hidden_segment` / `hidden_store_table`."""
    return _world()


def _native(w):
    """The generator's world behind `w` (an English case world keeps it as `native`)."""
    return getattr(w, "native", w)


def _value(table: dict[str, str], kind: str, v) -> str:
    v = str(v)
    if v not in table:
        raise glossary.MissingEnglish(f"library.tsv {kind}: no English for {v!r}")
    return table[v]


def hidden_store_table(w=None) -> pd.DataFrame:
    """The world's hidden store table in English: `store_id`, `segment`, `climate`, in the generator's
    row order (`w` None: the published world)."""
    t = getattr(_native(world() if w is None else w), _TABLE_TR)
    return pd.DataFrame({"store_id": [_G.id("store_id", str(m)) for m in t[_ID_TR]],
                         SEGMENT: [_value(_SEGMENTS, "sc_segment", s) for s in t[_SEGMENT_TR]],
                         CLIMATE: [_value(_CLIMATES, "sc_climate", c) for c in t[_CLIMATE_TR]]}, index=t.index)


def hidden_segment(world_or_table=None) -> pd.Series:
    """Store → hidden segment (indexed by `store_id`, sorted by id in canonical order, named
    `segment`).

    world_or_table   None: the published world (`world()`); a world with the hidden store table
                     (the generator's, or a case's English world keeping it as `native`); or an
                     English table with `store_id` and `segment` columns (the tests' fixture)."""
    if world_or_table is None:
        world_or_table = world()
    if isinstance(world_or_table, pd.DataFrame):
        t = world_or_table
    else:
        t = hidden_store_table(world_or_table)
    missing = [c for c in _COLUMNS if c not in t.columns]
    if missing:
        raise KeyError(f"hidden table columns missing: {missing}")
    ids = t["store_id"].astype(str)
    if ids.duplicated().any():
        raise ValueError("a duplicated store id in the hidden table")
    s = pd.Series(t[SEGMENT].astype(str).to_numpy(), index=pd.Index(ids.to_numpy(), name="store_id"),
                  name=SEGMENT)
    return ordering.sort_index(s, "store_id")
