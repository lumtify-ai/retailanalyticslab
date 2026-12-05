"""Referee: the only door to the hidden size shift and the true size share (measurement only).

`perakende_veri` (the v4 generator, installed pinned from the Turkish repository) and
`retail_lab_data` (the glossary) are imported in this module of the package and in
`simulation` alone; the decision modules import this module neither directly nor indirectly
(AST lock, `tests/test_leak.py`). A store's hidden size shift (the generator's hidden store table
`gizli_magaza`, column `beden_kayma`) is in no published table. The generator draws the shift
with `integers(-1, 2, endpoint=True)` (−1, 0, +1, +2; `magaza.py:442`) and the demand model
clips it to [−1, +1] (`talep.py:545`): +2 and +1 are the same in demand. `shift` therefore
gives the **effective** (clipped) shift by default (−1 towards the small sizes, 0 the chain,
+1 towards the large sizes); the raw draw with `clip=False`. The world is taken from the Store
clustering referee's in-process cache (`store_clustering.referee.world`: `dunya_kur(Olcek.TAM)`,
the default seed, ~20–35 s, once); no simulation runs.

**The boundary.** The generator speaks Turkish: its hidden store table crosses into English
here, row by row: store ids through `glossary/codes.tsv` (`Glossary.id`), the table's own names
through `glossary/library.tsv` (kind `sp_hidden`: `gizli_magaza` → `hidden_store`,
`beden_kayma` → `size_shift`; not `hidden.tsv`, for the reason the Store clustering case gives).
A store id the glossary does not know is an error (`MissingEnglish`), never passed through.

**True size share** (`true_share`). In the demand model the static base of a physical store's
five-size SKU is multiplied by `talep._beden_tablosu()[shift + 1, size_order − 1]` (mean 1);
the other multipliers are the same across an option's sizes. The store's true size share is
that row divided by five (the row sums to 5). Size substitution (5% of unmet demand to a
neighbouring size) moves sales slightly away from this share; the referee gives the share of
demand.

The referee does not enter decisions; `curve_metrics` and the report measure the curves'
correctness with it.
"""

import numpy as np
import pandas as pd
from perakende_veri.v4 import talep as _v4_demand
from retail_lab_data import glossary
from store_clustering import referee as clustering_referee

from size_and_pack import ordering

_G = glossary.load()


def _library(kind: str) -> dict[str, str]:
    return {r["name_tr"]: r["name_en"] for r in _G.rows("library.tsv") if r["kind"] == kind}


# The generator's hidden store table and its columns (Turkish, as the generator speaks), and
# their English names (glossary/library.tsv kind `sp_hidden`; until the rows are there, the
# names of the contract).
_TABLE_TR, _ID_TR, _SHIFT_TR = "gizli_magaza", "magaza_id", "beden_kayma"
_NAMES = {_TABLE_TR: "hidden_store", _SHIFT_TR: "size_shift"} | _library("sp_hidden")
HIDDEN_TABLE = _NAMES[_TABLE_TR]
SHIFT = _NAMES[_SHIFT_TR]
_HIDDEN_COLUMNS = ("store_id", SHIFT)
COLUMNS = ["s1", "s2", "s3", "s4", "s5"]


def world():
    """The published v4 world (FULL, the default seed; an in-process cache). The generator's own
    object (Turkish): read it only through `shift` / `true_share`."""
    return clustering_referee.world()


def _native(w):
    """The generator's world behind `w` (an English case world keeps it as `native`)."""
    return getattr(w, "native", w)


def _hidden_table(w) -> pd.DataFrame:
    """The world's hidden store table in English: `store_id`, `size_shift`, in the generator's row
    order."""
    t = getattr(_native(w), _TABLE_TR)
    missing = [c for c in (_ID_TR, _SHIFT_TR) if c not in t.columns]
    if missing:
        raise KeyError(f"hidden table columns missing: {missing}")
    return pd.DataFrame({"store_id": [_G.id("store_id", str(m)) for m in t[_ID_TR]],
                         SHIFT: t[_SHIFT_TR].to_numpy()}, index=t.index)


def shift(world_or_table=None, *, clip: bool = True) -> pd.Series:
    """Store → hidden size shift (int; indexed by `store_id`, sorted by id in canonical order,
    named `size_shift`); with `clip` the effective value in demand (clipped to [−1, +1]; module
    note).

    world_or_table   None: the published world; a world carrying the hidden store table (the
                     generator's, or a case's English world keeping it as `native`); or an
                     English table with `store_id` and `size_shift` columns (the tests' fixture)."""
    if world_or_table is None:
        world_or_table = world()
    t = world_or_table if isinstance(world_or_table, pd.DataFrame) else _hidden_table(world_or_table)
    missing = [c for c in _HIDDEN_COLUMNS if c not in t.columns]
    if missing:
        raise KeyError(f"hidden table columns missing: {missing}")
    ids = t["store_id"].astype(str)
    if ids.duplicated().any():
        raise ValueError("a duplicated store id in the hidden table")
    v = t[SHIFT].to_numpy(dtype="int64")
    s = pd.Series(np.clip(v, -1, 1) if clip else v, index=pd.Index(ids.to_numpy(), name="store_id"),
                  name=SHIFT)
    # the Turkish `sort_index()` (store ids as text): the canonical store order
    return ordering.sort_index(s, {"store_id": "store_id"})


def true_share(world_or_table=None) -> pd.DataFrame:
    """Store × size (s1..s5) true demand share (module note); in `shift` order, rows sum to one."""
    k = shift(world_or_table)
    table = _v4_demand._beden_tablosu()
    P = table[k.to_numpy() + 1] / table.shape[1]
    return pd.DataFrame(P, index=k.index, columns=COLUMNS)
