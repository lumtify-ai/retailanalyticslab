"""The online world: the generator's click engine, day by day, with a given ranking. Only this module and `referee` know the hidden
interest.

The engine speaks Turkish. This module and `world_build` are the package's doors to the generator (`perakende_veri`): a ranking is
asked for and answered here under this case's names (`View`, `Cells`, `Day`), and no number changes on the way.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from perakende_veri.v4.crm import online as _o

from . import constants as c

#: The prepared inputs of the click engine: this case's name → the generator's field.
PREPARED = {"options": "O", "list_names": "listeler", "category_list": "kat_liste", "search_list": "arama_liste", "list_kind": "liste_turu",
            "sales": "satin", "receipts": "fis_sayisi", "in_stock": "stoklu", "markdown_rate": "md_oran", "window": "penceresi",
            "appeal": "z", "preference": "tercih", "discount_taste": "ind_a"}
#: The generator's codes for the two kinds of list a method ranks.
CATEGORY_KIND, SEARCH_KIND = 0, 3


@dataclass(frozen=True)
class View:
    """What a ranking method may see of a morning: the day, each option's online sales of the last seven days and its launch day."""

    day: int
    sales7: np.ndarray
    launch_day: np.ndarray


@dataclass
class Cells:
    """A day's lists, cell by cell (list × position × option), with the hidden interest of every option and the lists' traffic."""

    list: np.ndarray
    position: np.ndarray
    option: np.ndarray
    interest: np.ndarray
    list_share: np.ndarray
    views: int
    native: object = field(repr=False, default=None)


@dataclass
class Day:
    """What a day's lists brought, cell by cell. `injected` marks a product sold without being in a list."""

    list: np.ndarray
    position: np.ndarray
    option: np.ndarray
    impressions: np.ndarray
    clicks: np.ndarray
    purchases: np.ndarray
    injected: np.ndarray


class World:
    def __init__(self, p: dict):
        self._prepared = _o._Hazir(**{PREPARED[k]: v for k, v in p["prepared"].items()}, olay_satir={}, olay_fis={})
        self.option_id = p["option_id"]
        self.lists = tuple(p["lists"])                              # the published names, in the generator's order
        self.click_constant, self.seed, (self.first, self.last) = p["click_constant"], p["seed"], p["published_window"]
        self._weights, promotion = p["archetype_weights"], p["promotion"]
        self._world = SimpleNamespace(kampanya_takvimi=lambda d: promotion[d][None, :])
        self._population = SimpleNamespace(magaza=SimpleNamespace(onl=0))
        self._cache: dict = {}
        hz = self._prepared
        self.options, self.list_kind, self.category_list, self.search_list = hz.O, hz.liste_turu, hz.kat_liste, hz.arama_liste
        self.sales, self.in_stock = hz.satin, hz.stoklu
        self.launch, self.exit, self.online = hz.penceresi
        self.measured = np.isin(hz.liste_turu, (CATEGORY_KIND, SEARCH_KIND))     # the other two take their order from their definition

    def cells(self, d: int, rank=None) -> Cells:
        """The day's cells. `rank(view, lists)` takes Lumoda's ranking as {list index: options in order} and gives back one of the same
        form; with no `rank` the ranking is Lumoda's."""
        names = self._prepared.listeler

        def ranking(g):
            lumoda = _o.lumoda_siralama(g)
            if rank is None:
                return lumoda
            new = rank(View(g.gun, g.satis7, g.lansman_gun), {names.index(l): a for l, a in lumoda.items()})
            return {l: new[names.index(l)] for l in lumoda}

        hc = _o.gun_hucreleri(d, self._prepared, self._world, self._population, ranking, self._weights[self.first + ((d - self.first) // 7) * 7])
        return Cells(hc.h_l, hc.h_s, hc.h_o, hc.ilgi, hc.w_l, hc.V_top, hc)

    def lumoda(self, d: int) -> Cells:
        """Lumoda's ranking has no chance in it and is the same in every arm; it is worked out once."""
        if d not in self._cache:
            self._cache[d] = self.cells(d)
        return self._cache[d]

    def day(self, d: int, cells: Cells, seed: int) -> Day:
        g = _o.online_gun(d, self._prepared, cells.native, self.click_constant, seed, False)
        return Day(g.liste, g.sira, g.option, g.gosterim, g.tiklama, g.satin_alma, g.enjekte)

    def click_probability(self, position, interest) -> np.ndarray:
        """The hidden rule: the probability of a click per list view, from the position and the option's interest."""
        return _o.tiklama_olasiligi(position, interest, self.click_constant)


def hidden_curve(length: int) -> np.ndarray:
    """The generator's own share of each position, position 1 = 1."""
    return _o.bakilma(np.arange(1, length + 1)) / _o.bakilma(1)


@lru_cache(1)
def load_world() -> World:
    with open(c.OUTPUT / "world.pkl", "rb") as f:
        return World(pickle.load(f))


def verify(world: World, k, last: int) -> dict:
    """Does the engine, with Lumoda's ranking and the published seed, rebuild the category and search lists row by row? If not, it stops."""
    parts = []
    for d in range(world.first, last + 1):
        g = world.day(d, world.lumoda(d), world.seed)
        m = world.measured[g.list]
        parts.append(np.stack([np.full(m.sum(), d), g.list[m], g.position[m], g.option[m], g.impressions[m], g.clicks[m], g.purchases[m]]))
    a = np.concatenate(parts, axis=1).T
    l = {x: i for i, x in enumerate(world.lists)}
    op = {x: i for i, x in enumerate(world.option_id)}
    k = k[k.day <= last]
    b = np.stack([k.day, k.list_name.map(l), k.position, k.option_id.map(op), k.impressions, k.clicks, k.purchases], axis=1).astype(np.int64)
    a, b = a[np.lexsort(a.T[::-1])], b[np.lexsort(b.T[::-1])]
    if a.shape != b.shape or (a != b).any():
        raise RuntimeError(f"the engine does not rebuild the published record: {a.shape} / {b.shape}")
    return {"rows": int(len(a)), "difference": 0}


@dataclass
class Record:
    """The record that builds up in a method's own world: [day, option] clicks, impressions, effective impressions (impressions × the
    learnt share of the position)."""

    clicks: np.ndarray
    impressions: np.ndarray
    effective: np.ndarray
    sales: np.ndarray
    curve: np.ndarray

    @classmethod
    def empty(cls, D: int, O: int, sales: np.ndarray, curve: np.ndarray) -> "Record":
        return cls(np.zeros((D, O)), np.zeros((D, O)), np.zeros((D, O)), sales, curve)

    def add(self, d: int, g: Day, measured: np.ndarray) -> None:
        m = measured[g.list] & ~g.injected
        op, s = g.option[m], g.position[m] - 1
        np.add.at(self.clicks[d], op, g.clicks[m])
        np.add.at(self.impressions[d], op, g.impressions[m])
        np.add.at(self.effective[d], op, g.impressions[m] * self.curve[s])


@dataclass
class Result:
    """Day × list: expected clicks per view, the part of them with a size in stock; option × day position and clicks."""

    expected: np.ndarray
    sized: np.ndarray
    weight: np.ndarray               # Lumoda's share of views × the day's views
    option_clicks: np.ndarray        # expected clicks
    realised: np.ndarray             # the day's realised clicks (the measured lists)
    sales_by_position: np.ndarray    # [day, list, 4] units sold that day: in the first 5, 10, 24 positions of the category list, and in all
    positions: dict = field(default_factory=dict)
