"""The referee (`referee.py`): the true trend, the decomposition and the oracle curve.

The toy world is built with the engine's own `Lambda` class and its own life/drift/surprise functions
(`perakende_veri.v4.talep`); the components' equality to the engine's `lam.gun(d)` is tested both on the
toy and on the real data. The reference computation (`_reference`) is independent of the referee, written
as a plain loop. The `data`+`slow` test runs AW24 in the real v4 world (path 0).

Ported from the Turkish `tests/test_hakem.py`: the same worlds and numbers. The toy world has the English
`World`'s fields (`options`, `stores`, `products`, `calendar`, `cell_*`) with English labels (Kazak →
Jumper, Mont → Coat; Üst Giyim → Tops, Dış Giyim → Outerwear; AVM → Mall, Cadde → High Street) and the
generator's own objects behind `native` (`lam`, `gizli_talep`, `optionlar`) in the generator's API names and
labels, as the engine's `World.native` carries them.
"""

import types
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest
from markdown_calendar import constants as markdown_constants
from markdown_calendar import game, learning
from perakende_veri.v4 import sabitler as v4_constants
from perakende_veri.v4 import talep

from life_cycle_curve import environment, referee

N_DAYS = 112
SEASON = "AW24"
STORES = [("A1", "Mall"), ("C1", "High Street"), ("O1", "Outlet"), ("ONL", "Online")]
# (season, wave, subcategory, category, launch, exit): 0–3 the test season, 4 another season
OPTIONS = [("AW24", 1, "Jumper", "Tops", 7, 70), ("AW24", 2, "Jumper", "Tops", 21, 84),
           ("AW24", 1, "Coat", "Outerwear", 7, 70), ("AW24", 2, "Coat", "Outerwear", 21, 84),
           ("AW23", 1, "Jumper", "Tops", 0, 50)]
# the generator's own (Turkish) subcategory labels behind `native`, and its τ jitter keyed by them
NATIVE_SUBCATEGORY = {"Jumper": "Kazak", "Coat": "Mont"}
TAU_JITTER = {"Kazak": 0.9, "Mont": 1.15}
BF_DAYS, HOLIDAY_DAY = (40, 41, 42), 60      # the toy calendar's special days
CLOSED = {"A1": range(0, 10), "C1": range(30, 40)}   # before opening and a refit


def _character(day: int, online: bool) -> float:
    """Weekday × special-day multiplier (the engine's `magaza_gun_carpani` rule, written plainly)."""
    hg = v4_constants.HAFTA_GUNU_CARPANI
    wd = (pd.Timestamp(markdown_constants.DAY_ZERO) + pd.Timedelta(days=day)).weekday()
    bf = day in BF_DAYS
    if online:
        return float(np.mean(hg)) * (v4_constants.BLACK_FRIDAY_CARPANI if bf else 1.0)
    special = v4_constants.BLACK_FRIDAY_CARPANI if bf else (v4_constants.TATIL_CARPANI if day == HOLIDAY_DAY else 1.0)
    return float(hg[wd]) * special


def _character_independent(calendar: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The character multiplier on the real calendar, rewritten independently of the referee (physical,
    ONL); its correctness is tested against the engine's `magaza_gun` multiplier (`test_aw24_life_ratio`)."""
    hg = np.asarray(v4_constants.HAFTA_GUNU_CARPANI, dtype=float)
    day = hg[pd.DatetimeIndex(calendar["date"]).weekday]
    bf, holiday = calendar["is_black_friday"].to_numpy(bool), calendar["is_holiday"].to_numpy(bool)
    physical = np.array([g * (v4_constants.BLACK_FRIDAY_CARPANI if b else v4_constants.TATIL_CARPANI if t else 1.0)
                         for g, b, t in zip(day, bf, holiday)])
    onl = np.array([hg.mean() * (v4_constants.BLACK_FRIDAY_CARPANI if b else 1.0) for b in bf])
    return physical, onl


def toy_world(life_only: bool = False, wave2_level: float = 1.0, closed: bool = True,
              seed: int = 7) -> types.SimpleNamespace:
    """Four test options (two waves × Jumper/Coat), one option of another season; four stores (one
    outlet, one ONL); two SKUs per option. `life_only`: every time change outside the life cycle fixed at 1
    (no drift, surprise, seasonality, growth or cannibalisation; only the character stays, and it leaves
    the trend)."""
    rng = np.random.default_rng(seed)
    opt = pd.DataFrame(OPTIONS, columns=["season_code", "wave", "subcategory", "category",
                                         "launch_day", "exit_day"])
    opt.insert(0, "option_id", [f"OPT{i}" for i in range(len(opt))])
    opt["line"] = "Collection"
    opt["markdown_day"] = opt["exit_day"] - 28
    opt["seasonal"] = True
    # the generator's frame (its column names and labels), as `World.native.optionlar` carries it
    native_options = pd.DataFrame({
        "option_id": opt["option_id"], "sezon_kodu": opt["season_code"], "dalga": opt["wave"],
        "alt_kategori": opt["subcategory"].map(NATIVE_SUBCATEGORY), "lansman_gun": opt["launch_day"],
        "cikis_gun": opt["exit_day"], "line": opt["line"]})
    O = len(opt)
    store = pd.DataFrame(STORES, columns=["store_id", "type"])
    M = len(store)
    products = pd.DataFrame({"product_id": [f"U{o}{k}" for o in range(O) for k in range(2)],
                             "option_id": [f"OPT{o}" for o in range(O) for _ in range(2)]})
    sku_opt = np.repeat(np.arange(O), 2)
    S = len(products)
    cm = np.repeat(np.arange(M), S)
    cs = np.tile(np.arange(S), M)
    co = sku_opt[cs]
    C = len(cm)

    static = rng.uniform(0.5, 3.0, C) * np.where(opt["wave"].to_numpy()[co] == 2, wave2_level, 1.0)
    if life_only:
        drift, surprise = np.ones((N_DAYS, O)), np.ones(O)
        seasonal = np.ones((N_DAYS, 5, 3))
        growth = np.ones((N_DAYS, M))
    else:
        drift, surprise = talep.suruklenme(rng, O, N_DAYS), talep.surpriz(rng, native_options)
        d = np.arange(N_DAYS, dtype=float)
        seasonal = (1.0 + 0.45 * np.sin(0.09 * d[:, None, None] + 0.7 * np.arange(5)[None, :, None]
                                        + 1.1 * np.arange(3)[None, None, :]))
        growth = (1.0 + 0.002 * d[:, None]) * np.array([1.0, 0.9, 1.1, 1.2])[None, :]
    life = talep.yasam_egrisi(native_options, TAU_JITTER, n_gun=N_DAYS)
    g_option = life * drift * surprise[None, :]

    store_day = np.empty((N_DAYS, M))
    for m, (sid, kind) in enumerate(STORES):
        for d in range(N_DAYS):
            store_day[d, m] = _character(d, kind == "Online") * growth[d, m]
        if closed:
            for d in CLOSED.get(sid, ()):
                store_day[d, m] = 0.0
    cannibalisation_base = np.ones(C) if life_only else 0.5 + 0.5 * (np.arange(C) % 7) / 7

    lam = talep.Lambda(
        statik=static, statik_sezon=np.vstack([static, static, static]), hucre_option=co, hucre_magaza=cm,
        magaza_iklim=np.array([0, 1, 2, 4]), option_mevsim=np.array([0, 1, 0, 1, 2]), g_option=g_option,
        mevsim_tablosu=seasonal, magaza_gun=store_day, sezon_gun=(np.arange(N_DAYS) // 40) % 3,
        kanib=lambda d: cannibalisation_base * (1.0 if life_only else 0.8 + 0.2 * np.cos(0.3 * d)))
    calendar = pd.DataFrame({"date": pd.date_range(markdown_constants.DAY_ZERO, periods=N_DAYS),
                             "is_black_friday": np.isin(np.arange(N_DAYS), BF_DAYS),
                             "is_holiday": np.arange(N_DAYS) == HOLIDAY_DAY})
    hidden_demand = {"tau_oynama": TAU_JITTER, "suruklenme": drift, "surpriz": surprise}
    return types.SimpleNamespace(
        options=opt, products=products, stores=store, calendar=calendar,
        cell_option=co, cell_store=cm, cell_sku=cs, cell_outlet_transfer=(cm == 2),
        native=types.SimpleNamespace(lam=lam, gizli_talep=hidden_demand, optionlar=native_options),
        life=life, drift=drift, surprise=surprise)


def _reference(w, season=SEASON) -> tuple[pd.DataFrame, dict]:
    """A plain loop independent of the referee: cell, day, multiplier; the telescope components and the
    counters."""
    opt, lam = w.options, w.native.lam
    rows, closed, before = {}, 0, 0
    chosen = [c for c in range(len(w.cell_option))
              if opt["season_code"][w.cell_option[c]] == season and not w.cell_outlet_transfer[c]]
    d0 = min(int(opt["launch_day"][w.cell_option[c]]) for c in chosen)
    d1 = max(int(opt["exit_day"][w.cell_option[c]]) for c in chosen)
    for d in range(d0, d1):
        engine_day = lam.gun(d)
        for c in chosen:
            o, m = w.cell_option[c], w.cell_store[c]
            launch, exit_ = int(opt["launch_day"][o]), int(opt["exit_day"][o])
            if d < launch:
                before += 1
                continue
            if d >= exit_:
                continue
            if lam.magaza_gun[d][m] == 0:
                closed += 1
                continue
            ch = _character(d, STORES[m][1] == "Online")
            p = [lam.statik_sezon[lam.sezon_gun[d]][c]]
            for f in (w.life[d][o], w.drift[d][o] * w.surprise[o],
                      lam.mevsim_tablosu[d][lam.magaza_iklim[m]][lam.option_mevsim[o]],
                      lam.magaza_gun[d][m] / ch, lam.kanib(d)[c], ch):
                p.append(p[-1] * f)
            hf = (d - launch) // 7
            record = rows.setdefault((c, hf), {"days": 0, "engine": 0.0, "s": np.zeros(7)})
            record["days"] += 1
            record["engine"] += engine_day[c]
            record["s"] += np.array(p)
    out = []
    for (c, hf), r in sorted(rows.items()):
        s = r["s"]
        out.append({"cell": c, "week": hf, "days": r["days"], "lam0": r["engine"], "lam0_trend": s[5],
                    "static": s[0] / r["days"],
                    **{b: s[j] / s[j - 1] for j, b in enumerate(referee.COMPONENTS) if j}})
    return pd.DataFrame(out), {"closed": closed, "before": before}


@pytest.fixture(scope="module")
def world():
    return toy_world()


@pytest.fixture(scope="module")
def toy_trend(world):
    return referee.compute(world, SEASON)


def _setup(tmp_path, **kw) -> game.Setup:
    return game.Setup(scale="small", cache=kw.get("cache", tmp_path / "k"), output=tmp_path,
                      learning=kw.get("learning", tmp_path / "o"), progress=False)


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------


def test_trend_components_multiplicative(world, toy_trend):
    """The product of the components gives `lam0` (the sum of the engine's `lam.gun(d)`); there is no
    residual term. `lam0` is also summed again by a plain loop: the decomposition is tested against the
    engine, not against itself."""
    t = toy_trend.table
    product = t["days"] * np.prod([t[b] for b in referee.COMPONENTS], axis=0)
    np.testing.assert_allclose(product, t["lam0"], rtol=1e-12)
    trend = t["days"] * np.prod([t[b] for b in referee.TREND_COMPONENTS], axis=0)
    np.testing.assert_allclose(trend, t["lam0_trend"], rtol=1e-12)
    np.testing.assert_allclose(t["lam0_trend"] * t["calendar_day"], t["lam0"], rtol=1e-12)
    ref, _ = _reference(world)
    one = t.sort_values(["cell", "week"]).reset_index(drop=True)
    assert len(one) == len(ref) > 100
    assert (one["cell"].to_numpy() == ref["cell"].to_numpy()).all()
    assert (one["week"].to_numpy() == ref["week"].to_numpy()).all()
    for column in ("days", "lam0", "lam0_trend", *referee.COMPONENTS):
        np.testing.assert_allclose(one[column], ref[column], rtol=1e-10, err_msg=column)
    assert t[list(referee.COMPONENTS)].notna().all().all() and (t["lam0"] > 0).all()


def test_decomposition_stops_if_it_does_not_match_the_engine(world):
    """If a component departs from the engine's multiplier (here the life cycle) no wrong table is written
    silently."""
    broken = types.SimpleNamespace(**vars(world))
    broken.native = types.SimpleNamespace(**vars(world.native))
    broken.native.gizli_talep = {**world.native.gizli_talep, "tau_oynama": {"Kazak": 1.4, "Mont": 0.6}}
    with pytest.raises(RuntimeError, match="does not match the engine's λ"):
        referee.compute(broken, SEASON)


def test_character_taken_out_of_the_trend(world, toy_trend):
    """`calendar_day` is only weekday × special day: on the toy it raises the Black Friday week,
    `store_day` (growth) does not carry it."""
    t = toy_trend.table
    mean = t[(t["wave"] == 1) & (t["week"].isin([3, 4]))].groupby("week")["calendar_day"].mean()
    assert mean[4] > mean[3] * 1.2          # the BF days (40–42) in wave 1's 4th week (33–39 → 40–46)
    assert t["store_day"].between(0.5, 1.5).all()


def test_cell_set(world, toy_trend):
    """The cell set: only the test season's options, outside the outlet transfer (3 stores × 8 SKUs)."""
    t = toy_trend.table
    assert t["cell"].nunique() == 24 == toy_trend.info["cells"]
    assert set(t["option_id"].astype(str)) == {"OPT0", "OPT1", "OPT2", "OPT3"}
    assert set(t["store_id"].astype(str)) == {"A1", "C1", "ONL"}
    assert t.groupby("cell")["week"].min().eq(0).all()


def test_undefined_cell_dropped_and_counted(world, toy_trend):
    """Spec §6: a closed store day and a pre-launch cell-day drop out of the measurement; their counts are
    in `info`."""
    b = toy_trend.info
    # By hand: wave 2's cells (3 stores × 4 SKUs) 14 days before launch (7..20); A1 before opening 3 days
    # (7, 8, 9) × wave 1's 4 SKUs; C1 refit 10 days (30..39) × 8 SKUs
    assert b["pre_launch_cell_days"] == 12 * 14
    assert b["closed_cell_days"] == 4 * 3 + 8 * 10
    assert b["dropped_cell_days"] == b["closed_cell_days"] + b["pre_launch_cell_days"]
    _, counter = _reference(world)
    assert (b["closed_cell_days"], b["pre_launch_cell_days"]) == (counter["closed"], counter["before"])
    # a dropped day is not in the table: measured = active window − closed
    window = sum(int((world.options["exit_day"] - world.options["launch_day"])[world.cell_option[c]])
                 for c in range(len(world.cell_option))
                 if world.options["season_code"][world.cell_option[c]] == SEASON and not world.cell_outlet_transfer[c])
    assert toy_trend.table["days"].sum() == b["measured_cell_days"] == window - b["closed_cell_days"]
    # with no closure the closed counter is 0 and the table holds those days
    open_ = referee.compute(toy_world(closed=False), SEASON)
    assert open_.info["closed_cell_days"] == 0
    assert open_.info["measured_cell_days"] == b["measured_cell_days"] + b["closed_cell_days"]


def test_trend_immutable_and_info_dict(toy_trend):
    with pytest.raises(FrozenInstanceError):
        toy_trend.table = None
    assert list(toy_trend.table.columns) == referee.COLUMNS


# ---------------------------------------------------------------------------
# The oracle curve
# ---------------------------------------------------------------------------


def test_true_curve_schema(toy_trend):
    y = referee.true_curve(toy_trend, "AW")
    assert list(y.columns) == ["season_type", "level", "group", "wave", "week", "multiplier", "source"]
    assert y["wave"].dtype == np.int64 and y["week"].dtype == np.int64 and y["multiplier"].dtype == np.float64
    assert set(y["season_type"]) == {"AW"} and set(y["level"]) == set(learning.LIFE_LEVELS)
    assert (y["source"] == y["level"]).all()
    assert set(y.loc[y["level"] == "subcategory", "group"]) == {"Jumper", "Coat"}
    assert set(y.loc[y["level"] == "line", "group"]) == {"Collection"}
    first = y[y["week"] == 0]
    assert (first["multiplier"] == 1.0).all() and len(first) == y.groupby(["level", "group", "wave"]).ngroups
    assert (y["multiplier"] > 0).all() and not y.duplicated(["level", "group", "wave", "week"]).any()
    # the consumer can read this table as `Learnt.life_cycle`
    lt = types.SimpleNamespace(life_cycle=y)
    curve = learning.Learnt.life_cycle_curve(lt, "Jumper", "Tops", 2)
    assert curve[0] == 1.0 and len(curve) == 9
    line = y[(y["level"] == "line") & (y["wave"] == 2)].sort_values("week")["multiplier"].to_numpy()
    np.testing.assert_array_equal(learning.Learnt.life_cycle_curve(lt, "Missing", "Missing", 2), line)  # the line fallback


def test_true_curve_life_only_gives_back_the_life_cycle():
    """A closed-form test: with no time change outside the life cycle (beyond the character) the curve is
    the weekly mean of `(h+1)^a·exp(−h/τ)` over week 0. The cell scale (`static`) and Black Friday/holiday
    do not affect the curve; with `lam0`, character included, they do."""
    e = referee.compute(toy_world(life_only=True, closed=False), SEASON)
    y = referee.true_curve(e, "AW")
    for sub, native in NATIVE_SUBCATEGORY.items():
        tau = v4_constants.YASAM_TAU_HAFTA * TAU_JITTER[native]
        a = v4_constants.YASAM_A
        weekly = np.array([np.mean([(h + k / 7 + 1) ** a * np.exp(-(h + k / 7) / tau) for k in range(7)])
                           for h in range(9)])
        for wave in (1, 2):
            s = y[(y["level"] == "subcategory") & (y["group"] == sub) & (y["wave"] == wave)].sort_values("week")
            np.testing.assert_allclose(s["multiplier"].to_numpy(), weekly / weekly[0], rtol=1e-9)
    with_character = referee.true_curve(e, "AW", column="lam0")
    k = with_character[(with_character["level"] == "line") & (with_character["wave"] == 1)].sort_values("week")["multiplier"]
    d = y[(y["level"] == "line") & (y["wave"] == 1)].sort_values("week")["multiplier"]
    assert np.max(np.abs(k.to_numpy() / d.to_numpy() - 1)) > 0.1      # the BF week spoils the character curve


def test_waves_pooled():
    """F3: the two waves of a subcategory join in one curve; the link is the λ0-weighted sum of the waves.
    The waves differ in seasonality and level (wave 2 three times), so the weight changes the result."""
    e = referee.compute(toy_world(wave2_level=3.0), SEASON)
    y = referee.true_curve(e, "AW")
    jumper = y[(y["level"] == "subcategory") & (y["group"] == "Jumper")]
    c1, c2 = (jumper[jumper["wave"] == d].sort_values("week")["multiplier"].to_numpy() for d in (1, 2))
    np.testing.assert_array_equal(c1, c2)                      # no wave dimension on the accuracy side

    # each wave's own curve (with the table cut to one wave) differs from the other and from the pool
    single = {d: referee.true_curve(referee.Trend(e.table[e.table["wave"] == d], e.info), "AW") for d in (1, 2)}
    single = {d: t[(t["level"] == "subcategory") & (t["group"] == "Jumper")].sort_values("week")["multiplier"].to_numpy()
              for d, t in single.items()}
    assert not np.allclose(single[1], single[2], rtol=1e-3)
    assert not np.allclose(c1, single[1], rtol=1e-3) and not np.allclose(c1, single[2], rtol=1e-3)

    # the pooled link = the denominator (λ0) weighted mean of the wave links
    t = e.table[e.table["subcategory"].astype(str) == "Jumper"]
    rate = (t["lam0_trend"] / t["days"]).rename("r")
    mid = pd.concat([t[["cell", "week", "wave", "days"]], rate], axis=1)
    after = mid.assign(week=mid["week"] - 1).rename(columns={"r": "r1", "days": "days1"})
    link = mid.merge(after[["cell", "week", "r1", "days1"]], on=["cell", "week"])
    link["m"] = np.minimum(link["days"], link["days1"])
    den = {(d, h): (g["m"] * g["r"]).sum() for (d, h), g in link.groupby(["wave", "week"])}
    for h in range(len(c1) - 1):
        links = {d: single[d][h + 1] / single[d][h] for d in (1, 2) if h + 1 < len(single[d])}
        weight = {d: den[(d, h)] for d in links}
        expected = sum(weight[d] * links[d] for d in links) / sum(weight.values())
        assert c1[h + 1] / c1[h] == pytest.approx(expected, rel=1e-9)
        if h in (3, 4):                                       # the unweighted mean would differ
            assert abs(np.mean(list(links.values())) / expected - 1) > 1e-4


def test_e3_oracle_comes_from_the_trend(monkeypatch, tmp_path):
    """`e3_oracle` = `true_curve(trend(...))`; `trend` does not walk the world again on the second call, it
    reads from the cache (the path's world is opened only once); a broken cache is computed again."""
    world = toy_world()
    counter = {"path": 0, "compute": 0}

    class FakePath:
        def __init__(self, path, setup_):
            counter["path"] += 1
            self.w = world

    real_compute = referee.compute

    def counting(w, season):
        counter["compute"] += 1
        return real_compute(w, season)

    monkeypatch.setattr(referee.game, "GamePath", FakePath)
    monkeypatch.setattr(referee, "compute", counting)
    s = _setup(tmp_path)
    e1 = referee.trend(0, SEASON, s)
    e2 = referee.trend(3, SEASON, s)                    # the path is not in the key: the same cache
    assert counter == {"path": 1, "compute": 1}
    pd.testing.assert_frame_equal(e1.table, e2.table)
    assert e1.info == e2.info
    assert len(list((tmp_path / "referee").glob("trend_AW24_*.parquet"))) == 1
    name = next((tmp_path / "referee").glob("trend_AW24_*.parquet")).stem   # temporary name `.trend_*.<pid>.*`
    assert sorted(p.name for p in (tmp_path / "referee").iterdir()) == [f"{name}.json", f"{name}.parquet"]
    pd.testing.assert_frame_equal(referee.e3_oracle(0, SEASON, s), referee.true_curve(e1, "AW"))

    (next((tmp_path / "referee").glob("trend_AW24_*.parquet"))).write_bytes(b"broken")
    referee.trend(0, SEASON, s)
    assert counter["compute"] == 2                      # the broken file was rebuilt silently


def test_invalid_input_rejected(tmp_path):
    s = _setup(tmp_path, cache=tmp_path, learning=tmp_path)
    with pytest.raises(ValueError, match="path"):
        referee.trend(7, SEASON, s)
    with pytest.raises(ValueError, match="season"):
        referee.trend(0, "AW23", s)


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------

# Measured in the discovery (path 0, AW24; the world is seeded so it repeats). The diagnosis note
# (`tahmin-tani.md` §4) had found 0.616 / 0.271: with this case's cell set (ONL included, Markdown calendar's
# `oracle_cells`) and whole-week windows the gap is ≤ 0.03; at day level 0.012 / 0.009 (the rest of the gap
# from the note's cell set).
NOTE_RATIO = (0.616, 0.271)
DAY_RATIO = (0.6039, 0.2617)          # the note's windows, day level, the engine's λ
TABLE_RATIO = (0.5950, 0.2406)        # the same windows rounded to whole weeks, from the referee's table
TREND_RATIO = (0.6114, 0.2476)        # the table, the character (weekday × special day) taken out
TOLERANCE = 0.003                     # the measurement is deterministic; catches only definition changes


@pytest.mark.data
@pytest.mark.slow
def test_aw24_life_ratio():
    """Path 0, AW24: the phase ÷ window daily λ0 ratio in the real world is close to the diagnosis note's.

    The windows are the note's (decision 9 December 2024, window = the previous 28 days, phase 1 =
    [decision+3, markdown), phase 2 = [markdown, exit)); in the table they are rounded to whole weeks. The
    day-level measurement is independent of the referee (the engine's `lam.gun(d)` directly); the table
    measurement is the referee's output. Their gap is only the window rounding."""
    from markdown_calendar import referee as markdown_referee
    from markdown_calendar import source

    o = environment.setup()
    e = referee.trend(0, "AW24", o)
    w = game.GamePath(0, o).w
    lam = w.native.lam
    decision = (pd.Timestamp("2024-12-09") - pd.Timestamp(markdown_constants.DAY_ZERO)).days

    # the table
    opt = w.options.set_index("option_id")
    t = e.table
    oo = t["option_id"].astype(str)
    launch = opt["launch_day"].reindex(oo).to_numpy()
    md = opt["markdown_day"].reindex(oo).to_numpy()
    h, a = t["week"].to_numpy(), (decision - launch) // 7
    window = (h >= a - 4) & (h < a)
    phase1 = (h >= a + 1) & (h < (md - launch) // 7)
    phase2 = h >= -((launch - md) // 7)

    def ratio(column):
        rate = lambda m: t.loc[m, column].sum() / t.loc[m, "days"].sum()       # noqa: E731
        return rate(phase1) / rate(window), rate(phase2) / rate(window)

    # day level (independent of the referee)
    idx = source.season_options(w.options, "AW24")
    hu = markdown_referee.oracle_cells(w, idx)
    co, cm = np.asarray(w.cell_option)[hu], np.asarray(w.cell_store)[hu]
    md_c, exit_c = (w.options[c].to_numpy()[co] for c in ("markdown_day", "exit_day"))
    total = {k: [0.0, 0] for k in ("p", "e1", "e2")}
    trend_total = {k: [0.0, 0] for k in total}
    # the table's week-aligned windows at day level (the same cell-days, the engine's λ): the gap with the
    # table must be floating point only; `total`/`trend_total` are the note's day windows (the rounding gap
    # is apart)
    aligned, aligned_trend = ({k: [0.0, 0] for k in total} for _ in range(2))
    launch_c = w.options["launch_day"].to_numpy()[co]
    decision_week = (decision - launch_c) // 7
    char_physical, char_onl = _character_independent(w.calendar)
    onl_cell = w.stores["type"].astype(str).to_numpy()[cm] == "Online"
    for d in range(decision - 35, int(exit_c.max())):
        lam_d, open_ = lam.gun(d)[hu], np.asarray(lam.magaza_gun[d])[cm] > 0
        trend_d = lam_d / np.where(onl_cell, char_onl[d], char_physical[d])
        win = np.full(len(hu), decision - 28 <= d < decision)
        for k, m in (("p", win), ("e1", (d >= decision + 3) & (d < md_c)), ("e2", (d >= md_c) & (d < exit_c))):
            m = m & open_
            total[k][0] += lam_d[m].sum()
            total[k][1] += int(m.sum())
            trend_total[k][0] += trend_d[m].sum()
            trend_total[k][1] += int(m.sum())
        hf = (d - launch_c) // 7
        for k, m in (("p", (hf >= decision_week - 4) & (hf < decision_week)),
                     ("e1", (hf >= decision_week + 1) & (hf < (md_c - launch_c) // 7)),
                     ("e2", (hf >= -((launch_c - md_c) // 7)) & (d < exit_c))):
            m = m & open_ & (d >= launch_c)
            aligned[k][0] += lam_d[m].sum()
            aligned_trend[k][0] += trend_d[m].sum()
            aligned[k][1] += int(m.sum())
            aligned_trend[k][1] += int(m.sum())
    rate = {k: s / n for k, (s, n) in total.items()}
    day = (rate["e1"] / rate["p"], rate["e2"] / rate["p"])
    rate_e = {k: s_ / n for k, (s_, n) in trend_total.items()}
    day_trend = (rate_e["e1"] / rate_e["p"], rate_e["e2"] / rate_e["p"])    # the engine's λ ÷ independent character

    def aligned_ratio(t):
        h = {k: s_ / n for k, (s_, n) in t.items()}
        return h["e1"] / h["p"], h["e2"] / h["p"]
    aligned_day, aligned_target = aligned_ratio(aligned), aligned_ratio(aligned_trend)

    assert day == pytest.approx(DAY_RATIO, abs=TOLERANCE)
    assert ratio("lam0") == pytest.approx(TABLE_RATIO, abs=TOLERANCE)
    assert ratio("lam0_trend") == pytest.approx(TREND_RATIO, abs=TOLERANCE)
    # The target's independent counterpart: **in the same windows** (the table's week-aligned windows) table
    # and engine are exact; the ratio with the character is a separate number. The gap with the note's day
    # windows (0.012 / 0.019) is the window rounding, not the character: that comparison's band cannot go
    # below 0.03 and cannot separate the character (the character gap 0.0075 / 0.014), so the separating
    # test is in the aligned windows above.
    assert ratio("lam0_trend") == pytest.approx(aligned_target, abs=1e-6)
    assert ratio("lam0") == pytest.approx(aligned_day, abs=1e-6)
    assert max(abs(a - b) for a, b in zip(aligned_target, aligned_day)) > 0.005    # the character removal is visible
    assert ratio("lam0_trend") == pytest.approx(day_trend, abs=0.03)    # LOOSE CHECK (the real guard is the 1e-6 above): the window rounding remains
    assert day_trend != pytest.approx(day, abs=1e-4)                    # taking out the character changes something
    assert day == pytest.approx(NOTE_RATIO, abs=0.02)                   # LOOSE CHECK: close to the note's measurement, not exact
    assert ratio("lam0") == pytest.approx(day, abs=0.03)                # LOOSE CHECK: the same thing up to rounding (does not separate the character)

    # the undefined cell-day counts (deterministic) and that the decomposition matches the engine (checked
    # inside compute)
    assert e.info["closed_cell_days"] > 0 and e.info["pre_launch_cell_days"] > 0
    assert e.info["dropped_cell_days"] == e.info["closed_cell_days"] + e.info["pre_launch_cell_days"]
    assert t["days"].sum() == e.info["measured_cell_days"]
    product = t["days"] * np.prod([t[b] for b in referee.COMPONENTS], axis=0)
    np.testing.assert_allclose(product, t["lam0"], rtol=1e-12)

    # the character removal matches the engine's real store-day multiplier (independently of the referee):
    # if the character is right `store_day ÷ character` does not jump on a special day. ONL and holiday
    # included: ONL has no holiday, a physical store does
    independent_physical, independent_onl = _character_independent(w.calendar)
    character_physical, character_onl = referee._day_character(w.calendar)
    np.testing.assert_allclose(character_physical, independent_physical, rtol=1e-14)
    np.testing.assert_allclose(character_onl, independent_onl, rtol=1e-14)
    kind = w.stores["type"].astype(str).to_numpy()
    sd = np.asarray(lam.magaza_gun)
    bf = w.calendar["is_black_friday"].to_numpy(dtype=bool)
    holiday = w.calendar["is_holiday"].to_numpy(dtype=bool)
    month = pd.DatetimeIndex(w.calendar["date"]).to_period("M").to_numpy()
    for name, stores, character in (("physical", np.flatnonzero(np.isin(kind, ["Mall", "High Street"])),
                                     independent_physical),
                                    ("ONL", np.flatnonzero(kind == "Online"), independent_onl)):
        rest = sd[:, stores] / character[:, None]
        for event, flag in (("BF", bf), ("holiday", holiday)):
            # a month boundary brings a growth/tourist step; an event shift spoils only its own days
            days = [d for d in np.flatnonzero(flag) if d > 0 and month[d] == month[d - 1]]
            assert days, (name, event)
            ratios = []
            for d in days:
                both_open = (rest[d] > 0) & (rest[d - 1] > 0)           # a closed store would be 0 ÷ 0
                ratios.append(np.median(rest[d][both_open] / rest[d - 1][both_open]))
            tol = 1e-9 if name == "physical" else 1e-4      # ONL: the refit/closing shift leaves a ~1e-6 residue
            assert np.median(ratios) == pytest.approx(1.0, abs=tol), (name, event, ratios)
            assert np.max(np.abs(np.array(ratios) - 1.0)) < 0.02, (name, event, ratios)   # the shift residue is bounded; a wrong character departs ≥ 20%
