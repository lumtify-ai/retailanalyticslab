"""The curve arms (`curve.py`): recovering a known curve in a toy world, censoring and substitution.

**The toy world.** The real engine's life cycle is `(h+1)^a · exp(−h/τ)`
(`perakende_veri/v4/talep.py: yasam_egrisi`; `a = YASAM_A = 1`, `τ = YASAM_TAU_HAFTA = 4`). The record table
is built here **backwards** from that curve: a cell's adjusted daily rate that week is
`base(product) × curve(week, wave)`, so we know the right answer and can measure whether the arms recover it
(the two waves have different τ: an arm that mixes the waves fails). `base` depends only on the
**product**, the exposure only on the **store**: the design is balanced, so within a week there is no
spurious relation between exposure and rate (with no substitution E2b's exposure coefficient comes out
exactly 0).

The thresholds are the real ones (`EXPOSURE_THRESHOLD = LIFE_THRESHOLD = 200` matched in-stock cell-days),
so the toy world is not small: the cell counts were chosen to pass the threshold (or on purpose not to);
the arithmetic is in the comments.

Ported from the Turkish `tests/test_egri.py`: the same worlds and numbers; the toy labels are the
glossary's English labels (Kazak → Jumper, Mont → Coat, Eşarp → Scarf; Üst Giyim → Tops, Aksesuar →
Accessories), the toy store ids `M00…` become `S00…`.
"""

import dataclasses
import logging
from datetime import date

import numpy as np
import pandas as pd
import pytest
from markdown_calendar import learning

from life_cycle_curve import constants, curve, exposure
from life_cycle_curve.datatypes import Records

A_SHAPE, TAU = 1.0, 4.0        # data v4 constants: YASAM_A, YASAM_TAU_HAFTA
TAU_WAVE1 = 2.5                # wave 1 has its own τ: if the arms mix the waves the test fails
WEEKS = 14                     # the number of weeks learnt in the toy world
STORES, PRODUCTS = 20, 8       # 160 cells per subcategory (80 per wave → 560 cell-days)
ZERO_EXPOSED = 8               # the siblings of the first this many stores never sell out (exposure 0)
RAMP = 8.0                     # the exposure ramp: w / RAMP, at most 1
FLOW = 1.2                     # the size of the substitution flow (daily units, at exposure 1)
OUT_OF_STOCK_WEEK = 6          # in the censoring test fast sellers sell out after this week
FLOW_SHAPES = ("linear", "root", "with_constant")      # the exposure dependence of the flow (`flow_extra`)
CONSTANT_SHARE = 0.5           # the exposure-independent share of the "with_constant" flow

# The columns of the record and raw tables (`learning.life_cycle_records` + `records.RAW_COLUMNS`).
RECORD_COLUMNS = ["cell", "store_id", "product_id", "week", "A", "N", "wave", "subcategory", "category"]

# subcategory -> category. "Scarf" is small on purpose (below the threshold) and alone in its category:
# the fallback chain goes subcategory -> category -> down to the line's last step.
SUB_CATEGORY = {"Jumper": "Tops", "Coat": "Tops", "Scarf": "Accessories"}
SMALL = "Scarf"
SMALL_STORES = 3               # 3 cells × 7 = 21 matched cell-days: far below the threshold (200)


def true_curve(weeks: int = WEEKS, wave: int = 0, a: float = A_SHAPE) -> np.ndarray:
    """The toy world's true curve, scaled to I(0) = 1 (a separate τ per wave)."""
    h = np.arange(weeks, dtype=float)
    e = (h + 1.0) ** a * np.exp(-h / (TAU if wave == 0 else TAU_WAVE1))
    return e / e[0]


def exposed(store: int, week: int, n_stores: int = STORES, zero: int = ZERO_EXPOSED,
            base: float = 0.0) -> float:
    """The toy exposure: `base` in the first `zero` stores, base + scale in the others, all × ramp.

    `base > 0` builds the real data's condition: **no** cell is clean, so even E2a's lowest bin carries
    flow. In that world the stratified link stays biased, the link extended to exposure 0 does not."""
    scale = 0.0 if store < zero else 0.4 + 0.6 * (store - zero) / max(n_stores - zero - 1, 1)
    return (base + scale) * min(1.0, week / RAMP)


def _cells(n_stores: int, n_products: int) -> pd.DataFrame:
    """Toy cells: `base` responsible only for the product, the `store` rank only for the exposure."""
    rows = []
    for sub, category in SUB_CATEGORY.items():
        nm, nu = (SMALL_STORES, 1) if sub == SMALL else (n_stores, n_products)
        for m in range(nm):
            for u in range(nu):
                rows.append({"store_id": f"S{m:02d}", "product_id": f"{sub}-{u}",
                             "subcategory": sub, "category": category, "wave": u % 2,
                             "base": 1.0 + 0.5 * (u % 4), "store": m})
    h = pd.DataFrame(rows)
    h.insert(0, "cell", np.arange(len(h), dtype=np.int64))
    return h


def flow_extra(flow: float, m: float, shape: str) -> float:
    """The exposure dependence of the substitution flow (`FLOW_SHAPES`).

    `linear`: `flow · m` — linear in the exposure and zero at 0, i.e. **the same** form E2b fits; in this
    world what E2b estimates is by definition the right link, so on its own it is no proof that "the
    method works". `root`: `flow · √m` — concave, still zero at 0: fitting a line and extending to zero
    does not see the bend, E2b over-corrects. `with_constant`: half the flow is independent of the
    exposure — that half cannot be seen by any exposure method (the limit), the other half can."""
    if shape == "linear":
        return flow * m
    if shape == "root":
        return flow * np.sqrt(m)
    if shape == "with_constant":
        return flow * (CONSTANT_SHARE + (1.0 - CONSTANT_SHARE) * m)
    raise ValueError(f"unknown flow shape: {shape!r}")


def _tables(weeks: int = WEEKS, n_stores: int = STORES, n_products: int = PRODUCTS,
            out_of_stock_above: float | None = None, flow: float = 0.0,
            flow_from_exposure: bool = True, exposure_base: float = 0.0,
            flow_shape: str = "linear"):
    """The toy (`records`, `raw`, exposure table) triple.

    `out_of_stock_above`: cells whose base is above this value empty the shelf after `OUT_OF_STOCK_WEEK`
    (a fast seller sells out early): their rows drop from `records`, in `raw` sales are 0 but the day count
    is 7. `flow`: the substitution flow; if `flow_from_exposure` is True it scales with the cell's **own**
    exposure (fully related), if False only with the week's mean exposure (the same in every cell, i.e.
    independent of the exposure). In both cases the weekly total flow is the same."""
    cell = _cells(n_stores, n_products)
    true = {wv: true_curve(weeks, wv) for wv in (0, 1)}
    mean_extra = float(np.mean([flow_extra(flow, exposed(m, RAMP, n_stores, base=exposure_base), flow_shape)
                                for m in range(n_stores)]))
    records, raw = [], []
    for row in cell.itertuples(index=False):
        for w in range(weeks):
            m = exposed(row.store, w, n_stores, base=exposure_base)
            extra = (flow_extra(flow, m, flow_shape) if flow_from_exposure
                     else mean_extra * min(1.0, w / RAMP))
            rate = row.base * true[row.wave][w] + extra
            in_stock = not (out_of_stock_above is not None and row.base > out_of_stock_above
                            and w > OUT_OF_STOCK_WEEK)
            common = {"cell": row.cell, "store_id": row.store_id, "product_id": row.product_id,
                      "week": w, "wave": row.wave, "subcategory": row.subcategory,
                      "category": row.category, "N": 7.0}
            if in_stock:
                records.append({**common, "A": 7 * rate, "exposure": m})
            raw.append({**common, "A": 7 * rate if in_stock else 0.0})
    k = pd.DataFrame(records)
    exp = k[RECORD_COLUMNS + ["exposure"]].copy()
    exp["siblings"], exp["continuity_siblings"] = 3, 1
    return k[RECORD_COLUMNS].copy(), pd.DataFrame(raw)[RECORD_COLUMNS], exp


def _learnt(life_cycle: pd.DataFrame) -> learning.Learnt:
    """The injection target: the fields other than `life_cycle` are toys (the curve arms do not look at
    them)."""
    return learning.Learnt(
        test_season="SS25", end=date(2025, 5, 5), seasons=("SS23", "SS24"),
        eps_promotion={"*": 1.0}, eps_markdown={"*": 1.0}, eps_plain=1.0, life_cycle=life_cycle,
        weekday={}, special_day={}, size_share=pd.DataFrame(), salvage=0.3,
        returns={"store": 0.1, "online": 0.2}, transaction_discount=0.01)


def toy(**kw) -> tuple[Records, pd.DataFrame]:
    """(`Records`, exposure table); `_tables`' keywords apply."""
    records, raw, exp = _tables(**kw)
    k = Records(path=0, season="SS25", end=date(2025, 5, 5), seasons=("SS23", "SS24"),
                learnt=_learnt(pd.DataFrame(columns=curve.COLUMNS)), records=records, raw=raw)
    return k, exp


def _multipliers(y: pd.DataFrame, sub: str = "Jumper", wave: int = 0) -> np.ndarray:
    s = y[(y["level"] == "subcategory") & (y["group"] == sub) & (y["wave"] == wave)]
    return s.sort_values("week")["multiplier"].to_numpy(float)


def _deviation(y: pd.DataFrame, sub: str = "Jumper", wave: int = 0) -> float:
    """The curve's largest relative deviation from the truth (max |estimate ÷ truth − 1|)."""
    c = _multipliers(y, sub, wave)
    return float(np.max(np.abs(c / true_curve(len(c), wave) - 1.0)))


def _last_ratio(y: pd.DataFrame, sub: str = "Jumper", wave: int = 0) -> float:
    """Estimate ÷ truth in the last week (the substitution bias accumulates there in the chain)."""
    c = _multipliers(y, sub, wave)
    return float(c[-1] / true_curve(len(c), wave)[-1])


# ---------------------------------------------------------------------------
# An uncensored world: the curve is recovered
# ---------------------------------------------------------------------------


def test_uncensored_world_e1_recovers_the_curve():
    k, _ = toy()
    y = curve.e1_current(k)
    assert len(_multipliers(y)) == WEEKS
    assert _deviation(y) < 0.02
    assert _deviation(y, "Coat", 1) < 0.02
    # E0 also gives the truth with no censoring and no substitution: the arms differ because of the world,
    # not their code
    assert _deviation(curve.e0_raw(k)) < 0.02


def test_uncensored_world_e2_also_recovers():
    """With no substitution the exposure information must not spoil the curve: E2a, E2b and the ablations
    give the truth too."""
    k, exp = toy()
    for y in (curve.e2a_stratified(k, exp), curve.e2b_regression(k, exp), curve.e2b_diff(k, exp),
              curve.e2b_level(k, exp)):
        assert len(_multipliers(y)) == WEEKS
        assert _deviation(y) < 0.02
        assert _deviation(y, "Coat", 1) < 0.02


def test_matched_link_mirror_reproduces_e1():
    """E2a's fallback is E1's links; the link arithmetic must mirror Markdown calendar's.

    A curve built with unrestricted matched links (every exposure bin) must be **exactly** the output of
    `life_cycle_curves`; if it drifts E2a silently falls back to another base."""
    k, _ = toy(out_of_stock_above=1.5)       # censored: the chain's match rule is tested too
    mirror = curve._build_curve(k.records, "SS", (("", curve._matched_links(k.records)),))
    pd.testing.assert_frame_equal(mirror, curve.e1_current(k))


# ---------------------------------------------------------------------------
# Censoring
# ---------------------------------------------------------------------------


def test_out_of_stock_days_break_e0_not_e1():
    """Fast sellers sell out after week 6: E0 collapses on raw sales, E1 holds the truth with its chain."""
    k, _ = toy(out_of_stock_above=1.5)
    assert _deviation(curve.e1_current(k)) < 0.02
    e0 = curve.e0_raw(k)
    assert _deviation(e0) > 0.30
    # the break is in the week the stock-out starts: before it right, after it shifts down
    c, d = _multipliers(e0), true_curve(WEEKS)
    assert abs(c[OUT_OF_STOCK_WEEK] / d[OUT_OF_STOCK_WEEK] - 1) < 0.02
    assert c[-1] / d[-1] < 0.7


def test_e2b_level_ablation_does_not_withstand_composition_shift():
    """The limit of E2b's **level** form (the ablation): no cell fixed effect, the composition shift passes.

    The first wording of spec §3.2 was "a week fixed effect + exposure on `log r`"; that definition has no
    cell dimension, so a fast seller selling out early and dropping from the table pulls the week effect
    down. In the same world the three forms using matched pairs (E1, E2a, E2b and the difference ablation)
    hold the truth; the article's "why the obvious regression is worse than the chain" number is exactly
    this difference."""
    k, exp = toy(out_of_stock_above=1.5)
    assert _deviation(curve.e1_current(k)) < 0.02
    assert _deviation(curve.e2a_stratified(k, exp)) < 0.02
    assert _deviation(curve.e2b_regression(k, exp)) < 0.02
    assert _deviation(curve.e2b_diff(k, exp)) < 0.02
    assert _last_ratio(curve.e2b_level(k, exp)) < 0.8


def test_binned_e2b_keeps_zero_sales_cells():
    """E2b's root design: **no log** is taken per cell, so a cell-week with zero sales enters the link too
    (a ratio of sums). The two log ablations must drop them — and since what drops are the slow cells whose
    sales fall to zero in late weeks, the selection is on **the outcome itself**.

    In the world the slow products (base 1.0) sell nothing after week 10; the shelf is full, sales zero.
    Measured: the ablations drop 332 rows, the binned form loses only 24 of 4,199 pairs — and not because
    of a cell filter but because E1's own rule (`num > 0`, `den > 0`) leaves the link undefined when
    **all** of a bin's pairs sold nothing that week. As long as that rule stays at bin level the selection
    is not at cell level, but it is not zero either: the count is in `excluded_pairs` and here it is
    tested to be smaller than a tenth of the ablations'."""
    k, exp = toy(flow=FLOW)
    zeroed = exp.copy()
    slow = zeroed["product_id"].str.endswith(("-0", "-4")) & (zeroed["week"] >= 10)
    zeroed.loc[slow, "A"] = 0.0
    k2 = dataclasses.replace(k, records=zeroed[RECORD_COLUMNS].copy())
    binned = curve.e2b_regression(k2, zeroed)
    assert "excluded_zero_sales" not in binned.attrs          # no log, no cell filter
    assert binned.attrs["own_links"] > 0
    for ablation in (curve.e2b_diff(k2, zeroed), curve.e2b_level(k2, zeroed)):
        dropped = ablation.attrs["excluded_zero_sales"]
        assert dropped >= int(slow.sum())
        assert binned.attrs["excluded_pairs"] < 0.1 * dropped
    # the zero sales really enter the link: the binned curve differs from the one in the world without zeros
    assert not np.allclose(_multipliers(binned), _multipliers(curve.e2b_regression(k, exp)))


def test_binned_e2b_dropped_pair_counts_are_live():
    """`excluded_pairs` and `broken_pairs` must not be dead counters: they are measured in worlds where they
    can be above zero.

    `excluded_pairs`: if **all** of a bin's pairs sold nothing that week (num or den 0) the bin cannot enter
    the link and those pairs drop. `broken_pairs`: when a row with unmeasurable exposure drops, the matched
    pairs that row was part of break — not the row count, the cost on the link side."""
    k, exp = toy(flow=FLOW)
    dead = exp.copy()
    dead.loc[dead["week"] >= 10, "A"] = 0.0           # no cell sells after week 10
    k2 = dataclasses.replace(k, records=dead[RECORD_COLUMNS].copy())
    y = curve.e2b_regression(k2, dead)
    assert y.attrs["excluded_pairs"] > 0
    assert y.attrs["broken_pairs"] == 0              # no unmeasurable row
    # unmeasurable exposure: the rows drop, the pairs built with them break
    nan = exp.copy()
    nan.loc[nan["store_id"] == "S00", "exposure"] = np.nan
    z = curve.e2b_regression(k, nan)
    assert z.attrs["excluded_unmeasurable"] == int((nan["store_id"] == "S00").sum())
    assert z.attrs["broken_pairs"] > 0
    assert z.attrs["broken_pairs"] < z.attrs["excluded_unmeasurable"]   # first/last weeks make no pair


def test_binned_e2b_narrow_spread_falls_back_to_e1():
    """The extension is undefined if the bins' exposure is almost the same: the slope grows without bound.

    In a world where the two bins' mean exposure is 0.5 and 0.5001 the spread is two thousandths of the
    extension distance; the arm must build no link, fall back to E1 and count the reason apart in
    `fallback_narrow_spread` (the three fallback reasons are not summed into one number)."""
    k, exp = toy(flow=FLOW)
    narrow = exp.copy()
    narrow["exposure"] = np.where(narrow["store_id"] <= "S09", 0.5, 0.5001)
    y = curve.e2b_regression(k, narrow)
    assert y.attrs["own_links"] == 0 and y.attrs["fallback_narrow_spread"] > 0
    assert y.attrs["fallback_threshold"] == 0                 # the reason is the spread, not the threshold
    assert np.allclose(y["multiplier"].to_numpy(float),
                       curve.e1_current(k)["multiplier"].to_numpy(float))
    # clipping is another guard: with it off the spread guard still works
    assert curve.e2b_regression(k, narrow, clip=False).attrs["fallback_narrow_spread"] > 0


def test_binned_e2b_clipping_bounds_the_link():
    """The intercept is clipped to the range of the observed bin links (the controller's decision), not
    dropped.

    So (i) no unbounded link enters the multiplicative chain, (ii) no link is dropped for "over-correcting"
    — i.e. no selection on the outcome. The cost of clipping is measured: the clipped curve corrects
    **less** than the unclipped one, both stay below E1."""
    k, exp = toy(flow=4.0, flow_shape="root", exposure_base=0.3)
    e1 = _last_ratio(curve.e1_current(k))
    clipped, unclipped = curve.e2b_regression(k, exp), curve.e2b_regression(k, exp, clip=False)
    assert clipped.attrs["clipped_links"] > 0                   # clipping is live, not a dead counter
    assert "fallback_not_positive" not in clipped.attrs         # positivity is structural, not a filter
    assert clipped.attrs["own_links"] == unclipped.attrs["own_links"]      # the same link count
    assert clipped["multiplier"].gt(0).all()
    assert _last_ratio(unclipped) < _last_ratio(clipped) < e1   # its cost: less correction


# ---------------------------------------------------------------------------
# Substitution: two separate cases (they do not mix)
# ---------------------------------------------------------------------------


def test_substitution_flow_shifts_e1_up_e2_reduces_it():
    """**The flow fully related to the exposure**: a cell with exposure 0 gets no flow at all.

    By definition a correctable bias: if this test fails the method is wrong (the correction does not work
    even in the world where its own assumption holds exactly). The exposure-independent flow is in a
    separate test (`test_exposure_independent_flow_breaks_e2_too`), they are not mixed."""
    k, exp = toy(flow=FLOW, flow_from_exposure=True)
    e1 = _last_ratio(curve.e1_current(k))
    assert e1 > 1.35                                   # a bias was born (the size F4 measured)
    y2a, y2b = curve.e2a_stratified(k, exp), curve.e2b_regression(k, exp)
    e2a, e2b = _last_ratio(y2a), _last_ratio(y2b)
    # E2a builds links only from cells with zero exposure: by definition no flow, the curve is right.
    # (In this fixture clean cells **exist**, so E2a hits exactly by definition and cannot be beaten; the
    # realistic case where E2a stays biased is in `test_no_clean_cell_binned_e2b_beats_e2a`.)
    assert _deviation(y2a) < 0.02, f"E2a did not remove the flow: last ratio {e2a:.3f} (E1 {e1:.3f})"
    # E2b extends from the bin links to exposure 0: with a clean bin present it must find it
    assert _deviation(y2b) < 0.02, f"E2b did not remove the flow: last ratio {e2b:.3f} (E1 {e1:.3f})"
    # both ablations reduce the flow too (their problems are not the flow: one censoring, the other the
    # zero-sales filter)
    for name, y in (("E2b_diff", curve.e2b_diff(k, exp)), ("E2b_level", curve.e2b_level(k, exp))):
        ratio = _last_ratio(y)
        assert abs(ratio - 1) < 0.5 * abs(e1 - 1), f"{name} did not reduce the bias: {ratio:.3f}"


def test_no_clean_cell_binned_e2b_beats_e2a():
    """The real data's condition: **no** cell is clean (the exposure's base is 0.3), three flow shapes.

    The `linear` shape alone is **not** proof: with the flow `flow · m` the form E2b fits is the very law
    that generates the data, so what it estimates is by definition the right link. So how much the method
    degrades with a concave flow (`root`: `flow · √m`, the extension does not see the bend) and a flow with
    an exposure-independent part (`with_constant`: half the flow cannot be seen by any exposure method) is
    **measured**. Measured (last week estimate ÷ truth, the share of the bias removed):

        linear        : E1 2.061 → E2a 1.906 (15%) → E2b 1.499 (52%)
        root          : E1 2.203 → E2a 2.128 (6%)  → E2b 1.899 (25%)
        with_constant : E1 1.620 → E2a 1.563 (9%)  → E2b 1.421 (32%)

    In all three shapes E2b is **closer** than E2a (the remaining bias ratio below 1) and the share it
    removes is 3.5–4.2 times as large; but as the bend grows the advantage melts. `expected_remaining`
    pins the measured degradation: not a target, a record — if it changes, the method changed."""
    expected_remaining = {"linear": 0.551, "root": 0.797, "with_constant": 0.748}
    for shape in FLOW_SHAPES:
        k, exp = toy(flow=FLOW, flow_shape=shape, exposure_base=0.3)
        e1 = _last_ratio(curve.e1_current(k))
        e2a = _last_ratio(curve.e2a_stratified(k, exp))
        e2b = _last_ratio(curve.e2b_regression(k, exp))
        assert e1 > 1.5 and 1 < e2a < e1, (shape, e1, e2a)       # a bias exists, E2a reduces it
        remaining = abs(e2b - 1) / abs(e2a - 1)
        assert remaining < 1.0, f"{shape}: E2b farther than E2a (E1 {e1:.3f} E2a {e2a:.3f} E2b {e2b:.3f})"
        assert abs(remaining - expected_remaining[shape]) < 0.02, f"{shape}: remaining ratio {remaining:.3f}"
    # with clean cells the exposure-independent part makes the two equal (both remove what can be
    # removed): E2b's advantage comes from the base, not from the method's magic
    k, exp = toy(flow=FLOW, flow_shape="with_constant")
    e2a, e2b = _last_ratio(curve.e2a_stratified(k, exp)), _last_ratio(curve.e2b_regression(k, exp))
    assert abs(e2b - e2a) < 0.01 * e2a


def test_exposure_independent_flow_breaks_e2_too():
    """**The flow independent of the exposure**: the same size of flow reaches every cell equally.

    Documents E2's limit: since the exposure no longer explains the flow, neither the stratified link nor
    the regression can see it; the bias stays as it is next to E1's. This test passing does not mean "E2
    does not work" but "E2 removes only the flow the exposure explains"."""
    k, exp = toy(flow=FLOW, flow_from_exposure=False)
    e1 = _last_ratio(curve.e1_current(k))
    assert e1 > 1.35
    for name, y in (("E2a", curve.e2a_stratified(k, exp)), ("E2b", curve.e2b_regression(k, exp)),
                    ("E2b_diff", curve.e2b_diff(k, exp)), ("E2b_level", curve.e2b_level(k, exp))):
        ratio = _last_ratio(y)
        assert ratio - 1 > 0.7 * (e1 - 1), f"{name} removed the unexplained flow (it cannot): {ratio:.3f}"


# ---------------------------------------------------------------------------
# Fallback chains (Review Focus)
# ---------------------------------------------------------------------------


def test_empty_subcategory_fallback_chain():
    """The subcategory below the threshold (`Scarf`) is alone in its category too: the chain goes to the
    line.

    The `source` column says which week came from which level; the curve is the line's curve too."""
    k, exp = toy()
    for name, y in (("E0", curve.e0_raw(k)), ("E1", curve.e1_current(k)),
                    ("E2a", curve.e2a_stratified(k, exp)), ("E2b", curve.e2b_regression(k, exp)),
                    ("E2b_level", curve.e2b_level(k, exp))):
        s = y[(y["level"] == "subcategory") & (y["group"] == SMALL) & (y["wave"] == 0)]
        s = s.sort_values("week")
        assert len(s) == WEEKS, name
        # the first row (I(0) = 1) carries its own level; every later week comes from the line
        assert s["source"].iloc[0] == "subcategory", name
        assert set(s["source"].iloc[1:]) <= {"line", "e1_line"}, (name, set(s["source"]))
        line = y[(y["level"] == "line") & (y["wave"] == 0)].sort_values("week")
        assert np.allclose(s["multiplier"].to_numpy(float), line["multiplier"].to_numpy(float)), name
        # a large subcategory comes from its own level (the fallback is not spread everywhere)
        large = y[(y["level"] == "subcategory") & (y["group"] == "Jumper") & (y["wave"] == 0)]
        assert set(large["source"]) <= {"subcategory"}, (name, set(large["source"]))


def test_e2a_falls_back_to_e1_in_an_empty_bin():
    """If the lowest exposure bin does not carry the threshold E2a falls back to E1's links, no error.

    A small world (8 stores × 5 products): in wave 0 at line level 8 × 3 × 2 + 3 = 51 cells, i.e. 357
    matched cell-days — E1's link passes the threshold. The lowest bin is a quarter of the stores (the
    first two: 2 × 3 × 2 + 2 = 14 cells, 98 cell-days) and passes the threshold at no level, so E2a falls
    back entirely to E1's links. The second case: if no sibling sold out (exposure 0 everywhere) the lowest
    bin is every row and E2a builds E1's links anyway."""
    k, exp = toy(n_stores=8, n_products=5, flow=FLOW)
    small = exp.copy()
    # a separate exposure per store: the lowest quarter = the first two stores (~25% of the rows)
    small["exposure"] = 0.1 * small["store_id"].str[1:].astype(int)
    d = exposure.exposure_bin(small["exposure"])
    assert set(d) == {0, 1, 2, 3} and (d == 0).mean() < 0.3      # the bin really is filled and small
    y, e1 = curve.e2a_stratified(k, small), curve.e1_current(k)
    assert np.allclose(_multipliers(y), _multipliers(e1))
    assert np.allclose(y["multiplier"].to_numpy(float), e1["multiplier"].to_numpy(float))
    assert set(y["source"]) & {"e1_subcategory", "e1_category", "e1_line"}
    assert y.attrs["e1_fallback"] > 0 and y.attrs["own_links"] == 0

    # no out-of-stock sibling at all: the lowest bin is everything, E2a builds E1's links (no error)
    k2, exp2 = toy()
    zero = exp2.copy()
    zero["exposure"] = 0.0
    y2 = curve.e2a_stratified(k2, zero)
    assert np.allclose(y2["multiplier"].to_numpy(float),
                       curve.e1_current(k2)["multiplier"].to_numpy(float))
    assert y2.attrs["e1_fallback"] == 0 and y2.attrs["own_links"] > 0


def test_unmeasurable_exposure_excluded_and_counted():
    """Rows whose exposure is unmeasurable (bin −1) **drop** from E2 and their count is reported."""
    k, exp = toy(flow=FLOW)
    nan = exp.copy()
    nan.loc[nan["store_id"] == "S00", "exposure"] = np.nan
    n = int((nan["store_id"] == "S00").sum())
    assert n > 0
    for y in (curve.e2a_stratified(k, nan), curve.e2b_regression(k, nan), curve.e2b_diff(k, nan),
              curve.e2b_level(k, nan)):
        assert y.attrs["excluded_unmeasurable"] == n
    # if all are unmeasurable both arms take every link from E1's fallback
    every = exp.copy()
    every["exposure"] = np.nan
    e1 = curve.e1_current(k)
    for y in (curve.e2a_stratified(k, every), curve.e2b_regression(k, every),
              curve.e2b_diff(k, every), curve.e2b_level(k, every)):
        assert y.attrs["excluded_unmeasurable"] == len(every)
        assert np.allclose(y["multiplier"].to_numpy(float), e1["multiplier"].to_numpy(float))


def test_short_curve_carries_the_last_value():
    """If the curve is shorter than the forecast horizon `life_cycle_rate` carries the last value; the arm
    raises no error (Review Focus)."""
    k, exp = toy(weeks=5)
    for name in ("E0", "E1", "E2a", "E2b", *curve.ABLATIONS):
        y = curve.build(name, k, exp)
        lt = dataclasses.replace(k.learnt, life_cycle=y)
        e = lt.life_cycle_curve("Jumper", "Tops", 0)
        assert len(e) == 5, name
        ratio = learning.life_cycle_rate(e, np.array([-3, 0, 4, 5, 40]))
        assert ratio[0] == e[0] == 1.0, name
        assert ratio[2] == ratio[3] == ratio[4] == e[4], name


# ---------------------------------------------------------------------------
# Schema and dispatch
# ---------------------------------------------------------------------------


def test_schema_same_as_learnt():
    """All four arms return the schema of `Learnt.life_cycle` (the next task injects it directly)."""
    k, exp = toy()
    reference = learning.life_cycle_curves(k.records, "SS")      # the site's current table = the schema
    assert list(reference.columns) == curve.COLUMNS
    for name in ("E0", "E1", "E2a", "E2b", *curve.ABLATIONS):
        y = curve.build(name, k, exp)
        assert list(y.columns) == list(reference.columns), name
        assert y.dtypes.astype(str).tolist() == reference.dtypes.astype(str).tolist(), name
        assert y["season_type"].eq("SS").all() and y["week"].min() == 0, name
        assert set(y["level"]) == set(learning.LIFE_LEVELS), name
        assert y["multiplier"].gt(0).all() and np.isfinite(y["multiplier"].to_numpy(float)).all(), name
        assert not y.duplicated(["level", "group", "wave", "week"]).any(), name
        assert len(y) == len(reference), name                # the grid is E1's exactly
        # injectable: `Learnt` reads the table as it is
        lt = dataclasses.replace(k.learnt, life_cycle=y)
        assert lt.life_cycle_curve("Jumper", "Tops", 0)[0] == 1.0, name
        assert len(lt.life_cycle_curve(SMALL, "Accessories", 0)) == WEEKS, name


def test_make_dispatches_the_arms():
    k, exp = toy(weeks=6)
    assert curve.build("E1", k).equals(curve.e1_current(k))
    assert curve.build("E0", k, exp).equals(curve.e0_raw(k))      # the exposure may be given, not used
    assert curve.build("E2b", k, exp).equals(curve.e2b_regression(k, exp))
    with pytest.raises(ValueError, match="exposure"):
        curve.build("E2a", k)
    with pytest.raises(ValueError, match="referee"):
        curve.build("E3", k, exp)
    with pytest.raises(ValueError, match="E2a"):
        curve.build("E9", k, exp)
    assert set(constants.ARMS) == {"E0", "E1", "E2a", "E2b", "E3"}
    # an ablation can be called from the grid but is not a main arm: it does not enter `ARMS`
    assert curve.ABLATIONS == ("E2b_diff", "E2b_level")
    assert not set(curve.ABLATIONS) & set(constants.ARMS)
    assert curve.build("E2b_level", k, exp).equals(curve.e2b_level(k, exp))
    assert curve.build("E2b_diff", k, exp).equals(curve.e2b_diff(k, exp))
    with pytest.raises(ValueError, match="exposure"):
        curve.build("E2b_level", k)


def test_e2a_ablation_parameters():
    """E2a's bin count and threshold are the parameters the grid sweeps; the default = the spec's value.

    Ruling: measure, do not tune — the default arm runs with the spec's values (`4`, `200`), the grid
    reports {2, 4} × {200, 50} side by side. The parameter must really have an effect (otherwise the
    ablation would be an empty report row) and the value used must be labelled in `attrs`."""
    k, exp = toy(flow=FLOW)
    default = curve.e2a_stratified(k, exp)
    assert default.attrs["bin_count"] == constants.EXPOSURE_BINS == 4
    assert default.attrs["stratified_threshold"] == constants.EXPOSURE_THRESHOLD == 200
    assert curve.build("E2a", k, exp).equals(default)
    # two bins: the lowest bin is half the rows (cells with non-zero exposure enter too)
    two = curve.e2a_stratified(k, exp, bin_count=2)
    assert two.attrs["bin_count"] == 2
    assert curve.build("E2a", k, exp, bin_count=2).equals(two)
    assert _last_ratio(two) > _last_ratio(default)          # the flow leaks: the correction weakens
    # a low threshold: in a small world it stops the fall back to E1
    k2, exp2 = toy(n_stores=8, n_products=5, flow=FLOW)
    small = exp2.copy()
    small["exposure"] = 0.1 * small["store_id"].str[1:].astype(int)
    assert curve.e2a_stratified(k2, small).attrs["own_links"] == 0
    loose = curve.e2a_stratified(k2, small, threshold=50)
    assert loose.attrs["stratified_threshold"] == 50 and loose.attrs["own_links"] > 0
    # E2b carries the same two parameters with the same defaults (the grid will sweep both together)
    b = curve.e2b_regression(k, exp)
    assert (b.attrs["bin_count"], b.attrs["stratified_threshold"]) == (4, 200)
    assert curve.build("E2b", k, exp, bin_count=2).attrs["bin_count"] == 2
    assert not np.allclose(_multipliers(curve.e2b_regression(k, exp, bin_count=2)), _multipliers(b))


def test_exposure_must_align_with_the_records():
    """E2's bin filter works by position: a misaligned table is not silently accepted."""
    k, exp = toy(weeks=6)
    for broken in (exp.drop(columns=["exposure"]), exp.iloc[:-1], exp.sort_values("week")):
        for name in ("E2a", "E2b", *curve.ABLATIONS):
            with pytest.raises(ValueError):
                curve.build(name, k, broken)


def test_empty_records_empty_table():
    """With no record (the season has no cell) the arms return an empty but schema'd table."""
    empty = pd.DataFrame(columns=RECORD_COLUMNS)
    k = Records(path=0, season="AW24", end=date(2024, 11, 11), seasons=("AW23",),
                learnt=_learnt(pd.DataFrame(columns=curve.COLUMNS)), records=empty, raw=empty)
    exp = empty.assign(exposure=pd.Series(dtype=float), siblings=pd.Series(dtype=int),
                       continuity_siblings=pd.Series(dtype=int))
    for name in ("E0", "E1", "E2a", "E2b", *curve.ABLATIONS):
        y = curve.build(name, k, exp)
        assert y.empty and list(y.columns) == curve.COLUMNS, name


def test_no_warning_raised(caplog):
    """In an ordinary run the arm raises no WARNING; the numbers to report are in `attrs`."""
    k, exp = toy(weeks=6)
    with caplog.at_level(logging.WARNING):
        for name in ("E0", "E1", "E2a", "E2b", *curve.ABLATIONS):
            curve.build(name, k, exp)
    assert caplog.records == []


# ---------------------------------------------------------------------------
# Real data (path 0, AW24): the schema and that the arms differ
# ---------------------------------------------------------------------------


@pytest.mark.data
@pytest.mark.slow
def test_real_data_arms_differ():
    """Path 0, AW24: all four arms keep the schema and E2 gives a **different** curve from E1.

    The learning comes from the cache (no new pass). It pins no number: measuring is Tasks 6–8's job."""
    from markdown_calendar import source

    from life_cycle_curve.records import get_records
    k = get_records(0, "AW24")
    con = source.connect()
    try:
        exp = exposure.exposure_table(con, k.records, k.end)
    finally:
        con.close()
    assert (exposure.exposure_bin(exp["exposure"]) >= 0).all()   # no unmeasurable row (Task 3 measured)
    e1 = curve.e1_current(k)
    for name in ("E0", "E2a", "E2b", *curve.ABLATIONS):
        y = curve.build(name, k, exp)
        assert list(y.columns) == curve.COLUMNS and len(y) > 0, name
        assert y["multiplier"].gt(0).all() and np.isfinite(y["multiplier"].to_numpy(float)).all(), name
        assert set(y["level"]) == set(learning.LIFE_LEVELS), name
        if name != "E0":                                    # E0 from a separate (raw) table: its own grid
            common = ["level", "group", "wave", "week"]
            b = e1.merge(y, on=common, suffixes=("_e1", "_e2"))
            assert len(b) == len(e1), name                  # the grid exactly the same
            assert (b["multiplier_e1"] - b["multiplier_e2"]).abs().max() > 1e-6, name
