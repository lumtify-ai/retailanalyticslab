"""Metrics (`metrics.py`): accuracy, the error decomposition and the money cost.

The toy tables are **closed-form**: when the within-cell time profile does not depend on the cell, the
true curve is `F(h) ÷ F(0)` (the cell scale drops out of the link), so the expected numbers are written by
hand (plain numpy) without calling `metrics`. That every expected value **discriminates** (a wrong
definition gives another number) is checked too: if the toy passes a wrong definition as well, the test
proves nothing.

Real data (`data`+`slow`): path 0, AW24. Paths 1–4 need simulation runs (Task 8).

Ported from the Turkish `tests/test_olcutler.py`: the same toys and numbers, English keys and labels.
"""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from life_cycle_curve import metrics, referee
from life_cycle_curve.metrics import Phases

H = 10                                      # the toy's number of weeks (0..9)
PHASE = Phases(window=(0, 2), phase1=(2, 4), phase2=(4, 7))
COLUMNS = ["season_type", "level", "group", "wave", "week", "multiplier", "source"]


def _one(h):
    return 1.0


# (subcategory, category, wave, cell scales, {component: week function}, calendar function)
def _a1():
    return ("A", "U", 1, [1.0, 2.0, 5.0], {"life": lambda h: 0.8 ** h}, lambda h: 1.6 if h == 3 else 1.0)


def _b1():
    return ("B", "U", 1, [3.0, 0.5], {"life": lambda h: 0.9 ** h, "seasonal": lambda h: 1.0 + 0.05 * h},
            lambda h: 1.6 if h == 3 else 1.0)


def _table(groups, weeks=H, per_cell=None) -> referee.Trend:
    """A toy `Trend`. `per_cell(cell_no, week) -> {component: multiplier}` cell-specific extra multipliers
    (multiplied with life, store_day, ...); without it the time profile does not depend on the cell."""
    rows = []
    no = 0
    for sub, cat, wave, scales, functions, calendar in groups:
        for scale in scales:
            for h in range(weeks):
                b = {name: 1.0 for name in referee.COMPONENTS}
                b["static"] = scale
                for name, f in functions.items():
                    b[name] = f(h)
                if per_cell is not None:
                    for name, c in per_cell(no, h).items():
                        b[name] *= c
                b["calendar_day"] = calendar(h)
                trend = 7 * math.prod(b[name] for name in referee.TREND_COMPONENTS)
                rows.append({"cell": no, "subcategory": sub, "category": cat, "wave": wave,
                             "week": h, "days": 7, "lam0_trend": trend, "lam0": trend * b["calendar_day"], **b})
            no += 1
    return referee.Trend(pd.DataFrame(rows), {"season": "AW24"})


def _curve(series: dict, level: str = "subcategory") -> pd.DataFrame:
    """A curve in the `Learnt.life_cycle` schema: `{(group, wave): array}` (weeks 0..len−1)."""
    rows = [("AW", level, g, wv, h, float(v), level) for (g, wv), d in series.items() for h, v in enumerate(d)]
    return pd.DataFrame(rows, columns=COLUMNS)


def _f(g):
    """The group's life×seasonal profile (the product of the week functions), 0..H-1."""
    functions = g[4]
    return np.array([math.prod(f(h) for f in functions.values()) for h in range(H)])


def _true(g):
    f = _f(g)
    return f / f[0]


def _weight(g):
    """The closed-form group-week λ0: Σ scale × 7 × F(h) × calendar(h) (not the `lam0` table column)."""
    return sum(g[3]) * 7 * _f(g) * np.array([g[5](h) for h in range(H)])


def _ratio_of(multiplier, phase):
    win = np.mean(multiplier[phase.window[0]:phase.window[1]])
    return tuple(np.mean(multiplier[a:b]) / win for a, b in (phase.phase1, phase.phase2))


# ---------------------------------------------------------------------------
# Accuracy: WAPE
# ---------------------------------------------------------------------------


def test_wape_weighted():
    """A's curve is 30% high in the first 5 weeks (0–4), B's is right. WAPE is λ0-weighted (the large and
    early weeks weigh more) and the weight is **`lam0`, character included**, not `lam0_trend`."""
    a, b = _a1(), _b1()
    e = _table([a, b])
    forecast_a = _true(a) * np.where(np.arange(H) < 5, 1.3, 1.0)
    curve = _curve({("A", 1): forecast_a, ("B", 1): _true(b)})
    s = metrics.accuracy(curve, e, phases={1: PHASE})

    w_a, w_b = _weight(a), _weight(b)
    expected = (0.3 * w_a[:5].sum()) / (w_a.sum() + w_b.sum())
    assert s["wape"] == pytest.approx(expected, rel=1e-12)

    # discrimination: the unweighted mean, the `lam0_trend` weight and A alone give other numbers
    unweighted = 0.3 * 5 / (2 * H)
    w_a_trend = w_a / np.array([a[5](h) for h in range(H)])
    w_b_trend = w_b / np.array([b[5](h) for h in range(H)])
    trend_weighted = (0.3 * w_a_trend[:5].sum()) / (w_a_trend.sum() + w_b_trend.sum())
    assert abs(expected - unweighted) > 0.02
    assert abs(expected - trend_weighted) > 5e-4
    # the breakdown: A with its own weight, B exactly right
    assert s["sub"]["A"]["wape"] == pytest.approx(0.3 * w_a[:5].sum() / w_a.sum(), rel=1e-12)
    assert s["sub"]["B"]["wape"] == pytest.approx(0.0, abs=1e-12)
    assert s["sub"]["A"]["weight"] + s["sub"]["B"]["weight"] == pytest.approx(1.0)


def test_true_curve_has_no_error():
    """If the curve is the truth itself every error measure is zero, the bias 1: the measure does not count
    the error-free as wrong."""
    a, b = _a1(), _b1()
    e = _table([a, b])
    s = metrics.accuracy(referee.true_curve(e, "AW"), e, phases={1: PHASE})
    assert s["wape"] == pytest.approx(0.0, abs=1e-12)
    assert s["trend_bias"]["phase1"] == pytest.approx(1.0, abs=1e-12)
    assert s["trend_bias"]["phase2"] == pytest.approx(1.0, abs=1e-12)
    assert all(v["mean_abs"] == pytest.approx(0.0, abs=1e-12) for v in s["weekly"].values())


def test_waves_pooled_by_weight():
    """Two waves of the same subcategory (the true curve the same per wave, the forecast different) are
    pooled weighted by λ0: wave 2 at half the weight and 50% wrong, wave 1 right → WAPE weight share × 0.5."""
    d1 = ("A", "U", 1, [4.0], {"life": lambda h: 0.8 ** h}, _one)
    d2 = ("A", "U", 2, [2.0], {"life": lambda h: 0.8 ** h}, _one)
    e = _table([d1, d2])
    g = _true(d1)
    curve = _curve({("A", 1): g, ("A", 2): g * 1.5})
    s = metrics.accuracy(curve, e, phases={1: PHASE, 2: PHASE})
    share = _weight(d2).sum() / (_weight(d1).sum() + _weight(d2).sum())
    assert share == pytest.approx(1 / 3)
    assert s["wape"] == pytest.approx(0.5 * share, rel=1e-12)
    assert list(s["sub"]) == ["A"]            # a wave is not a separate subcategory row (F3)
    assert s["sub"]["A"]["wape"] == pytest.approx(0.5 * share, rel=1e-12)      # the sub breakdown pools both waves too
    assert s["sub"]["A"]["weight"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Accuracy: phase ÷ window
# ---------------------------------------------------------------------------


def test_phase_ratio_definition():
    """Phase ÷ window = the curve mean over the phase's weeks ÷ the mean over the window's weeks (a
    half-open range); subcategories are pooled by the window λ0; bias = forecast ÷ actual."""
    a, b = _a1(), _b1()
    e = _table([a, b])
    ta, tb = _true(a), _true(b)
    ca = ta * np.array([1, 1, 1.5, 1.5, 2.0, 2.0, 2.0, 1, 1, 1])      # phase 1 and 2 inflated
    curve = _curve({("A", 1): ca, ("B", 1): tb})
    s = metrics.accuracy(curve, e, phases={1: PHASE})

    wp = {n: _weight(g)[:2].sum() for n, g in (("A", a), ("B", b))}
    for name, k in (("phase1_window", 0), ("phase2_window", 1)):
        actual_a, actual_b = _ratio_of(ta, PHASE)[k], _ratio_of(tb, PHASE)[k]
        forecast_a = _ratio_of(ca, PHASE)[k]
        pool = lambda x, y: (wp["A"] * x + wp["B"] * y) / (wp["A"] + wp["B"])      # noqa: E731
        assert s[name]["actual"] == pytest.approx(pool(actual_a, actual_b), rel=1e-12)
        assert s[name]["forecast"] == pytest.approx(pool(forecast_a, actual_b), rel=1e-12)
        assert s["sub"]["A"][name]["actual"] == pytest.approx(actual_a, rel=1e-12)
        assert s["sub"]["A"][name]["forecast"] == pytest.approx(forecast_a, rel=1e-12)
    bias = s["trend_bias"]
    assert bias["phase1"] == pytest.approx(s["phase1_window"]["forecast"] / s["phase1_window"]["actual"], rel=1e-12)
    assert bias["phase2"] == pytest.approx(s["phase2_window"]["forecast"] / s["phase2_window"]["actual"], rel=1e-12)
    assert s["sub"]["A"]["trend_bias"]["phase1"] == pytest.approx(
        _ratio_of(ca, PHASE)[0] / _ratio_of(ta, PHASE)[0], rel=1e-12)
    # discrimination: had the definition divided the phase sum by the window sum (or by week 0) it would differ
    assert _ratio_of(ta, PHASE)[1] != pytest.approx(np.sum(ta[4:7]) / np.sum(ta[0:2]), rel=1e-3)
    assert _ratio_of(ta, PHASE)[0] != pytest.approx(np.mean(ta[2:4]) / ta[0], rel=1e-3)
    assert bias["phase1"] > 1.1 and bias["phase2"] > 1.1


def test_phase_bounds_half_open():
    """`start` included, `end` excluded: spoiling week 3 (phase 1's last week) moves only phase 1, week 4
    (phase 2's first week) only phase 2; a week outside the window moves neither."""
    a = _a1()
    e = _table([a])
    t = _true(a)

    def bias(week):
        c = t.copy()
        c[week] *= 2.0
        return metrics.accuracy(_curve({("A", 1): c}), e, phases={1: PHASE})["trend_bias"]

    base = metrics.accuracy(_curve({("A", 1): t}), e, phases={1: PHASE})["trend_bias"]
    assert bias(3)["phase1"] > base["phase1"] * 1.1 and bias(3)["phase2"] == pytest.approx(1.0, abs=1e-12)
    assert bias(4)["phase2"] > base["phase2"] * 1.1 and bias(4)["phase1"] == pytest.approx(1.0, abs=1e-12)
    assert bias(7)["phase1"] == pytest.approx(1.0, abs=1e-12) and bias(7)["phase2"] == pytest.approx(1.0, abs=1e-12)


def test_short_curve_extended_by_the_last_value_and_fallback_chain():
    """The consumer's reading rule (`life_cycle_rate`, `life_cycle_curve`): the curve stays at its last value
    beyond its last week; with no subcategory curve the category, with none of that the `line`, with none
    a flat 1."""
    a = _a1()
    e = _table([a])
    t = _true(a)
    short = t[:5]                                                    # 0..4; 5..9 the last value
    s = metrics.accuracy(_curve({("A", 1): short}), e, phases={1: PHASE})
    extended = np.concatenate([short, np.full(H - 5, short[-1])])
    assert s["phase2_window"]["forecast"] == pytest.approx(_ratio_of(extended, PHASE)[1], rel=1e-12)
    assert s["phase2_window"]["forecast"] != pytest.approx(_ratio_of(t, PHASE)[1], rel=1e-2)

    slope = 1.1 ** np.arange(H)                                      # a forecast inflating week by week
    upper = _curve({("U", 1): t * slope}, level="category")          # no subcategory → category
    s = metrics.accuracy(upper, e, phases={1: PHASE})
    assert s["trend_bias"]["phase1"] == pytest.approx(np.mean(slope[2:4]) / np.mean(slope[0:2]), rel=1e-12)
    w = _weight(a)
    assert s["wape"] == pytest.approx((w * (slope - 1)).sum() / w.sum(), rel=1e-12)
    assert s["trend_bias"]["phase1"] > 1.1                           # a flat-1 fallback would give 1.0

    s = metrics.accuracy(_curve({("X", 1): t}), e, phases={1: PHASE})   # at no level → flat 1
    assert s["phase1_window"]["forecast"] == pytest.approx(1.0, abs=1e-12)
    assert s["phase1_window"]["actual"] < 0.9


def test_ready_true_curve_gives_the_same_result():
    """`actual=` is only for sharing the computation: for the same `e` a ready curve does not change the
    result; if another curve is given the result changes (the parameter really is used)."""
    a = _a1()
    e = _table([a])
    curve = _curve({("A", 1): _true(a) * 1.2 ** np.arange(H)})
    base = metrics.accuracy(curve, e, phases={1: PHASE})
    assert metrics.accuracy(curve, e, phases={1: PHASE}, actual=referee.true_curve(e, "AW")) == base
    other = _curve({("A", 1): np.ones(H)}, level="subcategory").assign(season_type="AW")
    assert metrics.accuracy(curve, e, phases={1: PHASE}, actual=other)["wape"] != pytest.approx(base["wape"], abs=0.01)


def test_season_without_phase_map_cannot_be_used_without_phases():
    """For a season not in the built-in `PHASES` the measurement makes no silent assumption without
    `phases`."""
    a = _a1()
    e = _table([a])
    e = replace(e, info={"season": "AW19"})
    with pytest.raises(ValueError, match="AW19"):
        metrics.accuracy(_curve({("A", 1): _true(a)}), e)


def test_wave_without_phase_rejected():
    e = _table([_a1()])
    with pytest.raises(ValueError, match="phase"):
        metrics.accuracy(_curve({("A", 1): _true(_a1())}), e, phases={2: PHASE})


# ---------------------------------------------------------------------------
# Accuracy: the unweighted weekly breakdown and the tail
# ---------------------------------------------------------------------------


def test_weekly_breakdown_unweighted_shows_the_tail():
    """Since the late weeks' weight is small, the λ0-weighted WAPE damps them; the weekly breakdown and the
    tail are unweighted and hide no error. Three groups, only A's last week (9) 60% high: c÷t per group
    (1.6; 1.0; 1.0) → median 1.0 ≠ mean 1.2 (catches the median turning into a mean)."""
    a, b = _a1(), _b1()
    c = ("C", "U", 1, [2.0], {"life": lambda h: 0.85 ** h}, _one)
    e = _table([a, b, c])
    ca = _true(a)
    ca[9] *= 1.6
    curve = _curve({("A", 1): ca, ("B", 1): _true(b), ("C", 1): _true(c)})
    s = metrics.accuracy(curve, e, phases={1: PHASE}, tail_week=8)

    w_a, w_b, w_c = _weight(a), _weight(b), _weight(c)
    total = w_a.sum() + w_b.sum() + w_c.sum()
    assert s["wape"] == pytest.approx(0.6 * w_a[9] / total, rel=1e-12)       # … the tail is ~1% here
    h = s["weekly"]
    assert sorted(h) == list(range(H))
    assert h[9]["n"] == 3 and h[9]["mean_abs"] == pytest.approx(0.2, rel=1e-12)      # (0.6 + 0 + 0) ÷ 3 groups
    assert h[9]["median"] == pytest.approx(1.0, rel=1e-12)                            # median(1.6; 1.0; 1.0)
    assert h[9]["weighted_abs"] == pytest.approx(0.6 * w_a[9] / (w_a[9] + w_b[9] + w_c[9]), rel=1e-12)
    assert h[9]["weight_share"] == pytest.approx((w_a[9] + w_b[9] + w_c[9]) / total, rel=1e-12)
    assert h[4]["mean_abs"] == pytest.approx(0.0, abs=1e-12)
    k = s["tail"]
    assert k["start"] == 8 and k["n"] == 6                # 3 groups × (week 8, 9)
    assert k["mean_abs"] == pytest.approx(0.6 / 6, rel=1e-12)
    assert k["median"] == pytest.approx(1.0, rel=1e-12)
    assert k["mean_abs"] > 5 * s["wape"]                  # the tail, more than 5 times the combined measure
    assert k["weight_share"] == pytest.approx((w_a[8:].sum() + w_b[8:].sum() + w_c[8:].sum()) / total, rel=1e-12)


def test_tail_starts_at_a_preset_week():
    assert metrics.TAIL_WEEK == 20          # spec R6: the first week E2b rises above E1


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------

SEPARABLE = {"life": lambda h: 0.85 ** h, "drift": lambda h: 1.0 - 0.01 * h,
             "seasonal": lambda h: 1.0 + 0.03 * (h % 4), "store_day": lambda h: 1.0 + 0.02 * h,
             "cannibalisation": lambda h: 1.0 - 0.015 * h}
LADDER = ("static", "life", "drift", "seasonal", "store_day", "cannibalisation")


def _ladder_expected(functions: dict, phase: Phases):
    """The step ratio for cell-independent components: R_k = phase÷window (the product of the first k
    components), r_k = R_k ÷ R_(k-1). Plain numpy, without `metrics`."""
    product = np.ones(H)
    previous = (1.0, 1.0)
    out = {}
    for name in LADDER:
        if name in functions:
            product = product * np.array([functions[name](h) for h in range(H)])
        new = _ratio_of(product, phase)
        out[name] = (new[0] / previous[0], new[1] / previous[1])
        previous = new
    return out, previous


def test_decomposition_components_closed_form():
    """For cell-independent components each component's phase ÷ window ratio equals the hand-written step
    ratio and their product equals the true ratio (the diagnosis note's 'life 0.632 × seasonal 1.018 ×…'
    pattern)."""
    g = ("A", "U", 1, [1.0, 2.0, 5.0], SEPARABLE, _one)
    e = _table([g])
    expected, (r1, r2) = _ladder_expected(SEPARABLE, PHASE)
    curve = _curve({("A", 1): _true_separable()})
    s = metrics.decompose(curve, e, phases={1: PHASE})
    for k, phase in enumerate(("phase1", "phase2")):
        b = s[phase]["components"]
        assert set(b) == set(LADDER)
        for name in LADDER:
            assert b[name] == pytest.approx(expected[name][k], rel=1e-12), (phase, name)
        assert math.prod(b.values()) == pytest.approx((r1, r2)[k], rel=1e-12)
        assert s[phase]["actual"] == pytest.approx((r1, r2)[k], rel=1e-12)
    # discrimination: the components differ from one another and from 1; with another order the ratio
    # would change
    assert all(abs(s["phase1"]["components"][name] - 1) > 1e-3 for name in SEPARABLE)
    assert s["phase1"]["components"]["static"] == pytest.approx(1.0, abs=1e-12)


def _true_separable():
    f = np.array([math.prod(fn(h) for fn in SEPARABLE.values()) for h in range(H)])
    return f / f[0]


def _heterogeneous(cell, h):
    """Cell-specific time profiles: a fast/slow fading life, a refitted store-day, a different seasonality."""
    rate = (0.97, 1.0, 1.04)[cell % 3]
    return {"life": rate ** h, "store_day": 1.0 if cell % 2 else 1.0 - 0.05 * (h >= 5),
            "seasonal": 1.0 + 0.02 * (cell % 3) * h}


def test_decomposition_multiplicative_exact():
    """Even with cell-specific profiles (a composition shift) the product of the component ratios equals
    the **true curve**'s phase ÷ window ratio and the log shares sum to 1: no residual term. The true ratio
    comes from `accuracy`'s `lam0_trend` chain (the decomposition from the step chains): two paths."""
    g1 = ("A", "U", 1, [1.0, 2.0, 5.0, 1.5, 0.7, 3.0], {"life": lambda h: 0.85 ** h,
                                                          "drift": lambda h: 1 - 0.01 * h}, _one)
    g2 = ("B", "U", 1, [3.0, 0.5, 1.0, 2.0, 2.5, 0.2], {"life": lambda h: 0.9 ** h,
                                                          "cannibalisation": lambda h: 1 - 0.02 * h}, _one)
    e = _table([g1, g2], per_cell=_heterogeneous)
    t = referee.true_curve(e, "AW")
    curve = t.assign(multiplier=t["multiplier"] * np.where(t["week"] >= 2, 1.2, 1.0))   # forecast: 20% in phase/window
    d = metrics.accuracy(curve, e, phases={1: PHASE})
    s = metrics.decompose(curve, e, phases={1: PHASE})
    for phase, key in (("phase1", "phase1_window"), ("phase2", "phase2_window")):
        r = s[phase]
        assert r["actual"] == pytest.approx(d[key]["actual"], rel=1e-12)
        assert r["forecast"] == pytest.approx(d[key]["forecast"], rel=1e-12)
        assert math.prod(r["components"].values()) == pytest.approx(d[key]["actual"], rel=1e-12)
        assert r["bias"] == pytest.approx(d["trend_bias"][phase], rel=1e-12)
        assert sum(r["log_share"].values()) == pytest.approx(1.0, rel=1e-12)
        assert set(r["log_share"]) == set(LADDER) and "error" not in r
        for sub in ("A", "B"):
            ra = s["sub"][sub][phase]
            assert math.prod(ra["components"].values()) == pytest.approx(d["sub"][sub][key]["actual"],
                                                                         rel=1e-12)
            assert sum(ra["log_share"].values()) == pytest.approx(1.0, rel=1e-12)
    # discrimination: in this toy the composition shift is real (the cells' mean ratio ≠ the pooled ratio)
    # and if a component were dropped the product would not hold
    b = s["phase2"]["components"]
    assert math.prod(v for k, v in b.items() if k != "store_day") != pytest.approx(s["phase2"]["actual"], rel=1e-3)
    assert abs(b["store_day"] - 1) > 1e-3 and abs(b["seasonal"] - 1) > 1e-3


def test_components_are_the_truths_make_up_not_the_arms():
    """The secondary output says **what the true trend is made of**, not where an arm's error is (the arms
    make one curve; it has no components). Three things are tested: the log shares are
    `log r_k ÷ log actual` (by hand, closed-form); the non-life product is `non_life`; and the components
    and log shares **do not depend on the arm's curve** (two very different curves give the same make-up;
    only `forecast`/`bias` move)."""
    g = ("A", "U", 1, [1.0, 2.0, 5.0], SEPARABLE, _one)
    e = _table([g])
    expected, (r1, r2) = _ladder_expected(SEPARABLE, PHASE)
    good = metrics.decompose(_curve({("A", 1): _true_separable()}), e, phases={1: PHASE})
    bad = metrics.decompose(_curve({("A", 1): np.linspace(1, 3, H)}), e, phases={1: PHASE})
    for k, (ph, actual) in enumerate((("phase1", r1), ("phase2", r2))):
        for name in LADDER:
            assert good[ph]["log_share"][name] == pytest.approx(math.log(expected[name][k]) / math.log(actual), rel=1e-12)
        assert good[ph]["non_life"] == pytest.approx(actual / expected["life"][k] / expected["static"][k], rel=1e-12)
        assert bad[ph]["components"] == good[ph]["components"] and bad[ph]["log_share"] == good[ph]["log_share"]
        assert bad[ph]["bias"] != pytest.approx(good[ph]["bias"], abs=0.1)     # the only arm-dependent part
    assert abs(good["phase1"]["log_share"]["life"] - 1) > 0.05           # the other components move the share off 1 (a share can exceed 1)


def test_symmetric_wape_counts_under_and_over_forecast_equally():
    """WAPE `|c÷t − 1|` is asymmetric (over-forecasting unbounded, under-forecasting ≤ 1); `symmetric_wape`
    is the λ0-weighted `|log(c÷t)|`. k times too much and k times too little are equal in the symmetric
    measure, not in WAPE."""
    a = _a1()
    e = _table([a])
    t = _true(a)
    high = metrics.accuracy(_curve({("A", 1): t * 3.0}), e, phases={1: PHASE})
    low = metrics.accuracy(_curve({("A", 1): t / 3.0}), e, phases={1: PHASE})
    assert high["wape"] == pytest.approx(2.0, rel=1e-12) and low["wape"] == pytest.approx(2 / 3, rel=1e-12)
    assert high["symmetric_wape"] == pytest.approx(math.log(3), rel=1e-12)
    assert low["symmetric_wape"] == pytest.approx(math.log(3), rel=1e-12)
    a, b = _a1(), _b1()
    e = _table([a, b])
    c = _true(a) * np.where(np.arange(H) < 5, 1.3, 1.0)
    s = metrics.accuracy(_curve({("A", 1): c, ("B", 1): _true(b)}), e, phases={1: PHASE})
    w_a, w_b = _weight(a), _weight(b)
    assert s["symmetric_wape"] == pytest.approx(math.log(1.3) * w_a[:5].sum() / (w_a.sum() + w_b.sum()), rel=1e-12)
    assert s["sub"]["A"]["symmetric_wape"] == pytest.approx(math.log(1.3) * w_a[:5].sum() / w_a.sum(), rel=1e-12)
    assert s["sub"]["B"]["symmetric_wape"] == pytest.approx(0.0, abs=1e-12)


def test_log_share_undefined_without_a_fall():
    """If the true ratio is exactly 1 (no time change) the log share would be 0 ÷ 0: `None` comes back, the
    components are 1."""
    flat = ("A", "U", 1, [1.0, 2.0], {}, _one)
    e = _table([flat])
    s = metrics.decompose(_curve({("A", 1): np.ones(H)}), e, phases={1: PHASE})
    for ph in ("phase1", "phase2"):
        assert s[ph]["actual"] == 1.0 and s[ph]["log_share"] is None
        assert all(v == pytest.approx(1.0, abs=1e-12) for v in s[ph]["components"].values())
    # with a fall it is defined (the tests above); this branch runs only at actual == 1.0


def test_decomposition_rejects_an_inconsistent_table():
    """If the components' product does not match `lam0_trend` (a broken table) the decomposition gives no
    silent wrong number."""
    g = ("A", "U", 1, [1.0, 2.0], SEPARABLE, _one)
    e = _table([g])
    broken = e.table.copy()
    broken.loc[broken["week"] == 3, "seasonal"] *= 1.01
    with pytest.raises(ValueError, match="lam0_trend"):
        metrics.decompose(_curve({("A", 1): _true_separable()}), replace(e, table=broken), phases={1: PHASE})


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------

CONTRIBUTION = {   # arm -> {path: opt's season contribution}
    "E1": {0: 100.0, 1: 100.0, 2: 100.0, 3: 100.0, 4: 100.0},
    "E2a": {0: 104.0, 1: 98.0, 2: 103.0, 3: 99.0, 4: 105.0},
    "E2b": {0: 110.0, 1: 112.0, 2: 109.0, 3: 111.0, 4: 113.0},
    "E3": {0: 130.0, 1: 90.0, 2: 125.0, 3: 140.0, 4: 135.0},
}


def test_cost_median_and_direction():
    """Three gaps apart: the path median and how many paths share the median's direction. The E3−E1 gaps
    (30, −10, 25, 40, 35) → median 30, 4/5 positive; E2a−E1 (4, −2, 3, −1, 5) → median 3, 3/5; E2b−E1 all
    positive → 5/5."""
    b = metrics.cost(CONTRIBUTION)
    e3 = b["e3_minus_e1"]
    assert e3["median"] == pytest.approx(30.0)
    assert e3["path_gaps"] == {0: 30.0, 1: -10.0, 2: 25.0, 3: 40.0, 4: 35.0}
    assert (e3["direction_count"], e3["path_count"], e3["direction"]) == (4, 5, "+")
    e2a = b["e2a_minus_e1"]
    assert e2a["median"] == pytest.approx(3.0) and (e2a["direction_count"], e2a["direction"]) == (3, "+")
    e2b = b["e2b_minus_e1"]
    assert e2b["median"] == pytest.approx(11.0) and (e2b["direction_count"], e2b["direction"]) == (5, "+")
    # discrimination: the mean differs from the median (the outlying path 1 pulls the mean), the direction
    # count comes from the sign
    assert np.mean(list(e3["path_gaps"].values())) != pytest.approx(e3["median"], abs=1.0)

    reverse = {**CONTRIBUTION, "E3": {p: 100.0 - (v - 100.0) for p, v in CONTRIBUTION["E3"].items()}}   # signs reversed
    t = metrics.cost(reverse)["e3_minus_e1"]
    assert (t["median"], t["direction"], t["direction_count"]) == (pytest.approx(-30.0), "-", 4)


def test_cost_zero_gap_counts_no_direction():
    """If the median is 0 the direction is '0' and the count is the number of paths with a zero gap; a
    non-zero path is not counted 'in the same direction'."""
    contribution = {k: {0: 1.0, 1: 1.0, 2: 1.0} for k in ("E1", "E2a", "E2b")}
    contribution["E3"] = {0: 1.0, 1: 1.0, 2: 5.0}
    b = metrics.cost(contribution)["e3_minus_e1"]
    assert (b["median"], b["direction"], b["direction_count"], b["path_count"]) == (0.0, "0", 2, 3)


def test_cost_four_arms_required_and_paths_must_match():
    missing = {k: v for k, v in CONTRIBUTION.items() if k != "E2b"}
    with pytest.raises(ValueError, match="E2b"):
        metrics.cost(missing)
    shifted = {**CONTRIBUTION, "E3": {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0}}          # no path 4
    with pytest.raises(ValueError, match="paths"):
        metrics.cost(shifted)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.cost({**CONTRIBUTION, "E3": {**CONTRIBUTION["E3"], 2: float("nan")}})
    assert metrics.ARMS == ("E1", "E2a", "E2b", "E3")


def test_side_effects_stay_out_of_the_headline():
    """The revenue flowing through substitution to options outside the test (SIDE EFFECT, K6) is a separate
    key: `e3_minus_e1` and the other headline numbers are **the same** whether the side effect is given or
    not, or changes; the side effect comes back apart in its own gap/median/direction structure."""
    side = {k: {p: 7.0 * (i + 1) * (1 + p) for p in range(5)} for i, k in enumerate(("E1", "E2a", "E2b", "E3"))}
    without = metrics.cost(CONTRIBUTION)
    with_ = metrics.cost(CONTRIBUTION, side_effects=side)
    for key in ("e3_minus_e1", "e2a_minus_e1", "e2b_minus_e1"):
        assert with_[key] == without[key], key
    assert without["side_effects"] is None
    y = with_["side_effects"]
    assert set(y) == {"e3_minus_e1", "e2a_minus_e1", "e2b_minus_e1"}
    assert y["e3_minus_e1"]["path_gaps"] == {p: 7.0 * (4 - 1) * (1 + p) for p in range(5)}
    assert y["e3_minus_e1"]["median"] == pytest.approx(21.0 * 3)
    # discrimination: headline + side effect is a different number; the headline does not include it
    assert with_["e3_minus_e1"]["median"] != pytest.approx(with_["e3_minus_e1"]["median"] + y["e3_minus_e1"]["median"])
    assert with_["e3_minus_e1"]["median"] == pytest.approx(30.0)
    with pytest.raises(ValueError, match="side_effects"):
        metrics.cost(CONTRIBUTION, side_effects={k: v for k, v in side.items() if k != "E1"})


# ---------------------------------------------------------------------------
# The phase definition: from the published season dates
# ---------------------------------------------------------------------------


def test_phase_weeks_from_dates():
    """The diagnosis note's windows (AW24 wave 1: launch 19 August 2024, markdown 2 January 2025, exit 24
    February): the decision 9 December = week 16 from launch; window = the 4 weeks before; phase 1 =
    decision+1 … up to the markdown's full week (week 19 has 3 full-price days, it enters neither); phase 2
    = the markdown's first full week … the exit."""
    ph = metrics.phase_weeks("2024-08-19", "2025-01-02", "2025-02-24", decision="2024-12-09")
    assert ph == Phases(window=(12, 16), phase1=(17, 19), phase2=(20, 27))
    # the decision rule for the season: 3 weeks before the markdown's Monday (AW24: 9 December; the note)
    assert metrics.PHASES["AW24"][1] == ph
    # wave 3 (launch 28 October): decision week 6
    assert metrics.PHASES["AW24"][3] == Phases(window=(2, 6), phase1=(7, 9), phase2=(10, 17))
    assert set(metrics.PHASES) == {"AW24", "SS25"} and all(set(v) == {1, 2, 3} for v in metrics.PHASES.values())


@pytest.mark.data
def test_phase_constants_same_as_the_published_season_table():
    """`PHASES` come from hand-written date constants; they must equal the published `season` table exactly
    (if a constant date drifted the phases would silently measure the wrong week)."""
    from markdown_calendar import source
    con = source.connect()
    try:
        s = con.execute("select season_code::varchar k, wave, launch_date::varchar l, "
                        "markdown_start::varchar i, exit_date::varchar c from season "
                        "where season_code in ('AW24','SS25')").df()
    finally:
        con.close()
    assert len(s) == 6
    for r in s.itertuples():
        assert metrics.PHASES[r.k][int(r.wave)] == metrics.phase_weeks(r.l[:10], r.i[:10], r.c[:10]), r


# ---------------------------------------------------------------------------
# Real data (path 0, AW24)
# ---------------------------------------------------------------------------


# The path 0, AW24 measurement (deterministic; drifts if the definitions change). Arm → (WAPE, phase 1 bias,
# phase 2 bias, tail median c÷t, tail mean |c÷t − 1|); the true phase ÷ window ratio 0.612 / 0.2575 (the
# diagnosis note 0.616 / 0.271).
REAL_AW24 = {"E0": (0.4270, 0.558, 1.206, 1.1753, 1.9000), "E1": (0.2599, 1.202, 1.501, 1.1639, 1.1106),
             "E2a": (0.2339, 1.138, 1.123, 1.1602, 0.5829), "E2b": (0.2342, 1.138, 1.212, 1.5627, 1.6626),
             "E3": (0.0, 1.0, 1.0, 1.0, 0.0)}
REAL_RATIO_AW24 = (0.6120, 0.2575)
# The symmetric companion `|log(c÷t)|` λ0-weighted: the ranking DIFFERS from WAPE's (E2a worse than E1; E2b best)
REAL_SYMMETRIC_AW24 = {"E0": 0.6298, "E1": 0.1946, "E2a": 0.2022, "E2b": 0.1818, "E3": 0.0}
# The true trend's log shares (phase 1, phase 2): the share of the fall on the life component; the product's own curve ≈ 100%
REAL_LOG_SHARE = (1.0123, 0.9994)
MEASURE_TOL = 0.002


@pytest.mark.data
@pytest.mark.slow
def test_real_data_path0_aw24():
    """Path 0, AW24: the cached true trend and the four arms' curves, pinned to the measured numbers.

    Three things to read: (1) E3 is error-free (the measure does not count the error-free as wrong); (2) the
    corrected arms beat E1, E2a and E2b cannot be told apart on the combined WAPE (0.2339 / 0.2342); (3)
    **the tail separates**: in weeks 20+ E2b's error is larger than E1's, three times E2a's, while these
    weeks are 1.4% of the weight; the combined measure does not show it. The learning comes from the cache
    (no new pass)."""
    from markdown_calendar import source

    from life_cycle_curve import curve, exposure
    from life_cycle_curve.records import get_records

    e = referee.trend(0, "AW24")
    k = get_records(0, "AW24")
    con = source.connect()
    try:
        exp = exposure.exposure_table(con, k.records, k.end)
    finally:
        con.close()
    actual = referee.true_curve(e, "AW")
    m = {name: metrics.accuracy(curve.build(name, k, exp), e, actual=actual) for name in ("E0", "E1", "E2a", "E2b")}
    m["E3"] = metrics.accuracy(actual, e, actual=actual)
    for name, (wape, y1, y2, t_median, t_abs) in REAL_AW24.items():
        o = m[name]
        assert o["wape"] == pytest.approx(wape, abs=MEASURE_TOL), name
        assert o["trend_bias"]["phase1"] == pytest.approx(y1, abs=MEASURE_TOL), name
        assert o["trend_bias"]["phase2"] == pytest.approx(y2, abs=MEASURE_TOL), name
        assert o["tail"]["median"] == pytest.approx(t_median, abs=MEASURE_TOL), name
        assert o["tail"]["mean_abs"] == pytest.approx(t_abs, abs=MEASURE_TOL), name
        assert o["phase1_window"]["actual"] == pytest.approx(REAL_RATIO_AW24[0], abs=MEASURE_TOL), name
        assert o["phase2_window"]["actual"] == pytest.approx(REAL_RATIO_AW24[1], abs=MEASURE_TOL), name
        assert o["coverage"]["measured_weight_share"] == pytest.approx(1.0, abs=1e-9), name
    # the tail shows what the combined measure does not
    assert m["E2b"]["tail"]["mean_abs"] > m["E1"]["tail"]["mean_abs"] > m["E2a"]["tail"]["mean_abs"]
    assert m["E2b"]["tail"]["weight_share"] < 0.02 and m["E2b"]["tail"]["n"] == 121
    assert abs(m["E2b"]["wape"] - m["E2a"]["wape"]) < 0.001
    # with the symmetric measure beside it: it does not favour E0 (which partly under-forecasts)
    for name, v in REAL_SYMMETRIC_AW24.items():
        assert m[name]["symmetric_wape"] == pytest.approx(v, abs=MEASURE_TOL), name
    assert m["E0"]["symmetric_wape"] > m["E1"]["symmetric_wape"]
    # The reading to publish: the ranking CHANGES with the measure. E2b beats E1 on both; E2a only on WAPE,
    # worse than E1 on the symmetric one (gap 0.0076: outside the pin band, but the reading is pinned directly too)
    sym = {name: m[name]["symmetric_wape"] for name in ("E1", "E2a", "E2b")}
    wap = {name: m[name]["wape"] for name in ("E1", "E2a", "E2b")}
    assert wap["E2b"] < wap["E1"] and sym["E2b"] < sym["E1"]
    assert wap["E2a"] < wap["E1"] and sym["E2a"] > sym["E1"]
    # decomposition: the TRUTH's make-up (not arm-dependent); the products exact, the log shares sum to 1
    s = metrics.decompose(curve.build("E1", k, exp), e)
    s2 = metrics.decompose(curve.build("E2b", k, exp), e)
    d = m["E1"]
    for phase, key, life, share in (("phase1", "phase1_window", 0.6083, REAL_LOG_SHARE[0]),
                                    ("phase2", "phase2_window", 0.2577, REAL_LOG_SHARE[1])):
        assert math.prod(s[phase]["components"].values()) == pytest.approx(d[key]["actual"], rel=1e-9)
        assert sum(s[phase]["log_share"].values()) == pytest.approx(1.0, rel=1e-9)
        assert s[phase]["components"]["life"] == pytest.approx(life, abs=MEASURE_TOL)
        assert s[phase]["log_share"]["life"] == pytest.approx(share, abs=MEASURE_TOL)
        # this is not E1's error but the truth's make-up: the same number in both arms (by definition, not a finding)
        assert s2[phase]["components"] == s[phase]["components"]
        assert s2[phase]["bias"] != pytest.approx(s[phase]["bias"], abs=0.02)      # the only arm-dependent part
