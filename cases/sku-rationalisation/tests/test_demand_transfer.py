"""`sku_rationalisation.demand_transfer`: the transfer-share estimate on a toy flow (the share is known) and in
the published v4 (`data`).

The toy flow imitates the observed shape of the engine's substitution step: every (store, subcategory, price
segment) group has a few Collection options and one Basic option; every option's day state is in `events` (as
in `source.group_states`). Collection options sell out at random (`sold_out` on the day, then
`out_of_stock`, back `in_stock` some time later). While an option is out of stock the `share` of its daily
demand moves to the group's in-stock options, weighted by their demand (one round); the rest is lost. Demand is
`λ_option × store factor × season(day)`; the season is common to every store. The Basic is either always in
stock or (`basic="replenish"`) sells out itself and is restocked the day after a Collection option in its group
sells out (the same replenishment; the toy of peers whose stock changes with the event in the real data). The
estimator sees the share only through `events` and `sales`.

Ported from the Turkish `tests/test_gecis.py`. The toy's subcategories are the glossary's English names; its
two price segments are `entry` and `mid`.
"""

import numpy as np
import pandas as pd
import pytest

from sku_rationalisation import demand_transfer
from sku_rationalisation.constants import TRANSFER_MIN_EVENTS

COLUMNS = ["subcategory", "share", "event_count", "source"]
# Tolerances: the inflation of λ̂ and r is cleaned inside b(share), the control is balanced peer by peer; on
# toys without a life cycle the pooled estimate (~2,400–4,000 events) is 0.28–0.32 across seeds, mean ~0.30
# (no visible bias) → 0.035. Per subcategory (~1,200 events) the sampling noise is ~0.02–0.025 → 0.05 stays.
POOL_TOLERANCE = 0.035
START = pd.Timestamp("2023-01-02")


def flow(shares: dict[str, float], *, stores: int = 40, days: int = 240, options: int = 4,
         season=None, hazard: float = 0.03, hazard_with_season: bool = False, gap: float = 10.0,
         store_counts: dict[str, int] | None = None, basic: str = "always", basic_factor: float = 1.0,
         basic_hazard: float = 0.08, life: float | None = None, wave: float = 1.0, warm_up: int = 100,
         seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(events, sales): a toy flow in the shape of `source.group_states` and `source.daily_sales`.

    `shares` subcategory → true transfer share; two price segments in every subcategory, `options` Collection
    options + one Basic option per segment. `season(d)` the common demand factor (default 1); `hazard` an
    in-stock option's daily chance of selling out (`hazard_with_season`: in proportion to the season, so the
    events pile up on the days demand rises); `gap` the mean number of days a sold-out option stays empty.
    `store_counts` subcategory → the number of stores that sell it (default all). `basic`: "always" (always in
    stock) or "replenish" (sells out with daily chance `basic_hazard`; restocked the day after a Collection
    option of the group sells out, or after 40 days); `basic_factor` the Basic's demand factor. With `life`
    the Collection options enter chain-wide on the same day, spread over the run (no row before entering), and
    their demand peaks with age (the peak at `life` days, then falling): the peers left in stock fall against
    the segment total. `wave` > 1: for every Collection option chain-wide common 15-day sell-out waves (every
    60 days, shifted by option) with the hazard this many times higher in a wave: the option sells out in many
    stores at once, the control stores' peers take A's demand too. The flow starts `warm_up` days early, those
    days are not published (every option starts in stock; until the gaps settle in-stock sales rise and the
    total falls)."""
    rng = np.random.default_rng(seed)
    T = days + warm_up
    d = np.arange(T)
    s = np.ones(T) if season is None else np.asarray([season(x - warm_up) for x in d], dtype=float)
    event_rows, sales_rows = [], []
    dates = START + pd.to_timedelta(d - warm_up, unit="D")
    entry = np.full(options, -1)
    in_wave = ((d[None, :] + np.arange(options)[:, None] * 60 // max(options, 1)) % 60) < 15   # (option, day)
    if life is not None:
        entry = np.round(np.arange(options) * T / options).astype(int)          # chain-wide entry day
    age = d[None, :] - entry[:, None]
    curve = np.ones((options, T)) if life is None else np.where(
        age >= 0, np.maximum(age / life, 0.05) * np.exp(1 - age / life), 0.0)
    for sub, share in shares.items():
        n_stores = stores if store_counts is None else store_counts.get(sub, stores)
        for seg in ("entry", "mid"):
            ids = [f"{sub}-{seg}-{i}" for i in range(options)] + [f"{sub}-{seg}-B"]
            k = options + 1
            base = rng.uniform(0.8, 2.5, k)
            base[-1] *= basic_factor
            for m in range(n_stores):
                mid = f"M{m + 1:03d}"
                lam_ = base[:, None] * rng.uniform(0.6, 1.4) * s[None, :]          # (k, day)
                lam_[:options] *= curve
                # state: 0 in stock, 1 sold out, 2 out of stock, 3 not yet there; the Basic (last row) always in stock
                state = np.zeros((k, T), dtype=np.int8)
                state[:options][age < 0] = 3
                for i in range(options):
                    st = 0
                    for g in range(max(entry[i], 0), T):
                        if st == 0:
                            h = hazard * (s[g] / s.mean() if hazard_with_season else 1.0)
                            h *= wave if in_wave[i, g] else 1.0
                            if rng.random() < h:
                                state[i, g], st = 1, int(rng.geometric(1 / gap))   # sells out, then empty
                        else:
                            state[i, g] = 2
                            st -= 1
                if basic == "replenish":
                    sold_out = (state[:options] == 1).any(axis=0)
                    empty_days = 0
                    for g in range(T):
                        if empty_days == 0:
                            if rng.random() < basic_hazard:
                                state[-1, g], empty_days = 1, 1
                        elif (g > 0 and sold_out[g - 1]) or empty_days > 40:
                            empty_days = 0                                            # replenished: in stock
                        else:
                            state[-1, g] = 2
                            empty_days += 1
                in_stock = state == 0
                # unmet demand: half on a sold-out day, all on an out-of-stock day
                unmet = lam_ * np.where(state == 1, 0.5, np.where(state == 2, 1.0, 0.0))
                moved = share * unmet.sum(axis=0)                                      # (day,)
                weight = lam_ * in_stock
                total = weight.sum(axis=0)
                received = np.divide(moved * weight, total, out=np.zeros_like(weight), where=total > 0)
                expected = np.where(state == 1, 0.5 * lam_, np.where(in_stock, lam_ + received, 0.0))
                units = rng.poisson(expected)
                for i in range(k):
                    for g in np.flatnonzero(units[i, warm_up:]) + warm_up:
                        sales_rows.append((mid, ids[i], sub, seg, dates[g], int(units[i, g])))
                    line = "Collection" if i < options else "Basic"
                    for g in range(warm_up, T):
                        if state[i, g] == 3:
                            continue
                        event_rows.append((mid, ids[i], line, sub, seg, dates[g],
                                           ("in_stock", "sold_out", "out_of_stock")[state[i, g]]))
    events = pd.DataFrame(event_rows, columns=["store_id", "option_id", "line", "subcategory",
                                               "price_segment", "day", "day_state"])
    sales = pd.DataFrame(sales_rows, columns=["store_id", "option_id", "subcategory", "price_segment",
                                              "day", "units"])
    return events, sales


def _row(p: pd.DataFrame, sub: str) -> pd.Series:
    return p.set_index("subcategory").loc[sub]


def test_recovers_a_known_share():
    """On a flow made with share 0.30 (and 0.15) the estimate is within 0.05 of the truth; each takes its own
    share."""
    events, sales = flow({"T-shirt": 0.30, "Coat": 0.15}, seed=1)
    p = demand_transfer.transfer_share(events, sales)
    assert list(p.columns) == COLUMNS
    assert list(p["subcategory"]) == ["Coat", "T-shirt"]
    print("\n" + p.to_string())
    for sub, true in (("T-shirt", 0.30), ("Coat", 0.15)):
        r = _row(p, sub)
        assert r["source"] == "subcategory" and r["event_count"] >= TRANSFER_MIN_EVENTS
        assert abs(r["share"] - true) < 0.05, (sub, r["share"])
    assert p["event_count"].dtype.kind == "i"


def test_near_zero_without_substitution():
    events, sales = flow({"T-shirt": 0.0, "Coat": 0.0}, seed=2)
    p = demand_transfer.transfer_share(events, sales)
    print("\n" + p.to_string())
    assert (p["source"] == "subcategory").all()
    assert (p["share"].abs() < 0.05).all(), p
    assert ((p["share"] >= 0) & (p["share"] <= 1)).all()


def test_few_events_fall_back_to_the_chain_share():
    """Review Focus: a subcategory with fewer events than `min_events` does not raise, takes the chain's pooled
    share and is marked `source='chain'`; its event count is still reported."""
    events, sales = flow({"T-shirt": 0.30, "Coat": 0.30, "Belt": 0.30},
                         store_counts={"Belt": 2}, seed=3)
    p = demand_transfer.transfer_share(events, sales)
    print("\n" + p.to_string())
    belt = _row(p, "Belt")
    assert 0 < belt["event_count"] < TRANSFER_MIN_EVENTS
    assert belt["source"] == "chain"
    assert (p.loc[p["subcategory"] != "Belt", "source"] == "subcategory").all()
    # the chain share = the pool of every event: if min_events is enough for no subcategory everyone takes it
    everyone = demand_transfer.transfer_share(events, sales, min_events=10**9)
    assert (everyone["source"] == "chain").all() and everyone["share"].nunique() == 1
    assert belt["share"] == everyone["share"].iloc[0]
    assert abs(belt["share"] - 0.30) < 0.05
    assert list(everyone["event_count"]) == list(p["event_count"])
    # threshold 0: every subcategory takes its own share (Belt's noisy own estimate)
    own = demand_transfer.transfer_share(events, sales, min_events=0)
    assert (own["source"] == "subcategory").all()


def test_subcategory_without_events_falls_back_to_the_chain():
    """A subcategory with no event at all (seen only in sales) has a row too: 0 events, the chain share."""
    events, sales = flow({"T-shirt": 0.30, "Coat": 0.30}, seed=4)
    extra = sales[sales["subcategory"] == "Coat"].assign(subcategory="Scarf",
                                                         option_id=lambda x: "S" + x["option_id"])
    p = demand_transfer.transfer_share(events, pd.concat([sales, extra], ignore_index=True))
    scarf = _row(p, "Scarf")
    assert scarf["event_count"] == 0 and scarf["source"] == "chain"


def season(d):
    """A fast rise from 1 to 4 (around day 120)."""
    return 1.0 + 3.0 / (1.0 + np.exp(-(d - 120) / 8.0))


def test_out_of_group_control_removes_the_season():
    """A season in which the whole group rises at once (and the events pile up on the rise) writes no share:
    with no substitution the uncontrolled before/after difference shows a large share, the out-of-group control
    removes it."""
    events, sales = flow({"T-shirt": 0.0, "Coat": 0.0, "Jumper": 0.0}, season=season, hazard_with_season=True,
                         seed=5)
    controlled = demand_transfer.transfer_share(events, sales)
    uncontrolled = demand_transfer.transfer_share(events, sales, control=False)
    print("\n" + controlled.to_string() + "\n" + uncontrolled.to_string())
    assert (controlled["share"] < 0.05).all(), controlled
    assert (uncontrolled["share"] - controlled["share"] > 0.08).all(), uncontrolled   # the season would look like a share


def test_known_share_in_a_season():
    """In the same season a share of 0.30 comes back too (the control removes the season, not the share)."""
    events, sales = flow({"T-shirt": 0.30, "Coat": 0.30, "Jumper": 0.30}, season=season, hazard_with_season=True,
                         seed=6)
    p = demand_transfer.transfer_share(events, sales)
    print("\n" + p.to_string())
    assert (abs(p["share"] - 0.30) < 0.05).all(), p


def test_share_in_a_gappy_group():
    """With half the options empty (long gaps) the estimate stays close to the truth: when A empties, the share
    A took of the other gaps' moved demand goes to the peers too; the dose (U ÷ in-stock demand) carries it."""
    events, sales = flow({"T-shirt": 0.30, "Coat": 0.30, "Jumper": 0.30}, gap=40, seed=20)
    assert (events["day_state"] != "in_stock").mean() > 0.40
    p = demand_transfer.transfer_share(events, sales, min_events=10**9)
    print(f"\n{p['share'].iloc[0]:.3f}")
    assert abs(p["share"].iloc[0] - 0.30) < POOL_TOLERANCE


def _old(e: pd.DataFrame) -> float:
    """The first version's raw estimate: the difference of every peer (those whose stock changes included) ÷
    A's rate."""
    return float((e["n_after"] * (e["peers_after"] - e["peers_before"] * e["ratio"])).sum()
                 / (e["n_after"] * e["rate"] * e["ratio"]).sum())


@pytest.mark.parametrize("share", [0.30, 0.0])
def test_peer_replenished_with_the_event_does_not_bias_the_share(share):
    """The toy of the R8 diagnosis: the group's best-selling Basic sells out itself and is replenished the day
    after a Collection option of the group sells out. Every peer's difference (the first version) takes the
    Basic's return for substitution and inflates the share (even at share 0); stable peers + the dose find the
    truth."""
    events, sales = flow({"T-shirt": share, "Coat": share, "Jumper": share}, basic="replenish", basic_factor=4.0,
                         seed=30)
    e = demand_transfer.event_table(events, sales)
    new, old = demand_transfer.estimate(e), _old(e)
    print(f"\nshare {share}: new {new:.3f}, old {old:.3f}, events {len(e)}")
    assert old - share > 0.20
    assert abs(new - share) < POOL_TOLERANCE


def test_estimate_defined_in_a_group_without_sales():
    """If the group's in-stock sales before are zero the dose counts as 0 (not NaN); the other event sets the
    share."""
    e = pd.DataFrame({"n_after": [5, 5], "stable_before": [2.0, 2.0], "stable_after": [2.2, 2.2],
                      "ratio": [1.0, 1.0], "lost_before": [0.0, 0.0], "group_before": [0.0, 4.0],
                      "lost_after": [0.0, 0.0], "rate": [1.0, 1.0], "peers_after": [3.0, 3.0],
                      "group_after": [3.0, 3.0]})
    p = demand_transfer.estimate(e)
    assert np.isfinite(p) and 0 < p < 1


def test_extreme_control_ratio_drops_the_event(monkeypatch):
    """When a store's traffic jumps tenfold in a day the `ratio` of that store's events measures the jump, not
    the control; those outside [1/3, 3] drop, all the rest are inside the limit."""
    events, sales = flow({"T-shirt": 0.30, "Coat": 0.30, "Jumper": 0.30}, stores=12, seed=40)
    jump = (sales["store_id"] == "M001") & (sales["day"] >= START + pd.Timedelta(days=120))
    sales.loc[jump, "units"] *= 10
    e = demand_transfer.event_table(events, sales)
    assert e["ratio"].between(1 / demand_transfer.RATIO_LIMIT, demand_transfer.RATIO_LIMIT).all()
    limit = demand_transfer.RATIO_LIMIT
    monkeypatch.setattr(demand_transfer, "RATIO_LIMIT", np.inf)
    e_unlimited = demand_transfer.event_table(events, sales)
    assert (e_unlimited["ratio"] > limit).sum() > 0
    assert len(e) < len(e_unlimited)


def test_no_drift_in_a_placebo_window():
    """The placebo in the repo: in windows where A stays in stock for 29 days the stable peer basket does not
    drift against the control (in units of A's demand); the model's residual is ~0 at the true share too. The
    sample is seeded and repeats."""
    events, sales = flow({"T-shirt": 0.30, "Coat": 0.30, "Jumper": 0.30}, seed=20)
    pl = demand_transfer.placebo_table(events, sales, max_windows=5000)
    assert len(pl) > 3000
    assert (pl["n_before"] == demand_transfer.BEFORE_DAYS).all() and (pl["n_after"] == demand_transfer.AFTER_DAYS).all()
    print(f"\n placebo {demand_transfer.placebo_rate(pl):.3f}, residual {demand_transfer.placebo_residual(pl, 0.30):.3f}")
    assert abs(demand_transfer.placebo_rate(pl)) < 0.02
    assert abs(demand_transfer.placebo_residual(pl, 0.30)) < 0.02
    assert demand_transfer.placebo_table(events, sales, max_windows=5000).equals(pl)


def test_life_cycle_breaks_the_total_control():
    """The toy of the review finding: the Collection options enter chain-wide on the same day, over the run,
    and their demand peaks with age. With the segment total (new entrants included) as the control the peers left
    in stock fall against it: the placebo clearly negative, the share down. With the balanced peer-by-peer
    control the placebo is ~0 and the share close to the truth (the remaining downward lean: λ̂ is the last 28
    days' rate and trails demand on the curve)."""
    events, sales = flow({"T-shirt": 0.30, "Coat": 0.30, "Jumper": 0.30}, life=45, options=8, seed=20)
    result = {}
    for k in ("balanced", "total"):
        pl = demand_transfer.placebo_table(events, sales, max_windows=5000, control=k)
        e = demand_transfer.event_table(events, sales, control=k)
        result[k] = (demand_transfer.placebo_rate(pl), demand_transfer.estimate(e),
                     float((e["ratio_total"] / e["ratio"]).mean()))
    print(f"\n{result}")
    assert result["total"][0] < -0.05
    assert abs(result["balanced"][0]) < 0.02
    assert result["balanced"][2] > 1.01                         # the total control above the balanced: entrants
    assert abs(result["balanced"][1] - 0.30) < 0.06
    assert abs(result["balanced"][1] - 0.30) < abs(result["total"][1] - 0.30) - 0.08


def test_chain_wide_sell_out_cleans_the_control_dose():
    """When options sell out together in chain-wide waves the copies in the control stores take A's demand too
    (the control is "treated" as well). `g(share)` cleans this with the copies' own dose: the estimate stays
    close to the truth and above the uncleaned version (`x_control_*` = 0)."""
    events, sales = flow({"T-shirt": 0.30, "Coat": 0.30, "Jumper": 0.30}, wave=15.0, seed=20)
    e = demand_transfer.event_table(events, sales)
    uncleaned = demand_transfer.estimate(e.assign(x_control_before=0.0, x_control_after=0.0))
    print(f"\n{demand_transfer.estimate(e):.3f} (uncleaned {uncleaned:.3f}); control dose rise "
          f"{(e['x_control_after'] - e['x_control_before']).mean():.3f}")
    assert (e["x_control_after"] - e["x_control_before"]).mean() > 0.03
    assert abs(demand_transfer.estimate(e) - 0.30) < POOL_TOLERANCE
    assert demand_transfer.estimate(e) > uncleaned + 0.01


def test_no_stable_peer_no_event():
    """If no peer in the group stays in stock in both windows (here no peer at all) the event does not enter the
    estimate: there is nowhere to read the lift."""
    single_e, single_s = flow({"T-shirt": 0.30}, stores=6, options=1, seed=7)
    single_s = single_s[~single_s["option_id"].str.endswith("-B")]            # single-option groups
    single_e = single_e[~single_e["option_id"].str.endswith("-B")]
    events, sales = flow({"Coat": 0.30}, stores=6, seed=7)
    p = demand_transfer.transfer_share(pd.concat([single_e, events]), pd.concat([single_s, sales]), min_events=0)
    assert (single_e["day_state"] == "sold_out").sum() > 0                   # sell-outs, but no measurable event
    assert _row(p, "T-shirt")["event_count"] == 0
    assert _row(p, "T-shirt")["source"] == "chain"
    assert _row(p, "Coat")["event_count"] > 0


def test_independent_of_input_order():
    events, sales = flow({"T-shirt": 0.30, "Coat": 0.15}, stores=12, seed=8)
    a = demand_transfer.transfer_share(events, sales)
    b = demand_transfer.transfer_share(events.sample(frac=1, random_state=1), sales.sample(frac=1, random_state=2))
    pd.testing.assert_frame_equal(a, b)


def test_empty_events_raise():
    events, sales = flow({"T-shirt": 0.30}, stores=2, seed=9)
    with pytest.raises(ValueError, match="event"):
        demand_transfer.transfer_share(events.iloc[0:0], sales)


# ------------------------------------------------------------------ the published v4


@pytest.mark.data
@pytest.mark.parametrize("season", ["AW24", "SS25"])
def test_real_data_shares(season):
    """The share and event count per subcategory at the decision moment (the comparison with the truth is in
    Task 6)."""
    import time

    from retail_analytics import source as shared_source

    from sku_rationalisation import source
    if not shared_source.DEFAULT_PATH.exists():
        pytest.skip("no v4 data")
    con = shared_source.connect()
    try:
        t = source.decision_day(con, season)
        t0 = time.perf_counter()
        events = source.group_states(con, t)
        sales = source.daily_sales(con, t)
        t1 = time.perf_counter()
        p = demand_transfer.transfer_share(events, sales)
        t2 = time.perf_counter()
        pl = demand_transfer.placebo_table(events, sales)
        t3 = time.perf_counter()
    finally:
        con.close()
    print(f"\n{season} t={t}: reading {t1 - t0:.0f} s, estimate {t2 - t1:.1f} s, placebo {t3 - t2:.1f} s "
          f"({len(pl)} windows, drift {demand_transfer.placebo_rate(pl):.3f}); "
          f"{events['store_id'].nunique()} stores\n" + p.to_string())
    assert list(p.columns) == COLUMNS
    assert set(events["subcategory"]) <= set(p["subcategory"])
    assert ((p["share"] >= 0) & (p["share"] <= 1)).all()
    assert p["event_count"].sum() > 0
    assert abs(demand_transfer.placebo_rate(pl)) < 0.05                  # it was −0.15 with the segment-total control
