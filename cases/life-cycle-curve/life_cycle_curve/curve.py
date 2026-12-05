"""The four curve arms: from the same record table, from published data only (spec §0.2 K3, §3.2).

    e0_raw(k)                 -> the naive path: raw weekly sales
    e1_current(k)             -> the site's current method (`markdown_calendar.learning.life_cycle_curves`)
    e2a_stratified(k, exp)    -> E1's links, from the lowest exposure bin only
    e2b_regression(k, exp)    -> a link per bin, a linear extension to exposure 0
    e2b_diff(k, exp)          -> ablation: the difference of the matched link (`ABLATIONS`)
    e2b_level(k, exp)         -> ablation: the level regression (`ABLATIONS`)
    build(name, k, exp=None)  -> dispatch by arm name (`E3` is not here: `referee`)

All four return **the same schema** as `Learnt.life_cycle` (`COLUMNS`) so they can be injected into the
learnt object directly; E1 is the reference schema (it calls Markdown calendar, it does not re-derive).

**Why four arms.** E0 sees neither the censoring (out-of-stock days) nor the character (weekday × special
day × price): it is the baseline, expected to break. E1 handles both correctly and is still biased: the
substitution flow (demand moving to the option in stock when its siblings sell out) is published as the
receiving cell's normal sales, every link of the chain carries it and the bias **accumulates** (spec F4).
E2a and E2b are two candidates for removing that flow through its published trace (`exposure`); which one
works is the measurement's question, not this module's answer.

**E2a (stratified link).** A link is built only from the matched cell-weeks whose exposure is in the
**lowest bin** in both weeks (`exposure.exposure_bin == 0`): where the flow is least the chain is clean.
If the sample falls below the threshold it falls back to E1's fallback levels (category → line); if that
is still not enough it falls back to **E1's unconstrained link**. The `source` column says which:
`subcategory`/`category`/`line` the stratified link, `e1_*` the E1 fallback, `none` no link (1). The number
of bins and the threshold are ablation parameters (the spec's values by default; `e2a_stratified`).

**E2b (binned link, extension to exposure 0).** The same matched link, used continuously instead of a bin
filter: in every exposure bin the link `Σ M·r(w+1) ÷ Σ M·r(w)`, then per (group, wave, week) an `M`
weighted line is fitted through the bin links and **extended to exposure 0**. **No log is taken per
cell**: the link stays in the ratio-of-sums structure of E1 and E2a. Its difference from E2a in one
sentence: E2a takes the lowest bin, E2b extends from every bin to zero (the links E2a drops carry
information, and the correction does not stop where the exposure saturates). The link is **clipped to
the range of the observed bin links**: the chain does not leave the ratio-of-sums range, positivity is
structural and no link is dropped "because it over-corrected". The three reasons for a fallback are
counted apart (fewer than two bins, below the threshold, a narrow spread). **What it extends:** the trend
of the bin links in the *pair's mean exposure*; the linear answer to "what would the link of a pair with
zero exposure be". If the flow is not linear in the exposure (convex/concave) the extension misses the
bend.

**The two regression forms left behind** (`ABLATIONS`, not main arms; they stay runnable because the
article takes its "why the plain regression is worse than the chain" number from them). The root cause in
both is **taking a log per cell**: `E2b_level` (`log r = β(week) + γ·exposure`) has no cell fixed effect
and lets the composition shift through (in the toy censoring world the curve 29% too low); `E2b_diff`
(`Δlog r = δ(week) + γ·Δexposure`) withstands the composition shift but, since both weeks of a pair must
have positive sales, it selects on the outcome (in the real AW24 51% of the pairs, in the level form 41.6%
of the rows are out) and sees only the change of the flow.

**Unmeasurable exposure.** Rows with `exposure_bin == −1` (exposure NaN: the week row falls on or after
the end) **drop** out of both E2 arms; their count is in `attrs["excluded_unmeasurable"]` (measured 0 on
path 0 / AW24, but the path is not closed).

**Reported counts** (`DataFrame.attrs`): `own_links` (links from the arm's own estimate), `e1_fallback`,
`no_link`; in E2 `excluded_unmeasurable` (rows with unmeasurable exposure) and `broken_pairs` (matched
pairs broken by those rows); in E2a and E2b `bin_count` and `stratified_threshold`; in E2b
`excluded_pairs` (pairs dropped because their bin sold nothing), `clipped_links`, the three separate
fallback reasons (`fallback_few_bins`, `fallback_threshold`, `fallback_narrow_spread`) and
`exposure_coefficient` ((level, group, wave, week) → extension slope); in the two log ablations
`excluded_zero_sales` and `exposure_coefficient` ((level, group, wave) → γ). Two key forms under one name
is a deliberate deviation, handed over to the report task.

A decision module: neither `markdown_calendar.game`, nor `perakende_veri`, nor the measurement side
(`referee`, `metrics`, `game`) is imported; nothing of the hidden truth is read (`tests/test_leak.py`
checks both the AST and the import graph in a fresh interpreter).

**Order.** The groups of a level are visited in the canonical (Turkish) order of their labels
(`ordering.level_key`): the curve table's rows and the coefficient dicts (written to `game.json`) come in
the Turkish edition's order.
"""

import logging

import numpy as np
import pandas as pd
from markdown_calendar import constants as markdown_constants
from markdown_calendar import learning

from life_cycle_curve import constants, ordering
from life_cycle_curve import exposure as exposure_module
from life_cycle_curve.datatypes import Records

LOG = logging.getLogger(__name__)

# The schema of `Learnt.life_cycle` (one to one with Markdown calendar's `learning.life_cycle_curves`)
COLUMNS = ["season_type", "level", "group", "wave", "week", "multiplier", "source"]
LEVELS = learning.LIFE_LEVELS               # subcategory -> category -> line
LINE = markdown_constants.LINE
E1_PREFIX = "e1_"                           # the prefix of the E1 fallback in `source`
NONE = "none"                               # `source` of a week with no link
# Forms that are not main arms, called only from the accuracy grid (not in `constants.ARMS`): the two
# regression forms of E2b tried and left (the article will use both numbers)
ABLATIONS = ("E2b_diff", "E2b_level")
# E2b's extension is defined only if the bins spread over a range worth the name: the spread (weighted
# standard deviation) must be at least this multiple of the extension distance (the mean exposure)
SPREAD_RATIO = 0.1

# The columns the exposure table (E2's input) must carry
_EXPOSURE_COLUMNS = ("cell", "week", "A", "N", "wave", "subcategory", "category", "exposure")


def _canonical(level: str, keys) -> list:
    """(group, wave[, week]) keys of a level in canonical order (the label by `ordering`, the rest by value)."""
    return sorted(keys, key=lambda t: (ordering.level_key(level, t[0]), *t[1:]))


# ---------------------------------------------------------------------------
# Building the curve from links (the same fallback logic as Markdown calendar's chain)
# ---------------------------------------------------------------------------


def _build_curve(records: pd.DataFrame, season_type: str, layers) -> pd.DataFrame:
    """A curve table in the `Learnt.life_cycle` schema from link dicts.

    `layers`: `((label, links), ...)`; tried in order, inside every layer the level chain (subcategory →
    category → line) is walked. `links[level][(group, wave, week)] = link`. The build mirrors
    `learning.life_cycle_curves`: the only difference is that the links come from outside and several
    layers are tried; I(0) = 1, I(w+1) = I(w) · link(w), after the last learnt week it is
    `life_cycle_rate`'s job. The curve length comes from the latest week of every layer's line links, so
    the arms return the same grid."""
    if records.empty:
        return pd.DataFrame(columns=COLUMNS)
    category_of = (records.groupby("subcategory")["category"].agg(lambda s: s.value_counts().index[0])
                   .to_dict())
    length = {}
    for _label, links in layers:
        for (_group, wv, w) in links.get("line", {}):
            length[int(wv)] = max(length.get(int(wv), 0), int(w) + 1)
    groups = {level: _canonical(level, records[[level, "wave"]].drop_duplicates().itertuples(index=False,
                                                                                               name=None))
              for level in ("subcategory", "category")}
    groups["line"] = sorted({(LINE, int(wv)) for wv in records["wave"].unique()})
    rows = []
    for level in LEVELS:
        for group, wv in groups[level]:
            wv = int(wv)
            chain = [(level, group)]
            if level == "subcategory":
                chain += [("category", category_of.get(group)), ("line", LINE)]
            elif level == "category":
                chain += [("line", LINE)]
            value, I = 1.0, [(0, 1.0, level)]
            for w in range(length.get(wv, 0)):
                link_w, source_w = _find_link(layers, chain, wv, w)
                value *= link_w
                I.append((w + 1, value, source_w))
            rows += [(season_type, level, str(group), wv, h, v, src) for h, v, src in I]
    y = pd.DataFrame(rows, columns=COLUMNS)
    y["wave"] = y["wave"].astype(np.int64)
    y["week"] = y["week"].astype(np.int64)
    return y


def _find_link(layers, chain, wave: int, week: int) -> tuple[float, str]:
    """The link from the first filled level of the first layer; if none (1, "none")."""
    for label, links in layers:
        for level, group in chain:
            v = links.get(level, {}).get((group, wave, week))
            if v is not None:
                return float(v), label + level
    return 1.0, NONE


def _link_counts(y: pd.DataFrame, arm: str = "") -> dict:
    """The link counts to report: the arm's own estimate, the E1 fallback, weeks with no link.

    Warns if **no** link came from the arm's own estimate (and the fallback was used): that run's E2
    curve equals E1's and, if silent, the result reads as "the correction made no difference"."""
    k = y.loc[y["week"] > 0, "source"]
    s = {"own_links": int(k.isin(LEVELS).sum()),
         "e1_fallback": int(k.str.startswith(E1_PREFIX).sum()),
         "no_link": int((k == NONE).sum())}
    if arm and s["e1_fallback"] and not s["own_links"]:
        LOG.warning("%s built no link (%d weeks from the E1 fallback): the curve equals E1's",
                    arm, s["e1_fallback"])
    return s


# ---------------------------------------------------------------------------
# Link estimates
# ---------------------------------------------------------------------------


def _pairs(records: pd.DataFrame, selection=None) -> pd.DataFrame:
    """Matched cell pairs (w → w+1): the link arm and the difference regression use the same pairs.

    Mirrors the match rule of `learning.life_cycle_curves`: two consecutive rows of the sorted table are a
    pair if they are two consecutive weeks of the same cell, the weight `M` = the smaller in-stock days
    of the two weeks. If `selection` is given (a boolean array in the order of the record rows) only pairs
    with **both** weeks selected count. If there is an `exposure` column, per pair `dlog` (the log
    difference of the rate; NaN if a week's sales are 0) and `dexposure` are added too."""
    columns = ["cell", "week", "A", "N", "wave", "subcategory", "category"]
    has_exposure = "exposure" in records.columns
    k = records[columns + (["exposure"] if has_exposure else [])].copy()
    k["_selected"] = True if selection is None else np.asarray(selection, dtype=bool)
    k = k.sort_values(["cell", "week"]).reset_index(drop=True)
    cell, week = k["cell"].to_numpy(), k["week"].to_numpy()
    same = (cell[1:] == cell[:-1]) & (week[1:] == week[:-1] + 1)
    if selection is not None:
        s = k["_selected"].to_numpy(bool)
        same = same & s[1:] & s[:-1]
    i = np.flatnonzero(same)
    N, A = k["N"].to_numpy(float), k["A"].to_numpy(float)
    m = np.minimum(N[i], N[i + 1])
    c = pd.DataFrame({
        "week": week[i], "wave": k["wave"].to_numpy()[i],
        "subcategory": k["subcategory"].to_numpy()[i],
        "category": k["category"].to_numpy()[i], "line": LINE, "M": m,
        "num": m * A[i + 1] / N[i + 1], "den": m * A[i] / N[i],
    })
    if has_exposure:
        r0, r1 = A[i] / N[i], A[i + 1] / N[i + 1]
        c["dlog"] = np.log(np.where(r1 > 0, r1, np.nan)) - np.log(np.where(r0 > 0, r0, np.nan))
        ex = k["exposure"].to_numpy(float)
        c["exposure"] = (ex[i] + ex[i + 1]) / 2       # the link's exposure: the mean of the two weeks
        c["dexposure"] = ex[i + 1] - ex[i]
    return c


def _matched_links(records: pd.DataFrame, selection=None, threshold: int = learning.LIFE_THRESHOLD) -> dict:
    """The links of the matched cell chain: `level -> {(group, wave, week): link}`.

    `Σ M·r(w+1) ÷ Σ M·r(w)`, the mirror of Markdown calendar's link computation (there the links are built
    together with the curve, so they cannot be taken separately);
    `tests/test_curve.py::test_matched_link_mirror_reproduces_e1` checks that the unconstrained form
    reproduces E1's output exactly."""
    link = _pairs(records, selection)
    links = {}
    for level in LEVELS:
        t = link.groupby([level, "wave", "week"])[["M", "num", "den"]].sum()
        ok = (t["M"] >= threshold) & (t["num"] > 0) & (t["den"] > 0)
        links[level] = (t["num"] / t["den"])[ok].to_dict()
    return links


def _pooled_links(raw: pd.DataFrame, threshold: int = learning.LIFE_THRESHOLD) -> dict:
    """E0's links: the ratio of the pooled daily rate, no matching.

    Every cell of a group-week is summed (`Σ A ÷ Σ N`) and the link is the ratio of two consecutive weeks.
    When the cell mix changes between weeks (a fast seller sells out and drops from the table, or its
    sales fall to zero in the raw table) the link shifts: this is where E0 breaks."""
    t = raw[["wave", "subcategory", "category", "week", "A", "N"]].copy()
    t["line"] = LINE
    links = {}
    for level in LEVELS:
        g = t.groupby([level, "wave", "week"], sort=True)[["A", "N"]].sum().reset_index()
        g = g.sort_values([level, "wave", "week"]).reset_index(drop=True)
        g["r"] = g["A"] / g["N"].where(g["N"] > 0)
        ahead = g.shift(-1)
        ok = ((g[level] == ahead[level]) & (g["wave"] == ahead["wave"])
              & (ahead["week"] == g["week"] + 1)
              & (g["N"] >= threshold) & (ahead["N"] >= threshold) & (g["r"] > 0) & (ahead["r"] > 0))
        s = g[ok]
        links[level] = {(gr, int(wv), int(w)): float(v) for gr, wv, w, v
                        in zip(s[level], s["wave"], s["week"],
                               ahead["r"][ok].to_numpy() / s["r"].to_numpy())}
    return links


def _dummy_regression(week, weight, y, x, threshold: float) -> tuple[dict, float]:
    """The weighted solution of `y = effect(week) + γ · x`: (the week effects dict, γ).

    The design is week dummies + one continuous column, so the normal equations have a closed form
    (Frisch–Waugh): γ is the weighted covariance demeaned within week ÷ the variance,
    effect(w) = (Σ_w a·y − γ · Σ_w a·x) ÷ Σ_w a. A week whose weight is below `threshold` is not used at
    all. If `x` does not vary within weeks (variance ~0) γ = 0: it is collinear with the dummies and cannot
    be separated."""
    a = np.asarray(weight, float)
    g = pd.DataFrame({"week": np.asarray(week), "n": a, "b": a * np.asarray(y, float),
                      "s": a * np.asarray(x, float)})
    g["sx2"] = g["s"] * np.asarray(x, float)
    g["sxy"] = g["s"] * np.asarray(y, float)
    h = g.groupby("week")[["n", "b", "s", "sx2", "sxy"]].sum()
    h = h[h["n"] >= threshold]
    if h.empty:
        return {}, 0.0
    cov = float(h["sxy"].sum() - (h["s"] * h["b"] / h["n"]).sum())
    var = float(h["sx2"].sum() - (h["s"] ** 2 / h["n"]).sum())
    gamma = cov / var if var > 1e-9 * max(float(h["sx2"].sum()), 1.0) else 0.0
    effect = (h["b"] - gamma * h["s"]) / h["n"]
    return {int(w): float(v) for w, v in effect.items()}, float(gamma)


def _binned_links(exp: pd.DataFrame, bin_count: int = constants.EXPOSURE_BINS,
                  threshold: int = constants.EXPOSURE_THRESHOLD,
                  clip: bool = True) -> tuple[dict, dict, dict]:
    """E2b's links: **a matched link per bin** and a linear extension to exposure 0.

    **No log** is taken per cell — that is what broke the two regression ablations (the composition shift
    in `E2b_level`, the dropping of zero-sales pairs in `E2b_diff`, i.e. selecting on the outcome). Here
    the link stays in the structure of E1 and E2a: in every bin `Σ M·r(w+1) ÷ Σ M·r(w)` (a ratio of sums,
    no division at cell level), then per (group, wave, week) an `M` weighted line is fitted through the bin
    links and **extended to exposure 0**. The difference from E2a is clean: E2a takes the lowest bin, E2b
    extends from every bin to zero — so the links E2a drops carry information too and the correction does
    not stop in weeks where the exposure saturates.

    The bin is cut by equal mass on the **pair's** exposure (the mean of the two weeks). A (group, wave,
    week) link must pass three conditions, otherwise it comes from the E1 fallback, and the condition it
    failed is counted apart (`attrs`):

    - `fallback_few_bins`: fewer than two bins (no line can be fitted),
    - `fallback_threshold`: total matched cell-days below `threshold`,
    - `fallback_narrow_spread`: the bins' `M` weighted exposure spread (standard deviation) is less than
      `SPREAD_RATIO` times the extension distance (`x̄`). As the spread shrinks the slope, and so the
      intercept, grows without bound; the extension is defined only if the bins spread over a range worth
      the name.

    **Clipping** (`clip`, on by default; the controller's decision): the intercept is clipped between the
    smallest and the largest observed bin link. So the link always stays within the range of the observed
    ratios of sums (no unbounded link can accumulate in the multiplicative chain) and its positivity is
    structural — no link is "dropped for not being positive", i.e. no selection on the outcome. The
    number of clipped links is in `clipped_links`. `clip=False` is only for measuring what the clipping
    costs (not an ablation, not an arm): on that path a non-positive intercept is dropped
    (`fallback_not_positive`), because the multiplier must be > 0.

    Returns: (links, (level, group, wave, week) → slope, the counts dict). The slopes come in the
    canonical order of the group labels."""
    c = _pairs(exp)
    info = {"excluded_pairs": 0, "clipped_links": 0, "fallback_few_bins": 0, "fallback_threshold": 0,
            "fallback_narrow_spread": 0}
    if not clip:
        info["fallback_not_positive"] = 0
    links, slopes = {level: {} for level in LEVELS}, {}
    if c.empty:
        return links, slopes, info
    c = c.assign(bin=exposure_module.exposure_bin(c["exposure"], bin_count).to_numpy(),
                 Mx=c["M"] * c["exposure"], pair=1)
    for level in LEVELS:
        b = c.groupby([level, "wave", "week", "bin"])[["M", "Mx", "num", "den", "pair"]].sum()
        valid = (b["num"] > 0) & (b["den"] > 0) & (b["M"] > 0)
        # a pair whose bin drops can never enter a link (all of them sold nothing that week)
        info["excluded_pairs"] += int(b.loc[~valid, "pair"].sum())
        b = b[valid]
        if b.empty:
            continue
        x, y = b["Mx"] / b["M"], b["num"] / b["den"]
        g = pd.DataFrame({"n": 1.0, "S": b["M"], "Sx": b["M"] * x, "Sxx": b["M"] * x * x,
                          "Sy": b["M"] * y, "Sxy": b["M"] * x * y, "y": y})
        t = g.groupby(level=[0, 1, 2]).agg(n=("n", "sum"), S=("S", "sum"), Sx=("Sx", "sum"),
                                           Sxx=("Sxx", "sum"), Sy=("Sy", "sum"),
                                           Sxy=("Sxy", "sum"), low=("y", "min"), high=("y", "max"))
        mean_x = t["Sx"] / t["S"]
        spread = np.sqrt(np.maximum(t["Sxx"] / t["S"] - mean_x ** 2, 0.0))
        den = t["S"] * t["Sxx"] - t["Sx"] ** 2
        slope = np.where(den > 0, (t["S"] * t["Sxy"] - t["Sx"] * t["Sy"]) / den.where(den > 0), 0.0)
        intercept = (t["Sy"] - slope * t["Sx"]) / t["S"]
        few, below = t["n"] < 2, t["S"] < threshold
        narrow = spread < SPREAD_RATIO * mean_x
        info["fallback_few_bins"] += int(few.sum())
        info["fallback_threshold"] += int((~few & below).sum())
        info["fallback_narrow_spread"] += int((~few & ~below & narrow).sum())
        usable = ~(few | below | narrow)
        if clip:
            link = np.clip(intercept, t["low"], t["high"])
            info["clipped_links"] += int((usable & (link != intercept)).sum())
        else:
            link = intercept
            info["fallback_not_positive"] += int((usable & (link <= 0)).sum())
            usable = usable & (link > 0)
        kept = list(zip(t.index[usable], link[usable], slope[usable]))
        for (group, wave, week), v, e in sorted(kept, key=lambda r: (ordering.level_key(level, r[0][0]),
                                                                     r[0][1], r[0][2])):
            links[level][(group, int(wave), int(week))] = float(v)
            slopes[(level, str(group), int(wave), int(week))] = float(e)
    return links, slopes, info


def _canonical_groups(t: pd.DataFrame, level: str):
    """`t.groupby([level, "wave"])` in the canonical order of the group labels (`(key, frame)` pairs)."""
    return sorted(t.groupby([level, "wave"], sort=True),
                  key=lambda kv: (ordering.level_key(level, kv[0][0]), kv[0][1]))


def _diff_links(exp: pd.DataFrame, threshold: int = learning.LIFE_THRESHOLD) -> tuple[dict, dict, dict]:
    """`E2b_diff`'s links: a regression on **the difference of the matched link** (Ruling: the difference
    form).

    Per pair `Δlog r = δ(week) + γ · Δexposure`, weight `M` (the smaller in-stock days of the two weeks, the
    same as E1's link weight); the link `exp(δ(w))`, i.e. the link with the exposure difference fixed at 0.
    The cell goes with the difference: this is where the level form (`_level_links`, ablation) is open to
    the composition shift. It also uses the links E2a drops — high-exposure pairs enter as a **continuous
    covariate**, not dropped by a bin filter.

    Returns: (links, (level, group, wave) → γ, {"excluded_zero_sales": pairs with no log})."""
    c = _pairs(exp)
    measured = c["dlog"].notna() & c["dexposure"].notna()
    links, coefficient = {level: {} for level in LEVELS}, {}
    excluded = {"excluded_zero_sales": int((~measured).sum())}
    c = c[measured]
    if c.empty:
        return links, coefficient, excluded
    for level in LEVELS:
        for (group, wave), p in _canonical_groups(c, level):
            delta, gamma = _dummy_regression(p["week"], p["M"], p["dlog"], p["dexposure"], threshold)
            coefficient[(level, str(group), int(wave))] = gamma
            for w, v in delta.items():
                links[level][(group, int(wave), w)] = float(np.exp(v))
    return links, coefficient, excluded


def _level_links(exp: pd.DataFrame, threshold: int = learning.LIFE_THRESHOLD) -> tuple[dict, dict, dict]:
    """The links of the `E2b_level` ablation: the level regression (`log r` ~ week effect + exposure).

    The first wording of spec §3.2; **not** a main arm (no cell fixed effect, the composition shift passes
    through — `tests/test_curve.py::test_e2b_level_ablation_does_not_withstand_composition_shift`). The
    fifth article's "the plain regression is worse than the chain, and here is why" number comes from it,
    so it stays runnable. The link `exp(β(w+1) − β(w))`."""
    t = exp[["wave", "subcategory", "category", "week", "A", "N", "exposure"]].copy()
    t["line"] = LINE
    t["_logr"] = np.log(t["A"].where(t["A"] > 0) / t["N"].where(t["N"] > 0))
    measured = t["_logr"].notna() & t["exposure"].notna()
    links, coefficient = {level: {} for level in LEVELS}, {}
    excluded = {"excluded_zero_sales": int((~measured).sum())}
    t = t[measured]
    if t.empty:
        return links, coefficient, excluded
    for level in LEVELS:
        for (group, wave), p in _canonical_groups(t, level):
            beta, gamma = _dummy_regression(p["week"], p["N"], p["_logr"], p["exposure"], threshold)
            coefficient[(level, str(group), int(wave))] = gamma
            for w, b in beta.items():
                if w + 1 in beta:
                    links[level][(group, int(wave), w)] = float(np.exp(beta[w + 1] - b))
    return links, coefficient, excluded


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


def e0_raw(k: Records) -> pd.DataFrame:
    """E0 — the naive path: raw weekly sales (no in-stock/out-of-stock split, no character division)."""
    y = _build_curve(k.raw, k.season[:2], (("", _pooled_links(k.raw)),))
    y.attrs.update(_link_counts(y))
    return y


def e1_current(k: Records) -> pd.DataFrame:
    """E1 — the site's current method: `markdown_calendar.learning.life_cycle_curves` as it is.

    Not re-derived; the arm stands for "the site as it is today", so Markdown calendar's own code is called
    (a rewrite would make the comparison meaningless)."""
    y = learning.life_cycle_curves(k.records, k.season[:2])
    y.attrs.update(_link_counts(y))
    return y


def e2a_stratified(k: Records, exp: pd.DataFrame, bin_count: int = constants.EXPOSURE_BINS,
                   threshold: int = constants.EXPOSURE_THRESHOLD) -> pd.DataFrame:
    """E2a — links from the lowest exposure bin only; below the threshold it falls back to E1's fallbacks.

    `bin_count` and `threshold` are **ablation parameters** (Ruling: measure, do not tune): the defaults are
    the spec's values (`EXPOSURE_BINS = 4`, `EXPOSURE_THRESHOLD = 200`) and the headline arm runs with them;
    the accuracy grid reports the {2, 4} × {200, 50} grid side by side. The values used stay in `attrs` so
    the report row can label them."""
    _check_exposure(k, exp)
    d = exposure_module.exposure_bin(exp["exposure"], bin_count)
    layers = (("", _matched_links(exp, d.to_numpy() == 0, threshold)),
              (E1_PREFIX, _matched_links(k.records)))
    y = _build_curve(k.records, k.season[:2], layers)
    y.attrs.update(_link_counts(y, "E2a"), excluded_unmeasurable=int((d < 0).sum()),
                   bin_count=int(bin_count), stratified_threshold=int(threshold))
    return y


def e2b_regression(k: Records, exp: pd.DataFrame, bin_count: int = constants.EXPOSURE_BINS,
                   threshold: int = constants.EXPOSURE_THRESHOLD, clip: bool = True) -> pd.DataFrame:
    """E2b — a matched link per bin, a linear extension to exposure 0 (`_binned_links`).

    `bin_count` and `threshold` are the same ablation parameters as E2a's, with the same defaults; `clip`
    turns the clipping off (only to measure what the clipping costs, `_binned_links`)."""
    return _exposure_arm(k, exp, lambda t: _binned_links(t, bin_count, threshold, clip), "E2b",
                         bin_count=int(bin_count), stratified_threshold=int(threshold))


def e2b_diff(k: Records, exp: pd.DataFrame) -> pd.DataFrame:
    """The `E2b_diff` **ablation** — the difference of the matched link: `Δlog r` ~ week effect +
    `Δexposure`.

    It withstands the composition shift (the cell goes with the difference) but, since both weeks of a
    pair must have positive sales, it **selects on the outcome**: cells whose sales fall to zero in late
    weeks drop, the pairs left are the good sellers, the curve fades more slowly than it should (in the
    real AW24 51% of the pairs dropped). It also sees only the **change** of the flow, not its level."""
    return _exposure_arm(k, exp, _diff_links, "E2b_diff")


def e2b_level(k: Records, exp: pd.DataFrame) -> pd.DataFrame:
    """The `E2b_level` **ablation** — the level regression: `log r` ~ week effect + exposure.

    The first wording of spec §3.2; with no cell fixed effect the composition shift passes through."""
    return _exposure_arm(k, exp, _level_links, "E2b_level")


def _exposure_arm(k: Records, exp: pd.DataFrame, estimate, arm: str, **label) -> pd.DataFrame:
    """The common body of the E2b forms: exclude the unmeasurable exposure, build the links, fall back to
    E1.

    `estimate` returns (links, coefficient, info); `info` holds the arm's own counts (into `attrs`).
    `broken_pairs`: the matched pairs **broken** because a row with unmeasurable exposure dropped (the
    link-side cost of dropping rows; 0 and not computed if there is no unmeasurable row)."""
    _check_exposure(k, exp)
    d = exposure_module.exposure_bin(exp["exposure"])
    unmeasurable = int((d < 0).sum())
    measured = exp[d.to_numpy() >= 0]
    broken = len(_pairs(exp)) - len(_pairs(measured)) if unmeasurable else 0
    links, coefficient, info = estimate(measured)
    layers = (("", links), (E1_PREFIX, _matched_links(k.records)))
    y = _build_curve(k.records, k.season[:2], layers)
    y.attrs.update(_link_counts(y, arm), excluded_unmeasurable=unmeasurable,
                   broken_pairs=int(broken), exposure_coefficient=coefficient, **info, **label)
    return y


def build(name: str, k: Records, exp: pd.DataFrame | None = None, **options) -> pd.DataFrame:
    """A curve table from an arm name (`constants.ARMS` + `ABLATIONS`; the `E3` oracle curve is in
    `referee`).

    `options` go to the arm's maker (E2a's ablation parameters `bin_count`, `threshold`); an option given
    to an arm with no parameters raises `TypeError`."""
    if name == "E0":
        return e0_raw(k, **options)
    if name == "E1":
        return e1_current(k, **options)
    if name in ("E2a", "E2b", *ABLATIONS):
        if exp is None:
            raise ValueError(f"{name} needs the exposure table (`exposure.exposure_table`)")
        maker = {"E2a": e2a_stratified, "E2b": e2b_regression, "E2b_diff": e2b_diff,
                 "E2b_level": e2b_level}[name]
        return maker(k, exp, **options)
    if name == "E3":
        raise ValueError("the E3 oracle curve is made in `referee.e3_oracle`; `curve` builds curves from "
                         "published data only")
    raise ValueError(f"unknown arm {name!r}; `curve`'s arms: E0, E1, E2a, E2b "
                     f"(ablation: {', '.join(ABLATIONS)})")


def _check_exposure(k: Records, exp: pd.DataFrame) -> None:
    """The E2 arms rely on the exposure table being **one to one** with the record rows."""
    missing = [s for s in _EXPOSURE_COLUMNS if s not in exp.columns]
    if missing:
        raise ValueError(f"columns missing from the exposure table: {missing}")
    if len(exp) != len(k.records):
        raise ValueError(f"the exposure table is not on the same rows as the records: "
                         f"{len(exp)} ≠ {len(k.records)}")
    # E2a's bin filter works by position: if the order shifted, wrong links would be built silently
    for s in ("cell", "week"):
        if not np.array_equal(exp[s].to_numpy(), k.records[s].to_numpy()):
            raise ValueError(f"the exposure table's {s} order is not the records'")
