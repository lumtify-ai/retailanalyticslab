"""The calling lists and the money a list reaches. They do not read the referee; if the referee's columns are there, they only count."""

from __future__ import annotations

import numpy as np
import pandas as pd

#: name → what the report and the demo call it
LIST_NAME = {
    "rule_longest": "180+ days, longest silent first",
    "rule_spend": "180+ days, biggest spender first",
    "threshold120_spend": "120+ days, biggest spender first",
    "threshold90_spend": "90+ days, biggest spender first",
    "spend": "spend only",
    "tree": "probability only (trees)",
    "silence_x": "silence x spend",
    "rhythm_x": "rhythm x spend",
    "classic_x": "classic model x spend",
    "logistic_x": "logistic x spend",
    "tree_x": "trees x spend",
    "knowing_x": "knowing the outcome",
}
_THRESHOLD = "threshold"


def rank(d: pd.DataFrame, name: str) -> np.ndarray:
    """The list's ranking score; the larger comes first. −inf for a customer who cannot be on the list."""
    net, s = d.net.to_numpy(float), d.silence.to_numpy(float)
    if name == "rule_longest":
        return np.where(s >= 180, s, -np.inf)
    if name == "rule_spend":
        return np.where(s >= 180, net, -np.inf)
    if name.startswith(_THRESHOLD):
        return np.where(s >= int(name[len(_THRESHOLD):].split("_")[0]), net, -np.inf)
    if name == "spend":
        return net
    if name == "tree":
        return d.tree.to_numpy(float)
    y = name.removesuffix("_x")
    factor = d.absent.to_numpy(float) if y == "knowing" else d[y].to_numpy(float)
    return factor * net


def pick(d: pd.DataFrame, name: str, n: int) -> np.ndarray:
    """The row positions of the first n customers. On a tie the smaller customer number first (`d` is in the order of `no`)."""
    p = rank(d, name)
    i = np.argsort(-p, kind="stable")[:n]
    return i[np.isfinite(p[i])]


def measure(d: pd.DataFrame, i: np.ndarray) -> dict:
    s = d.iloc[i]
    g, k = s[s.absent == 1], s[s.absent == 0]
    o = {"people": len(s), "absentees": len(g), "absentees_net": float(g.net.sum()), "came_back": len(k),
         "came_back_later": float(k.later_net.sum()), "came_back_mean": float(k.later_net.mean()) if len(k) else 0.0,
         "silence": float(s.silence.median()), "visits": float(s.visits.mean())}
    if "churned" in s:
        b, y = s.churned.to_numpy(bool), s.will_churn.to_numpy(bool)
        gm, no_card = s.absent.to_numpy(bool), s.came_without_card.to_numpy(bool)
        o |= {"r_churned": int(b.sum()), "r_churned_net": float(s.net[b].sum()),
              "r_absent_will_churn": int((gm & ~b & y).sum()), "r_absent_stayed": int((gm & ~b & ~y).sum()),
              "r_absent_no_card": int((gm & no_card).sum())}
    return o


def break_even(absent: int, came_back: int, return_net: float, margin: float, voucher: float) -> float:
    """The share of the customers who would not come that has to come back for the campaign to pay for itself.

    The voucher also goes to those who would have come back anyway (came_back · voucher is wasted); each extra customer who comes back
    leaves return_net · margin − voucher.
    """
    gain = return_net * margin - voucher
    return float("inf") if gain <= 0 or not absent else came_back * voucher / (absent * gain)


def control(absent: np.ndarray, group: int, draws: int, seed: int) -> dict:
    """The come-back share of `group` customers set aside from the list at random: how much it moves even with no campaign."""
    back = 1 - np.asarray(absent, float)
    r = np.random.default_rng(seed)
    p = np.array([(lambda j: back[j].mean() - (back.sum() - back[j].sum()) / (len(back) - group))(
        r.choice(len(back), group, replace=False)) for _ in range(draws)])
    return {"share": float(back.mean()), "group": group, "draws": draws, "low": float(np.quantile(p, .025)),
            "high": float(np.quantile(p, .975))}
