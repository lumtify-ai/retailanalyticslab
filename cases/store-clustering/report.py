"""EVERY number the Store Clustering series (6 articles, `/store-clustering/store-grouping/`) will publish is
printed from here (v4).

    cd cases\\store-clustering
    ..\\..\\.venv\\Scripts\\python -m store_clustering.game          # output/result.json, clusters.json
    ..\\..\\.venv\\Scripts\\python scenarios.py                      # the demo JSON
    ..\\..\\.venv\\Scripts\\python report.py > output\\report.txt
    ..\\..\\.venv\\Scripts\\python report.py --draft                 # a format check with a stale run

Standing rule: a new number is added here before it goes into an article; the shared number check (`cd
cases\\store-clustering && ..\\..\\.venv\\Scripts\\python -m retail_analytics.number_check --articles
..\\..\\site\\src\\content\\article\\store-clustering\\store-grouping --report output\\report.txt`) checks
that every number in the articles appears in this output. The numbers are printed in English (comma
thousands, point decimals, `12.3%`, `−0.32`). Invented numbers are forbidden; values set by hand for the
narrative are only in NARRATIVE ASSUMPTIONS. Calendar dates appear in the report (traceability); the
articles print no dates or years.

Sections (`SECTIONS`, in this order; spec §5). Each headline question (spec §5) is a single `QUESTION n ·
…` line in its section (the answer from the printed values):

    DATA                   scope (candidates, clustered, new), those left out, the windows
    RULE                   the K1–K4 groups, the revenue thresholds, the region × grade table
    FEATURES               families, columns, weighting, filling; the "how many ways" arithmetic
    ML                     the candidate table, the k and recommendation rules, the null silhouette, the
                           stability-first explanation (R9), the profile, the clusters that go to Initial
                           Allocation (QUESTION 7)
    REFEREE                ARI/AMI/purity, the metro split, crosstabs, segment purity (QUESTIONS 1, 2)
    STABILITY              between years, bootstrap, subsample, K2/K3 between years (QUESTION 5)
    NEW STORE              leave-one-out 5-NN and centroid (R10), static rules, the two real new stores
                           (QUESTION 6)
    ABLATION               S1–S5, S1 + scale, S1 in stock, column-proportional weighting (R7) (QUESTIONS 3, 4)
    STORY                  the scene, the lesson items, the referee verification, the alternative
    DEMO                   15 combinations
    NARRATIVE ASSUMPTIONS
    CONSERVATION

The report is first written to a buffer; if the conservation does not hold or an input is missing or stale
(no `result.json`; not written with today's package code or v4 file; `clusters.json` or the demo file not
the same as produced from `result.json`) not a single line goes to stdout, the message goes to stderr, the
exit code is 1. `--draft` prints with a stale or missing input (`result.json` is still needed) and lists
what is missing at the end (exit code 2; this output cannot be a source for the articles). Every
difference and ratio printed is computed from the printed operands (`shown`, `diff`, `ratio`); every
one-decimal difference is the two-decimal difference rounded once (`diff1`): one value for one quantity.
No measured time is printed: two runs with the same input are byte for byte the same. This file does not
read the data or run the clustering.

Reading notes: the metrics with the referee (ARI, AMI, purity, segment hit) enter no choice, they measure
afterwards. ARI 1 is a perfect match, 0 the random level. If the recommendation's clusters coincide with
the hidden segment one to one, "the hit on the own sales cluster" and "the segment hit" are the same
number.

Order: every list sorted here (counts at equal size, regions, the most volatile stores, the new stores'
assignment) sorts by the case's canonical keys (`store_clustering.ordering`): the Turkish report's order.
"""

import argparse
import contextlib
import io
import json
import math
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import scenarios
from store_clustering import features, game, ordering, rules

ROOT = Path(__file__).resolve().parent
RESULT = game.RESULT
CLUSTERS = game.CLUSTERS

NARRATIVE_ASSUMPTIONS = {
    "volume_grades": "the volume grade shares: A the first 20%, B the next 30%, C the remaining 50% (a narrative "
                     "assumption set as Lumoda's current rule; spec §4.1)",
    "cast": "the Istanbul stores are Ali's, the Anatolian stores Veli's (allocator); Pelin planner; Pars the analyst who "
            "opens up the data (the series' cast)",
    "smallest_cluster": "the smallest cluster has at least 3 stores: no plan group smaller than three stores is set up "
                        "(an assumption set as a business constraint)",
    "history_threshold": "a store with less than 26 selling weeks of history counts as new (the executor's threshold)",
}
REVENUE_LIKENESS = 0.5    # "a partition like revenue": ARI with K2 at least this and larger than the ARI with the hidden segment
SEGMENT_NAMES = ("anatolian_family", "metro_young", "metro_premium", "warm_coast", "cold_climate")


# ---------------------------------------------------------------------------
# Format
# ---------------------------------------------------------------------------

def _none(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _is_zero(text: str) -> bool:
    return text.lstrip("-").replace(".", "").replace(",", "").strip("0") == ""


def s(x, decimals: int = 0) -> str:
    """An English number: 1,234,567 · 0.55 · −3.2 (a negative that rounds to zero has no sign)."""
    if _none(x):
        return "—"
    if isinstance(x, int) and not isinstance(x, bool) and decimals == 0:
        text = f"{x:,}"                                  # a whole number is printed whole (no floating point for big numbers)
    else:
        text = f"{shown(x, decimals):,.{decimals}f}"     # half up (`shown`): printed = `shown`
    if _is_zero(text):
        text = text.lstrip("-")
    return text.replace("-", "−")


def y(x, decimals: int = 1) -> str:
    """A percentage, x a ratio: 0.123 → 12.3%; negative → −3.2%."""
    if _none(x):
        return "—"
    return pct(100 * float(x), decimals)


def pct(x, decimals: int = 1) -> str:
    """A percentage, x already a percentage: 65.102 → 65.1%."""
    if _none(x):
        return "—"
    body = s(abs(float(x)), decimals)
    return ("−" if x < 0 and not _is_zero(body) else "") + body + "%"


def signed(x, decimals: int = 0) -> str:
    """A signed number: +1.23 · −0.32 · 0.00."""
    text = s(x, decimals)
    return text if text.startswith("−") or text == "—" or _is_zero(text) else "+" + text


def try_(x) -> str:
    """Whole TRY and million TRY: TRY 116,405,702 (TRY 116.4 million)."""
    return "—" if _none(x) else f"TRY {s(x)} (TRY {s(float(x) / 1e6, 1)} million)"


def shown(x, decimals: int = 0) -> float:
    """The value `s(x, decimals)` prints (half up, in decimal arithmetic)."""
    q = Decimal(1).scaleb(-decimals)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def diff(a, b, decimals: int = 0) -> float:
    """b − a, both as printed with `decimals` places."""
    return shown(shown(b, decimals) - shown(a, decimals), decimals)


def one_decimal(x2) -> float:
    """A two-decimal value rounded once, half away from zero (in decimal arithmetic)."""
    return float(Decimal(f"{float(x2):.2f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def diff1(a, b) -> float:
    """b − a, one decimal: the two-decimal difference (`diff(a, b, 2)`) rounded once. The two-decimal and the
    one-decimal form of one quantity are one value in the report; it is not the difference of one-decimal
    levels."""
    return one_decimal(diff(a, b, 2))


def ratio(a, b, decimals_a: int = 0, decimals_b: int = 0) -> float | None:
    """a / b, both as printed."""
    den = shown(b, decimals_b)
    return shown(a, decimals_a) / den if den else None


def count_share(n: int, d: int) -> str:
    """A count and its percentage: 55/67 (82.1%)."""
    return f"{n}/{d} ({y(n / d)})" if d else f"{n}/{d}"


def share(x) -> str:
    """A share (0–1) as a one-decimal percentage: 0.0371 → 3.7%."""
    return y(x, 1)


def points(a, b) -> str:
    """b − a in percentage points, one decimal (the difference of two-decimal percentages rounded once)."""
    return f"{signed(diff1(100 * float(a), 100 * float(b)), 1)} pts"


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def sub(text: str) -> None:
    print(f"\n--- {text} ---")


def question(n: int, text: str) -> None:
    print(f"QUESTION {n} · {text}")


def buffered(body) -> tuple[int, str]:
    """Runs `body()` with stdout buffered: (0, text) or, if the conservation breaks, (1, "") and the message to
    stderr."""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            body()
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1, ""
    return 0, buffer.getvalue()


def conservation(checks: list[tuple[str, bool]]) -> int:
    """Every check must hold; those that do not raise AssertionError with their names. Returns: the number of
    checks."""
    if not checks:
        raise AssertionError("conservation: no check at all")
    failed = [name for name, ok in checks if not bool(ok)]
    if failed:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(failed))
    return len(checks)


def stirling2(n: int, k: int) -> int:
    """The number of ways to split n items into k non-empty groups (the Stirling number of the second kind)."""
    return sum((-1) ** i * math.comb(k, i) * (k - i) ** n for i in range(k + 1)) // math.factorial(k)


def scientific(n: int) -> str:
    """A big whole number's approximate value: 5.6 × 10⁴⁴ (the exponent in superscript; the exponent does not
    enter the number check)."""
    exponent = len(str(n)) - 1
    body = s(n / 10 ** exponent, 1)
    sup = str(exponent).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{body} × 10{sup}"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class Data:
    result: dict
    clusters: dict | None
    demo_file: dict | None
    draft: bool = False
    demo_bytes: int | None = None
    missing: list[str] = field(default_factory=list)


def _json(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def prepare(result_path: Path = RESULT, clusters_path: Path = CLUSTERS, demo_path: Path = scenarios.TARGET,
            draft: bool = False, code: str | None = None, fingerprint: list | None = None) -> Data:
    """Reads the inputs and checks their identities. In the final mode a stale / missing input is a
    `RuntimeError`; in the draft it is written to `Data.missing`. `result.json` is needed in both modes."""
    result = _json(result_path)
    if result is None:
        raise RuntimeError(f"{result_path} does not exist: first `python -m store_clustering.game`")
    code = game.code_digest() if code is None else code
    fingerprint = game.data_fingerprint() if fingerprint is None else fingerprint
    problems = []
    if result.get("version") != game.RECORD_VERSION:
        problems.append(f"result.json record version {result.get('version')} (expected {game.RECORD_VERSION})")
    if result.get("code") != code:
        problems.append("result.json was not written with today's package code (first python -m store_clustering.game)")
    if result.get("data_fingerprint") != fingerprint:
        problems.append("result.json was not written with today's v4 file")
    clusters = _json(clusters_path)
    if clusters is None:
        problems.append(f"{Path(clusters_path).name} does not exist")
    demo = _json(demo_path)
    if demo is None:
        problems.append(f"{Path(demo_path).name} does not exist (first scenarios.py)")
    if problems and not draft:
        raise RuntimeError("an input missing or stale:\n  " + "\n  ".join(problems))
    return Data(result=result, clusters=clusters, demo_file=demo, draft=draft, missing=problems,
                demo_bytes=Path(demo_path).stat().st_size if demo is not None else None)


# ---------------------------------------------------------------------------
# Shortcuts
# ---------------------------------------------------------------------------


def scope(v) -> list[dict]:
    return v.result["data"]["scope"]


def clustered(v) -> list[str]:
    return [r["store_id"] for r in scope(v) if r["clusterable"]]


def new_stores(v) -> list[dict]:
    return [r for r in scope(v) if r["new"]]


def store(v, m: str) -> dict:
    return next(r for r in scope(v) if r["store_id"] == m)


def recommendation(v) -> dict:
    return v.result["ml"]["recommendation"]


def method_name(m: str) -> str:
    return {"kmeans": "k-means", "ward": "Ward"}.get(m, m)


def family_name(a: str) -> str:
    return {"S1": "S1 sales mix", "S2": "S2 mix + size + season", "S4": "S4 assortment-adjusted S2",
            "S5": "S5 S2 + scale", "S1+scale": "S1 + scale", "S1_in_stock": "S1 in stock (assortment-adjusted mix)"
            }.get(a, a)


def short_name(a: str) -> str:
    return {"S1+scale": "S1 + scale", "S1_in_stock": "S1 in stock"}.get(a, a)


def recommendation_name(v) -> str:
    o = recommendation(v)
    return f"{o['family']} {method_name(o['method'])} k = {o['k']}"


def sizes(b) -> str:
    return "/".join(str(int(x)) for x in b)


def tally(label: dict, ids) -> dict:
    out: dict = {}
    for m in ids:
        out[label[m]] = out.get(label[m], 0) + 1
    return out


def tally_text(c: dict, keys=None) -> str:
    if keys is None:
        rank = ordering.label_ranks(c)
        keys = sorted(c, key=lambda a: (-c[a], rank[a]))
    return " · ".join(f"{a} {c[a]}" for a in keys if a in c)


def candidate_row(v, family, method, k) -> dict:
    return next(r for r in v.result["ml"]["candidate_table"]
                if r["family"] == family and r["method"] == method and r["k"] == k)


def _table(headings: list[str], rows: list[list[str]]) -> None:
    width = [max(len(b), *(len(r[i]) for r in rows)) if rows else len(b) for i, b in enumerate(headings)]
    print("  " + "  ".join(b.ljust(g) for b, g in zip(headings, width)))
    for r in rows:
        print("  " + "  ".join(c.ljust(g) for c, g in zip(r, width)))


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def data_section(v, ek) -> None:
    d = v.result["data"]
    cl = clustered(v)
    new = new_stores(v)
    print(f"  decision day {d['decision_day']} (SS25's first Collection decision day; launch Monday {d['launch']})")
    print("  store table: " + " · ".join(f"{t} {n}" for t, n in d["type_counts"].items()))
    print(f"  physical (Mall and High Street) stores: {d['physical']}; the outlet is a group of its own (not clustered), "
          "online out of scope")
    for r in d["excluded"]:
        print(f"  out of scope: {r['store_id']} {r['name']} ({r['reason']}; opening {r['opening']}"
              + (f", closing {r['closing']})" if r["closing"] else ")"))
    print(f"  candidate stores (scope): {len(scope(v))} = clustered {len(cl)} + new {len(new)} "
          f"(new: less than {d['history_weeks_threshold']} selling weeks of history)")
    for r in new:
        print(f"  new store {r['store_id']} {r['name']} ({r['city']}, {r['region']}, {r['type']}, "
              f"{s(r['area_sqm'])} m²): {r['history_weeks']} selling weeks")
    met = [m for m in cl if store(v, m)["metro"]]
    city = tally({m: store(v, m)["city"] for m in met}, met)
    print(f"  {len(cl)} clustered stores: metro {len(met)} ({tally_text(city)}) · non-metro "
          f"{len(cl) - len(met)}; Istanbul {sum(store(v, m)['istanbul'] for m in cl)}, Anatolia (outside Istanbul) "
          f"{len(cl) - sum(store(v, m)['istanbul'] for m in cl)}")
    print(f"  among the clustered stores regions {len({store(v, m)['region'] for m in cl})}, cities "
          f"{len({store(v, m)['city'] for m in cl})}; type: "
          + tally_text(tally({m: store(v, m)["type"] for m in cl}, cl)))
    start, end = d["feature_window"]
    print(f"  feature window {start} … {end} (the 104 completed weeks before the decision day; the decision week is not read)")
    kp = d["calibration_feature_window"]
    print(f"  the calibration season's decision day {kp['decision_day']} (in Initial Allocation the cluster share's setting "
          f"is chosen with this day's clusters): feature window {kp['start']} … {kp['end']} ({kp['weeks']} weeks); the data "
          f"starts on {kp['first_sale']}, {kp['data_weeks']} completed weeks of the window carry data")
    rs, rend = d["revenue_window"]
    print(f"  revenue window {rs} … {rend} (the 12 months before the decision day)")
    ek += [("DATA: scope = clustered + new", len(scope(v)) == len(cl) + len(new)),
           ("DATA: ids unique", len({r["store_id"] for r in scope(v)}) == len(scope(v))),
           ("DATA: physical = scope + excluded", d["physical"] == len(scope(v)) + len(d["excluded"]))]


def rule_section(v, ek) -> None:
    kr = v.result["rule"]
    e = kr["labels"]
    cl = clustered(v)
    new = [r["store_id"] for r in new_stores(v)]
    n = len(cl)
    k1 = tally(e["k1"], cl)
    print(f"  K1 region (the published region): {len(k1)} groups: {tally_text(k1)} (clustered {n})")
    k2 = tally(e["k2"], cl)
    print(f"  K2 sales volume grade (the last 12 months' net revenue, ranked): A the first {y(kr['fractions']['A'], 0)} → "
          f"{k2.get('A', 0)}, B the next {y(kr['fractions']['B'], 0)} → {k2.get('B', 0)}, C the rest → {k2.get('C', 0)}")
    print(f"    thresholds: A ≥ {try_(kr['thresholds']['A'])} · B ≥ {try_(kr['thresholds']['B'])}")
    revenue = kr["net_revenue"]
    c = sorted(revenue[m] for m in cl)
    med = (c[(n - 1) // 2] + c[n // 2]) / 2
    print(f"    the clustered stores' net revenue: lowest {try_(c[0])} · median {try_(med)} · highest {try_(c[-1])}")
    for m in kr["annualised_short"]:
        r = store(v, m)
        print(f"    a history shorter than 12 months annualised: {m} {r['name']} ({r['history_weeks']} selling weeks) → "
              f"{try_(revenue[m])}, grade {e['k2'][m]}")
    for m in new:
        info = f"annualised revenue for information only: {try_(revenue[m])}" if revenue[m] else "no sales by the decision day"
        print(f"    a new store does not enter the ranking, gets C: {m} ({info})")
    regions = sorted(k1, key=lambda b: (-k1[b], ordering.key("region", b)))
    rows = []
    for b in regions:
        ms = [m for m in cl if e["k1"][m] == b]
        sc = tally(e["k2"], ms)
        rows.append([b, str(len(ms))] + [str(sc.get(x, 0)) for x in "ABC"])
    sub("region × sales volume grade (clustered stores)")
    _table(["region", "stores", "A", "B", "C"], rows)
    ist = [m for m in cl if store(v, m)["istanbul"]]
    si = tally(e["k2"], ist)
    print(f"  Istanbul {len(ist)} stores: A {si.get('A', 0)} · B {si.get('B', 0)} · C {si.get('C', 0)}")
    k3 = tally(e["k3"], cl)
    print(f"  K3 region × sales volume grade (a cell with fewer than {kr['k3_min']} stores merges with the neighbouring "
          f"grade): {len(k3)} groups: {tally_text(k3)}")
    k4 = tally(e["k4"], cl)
    print(f"  K4 location (metro or the city's climate class; a holiday resort warm coast): {len(k4)} groups: {tally_text(k4)}")
    for m in new:
        print(f"  new store {m}: K1 {e['k1'][m]} · K2 {e['k2'][m]} · K3 {e['k3'][m]} · K4 {e['k4'][m]}")
    na, nb = int(math.floor(kr["fractions"]["A"] * n + 0.5)), int(math.floor(kr["fractions"]["B"] * n + 0.5))
    ek += [("RULE: K1–K4 on every store of the scope", all(set(e[x]) == {r["store_id"] for r in scope(v)}
                                                          for x in game.RULES)),
           ("RULE: K2 = A/B half up, C the rest", (k2.get("A", 0), k2.get("B", 0)) == (na, nb)),
           ("RULE: a new store C", all(e["k2"][m] == "C" for m in new)),
           ("RULE: the A threshold > the B threshold", kr["thresholds"]["A"] > kr["thresholds"]["B"]),
           ("RULE: the K3 label's region is the store's K1, its grades include the store's K2",
            all(_k3_holds(e["k3"][m], e["k1"].get(m), e["k2"].get(m)) for m in e["k3"]))]


def _k3_holds(k3: str, k1, k2) -> bool:
    """A K3 label is `region×grades` (`rules.region_grade`): the region equals K1, the grades include K2 (K3 is
    consistent with the labels built separately from K1 and K2)."""
    parts = str(k3).split(rules.SEPARATOR)
    return len(parts) == 2 and parts[0] == k1 and k2 is not None and str(k2) in parts[1]


def features_section(v, ek) -> None:
    oz = v.result["features"]
    block_name = {"mix": "mix", "size": "size curve", "season": "seasonality", "scale": "scale",
                  "mix_in_stock": "mix (in stock)", "size_in_stock": "size (in stock)", "season_in_stock": "season (in stock)"}
    rows = []
    for name, r in oz.items():
        rows.append([family_name(name), f"{r['stores']} × {r['column_count']}", str(r["standard_columns"]),
                     " + ".join(f"{block_name.get(b, b)} {r['block_columns'][b]}" for b in r["blocks"]),
                     str(sum(r["filled"].values())), s(sum(r["dropped_sales"].values())), r["identity"][:12]])
    _table(["family", "stores × features", "standardised", "blocks (columns)", "filled cells", "dropped units", "identity"],
           rows)
    s1 = oz["S1"]
    print(f"  sales mix (S1): {s1['sub_blocks']['mix']} sub-blocks = two line groups (Collection, Basic+NOS) × "
          "subcategory, price segment, fit; within each attribute the shares sum to one")
    print("  weighting (Ruling R7): each block total variance 1, within a block each sub-block equal (in the mix each "
          "1/6); in the ablation column-proportional")
    print("  size curve: the share of size order 1-5, within the size set, the sets equally weighted; season: the 12 "
          "months' share per selling day; scale: log daily revenue, log m², log capacity (in the same vector as the mix "
          "only in the ablation)")
    print("  assortment adjustment (S4): a share from sales per in-stock day instead of raw units; an unobserved cell is "
          "filled neutrally")
    o = recommendation(v)
    n = len(clustered(v))
    ways = stirling2(n, o["k"])
    print(f"  {n} stores × {s1['column_count']} features (S1); the ways to split {n} stores into {o['k']} non-empty groups: "
          f"{s(ways)} (about {scientific(ways)}; {len(str(ways))} digits)")
    ek += [("FEATURES: the families on the clustered stores", all(r["stores"] == n for r in oz.values())),
           ("FEATURES: the same block has the same column count in every family (S1, S2, S4, S5 are separately built "
            "tables)", all(len(n_) == 1 for n_ in _block_column_counts(oz).values())),
           ("FEATURES: in the mix sub-blocks = line group × attribute",
            all(r["sub_blocks"][b] == len(features.LINE_GROUPS) * len(features.ATTRIBUTES)
                for r in oz.values() for b in r["blocks"] if b in ("mix", "mix_in_stock"))),
           ("FEATURES: the recommended family's identity", oz[o["family"]]["identity"] == o["feature_identity"])]


def _block_column_counts(oz: dict) -> dict[str, set[int]]:
    """Block → the column counts seen in the families. The families are built from separate tables
    (`features.feature_table` per family; the ablation families from the base family's table): the same block
    must carry the same columns in every family."""
    out: dict[str, set[int]] = {}
    for r in oz.values():
        for b, n_ in r["block_columns"].items():
            out.setdefault(b, set()).add(int(n_))
    return out


def ml_section(v, ek) -> None:
    ml = v.result["ml"]
    o = recommendation(v)
    sub("candidate table: S1, S2 × k-means, Ward × k (the referee ARI is measured afterwards, it does not enter the choice)")
    rows = []
    for r in ml["candidate_table"]:
        rows.append([r["family"], method_name(r["method"]), str(r["k"]), s(r["silhouette"], 3), s(r["w"], 1),
                     str(r["smallest"]), sizes(r["sizes"]), "yes" if r["eligible"] else "no",
                     "candidate" if r["chosen"] else "", s(r["stability"], 3) if r["chosen"] else "",
                     ("recommended" if r["recommended"] else ("tied" if r["tied"] else "")), s(r["ari"], 3)])
    _table(["family", "method", "k", "silhouette", "elbow w", "smallest", "sizes", "eligible", "", "stability", "", "ARI"],
           rows)
    print(f"  k rule (without the referee): the smallest cluster ≥ {ml['smallest_cluster']} stores; among the rest the "
          f"smallest k within {s(ml['silhouette_tie'], 2)} of the best silhouette; the elbow is printed, not in the rule")
    print(f"  recommendation rule (Ruling R9): among the candidates silhouette first (tied within {s(ml['silhouette_tie'], 2)}); "
          f"among the tied the partition stability (tied within {s(ml['stability_tie'], 2)}), then the smaller k, S1, k-means")
    print(f"  stability: {y(ml['stability_fraction'], 0)} of the stores drawn {ml['stability_samples']} times without "
          "replacement and clustered again, the mean ARI with the full partition")
    candidates = [r for r in ml["candidate_table"] if r["chosen"]]
    for r in candidates:
        print(f"  candidate {r['family']} {method_name(r['method'])} k = {r['k']}: silhouette {s(r['silhouette'], 3)}, "
              f"stability {s(r['stability'], 3)} (partition {s(r['partition_stability'], 3)}), sizes {sizes(r['sizes'])}"
              f"{', tied in silhouette' if r['tied'] else ''}")
    row_o = candidate_row(v, o["family"], o["method"], o["k"])
    same = [r for r in candidates if r["identity"] == o["identity"] and r["method"] != o["method"]]
    print(f"RECOMMENDATION: {recommendation_name(v)}"
          + (f" ({', '.join(method_name(r['method']) for r in same)} the same partition)" if same else "")
          + f"; sizes {sizes(o['sizes'])}, silhouette {s(row_o['silhouette'], 3)}, stability "
          f"{s(row_o['stability'], 3)}, identity {o['identity'][:12]}")
    sub(f"null silhouette (columns shuffled independently, data without structure; the mean of {ml['null_samples']} shuffles)")
    for b in ml["null_silhouette"]:
        r = candidate_row(v, b["family"], b["method"], b["k"])
        print(f"  {b['family']} {method_name(b['method'])} k = {b['k']}: null {s(b['null_silhouette'], 3)} · real "
              f"{s(r['silhouette'], 3)}")
    null = {a: [b["null_silhouette"] for b in ml["null_silhouette"] if b["family"] == a] for a in ("S1", "S2")}
    if all(null.values()):
        null_mean = {a: sum(x) / len(x) for a, x in null.items()}
        null_diff = diff(null_mean["S1"], null_mean["S2"], 3)
        print(f"  mean null silhouette S1 {s(null_mean['S1'], 3)} · S2 {s(null_mean['S2'], 3)} (difference "
              f"{signed(null_diff, 3)}; silhouette tie margin {s(ml['silhouette_tie'], 2)})")
        if abs(null_diff) <= ml["silhouette_tie"]:
            print("  the null silhouette is within the tie margin in S1 and S2: the silhouette is comparable across "
                  "families (the reason for the recommendation rule)")
    else:
        print("  the null silhouette was measured only in the " + " and ".join(a for a, x in null.items() if x)
              + " candidates (no candidate in the " + " and ".join(a for a, x in null.items() if not x)
              + " family): no comparison across families can be made")
    kk = ml["stability_first"]
    print(f"  explanation (Ruling R9): the rule making stability primary (the first draft) would choose {kk['family']} "
          f"{method_name(kk['method'])} k = {kk['k']} (stability {s(kk['stability'], 3)}, silhouette "
          f"{s(kk['silhouette'], 3)}); its referee ARI {s(kk['ari'], 3)}. The rule went back to the form the reviewer "
          "had written beforehand after the referee's result was seen: the choice cannot be said to be fully "
          "independent of the referee")
    he = ml["best_by_referee"]
    print(f"  the best if chosen by the referee (the eligible candidate rows): {he['family']} {method_name(he['method'])} "
          f"k = {he['k']}, ARI {s(he['ari'], 3)} (recommendation ARI {s(row_o['ari'], 3)})")
    sub(f"the recommendation's profile: each cluster's {game.PROFILE_N} most distinctive features (mean z; cluster "
        "mean / overall)")
    size = tally(o["label"], list(o["label"]))
    for c, items in ml["profile"].items():
        parts = [f"{scenarios.feature_name(f['feature'])} z {signed(f['z'], 2)} ({share(f['cluster_mean'])} / "
                 f"{share(f['overall_mean'])})" for f in items]
        print(f"  cluster {c} ({size[int(c)]} stores): " + "; ".join(parts))
    sub("the clusters that go to Initial Allocation (clusters.json, in git)")
    k = v.clusters or {}
    assignment = k.get("ml", {}).get("new_store", {}).get("assignment", {})
    pairs = sorted(assignment.items(), key=lambda p: ordering.key("store_id", p[0]))
    print(f"  recommendation {recommendation_name(v)} identity {o['identity'][:12]}; K1–K4 on the scope's "
          f"{len(scope(v))} stores; new stores {', '.join(f'{m} → cluster {c}' for m, c in pairs)} "
          "(5-NN static assignment); the hidden segment separate and for measurement only (the oracle cluster arm)")
    question(7, "Is a plan by cluster better in Initial Allocation than the store's own history and LightGBM; what does "
                "a plan by sales volume grade give; how far ahead is the hidden segment? The answer is in the CLUSTER "
                "section of the Initial Allocation report (cases/initial-allocation/output/report.txt); this report "
                "only gives its input (clusters.json)")
    ek += [("ML: a single recommendation row", sum(r["recommended"] for r in ml["candidate_table"]) == 1),
           ("ML: the recommendation is a candidate", row_o["chosen"] and row_o["identity"] == o["identity"]),
           ("ML: the recommendation's sizes the clustered", sum(o["sizes"]) == len(clustered(v))),
           ("ML: the recommendation's label on the clustered stores", sorted(o["label"]) == sorted(clustered(v))),
           ("ML: the size rows' totals", all(sum(r["sizes"]) == len(clustered(v)) for r in ml["candidate_table"])),
           ("ML: smallest = the smallest of the sizes", all(r["smallest"] == min(r["sizes"]) for r in ml["candidate_table"])),
           ("ML: ARI in range", all(-1 <= r["ari"] <= 1 for r in ml["candidate_table"]))]


def _print_crosstab(c: dict, name: str) -> None:
    _table([name] + [str(x) for x in c["columns"]] + ["total"],
           [[str(row)] + [str(x) for x in r] + [str(sum(r))] for row, r in zip(c["rows"], c["values"])])


def referee_section(v, ek) -> None:
    h = v.result["referee"]
    g = h["groupings"]
    n = len(clustered(v))
    print(f"  hidden segment (measurement only; {n} clustered stores): " + " · ".join(f"{a} {b}" for a, b in
                                                                                h["segment_counts"].items()))
    names = {"k1": "K1 region", "k2": "K2 sales volume grade", "k3": "K3 region × volume grade", "k4": "K4 location",
             "ml": f"recommendation ({recommendation_name(v)})"}
    _table(["grouping", "groups", "ARI", "AMI", "purity"],
           [[names[a], str(r["groups"]), s(r["ari"], 3), s(r["ami"], 3), y(r["total_purity"])] for a, r in g.items()])
    print("  purity: the total share of each group's stores in its majority segment")
    question(1, f"How well do region and sales volume grade fit the hidden segment? K1 region ARI {s(g['k1']['ari'], 3)} "
                f"(AMI {s(g['k1']['ami'], 3)}) · K2 sales volume grade ARI {s(g['k2']['ari'], 3)} (AMI "
                f"{s(g['k2']['ami'], 3)}) · K3 region × volume grade ARI {s(g['k3']['ari'], 3)} (AMI {s(g['k3']['ami'], 3)}); "
                "1 perfect, 0 the random level")
    m4, mm = g["k4"]["split"], g["ml"]["split"]
    question(2, f"How well do the clusters found from the sales mix fit; how much of it does the location rule already "
                f"know? recommendation ARI {s(g['ml']['ari'], 3)} · K4 location ARI {s(g['k4']['ari'], 3)} (AMI "
                f"{s(g['k4']['ami'], 3)}); outside the metros ({m4['non_metro']['n']} stores) K4 ARI "
                f"{s(m4['non_metro']['ari'], 3)}, in the metros ({m4['metro']['n']} stores, {m4['metro']['segments']} "
                f"segments) K4 {'a single group' if m4['metro']['groups'] == 1 else str(m4['metro']['groups']) + ' groups'}, "
                f"recommendation ARI {s(mm['metro']['ari'], 3)}")
    sub("metro / non-metro (a separate ARI in each)")
    _table(["grouping", "metro groups", "metro ARI", "non-metro groups", "non-metro ARI"],
           [[names[a], str(r["split"]["metro"]["groups"]), s(r["split"]["metro"]["ari"], 3),
             str(r["split"]["non_metro"]["groups"]), s(r["split"]["non_metro"]["ari"], 3)] for a, r in g.items()])
    print(f"  metro: {m4['metro']['n']} stores, {m4['metro']['segments']} segments; non-metro: "
          f"{m4['non_metro']['n']} stores, {m4['non_metro']['segments']} segments")
    km = h["k4_ml"]
    print(f"  K4 ↔ recommendation (without the referee, the agreement of two partitions): ARI {s(km['ari'], 3)}")
    _print_crosstab(km["crosstab"], "K4 \\ recommended cluster")
    for a in ("k1", "k2", "k4", "ml"):
        sub(f"crosstab: {names[a]} × hidden segment")
        _print_crosstab(g[a]["crosstab"], names[a])
    sub("segment purity: the group where the segment falls most, the segment's share there, the group's share from "
        "that segment")
    for a in ("ml", "k4", "k1"):
        for seg, r in g[a]["purity"].items():
            print(f"  {names[a]} · {seg} ({r['n']}): most in {r['cluster']} ({count_share(round(r['share'] * r['n']), r['n'])}); "
                  f"the group's share from this segment {y(r['share_in_cluster'])}")
    seg_k1 = g["k1"]["crosstab"]
    if "anatolian_family" in seg_k1["columns"]:
        j = seg_k1["columns"].index("anatolian_family")
        top = sum(r[j] for r in seg_k1["values"])
        by_region = {row: r[j] for row, r in zip(seg_k1["rows"], seg_k1["values"])}
        ist = sum(1 for m in clustered(v) if store(v, m)["istanbul"] and v.result["hidden_scope"][m] == "anatolian_family")
        print(f"  the anatolian_family segment's {top} stores: in Marmara {by_region.get('Marmara', 0)}, in Istanbul {ist}")
    si = h["city_climate"]
    print(f"  the case's city → climate table (K4 and the new-store statics) agrees with the simulator's hidden climate "
          f"axis city by city: {si['matching']}/{si['cities']} cities; differing: "
          + (", ".join(f"{f['city']} (case {f['case']}, simulator {'/'.join(f['simulator'])})" for f in si["differing"])
             or "none")
          + ". The synthetic chain is built on real geography: the location rule's success is partly the data's "
            "construction (R5)")
    ek += [(f"REFEREE: {a} crosstab total = clustered", sum(map(sum, r["crosstab"]["values"])) == n) for a, r in g.items()]
    ek += [("REFEREE: city climate count", si["matching"] + len(si["differing"]) == si["cities"])]
    e4 = v.result["rule"]["labels"]["k4"]
    for sub_name, met in (("metro", True), ("non_metro", False)):
        ms = [m for m in clustered(v) if store(v, m)["metro"] == met]
        ek.append((f"REFEREE: K4 {sub_name} group count = from the rule labels", m4[sub_name]["groups"] == len({e4[m] for m in ms})
                   and m4[sub_name]["n"] == len(ms)))
    ek += [("REFEREE: segment counts' total", sum(h["segment_counts"].values()) == n),
           ("REFEREE: outlet/online not measured", not ({"outlet", "online"} & set(h["segment_counts"]))),
           ("REFEREE: metro + non-metro = clustered", all(r["split"]["metro"]["n"] + r["split"]["non_metro"]["n"] == n
                                                          for r in g.values())),
           ("REFEREE: recommendation ARI = candidate table", g["ml"]["ari"] == candidate_row(
               v, recommendation(v)["family"], recommendation(v)["method"], recommendation(v)["k"])["ari"])]


def stability_section(v, ek) -> None:
    kr = v.result["stability"]
    n = len(clustered(v))
    d = kr["periods"]
    print(f"  between years: partitions built with the same method ({recommendation_name(v)}) from each period's own "
          "52 weeks only")
    for r in d:
        print(f"    period {r['period']}: {r['start']} … {r['end']} ({r['weeks']} weeks), {r['stores']} stores, sizes "
              f"{sizes(kr['period_sizes'][r['period']])}, referee ARI {s(kr['period_referee_ari'][r['period']], 3)}")
    for m in kr["excluded"]:
        sw = kr["selling_weeks_excluded"][m]
        print(f"    excluded {m} {store(v, m)['name']}: selling weeks " + " · ".join(f"{a} {b}" for a, b in sw.items())
              + f" (threshold {v.result['data']['history_weeks_threshold']})")
    ari = next(iter(kr["ari"].values()))
    print(f"  recommendation ARI between years {s(ari, 3)} ({d[0]['stores']} stores)")
    ka = kr["rule_ari"]
    print(f"  K2 sales volume grade ARI between years {s(ka['k2'], 3)} (the same {kr['rule_stores']} stores, with the 12 "
          f"months before the period's end; grade changed {count_share(kr['k2_changed'], kr['rule_stores'])}) · K3 "
          f"{s(ka['k3'], 3)} · K1 and K4 static (1 by definition)")
    change = kr["change"]
    never = sum(1 for x in change.values() if x == 0)
    volatile = sorted(change, key=lambda m: (-change[m], ordering.key("store_id", m)))[:6]
    print(f"  bootstrap ({kr['samples']} draws with replacement, Hungarian matching): ARI {s(kr['bootstrap_ari'], 3)}; the "
          f"mean frequency of a store changing cluster {y(kr['change_mean'])}; never changing {count_share(never, n)}")
    print("  the most volatile stores: " + " · ".join(f"{m} {store(v, m)['name']} {y(change[m], 0)}" for m in volatile))
    print(f"  subsample stability (80% × 50, the ML section) {s(kr['subsample'], 3)}")
    question(5, f"Are the clusters stable from season to season? recommendation ARI between years {s(ari, 3)} "
                f"({d[0]['stores']} stores), in the bootstrap ARI {s(kr['bootstrap_ari'], 3)} and a store's change "
                f"{y(kr['change_mean'])}; K2 sales volume grade ARI between years {s(ka['k2'], 3)}")
    ek += [("STABILITY: common + excluded = clustered", d[0]["stores"] + len(kr["excluded"]) == n),
           ("STABILITY: change on every clustered store", sorted(change) == sorted(clustered(v))),
           ("STABILITY: change 0–1", all(0 <= x <= 1 for x in change.values())),
           ("STABILITY: the period sizes the common stores", all(sum(b) == d[0]["stores"] for b in kr["period_sizes"].values())),
           ("STABILITY: seen > 0 on every clustered store", sorted(kr["seen"]) == sorted(clustered(v))
            and all(x > 0 for x in kr["seen"].values()))]


def _summary_rows(oz: dict) -> list[list[str]]:
    names = {"all": "all", "metro": "metro", "non_metro": "non-metro"}
    return [[names[g], count_share(r["correct_cluster"], r["n"]), count_share(r["correct_segment"], r["n"]),
             count_share(r["cluster_correct_segment"], r["n"]), count_share(r["baseline_cluster"], r["n"]),
             count_share(r["baseline_segment"], r["n"])]
            for g, r in oz.items()]


def new_store_section(v, ek) -> None:
    ns = v.result["new_store"]
    n = len(clustered(v))
    print("  leave-one-out: each clustered store as if new; the clusters are built without that store, the store is "
          "assigned with its statics alone (region, metro, climate, type, log m², latitude)")
    names = {"knn": f"the {ns['neighbours']} nearest neighbours (5-NN, the default)", "centroid": "the nearest cluster centre"}
    for m_, r in ns["methods"].items():
        sub(f"{names[m_]}: the leave-one-out partition the same as the full partition {count_share(r['same_partition'], n)}")
        _table(["group", "cluster hit", "segment hit", "the own sales cluster's segment", "baseline: the largest cluster",
                "baseline: the most frequent segment"], _summary_rows(r["summary"]))
    k, mz = ns["methods"]["knn"]["summary"], ns["methods"]["centroid"]["summary"]
    group_name = {"all": "all", "metro": "metro", "non_metro": "non-metro"}
    print("  5-NN − centroid cluster hit: " + " · ".join(
        f"{group_name[g]} {points(mz[g]['correct_cluster'] / mz[g]['n'], k[g]['correct_cluster'] / k[g]['n'])}" for g in k))
    print("  Ruling R10: the default 5-NN was chosen after the results were seen (the measure without the referee: the "
          "hit on the own sales cluster); the neighbour count 5 had been written beforehand; both methods are printed")
    sub("static rules: a new store gets its group without seeing sales (segment hit: the group's majority, the store "
        "itself excluded)")
    for a, oz in ns["static_rules"].items():
        name = {"k1": "K1 region", "k4": "K4 location"}[a]
        print(f"  {name}: " + " · ".join(f"{g} {count_share(r['correct_segment'], r['n'])}" for g, r in
                                        zip(("all", "metro", "non-metro"), oz.values())))
    sub("the two real new stores (without seeing sales, with the statics; clusters.json carries the 5-NN assignment)")
    cs = ns["cluster_majority_segment"]
    for m, r in ns["actual"].items():
        right = r["knn_segment"] == r["hidden"]
        print(f"  {m} {r['name']} ({r['city']}, {r['region']}, {r['type']}, {s(r['area_sqm'])} m², "
              f"{'metro' if r['metro'] else 'non-metro'}, {r['history_weeks']} selling weeks): 5-NN → cluster "
              f"{r['knn']} (its majority {r['knn_segment']}), centroid → cluster {r['centroid']}; hidden segment "
              f"{r['hidden']}: {'hit' if right else 'miss'}; K4 {r['k4']}, K2 {r['k2']}")
    print("  the majority segment of the recommendation's clusters: " + " · ".join(f"cluster {c} {sg}" for c, sg in cs.items()))
    kh, km = k["all"], k["metro"]
    kd = k["non_metro"]
    hits = [m for m, r in ns["actual"].items() if r["knn_segment"] == r["hidden"]]
    nr = len(ns["actual"])
    question(6, f"Can a new store be put in the right cluster without seeing sales? in leave-one-out 5-NN "
                f"{count_share(kh['correct_cluster'], kh['n'])}; in the metros {count_share(km['correct_cluster'], km['n'])}, "
                f"outside the metros {count_share(kd['correct_cluster'], kd['n'])}; the largest-cluster baseline "
                f"{count_share(kh['baseline_cluster'], kh['n'])}; of the {nr} real new stores {s(len(hits))} right on "
                f"the segment ({', '.join(hits) or 'none'})")
    ek += [("NEW: a real new store's segment = the majority of its assigned cluster",
            all(r["knn_segment"] == cs[str(r["knn"])] and r["centroid_segment"] == cs[str(r["centroid"])]
                for r in ns["actual"].values()))]
    for m_, r in ns["methods"].items():
        oz = r["summary"]
        ek += [(f"NEW: {m_} all = metro + non-metro", all(oz["all"][c] == oz["metro"][c] + oz["non_metro"][c]
                                                        for c in oz["all"])),
               (f"NEW: {m_} leave-one-out n = clustered", oz["all"]["n"] == n and len(r["stores"]) == n)]
    ek += [("NEW: the real new stores = the scope's new ones", sorted(ns["actual"]) == sorted(
        r["store_id"] for r in new_stores(v)))]


def _grid_row(r: dict) -> list[str]:
    return [method_name(r["method"]), str(r["k"]), s(r["silhouette"], 3), sizes(r["sizes"]), s(r["ari"], 3),
            s(r["ami"], 3), s(r["ari_k2"], 3)]


def ablation_section(v, ek) -> None:
    ab = v.result["ablation"]
    k, mo = ab["fixed_k"], ab["fixed_method"]
    print(f"  each family: k without the referee (the same rule) and with the recommendation's method and k ({method_name(mo)} "
          f"k = {k}); ARI and AMI against the hidden segment, ARI against the K2 sales volume grade (without the referee: how "
          "much the partition looks like revenue)")
    rows, fixed = [], {}
    for weighting, table in (("sub-block", ab["sub_block"]), ("column", ab["column"])):
        for family, grid in table.items():
            for r in grid:
                if r["chosen"]:
                    rows.append([family_name(family), weighting, "k without referee"] + _grid_row(r))
            sb = next(r for r in grid if r["method"] == mo and r["k"] == k)
            fixed[(family, weighting)] = sb
            rows.append([family_name(family), weighting, f"k = {k}"] + _grid_row(sb))
    _table(["family", "weighting", "choice", "method", "k", "silhouette", "sizes", "ARI", "AMI", "ARI (K2)"], rows)
    u = ab["agreement"]
    print(f"  agreement between two families' partitions ({method_name(mo)} k = {k}, ARI without the referee): "
          + " · ".join(f"{short_name(a.split('|')[0])} ↔ {short_name(a.split('|')[1])} {s(x, 3)}" for a, x in u.items()))
    print(f"  K2 sales volume grade ↔ recommendation ARI {s(ab['k2_ml_ari'], 3)}")
    s1, s1o = fixed[("S1", "sub-block")], fixed[("S1+scale", "sub-block")]
    s2, s5 = fixed[("S2", "sub-block")], fixed[("S5", "sub-block")]

    def without_referee(family: str) -> str:
        return "; ".join(f"{method_name(r['method'])} k = {r['k']} silhouette {s(r['silhouette'], 3)} ARI {s(r['ari'], 3)} "
                         f"(with K2 {s(r['ari_k2'], 3)})" for r in ab["sub_block"][family] if r["chosen"])

    print(f"  S1 + scale with k without the referee: {without_referee('S1+scale')}")
    chosen_s1o = [r for r in ab["sub_block"]["S1+scale"] if r["chosen"]]
    candidate_silhouette = max(r["silhouette"] for r in v.result["ml"]["candidate_table"] if r["chosen"])
    rec_silhouette = candidate_row(v, recommendation(v)["family"], recommendation(v)["method"],
                                   recommendation(v)["k"])["silhouette"]
    if chosen_s1o:
        best = max(chosen_s1o, key=lambda r: (r["silhouette"], -r["k"]))
        print(f"  S1 + scale's highest silhouette without the referee {s(best['silhouette'], 3)} ({method_name(best['method'])} "
              f"k = {best['k']}), the candidates' highest {s(candidate_silhouette, 3)}, the recommendation's "
              f"{s(rec_silhouette, 3)}; that partition's ARI with K2 {s(best['ari_k2'], 3)}, with the hidden segment "
              f"{s(best['ari'], 3)}")
        above = diff(candidate_silhouette, best["silhouette"], 3) > v.result["ml"]["silhouette_tie"]
        revenue = shown(best["ari_k2"], 3) >= REVENUE_LIKENESS and shown(best["ari_k2"], 3) > shown(best["ari"], 3)
        if above and revenue:
            print(f"  if scale were put into the candidate families the silhouette rule (above the tie margin) would choose "
                  f"this partition; the partition looks more like the volume grade than the segment (ARI with K2 ≥ "
                  f"{s(REVENUE_LIKENESS, 1)}): scale does not go into the same vector as the mix")
    question(3, f"What does adding scale to the mix break? at k = {k} S1 ARI {s(s1['ari'], 3)} → S1 + scale "
                f"{s(s1o['ari'], 3)}; S2 {s(s2['ari'], 3)} → S5 {s(s5['ari'], 3)}; agreement with the K2 sales volume grade "
                f"S1 {s(s1['ari_k2'], 3)} → S1 + scale {s(s1o['ari_k2'], 3)}")
    s1s, s4 = fixed[("S1_in_stock", "sub-block")], fixed[("S4", "sub-block")]
    print(f"  S1 in stock with k without the referee: {without_referee('S1_in_stock')}")
    question(4, f"How large is the assortment bias? with k without the referee the assortment-adjusted mix (S1 in stock) "
                + "; ".join(f"{method_name(r['method'])} k = {r['k']} ARI {s(r['ari'], 3)}"
                            for r in ab["sub_block"]["S1_in_stock"] if r["chosen"])
                + f", the raw mix (S1) ARI {s(s1['ari'], 3)}; at k = {k} {method_name(mo)} S1 in stock {s(s1s['ari'], 3)} "
                f"(agreement with the raw partition {s(u['S1|S1_in_stock'], 3)}); S2 {s(s2['ari'], 3)}, S4 {s(s4['ari'], 3)} "
                f"(agreement {s(u['S2|S4'], 3)})")
    s1c, s2c = fixed[("S1", "column")], fixed[("S2", "column")]
    print(f"  Ruling R7 ablation (column-proportional weighting, k = {k}): S1 ARI {s(s1['ari'], 3)} → {s(s1c['ari'], 3)}, "
          f"S2 {s(s2['ari'], 3)} → {s(s2c['ari'], 3)}")
    every = [(family, weighting, r) for weighting, t in (("sub-block", ab["sub_block"]), ("column", ab["column"]))
             for family, grid in t.items() for r in grid if r["eligible"]]
    best = max(every, key=lambda x: (x[2]["ari"], -x[2]["k"]))
    print(f"  the best by the referee in the whole ablation grid (eligible rows): {family_name(best[0])}, {best[1]}, "
          f"{method_name(best[2]['method'])} k = {best[2]['k']}, ARI {s(best[2]['ari'], 3)}")
    ml = candidate_row(v, "S1", mo, k)
    ek += [("ABLATION: S1 sub-block = candidate table", s1["identity"] == ml["identity"] and s1["silhouette"] == ml["silhouette"]),
           ("ABLATION: in each family at most one choice without the referee per method", all(
               sum(r["chosen"] and r["method"] == m_ for r in grid) <= 1 for t in (ab["sub_block"], ab["column"])
               for grid in t.values() for m_ in ("kmeans", "ward"))),
           ("ABLATION: sizes the clustered", all(sum(r["sizes"]) == len(clustered(v)) for t in
                                                (ab["sub_block"], ab["column"]) for grid in t.values() for r in grid))]


def _item_name(f: str) -> str:
    return scenarios.feature_name(f) + " share"


def _particulars(v, m: str, h: dict) -> str:
    r = h["stores"][m]
    return (f"{m} {r['name']} ({r['city']}, {r['region']}, {r['type']}, {s(r['area_sqm'])} m²; K2 {r['k2']}, K3 {r['k3']}, "
            f"K4 {r['k4']}; recommended cluster {r['ml_cluster']}; net revenue {try_(r['net_revenue'])})")


def _scene(v, h: dict, name: str) -> None:
    a, b = h["pair1"]
    c, d = h["pair2"]
    print(f"  {name} pair 1 (same group, selling differently): {a} – {b}; mix distance {s(h['distance'][0], 3)} (upper "
          f"{y(1 - h['tails'][0], 0)} threshold {s(h['thresholds']['upper'], 3)}, difference "
          f"{signed(diff(h['thresholds']['upper'], h['distance'][0], 3), 3)})")
    print(f"  {name} pair 2 (different group, selling alike): {c} – {d}; mix distance {s(h['distance'][1], 3)} (lower "
          f"{y(h['tails'][1], 0)} threshold {s(h['thresholds']['lower'], 3)})")
    for m in dict.fromkeys((a, b, c, d)):
        print(f"    {_particulars(v, m, h)}")
    for k1, k2 in zip(h["items"], h["items2"]):
        print(f"    {_item_name(k1['feature'])}: {a} {share(k1['a'])} · {b} {share(k1['b'])} (difference "
              f"{points(k1['a'], k1['b'])}); {c} {share(k2['c'])} · {d} {share(k2['d'])} (difference {points(k2['c'], k2['d'])})")
    dg = h["verification"] or {}
    print("    referee (verification only): " + " · ".join(f"{m} {sg}" for m, sg in dg.get("segments", {}).items())
          + f"; pair 1 different {'yes' if dg.get('pair1_differ') else 'no'}, pair 2 the same "
          f"{'yes' if dg.get('pair2_same') else 'no'}")
    print(f"    relaxed: {'; '.join(h['relaxed']) or 'none'}; scenes rejected in the verification {h['rejected']}")


def story_section(v, ek) -> None:
    h = v.result["story"]
    print("  ladder (spec §6): pair 1 two metro stores in the same region and sales volume grade (one Istanbul), mix "
          "distance in the upper quartile, different recommended clusters; pair 2 in different regions one Istanbul one "
          "Anatolian (non-metro), distance in the lower quartile, the same recommended cluster; the distance Euclidean in "
          "the S1 standard space")
    _scene(v, h, "SCENE")
    shared = set(h["pair1"]) & set(h["pair2"])
    if shared:
        m = ordering.sort_values(shared, "store_id")[0]
        print(f"  shared store {m} {h['stores'][m]['name']}: parts from its neighbour, sells like an Anatolian store "
              f"(the Istanbul store is Ali's, the Anatolian store Veli's)")
    print(f"  the choice without the referee gives the same scene: {'yes' if h['same_without_referee'] else 'no'}")
    if h.get("alternative"):
        _scene(v, h["alternative"], "ALTERNATIVE")
    cl = set(clustered(v))
    ek += [("STORY: the scene's stores clustered", set(h["pair1"]) | set(h["pair2"]) <= cl),
           ("STORY: pair 1 above the upper threshold", h["distance"][0] >= h["thresholds"]["upper"]),
           ("STORY: pair 2 below the lower threshold", h["distance"][1] <= h["thresholds"]["lower"]),
           ("STORY: the recommendation identity the same", h["ml"]["identity"] == recommendation(v)["identity"]),
           ("STORY: the ML clusters the same as the recommendation", all(r["ml_cluster"] == recommendation(v)["label"][m]
                                                                       for m, r in h["stores"].items()))]


def demo_section(v, ek) -> None:
    res = scenarios.results(v.result)
    print(f"  {len(res)} combinations: feature set {{{', '.join(scenarios.FAMILIES)}}} × k "
          f"{{{', '.join(str(k) for k in scenarios.KS)}}}, k-means; cards referee ARI, stability, smallest cluster, silhouette")
    _table(["combination", "ARI", "stability", "smallest", "silhouette", "clusters"],
           [[a, s(r["summary"]["referee_ari"], 3), s(r["summary"]["stability"], 3), str(r["summary"]["smallest_cluster"]),
             s(r["summary"]["silhouette"], 3), sizes(x["stores"] for x in r["rows"])] for a, r in res.items()])
    o = recommendation(v)
    f = v.demo_file
    if f is None or f != scenarios.build(v.result):
        if not v.draft:
            raise AssertionError("DEMO: the site file is not the same as scenarios.build()")
        print("  [missing: the demo file is not up to date]")
    else:
        print(f"  site file {scenarios.TARGET.name}: version {f['version']} (a digest of the content)")
    d5 = v.result["demo"].get(scenarios.key(o["family"], o["k"]))
    if v.demo_bytes is not None or not v.draft:
        ek.append(("DEMO: the site file within the budget", v.demo_bytes is not None and v.demo_bytes < scenarios.BUDGET))
    ek += [
           ("DEMO: the clusters' total the clustered", all(sum(x["stores"] for x in r["rows"]) == len(clustered(v))
                                                         for r in res.values()))]
    if o["method"] == "kmeans" and d5 is not None:
        r = candidate_row(v, o["family"], "kmeans", o["k"])
        ek.append(("DEMO: the recommendation's combination = candidate table",
                   d5["ari"] == r["ari"] and d5["silhouette"] == r["silhouette"] and d5["stability"] == r["stability"]))


def narrative_section(v, ek) -> None:
    print("Values that do not come from the data, set for the narrative (assumptions; not presented as exact numbers in "
          "the articles):")
    for key, value in NARRATIVE_ASSUMPTIONS.items():
        print(f"  {key}: {value}")


def conservation_section(v, ek) -> None:
    expected = game.clusters_record(v.result)
    if v.clusters != expected:
        if not v.draft:
            ek.append(("clusters.json = produced from result.json", False))
        else:
            print("  [missing: clusters.json is not up to date]")
    else:
        ek.append(("clusters.json = produced from result.json", True))
    n = conservation(ek)
    print(f"  {s(n)} checks held: scope, rule grades, feature sizes, the recommendation and the candidate table, crosstabs,")
    print("  stability and leave-one-out counts, story thresholds, demo combinations and the site file, clusters.json.")
    print(f"  result.json was written with today's package code ({v.result['code'][:12]}) and v4 file.")


SECTIONS = [
    ("DATA", data_section), ("RULE", rule_section), ("FEATURES", features_section), ("ML", ml_section),
    ("REFEREE", referee_section), ("STABILITY", stability_section), ("NEW STORE", new_store_section),
    ("ABLATION", ablation_section), ("STORY", story_section), ("DEMO", demo_section),
    ("NARRATIVE ASSUMPTIONS", narrative_section), ("CONSERVATION", conservation_section),
]


def body(v) -> None:
    """Every section in order; the conservation last (AssertionError if it does not hold)."""
    print("Store Clustering — v4 report. Source: output/result.json (python -m store_clustering.game), clusters.json, "
          f"site/src/data/scenarios/{scenarios.TARGET.name}.")
    ek: list = []
    for name, f in SECTIONS:
        heading(name)
        f(v, ek)
    if v.draft:
        print(f"\nDRAFT: {s(len(v.missing))} missing or stale inputs (this output cannot be a source for the articles):")
        for e in v.missing:
            print(f"  {e}")
    conservation(ek)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    p.add_argument("--draft", action="store_true", help="a format check with a stale or missing input (exit 2)")
    a = p.parse_args(argv)
    try:
        v = prepare(draft=a.draft)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    code, text = buffered(lambda: body(v))
    if code:
        return code
    sys.stdout.write(text)
    return 2 if v.draft else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
