"""The demo file from an English run (run by hand; not part of the build).

    cd cases/returns-consolidation
    python scenarios.py output/demo-site.json

The site's demo is the Turkish full run's, translated by `site_demo.py`; this file builds the same content from `output/run.json` of an English run and holds
the English texts both use: every sentence is a function of its numbers, already written as text.

Three parameters: the extra time of sorting at the desk, the extra time of searching at the shelf, the carton size.

**From the run only.** The input is `output/run.json`, read like the report's with the freshness keys (`report.read`: exit code 1 if stale). This file reads no
data and runs no arm. The cards and the verdict are the rows of the report's DEMO table (`report.demo_results`); the rule that chose the example delivery is
in `returns_consolidation/story.py`. The day of the delivery and the codes of the arms do not go to the site.

Each result carries a `plan` (WarehousePlan.astro draws it as SVG at build time): the first cart of the example delivery under the arrangement with the
fewest hours, `tours` its walk carton by carton (a single part when the cartons are emptied together). The parts join end to end; if their length is not the
measured one, the build of the file stops.
"""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import report
from returns_consolidation import constants as sb
from returns_consolidation.measure import total

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
BUDGET = 500 * 1024
METRE_TOLERANCE = 1e-6
START = (10, 10, "medium")

# The key on the page → the carton in the run and on the button
CARTONS = {"medium": "Medium", "large": "Large"}
# Arm → (card, name, the arrangement in words)
ARRANGEMENTS = {
    "R2": ("unsorted_hours", "Carrying unsorted",
           "Carrying unsorted: items go into a single open carton in the order they arrive. The cart takes the full cartons from the desk straight to the shelves and empties them one by one."),
    "R3": ("shelf_search_hours", "Searching at the shelf",
           "Searching at the shelf: items again go into a single open carton in the order they arrive. On the cart, though, all the cartons are open; at every shelf the items that belong there are "
           "looked for in all of them, and the cart goes round the warehouse once."),
    "R4": ("desk_sort_hours", "Sorting at the desk",
           "Sorting at the desk: the warehouse is divided into {K} zones and each item goes into the open carton of its own zone. The cart empties the cartons one by one; the items in a carton "
           "belong on shelves close to one another."),
}


def _whole(x: float) -> int:
    """The rounding of `report.s` (half up)."""
    return int(Decimal(repr(float(x))).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _lower(name: str) -> str:
    return name[0].lower() + name[1:]


# ---------------------------------------------------------------------------
# The texts (numbers come in as text)
# ---------------------------------------------------------------------------


def condition(cartons: str, units: str, metres: str, minutes: str, carts: str, batch_metres: str, batch_minutes: str) -> str:
    return (f"The first cart of the example delivery: {cartons} cartons, {units} items, {metres} metres, {minutes} minutes of walking. For all the items of the delivery: {carts} carts, "
            f"{batch_metres} metres, {batch_minutes} minutes of walking.")


def title(cartons: str, units: str, metres: str, separate: bool) -> str:
    return (f"The tour of one cart on the warehouse plan: {cartons} cartons, {units} items, {metres} metres. The dots are the shelves where items are put back. "
            + ("The wide pale lines are the walks of the cartons, the thin sharp line that of the first carton emptied." if separate
               else "The cartons are emptied together; the line is the single walk of the cart."))


def verdict_text(first: str, second: str, lead: str, share: str | None, large: bool) -> dict:
    """`first`, `second`: arms of `ARRANGEMENTS`; `share` (the tie threshold) is given when the two are a tie."""
    note = " Longer finding in a large carton is not included in these hours." if large else ""
    a, b = (_lower(ARRANGEMENTS[x][1]) for x in (first, second))
    if share is not None:
        return {"word": "Tie", "name": f"{a} and {b}", "note": f"They are {lead} hours apart, less than {share}% of the total. The plan shows {a}, the one with fewer hours.{note}"}
    return {"word": "Fewest hours", "name": a, "note": f"In second place, {b} is {lead} hours behind.{note}"}


def notes(*, medium: str, medium_litres: str, large: str, large_litres: str, medium_kg: str, large_kg: str, days: str, returns: str, lumoda: str, cart: str, large_gap: str, share: str,
          find_unsorted: str, sec: str, find_sorted: str, large_hours: str | None, aisles: str, time: str, units: str) -> list[str]:
    """The paragraphs under the demo."""
    return [
        "The extra time is what a job takes over doing it with a single open carton. The person sorting at the desk puts each item into the right one of several open cartons; the question is how "
        "many seconds longer that takes than putting it into the only one. The person searching at the shelf has all the cartons of the cart open in front of them; the question is how many "
        "seconds longer it takes to find the item than in a single open carton. Neither is a measurement, both are assumptions. Time them in your own warehouse and pick the nearest value.",
        f"The Medium carton is {medium} centimetres, with an outer volume of {medium_litres} litres; the Large carton is {large} centimetres, with an outer volume of {large_litres} litres. Filled "
        f"unsorted, the median carton weighs {medium_kg} kilograms in Medium and {large_kg} in Large.",
        f"The cards are not the hours of one cart but of the whole period the series measured: {days} days and {returns} returns in the published data. The hours take in checking, closing cartons, "
        f"walking and the extra times you choose. On the two gap cards a minus means fewer hours. Lumoda's arrangement of today takes {lumoda} hours: Medium cartons are carried one at a time to "
        f"reserve, where the spare stock is kept, and from there to the shelves. The full cart is carrying the same cartons on a cart: {cart} hours. Both gap cards are always against "
        f"arrangements with a Medium carton. When you choose Large, part of the gap comes from the carton itself: using a Large carton instead of a Medium one on the full cart makes a difference "
        f"of {large_gap} hours on its own (longer finding in a large carton not counted). If the best two arrangements are less than {share}% of the total apart there is no winner, and the demo "
        "says tie.",
        "More items go into a large carton, so finding the one you want inside it may take longer. The hours do not count that. When cartons are carried unsorted, the lead of the large carton over "
        f"the Medium one ends if finding an item takes {find_unsorted} seconds longer. Its lead over a Medium carton sorted at the desk at {sec} seconds extra ends at {find_sorted} seconds longer."
        + ("" if large_hours is None else f" With both extra times at {sec} seconds, carrying unsorted in a Large carton takes fewer hours than all three arrangements with a Medium one: "
           f"{large_hours} hours. Choose Large to see it."),
        f"The plan looks down on the warehouse from above: {aisles} aisles and the shelves between them. The returns desk is the square at the bottom right; the cart leaves from there and comes back "
        "to it. Each dot is a shelf where an item is put back. Each of the wide pale lines is the walk of one carton; the more cartons pass the same place, the stronger the line. The thin sharp "
        "line belongs to the first carton emptied. When searching at the shelf the cartons are emptied together, so there is a single walk. The dashed frame on the right is where reserve begins.",
        f"The example delivery is the {units} returns that came with the {time} carrier. It was chosen without comparing the results of the arrangements: of the deliveries whose first cart is full, "
        "the one where the first cart carried unsorted walks closest to the median. The first cart carries different items in each arrangement; to compare the arrangements, look at all the carts of "
        "the delivery. The minutes are walking only, the extra times are not in them.",
    ]


def parameters() -> list[dict]:
    seconds = {"values": list(report.DEMO_SEC), "value_labels": {str(x): f"{x} sec" for x in report.DEMO_SEC}}
    return [{"name": "sorting", "label": "Extra time to sort at the desk, per item (over putting it into a single open carton)", **seconds, "start": START[0]},
            {"name": "searching", "label": "Extra time to search at the shelf, per item (over finding it in a single open carton)", **seconds, "start": START[1]},
            {"name": "carton", "label": "Carton", "values": list(CARTONS), "value_labels": dict(CARTONS), "start": START[2]}]


# ---------------------------------------------------------------------------
# The drawing
# ---------------------------------------------------------------------------


def walks(dc: dict, slots: list[list[list[float]]]) -> list[list[list[float]]]:
    """The corners of the path, part by part: it leaves the desk and visits the slots in order, each part starts where the one before ended and the last returns to
    the desk. Between aisles it takes the front or the back cross aisle, whichever is shorter (the front if equal); the desk is in front of the front one. A
    slot passed while walking on in the same direction is not a corner."""
    desk, length, now, result = dc["desk"], dc["length"], dc["desk"], []
    for i, part in enumerate(slots):
        d = [now]
        for x, y in [*part, *([desk] if i == len(slots) - 1 else [])]:
            x0, y0 = d[-1]
            if x != x0:
                cross = 0.0 if y0 + y <= 2 * length - y0 - y else length
                d += [[x0, cross], [x, cross]]
            d.append([x, y])
        now, corners = d[-1], d[:1]
        for p in d[1:]:
            if p == corners[-1]:
                continue
            if len(corners) > 1:
                a, b = corners[-2:]
                if any(a[e] == b[e] == p[e] and (b[1 - e] - a[1 - e]) * (p[1 - e] - b[1 - e]) > 0 for e in (0, 1)):
                    corners.pop()
            corners.append(p)
        result.append(corners)
    return result


def _length(d: list[list[float]]) -> float:
    return sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(d, d[1:]))


def plan(demo: dict, arm: str, K: int) -> dict:
    """The first cart of the arm: the words, the numbers and the drawing."""
    dc, x, batch, s = demo["dc"], demo["arms"][arm]["first"], demo["arms"][arm]["batch"], report.s
    paths = walks(dc, x["walks"])
    if abs(sum(map(_length, paths)) - x["m"]) > METRE_TOLERANCE:
        raise RuntimeError(f"{arm}: the path drawn is {sum(map(_length, paths)):.3f} m, the measured one {x['m']} m")
    cart = s(x["cartons"]), s(x["units"]), s(x["m"], 1)
    return {"method": ARRANGEMENTS[arm[:2]][2].format(K=s(K)),
            "condition": condition(*cart, s(x["min"], 1), s(batch["trips"]), s(batch["m"], 1), s(batch["min"], 1)),
            "title": title(*cart, len(paths) > 1),
            "desk": {"name": "Returns desk", "reserve_x": dc["reserve_x"]}, "aisles": dc["aisle_x"], "bays": dc["bay_y"], "size": dc["length"], "dispatch": dc["desk"],
            "tours": [{"path": y, "slots": [list(p) for p in dict.fromkeys(map(tuple, z))]} for y, z in zip(paths, x["walks"], strict=True)], "example": 0}


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def verdict(x: dict) -> dict:
    """The result of the three arrangements by the report's rule: if the best two are less than 2% apart there is no winner and both are written as a tie."""
    return verdict_text(x["first"], x["second"], report.s(x["lead"]), report.s(100 * sb.TIE_SHARE) if x["tie"] else None, x["carton"] == "Large")


def _carton(kind: str) -> str:
    return "×".join(f"{x:g}" for x in report.ls.CARTON_TYPES[kind][:3])


def _notes(v: report.Data) -> list[str]:
    s, d, b = report.s, v.k["story"]["demo"], v.k["finding_break_even"]["headline"]
    large, cart = total(v.o["R2_large"]), total(v.o["R1"])
    return notes(medium=_carton("Medium"), medium_litres=s(report.carton_dm3("Medium")), large=_carton("Large"), large_litres=s(report.carton_dm3("Large")),
                 medium_kg=s(v.o["R2"].kg_median, 1), large_kg=s(v.o["R2_large"].kg_median, 1), days=s(v.k["window"]["days"]), returns=s(v.discovery["units"]),
                 lumoda=s(total(v.o["R0"])), cart=s(cart), large_gap=report.signed(total(v.o["R1_large"]) - cart), share=s(100 * sb.TIE_SHARE),
                 find_unsorted=s(b["R2"], 1), sec=s(sb.SORTING_SEC), find_sorted=s(b["R4"], 1),
                 large_hours=s(large) if large < min(total(v.o[name]) for name in ARRANGEMENTS) else None,
                 aisles=str(len(d["dc"]["aisle_x"])), time=report.TIME_NAMES.get(str(d["batch"]), str(d["batch"])), units=s(d["units"]))


def build(v: report.Data, version: str | None = None) -> dict:
    """The content of the demo file: `{version, parameters, notes, results}`."""
    rows = {(x["sorting_sec"], x["searching_sec"], x["carton"]): x for x in report.demo_results(v)}
    plans = {arm: plan(v.k["story"]["demo"], arm, v.K) for arm in {x["arm"] for x in rows.values()}}
    results = {}
    for a in report.DEMO_SEC:
        for r in report.DEMO_SEC:
            for key, carton in CARTONS.items():
                x = rows[a, r, carton]
                results[f"{a}|{r}|{key}"] = {
                    "summary": {card: _whole(x["total"][name]) for name, (card, *_) in ARRANGEMENTS.items()}
                    | {"gap_to_lumoda_hours": _whole(x["gap"]["R0"]), "gap_to_cart_hours": _whole(x["gap"]["R1"])},
                    "rows": [], "verdict": verdict(x), "plan": plans[x["arm"]]}
    return {"version": version if version is not None else _version(), "parameters": parameters(), "notes": _notes(v), "results": results}


def _version() -> str:
    """The version of the code: the short digest of HEAD (no date: two builds at the same commit are the same byte for byte)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    except Exception:  # noqa: BLE001 — no git: a local build
        return "local"


def text(content: dict) -> str:
    """The JSON text; `ValueError` if it is over the budget (`BUDGET`)."""
    m = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    if len(m.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the demo file is over its budget: {len(m.encode('utf-8'))} bytes ≥ {BUDGET}")
    return m


def write(content: dict, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text(content) + "\n", encoding="utf-8", newline="\n")
    return target


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python scenarios.py <target.json>", file=sys.stderr)
        return 2
    try:
        content = build(report.read(report.RUN))
    except report.Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1
    print(f"written: {write(content, Path(argv[0]))}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
