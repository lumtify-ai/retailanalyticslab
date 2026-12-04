"""The plan cells the parity compares, shared by both sides (tests only).

Every plan the Turkish run cached and its report and demo JSON read: the 16 demo
cells (donor floor × receiver cap) × 2 methods, valued at revenue, and the reference
cell valued at margin (the report's margin-weighted plans) × 2 methods. A cell's label
is `floor|cap|method|value` with the English value name (`revenue`, `margin`); the
Turkish side maps the value name to its own (`ciro`, `kar`).
"""

FLOORS = (6, 14, 18, 26)
CAPS = (0, 3, 6, 14)
METHODS = ("greedy", "mip")
VALUE_TR = {"revenue": "ciro", "margin": "kar"}


def cells() -> list[tuple[int, int, str, str]]:
    out = [(f, c, m, "revenue") for f in FLOORS for c in CAPS for m in METHODS]
    out += [(6, 0, m, "margin") for m in METHODS]
    return out


def label(floor: int, cap: int, method: str, value: str) -> str:
    return f"{floor}|{cap}|{method}|{value}"


def file_name(label_: str) -> str:
    """A file-name-safe form of a label."""
    return label_.replace("|", "_")
