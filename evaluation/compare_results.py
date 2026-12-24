"""Compare a generated result set with the ground truth.

Column names and column order are ignored, because "revenue" and "total_revenue" are both correct.
A full name may be split into two neighbouring columns.
Extra descriptive columns are allowed; every expected column must be present. Duplicates count.
Row order matters only when the question asks for an order."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from typing import Any

MAX_PERMUTATIONS = 5000


@dataclass
class Comparison:
    match: bool
    accuracy: float              # row-level F1 for the best column mapping
    reason: str | None = None


def _norm(value: Any, digits: int = 2) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return round(float(value) + 0.0, digits)
    text = str(value).strip()
    try:
        return round(float(text), digits)      # a number returned as text
    except ValueError:
        return text.casefold()


def _close(a: Any, b: Any, tolerance: float = 0.011) -> bool:
    return abs(a - b) <= tolerance if isinstance(a, float) and isinstance(b, float) else a == b


def _rows_equal(a: tuple, b: tuple) -> bool:
    return all(_close(x, y) for x, y in zip(a, b))


def _overlap(expected: list[tuple], actual: list[tuple]) -> int:
    """Multiset overlap, first by exact normalised value and then within rounding tolerance."""
    left, right = Counter(expected), Counter(actual)
    common = left & right
    count = sum(common.values())
    rest_right = list((right - common).elements())
    if len(rest_right) <= 300:
        for row in (left - common).elements():
            i = next((i for i, other in enumerate(rest_right) if _rows_equal(row, other)), None)
            if i is not None:
                rest_right.pop(i)
                count += 1
    return count


def _join_names(rows: list[tuple]) -> list[tuple]:
    """Add 'first last' for each neighbouring pair of text columns, so split and joined names compare equal."""
    pairs = [i for i in range(len(rows[0]) - 1) if all(isinstance(r[i], str) and isinstance(r[i + 1], str) for r in rows)]
    return [r + tuple(f"{r[i]} {r[i + 1]}" for i in pairs) for r in rows]


def compare(expected: list[list], actual: list[list], ordered: bool = False) -> Comparison:
    if not expected and not actual:
        return Comparison(True, 1.0)
    if not expected or not actual:
        return Comparison(False, 0.0, f"expected {len(expected)} rows, got {len(actual)}")
    exp = [tuple(_norm(v) for v in r) for r in expected]
    act = _join_names([tuple(_norm(v) for v in r) for r in actual])
    width, available = len(exp[0]), len(act[0])
    if available < width:
        return Comparison(False, 0.0, f"expected {width} columns, got {available}")

    # Only try mappings where each expected column shares values with the chosen actual column.
    columns = list(zip(*act))
    options = []
    for col in zip(*exp):
        wanted = Counter(col)
        options.append(sorted(range(available), key=lambda j: -sum((wanted & Counter(columns[j])).values())))
    best = Comparison(False, 0.0, "values differ")
    first = tuple(o[0] for o in options)
    candidates = [first] if len(set(first)) == width else []
    candidates += [p for i, p in enumerate(permutations(range(available), width)) if i < MAX_PERMUTATIONS]
    for mapping in candidates:
        projected = [tuple(r[j] for j in mapping) for r in act]
        shared = _overlap(exp, projected)
        f1 = 2 * shared / (len(exp) + len(projected))
        if f1 > best.accuracy or f1 == 1.0:
            same = f1 == 1.0
            in_order = not ordered or all(_rows_equal(a, b) for a, b in zip(exp, projected))
            reason = None if same and in_order else "rows are correct but in the wrong order" if same else \
                f"{shared} of {len(exp)} expected rows found, {len(projected)} returned"
            best = Comparison(same and in_order, round(f1, 4), reason)
            if best.match:
                break
    return best
