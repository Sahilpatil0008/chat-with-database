"""Small shared helpers."""
from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Callable

_QUOTED = re.compile(r"('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\")")


def jsonable(value: Any) -> Any:
    """Convert a database value into a JSON-safe Python value."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() and value.as_tuple().exponent >= 0 else float(value)
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def map_sql(sql: str, code: Callable[[str], str] = lambda s: s, quoted: Callable[[str], str] = lambda s: s) -> str:
    """Apply one function outside quoted literals/identifiers and another inside them."""
    return "".join(quoted(p) if i % 2 else code(p) for i, p in enumerate(_QUOTED.split(sql)))


def format_value(value: Any, money: str = "") -> str:
    if value is None:
        return "no value"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return f"{money}{value:,}"
    if isinstance(value, float):
        return f"{money}{value:,.2f}"
    return str(value)


def humanize(name: str) -> str:
    return name.replace("_", " ").strip()
