"""Built-in rules: question -> QuerySpec -> SQL, in milliseconds.

Nothing maps a question to a stored query. The parser recognises business concepts (metrics,
dimensions, filters, periods, rankings) and the compiler assembles SQL from them using the
foreign-key graph discovered from the live database.

Two rules keep it honest:
* A metric is only aggregated at a grain whose joins are all many-to-one, so joins can never
  double count.
* Every meaningful word must be understood. Leftover words trigger a clarification, not a guess.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

from app.schemas.sql_schemas import GeneratedSQL, QueryParam, SchemaSnapshot

ALIAS = {"customers": "c", "orders": "o", "order_items": "oi", "products": "p", "categories": "cat",
         "payments": "pay", "reviews": "r"}


# --------------------------------------------------------------------------- semantic layer
@dataclass(frozen=True)
class Grain:
    base: str
    expr: str
    where: str = ""


@dataclass(frozen=True)
class Metric:
    label: str
    pattern: str
    grains: tuple[Grain, ...]
    needs: tuple[str, ...] = ()        # extra tables the expression reads
    completed_only: bool = False       # business rule: only completed orders count
    round_to: int | None = None
    note: str = ""


NET = "oi.quantity * oi.unit_price * (1 - oi.discount / 100.0)"
PROFIT = "oi.quantity * (oi.unit_price * (1 - oi.discount / 100.0) - p.cost)"
REVENUE_NOTE = "Revenue counts completed orders only, net of item discounts."

METRICS: dict[str, Metric] = {  # order matters: more specific phrases first
    "average_order_value": Metric("average order value", r"(average|avg|mean) (order|basket)( value| size| amount)?|\baov\b|average (value|amount) of (an? |our )?orders?|average (spend|spending) per order|(spend|spends|spent|pay) on average( per order| each time)?",
                                  (Grain("orders", "AVG(o.total_amount)"),), completed_only=True, round_to=2, note="Average order value is measured over completed orders."),
    "gross_margin_pct": Metric("gross margin", r"(gross |profit )?margins?( percentage| percent| %)?|profitability",
                               (Grain("order_items", f"100.0 * SUM({PROFIT}) / NULLIF(SUM({NET}), 0)"),), ("products",), True, 2,
                               "Gross margin is (net sales - unit cost) / net sales; operating costs and taxes are not stored."),
    "gross_profit": Metric("gross profit", r"(gross )?profits?", (Grain("order_items", f"SUM({PROFIT})"),), ("products",), True, 2,
                           "This is gross profit (net sales minus product cost). Taxes, salaries and other operating costs are not stored."),
    "average_rating": Metric("average rating", r"(average |avg |mean )?(product |customer |review )*(ratings?|review scores?)|\b(best|highest|top|worst|lowest)[ -]rated|\brated\b",
                             (Grain("reviews", "AVG(r.rating)"),), round_to=2),
    "review_count": Metric("number of reviews", r"(number|count) of (product |customer )?reviews|how many (product |customer )?reviews|review counts?|(most|fewest) (reviews|reviewed)|total reviews",
                           (Grain("reviews", "COUNT(*)"),)),
    "units_sold": Metric("units sold", r"(number of |how many |total )?(units|items|quantity|quantities)( were| was| are)?( sold| ordered)?|(best|top|worst|highest|most|least)[ -]?(selling|sold|popular)|(best|top)[ -]?sellers?|sales volume|how many (?!different|distinct|customers|orders|categories).{0,40}\bsold\b",
                         (Grain("order_items", "SUM(oi.quantity)"),), completed_only=True, note="Units sold counts completed orders only."),
    "inventory_value": Metric("inventory value", r"(inventory|stock) value|value of (our |the )?(inventory|stock)", (Grain("products", "SUM(p.stock_quantity * p.cost)"),),
                              round_to=2, note="Inventory value is stock quantity times unit cost."),
    "units_in_stock": Metric("units in stock", r"(total |units in |units of |how many units (do we have )?in )(stock|inventory)|stock levels?|(most|least|highest|lowest) (stock|inventory)( quantity)?", (Grain("products", "SUM(p.stock_quantity)"),)),
    "average_price": Metric("average list price", r"(average|avg|mean) (product |list |unit )*prices?( of (a |our )?products?)?", (Grain("products", "AVG(p.price)"),), round_to=2),
    "average_discount": Metric("average discount %", r"(average|avg|mean) discounts?( percentage| percent| rate)?", (Grain("order_items", "AVG(oi.discount)"),), round_to=2,
                               note="Discounts are stored as percentages per order line; the average covers every line, including those with no discount."),
    "collected_amount": Metric("collected payments", r"(amount|money|payments?) (we )?(collected|received|paid)|collected( payments| amount| money)?|(total |value of )(completed )?payments?( amount)?|payment (amount|value|volume)s?|amount of payments",
                               (Grain("payments", "SUM(pay.amount)", "pay.payment_status = 'completed'"),), round_to=2, note="Only completed payments count as collected money."),
    "payment_count": Metric("number of payments", r"(number|count) of (\w+ )?payments|how many (\w+ )?payments|payment counts?|payments? attempts?",
                            (Grain("payments", "COUNT(*)"),)),
    "revenue": Metric("revenue", r"(total |net |gross |overall )*(revenues?|sales( figures?| amount| value)?|turnover|earnings)|(money|much|amount) (did |do |have |has )?(we |our \w+ |the (company|business|store) )?(make|made|earn(ed)?|sold|sell|generated?)|(spent|spend|spending|spenders?|spends)( the most)?( money)?|lifetime value|(did|have) we (earn(ed)?|make|made)( in total)?|order value|total (order )?amounts?|(?<=refunded )(amount|value|money)|refunds|(most |least )?(money|cash)( in)?",
                      (Grain("orders", "SUM(o.total_amount)"), Grain("order_items", f"SUM({NET})"),
                       Grain("payments", "SUM(pay.amount)", "pay.payment_status = 'completed'")), completed_only=True, round_to=2, note=REVENUE_NOTE),
    "order_count": Metric("number of orders", r"(number|count|total number) of (\w+ )?orders|how many (\w+ )?orders|orders? (counts?|volume)|total orders|(most|fewest|highest|least|more|fewer)( number of)? orders|orders(?= (by|per|for each|in each|placed (by|per|each)) )|how many times",
                          (Grain("orders", "COUNT(*)"), Grain("order_items", "COUNT(DISTINCT oi.order_id)"), Grain("payments", "COUNT(DISTINCT pay.order_id)"))),
    "customer_count": Metric("number of customers", r"(number|count|total number) of (\w+ )?(customers|buyers|clients)|how many (\w+ )?(customers|buyers|clients|people)|customer counts?|total customers|(most|fewest) customers|customers(?= (by|per|in each|for each) )|(size of )?(our )?customer base|new (customers|registrations|signups)( registered| signed up)?|customer (registrations|signups)|registrations",
                             (Grain("customers", "COUNT(*)"), Grain("orders", "COUNT(DISTINCT o.customer_id)"), Grain("order_items", "COUNT(DISTINCT o.customer_id)"))),
    "product_count": Metric("number of products", r"(number|count|total number) of (\w+ )?products|how many (different |distinct )?(\w+ )?products|product counts?|total products|(most|fewest) products|products(?= (by|per|in each|for each) )",
                            (Grain("products", "COUNT(*)"), Grain("order_items", "COUNT(DISTINCT oi.product_id)"))),
    "category_count": Metric("number of categories", r"(number|count) of (product )?categories|how many (different |distinct )?(product )?categories", (Grain("categories", "COUNT(*)"),)),
}
COUNT_METRIC = {"customers": "customer_count", "products": "product_count", "orders": "order_count", "payments": "payment_count",
                "reviews": "review_count", "categories": "category_count"}


@dataclass(frozen=True)
class Dimension:
    label: str
    pattern: str
    table: str                          # "" for time dimensions
    select: tuple[tuple[str, str], ...]  # (expression, column alias)
    group: tuple[str, ...]


def _dim(label, pattern, table, column, alias=None) -> Dimension:
    return Dimension(label, pattern, table, ((column, alias or column.split(".")[1]),), (column,))


CUSTOMER_NAME = "c.first_name || ' ' || c.last_name"
DIMENSIONS: dict[str, Dimension] = {
    "product": Dimension("product", r"products?|items?", "products", (("p.product_name", "product_name"),), ("p.product_id", "p.product_name")),
    "category": Dimension("category", r"(product )?(category|categories)|departments?", "categories", (("cat.category_name", "category_name"),), ("cat.category_id", "cat.category_name")),
    "segment": _dim("customer segment", r"(customer )?segments?|types? of customers?|customer types?", "customers", "c.customer_segment"),
    "customer": Dimension("customer", r"customers?|clients?|buyers?|shoppers?|who", "customers", (("c.customer_id", "customer_id"), (CUSTOMER_NAME, "customer_name")), ("c.customer_id", "c.first_name", "c.last_name")),
    "region": _dim("region (state)", r"regions?|states?|provinces?|territor(y|ies)", "customers", "c.state"),
    "country": _dim("country", r"countr(y|ies)", "customers", "c.country"),
    "city": _dim("city", r"(shipping |delivery )?(city|cities)|locations?", "orders", "o.shipping_city"),
    "home_city": _dim("customer city", r"(?!)", "customers", "c.city"),
    "order_status": _dim("order status", r"(order )?status(es)?", "orders", "o.order_status"),
    "payment_status": _dim("payment status", r"payment status(es)?", "payments", "pay.payment_status"),
    "payment_method": _dim("payment method", r"(payment )?(methods?|modes?|types?)( of payment)?|ways? of paying", "payments", "pay.payment_method"),
    "month": Dimension("month", r"month by month|month to month|months?|monthly", "", (), ()),
    "quarter": Dimension("quarter", r"quarter by quarter|quarters?|quarterly", "", (), ()),
    "year": Dimension("year", r"year by year|years?|yearly|annual(ly)?", "", (), ()),
    "day": Dimension("day", r"days?|daily|dates?", "", (), ()),
}
TIME_DIMS = ("month", "quarter", "year", "day")
DATE_COLUMN = {"orders": "o.order_date", "order_items": "o.order_date", "payments": "pay.payment_date",
               "reviews": "r.review_date", "customers": "c.registration_date", "products": "p.created_at"}

ENTITY_DIM = {"products": "product", "categories": "category", "customers": "customer"}
ENTITIES = {  # noun pattern, columns shown in a plain listing, default order
    "orders": (r"orders?|purchases?", (("o.order_id", "order_id"), (CUSTOMER_NAME, "customer_name"), ("o.order_date", "order_date"), ("o.order_status", "order_status"),
                                       ("o.shipping_city", "shipping_city"), ("o.total_amount", "total_amount")), "o.order_date DESC, o.order_id DESC", ("customers",)),
    "payments": (r"payments?|transactions?", (("pay.payment_id", "payment_id"), ("pay.order_id", "order_id"), ("pay.payment_date", "payment_date"), ("pay.payment_method", "payment_method"),
                                              ("pay.payment_status", "payment_status"), ("pay.amount", "amount")), "pay.payment_date DESC, pay.payment_id DESC", ()),
    "reviews": (r"reviews?|feedback", (("r.review_id", "review_id"), ("p.product_name", "product_name"), ("r.rating", "rating"), ("r.review_text", "review_text"), ("r.review_date", "review_date")),
                "r.review_date DESC, r.review_id DESC", ("products",)),
    "customers": (r"customers?|clients?|buyers?|shoppers?|who", (("c.customer_id", "customer_id"), ("c.first_name", "first_name"), ("c.last_name", "last_name"), ("c.city", "city"), ("c.state", "state"),
                                                                 ("c.customer_segment", "customer_segment"), ("c.registration_date", "registration_date")), "c.customer_id", ()),
    "products": (r"products?|items?", (("p.product_name", "product_name"), ("cat.category_name", "category_name"), ("p.price", "price"), ("p.stock_quantity", "stock_quantity")), "p.product_name", ("categories",)),
    "categories": (r"(product )?(categories|category)", (("cat.category_name", "category_name"), ("cat.description", "description")), "cat.category_name", ()),
}

# Attribute superlatives on a single table: "most expensive product", "latest orders".
ATTRIBUTES = [  # pattern, entity, column, direction
    (r"most expensive|priciest|highest[ -](price|priced)|(?<!\w)costliest", "products", "p.price", "DESC"),
    (r"cheapest|least expensive|lowest[ -](price|priced)|most affordable", "products", "p.price", "ASC"),
    (r"(largest|biggest|highest[ -]value|most valuable|most expensive|highest)(?= (single )?orders?\b)", "orders", "o.total_amount", "DESC"),
    (r"(smallest|lowest[ -]value|cheapest)(?= (single )?orders?\b)", "orders", "o.total_amount", "ASC"),
    (r"(latest|most recent|newest|recent|last)(?= (\d+ )?(\w+ )?(orders?|payments?|reviews?|customers?|products?)\b)", None, "date", "DESC"),
    (r"(oldest|earliest|first)(?= (\d+ )?(\w+ )?(orders?|payments?|reviews?|customers?|products?)\b)", None, "date", "ASC"),
]

NUMBER_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())} | {"fifteen": 15, "twenty": 20}
MONTHS = {m: i for i, m in enumerate("january february march april may june july august september october november december".split(), 1)}
MONTHS |= {m[:3]: i for m, i in list(MONTHS.items())} | {"sept": 9}
MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
DATE_RE = rf"\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}(?:st|nd|rd|th)? (?:of )?(?:{MONTH_RE})(?:,? \d{{4}})?|(?:{MONTH_RE}) \d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?(?!\d)|(?:{MONTH_RE})(?:,? \d{{4}})?|\d{{4}}"

STOPWORDS = set("""live lives living located given went still catalogue catalog came come comes coming ended end people use used uses brings bringing a an the of to in on for from and or is are was were be been do does did have has had having our we us i me my you your
with by per each every at as that which what who whose whom when where how show list give tell display find get fetch return see view want need
would like could can please all any there total overall number count amount many much value names name details detail information info data
identify ship placed place made make generated generate generates earned bring brought in into sell sold sells selling order ordered ordering registered
signed up company business store shop so far ever currently current now right also just only between their them it its this these those
terms based across among within added created launched introduced during over time period top belong belongs highest most lowest breakdown break down
split group grouped different various respective exist us rank ranked ranking result results out using through via
shipping sum figure figures performance performed perform more less than has got sorted sort descending ascending
s re ve d""".split()) - {"top", "highest", "most", "lowest", "more", "less", "than", "between"}  # these must be understood, never ignored


class NotUnderstood(Exception):
    """The question cannot be compiled faithfully. `kind` matches the Answerability labels."""

    def __init__(self, message: str, kind: str = "ambiguous", missing: list[str] | None = None, needed: list[str] | None = None):
        super().__init__(message)
        self.kind, self.missing, self.needed = kind, missing or [], needed or []


@dataclass
class Filter:
    table: str
    column: str          # with alias, e.g. o.shipping_city
    op: str              # = | IN | > | >= | < | <= | <>
    value: Any
    label: str = ""


@dataclass
class QuerySpec:
    shape: str = "aggregate"           # aggregate | list | anti | growth | share | repeat | lookup | rate
    metric: str | None = None
    dims: list[str] = field(default_factory=list)
    entity: str | None = None
    filters: list[Filter] = field(default_factory=list)
    start: str | None = None           # inclusive ISO date
    end: str | None = None             # exclusive ISO date
    period: str = ""
    having: list[tuple[str, str, float]] = field(default_factory=list)   # metric, operator, value
    order: str | None = None           # ASC | DESC on the metric
    order_column: str | None = None
    limit: int | None = None
    count_only: bool = False
    anti_target: str | None = None
    prefer_orders: bool = False        # count customers through their orders
    assumptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "QuerySpec":
        data = dict(data)
        data["filters"] = [Filter(**f) for f in data.get("filters", [])]
        data["having"] = [tuple(h) for h in data.get("having", [])]
        return cls(**data)

    def describe(self) -> str:
        """Readable restatement, shown to the user for follow-up questions."""
        what = METRICS[self.metric].label if self.metric else (self.entity or "records")
        parts = [what]
        if self.dims:
            parts.append("by " + " and ".join(DIMENSIONS[d].label for d in self.dims))
        if self.limit:
            parts.append(f"(top {self.limit})" if self.order != "ASC" else f"(bottom {self.limit})")
        parts += [f"for {f.label}" for f in self.filters if f.label]
        if self.period:
            parts.append(f"in {self.period}")
        return " ".join(parts)


# --------------------------------------------------------------------------- periods
def _month_shift(d: date, months: int) -> date:
    index = d.year * 12 + d.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


def _parse_date(raw: str, today: date) -> tuple[date, date]:
    """Return [start, end) for a day, a month or a year."""
    raw = raw.strip().lower().replace(",", "")
    try:
        if m := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", raw):
            d = date(int(m[1]), int(m[2]), int(m[3]))
            return d, d + timedelta(days=1)
        if re.fullmatch(r"\d{4}", raw):
            return date(int(raw), 1, 1), date(int(raw) + 1, 1, 1)
        month = next(MONTHS[w] for w in raw.split() if w in MONTHS)
        years, days = re.findall(r"\b\d{4}\b", raw), re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", raw)
        year = int(years[0]) if years else (today.year if month <= today.month else today.year - 1)
        if days:
            d = date(year, month, int(days[0]))
            return d, d + timedelta(days=1)
        return date(year, month, 1), _month_shift(date(year, month, 1), 1)
    except ValueError as exc:
        raise NotUnderstood(f"'{raw}' is not a valid date.") from exc


class QuestionParser:
    def __init__(self, question: str, snapshot: SchemaSnapshot, state: dict | None = None):
        self.raw = question
        self.text = re.sub(r"\s+", " ", re.sub(r"[?!\"“”;()]|(?<=\w)[.,](?=\s|$)|'s\b|’s\b|'", " ", question.lower().replace("’", "'"))).strip()
        self.text = re.sub(r"\bproduct (?=categor)", "", self.text)
        self.snapshot = snapshot
        self.today = date.fromisoformat(snapshot.reference_date)
        self.state = state or {}
        self.used = [False] * len(self.text)
        self.spec = QuerySpec()

    # ---------------------------------------------------------------- matching helpers
    def take(self, pattern: str, consume: bool = True) -> re.Match | None:
        """First match that does not overlap words already understood."""
        regex, pos = re.compile(rf"(?<![\w-])(?:{pattern})(?![\w])"), 0
        while m := regex.search(self.text, pos):
            if not any(self.used[m.start():m.end()]):
                if consume:
                    self.mark(m)
                return m
            pos = m.start() + 1      # a shorter match may start later
        return None

    def has(self, pattern: str) -> bool:
        return re.search(rf"(?<!\w)(?:{pattern})(?!\w)", self.text) is not None

    def mark(self, m: re.Match) -> None:
        self.used[m.start():m.end()] = [True] * (m.end() - m.start())

    # ---------------------------------------------------------------- pipeline
    def parse(self) -> tuple[QuerySpec, bool]:
        """Return the query plan and whether it depends on the previous turn."""
        s = self.spec
        previous = QuerySpec.from_dict(self.state["spec"]) if self.state.get("spec") else None
        self.take(r"(?:shipped|delivered|sent|going|shipping|delivery)(?= to\b)")  # a destination, not an order status
        self.take(r"(?:given|written|left|placed|made|posted|submitted) by (?:our |the )?(?:customers|buyers|people)")  # who acted, not a grouping
        self._periods()
        self._values()
        special = self._anti() or self._repeat()
        if not special:
            self._thresholds()
            self._attribute()
            self._metric()
            self._ranking()
            self._dimensions()
            self._shape()
        follow_up = self._follow_up(previous)
        self._entity(special or follow_up)
        self._singular_limit()
        self._check_leftovers()
        self._resolve_city_scope()
        self._finish(follow_up)
        return s, follow_up

    # ---------------------------------------------------------------- periods
    def _set_period(self, start: date | None, end: date | None, label: str) -> bool:
        self.spec.start = start.isoformat() if start else None
        self.spec.end = end.isoformat() if end else None
        self.spec.period = label
        return True

    def _periods(self) -> None:
        """Read the period, and a second one when two consecutive periods are compared."""
        s = self.spec
        if not self._period():
            return
        first, unit = (s.start, s.end, s.period), None
        if not self._period():
            return
        for word in ("month", "quarter", "year"):
            if self.text.count(word) >= 2 or (word == "month" and len(re.findall(rf"\b({MONTH_RE})\b", self.text)) >= 2):
                unit = word
                break
        spans = sorted([first[:2], (s.start, s.end)], key=lambda p: p[0] or "")
        if unit is None or not all(all(p) for p in spans) or spans[0][1] != spans[1][0]:
            raise NotUnderstood("I can compare two periods only when one directly follows the other, such as this month and last month. "
                                "Try asking for the monthly figures over the whole range.")
        self._set_period(date.fromisoformat(spans[0][0]), date.fromisoformat(spans[1][1]), f"{first[2]} and {s.period}")
        s.dims = [unit]
        self.take("compared?( to| with)?|comparison|versus|vs|with|against")

    def _period(self) -> bool:
        t, tomorrow = self.today, self.today + timedelta(days=1)
        month0, q0 = t.replace(day=1), date(t.year, 3 * ((t.month - 1) // 3) + 1, 1)
        num = rf"(\d+|{'|'.join(NUMBER_WORDS)})"
        if m := self.take(rf"(?:in |for |over |during |within )?(?:the )?(?:last|past|previous) {num} (day|week|month|year)s?"):
            n, unit = self._int(m[1]), m[2]
            if unit in ("day", "week"):
                start = tomorrow - timedelta(days=n * (7 if unit == "week" else 1))
            else:
                first = _month_shift(tomorrow, -n * (12 if unit == "year" else 1))
                last_day = (_month_shift(first, 1) - timedelta(days=1)).day
                start = first.replace(day=min(tomorrow.day, last_day))   # whole months when today is a month end
            return self._set_period(start, tomorrow, f"the last {n} {unit}{'s' if n != 1 else ''} to {t}")
        fixed = {
            r"last month|previous month|the month before": (_month_shift(month0, -1), month0),
            r"this month|current month|month to date|mtd": (month0, tomorrow),
            r"last quarter|previous quarter": (_month_shift(q0, -3), q0),
            r"this quarter|current quarter|quarter to date|qtd": (q0, tomorrow),
            r"last year|previous year": (date(t.year - 1, 1, 1), date(t.year, 1, 1)),
            r"this year|current year|year to date|ytd": (date(t.year, 1, 1), tomorrow),
            r"last week|past week": (tomorrow - timedelta(days=7), tomorrow),
            r"today": (t, tomorrow), r"yesterday": (t - timedelta(days=1), t),
        }
        for pattern, (start, end) in fixed.items():
            if m := self.take(rf"(?:in |for |during |over )?(?:the )?(?:{pattern})"):
                label = re.sub(r"^(in|for|during|over) ", "", m[0])
                return self._set_period(start, end, f"{label} ({start} to {end - timedelta(days=1)})")
        if m := self.take(r"(?:in |for |during )?(?:the )?q([1-4])(?: (?:of )?(\d{4}))?|(?:in |for )?(?:the )?(first|second|third|fourth) quarter(?: (?:of )?(\d{4}))?"):
            q = int(m[1]) if m[1] else ["first", "second", "third", "fourth"].index(m[3]) + 1
            year = int(m[2] or m[4] or (t.year if 3 * q - 2 <= t.month else t.year - 1))
            start = date(year, 3 * q - 2, 1)
            return self._set_period(start, _month_shift(start, 3), f"Q{q} {year}")
        if m := self.take(rf"(?:between|from) ({DATE_RE}) (?:and|to|until|till|through) ({DATE_RE})"):
            second = _parse_date(m[2], t)
            first_raw = m[1]
            if not re.search(r"\d{4}", first_raw) and (y := re.search(r"\d{4}", m[2])):
                first_raw += f" {y[0]}"
            first = _parse_date(first_raw, t)
            if first[0] >= second[1]:
                raise NotUnderstood("The start of that date range is after its end. Which dates did you mean?")
            return self._set_period(first[0], second[1], f"{first[0]} to {second[1] - timedelta(days=1)}")
        if m := self.take(rf"(since|after|before|until|starting|from) ({DATE_RE})"):
            first, last = _parse_date(m[2], t)
            if m[1] in ("before", "until"):
                return self._set_period(None, first if m[1] == "before" else last, f"the period {m[0]}")
            return self._set_period(last if m[1] == "after" else first, None, f"the period {m[0]}")
        if m := self.take(rf"(?:in|on|during|for|of) ({DATE_RE})") or self.take(rf"((?:{MONTH_RE}) \d{{4}})"):
            start, end = _parse_date(m[1], t)
            label = str(start) if (end - start).days == 1 else f"{start:%B %Y}" if (end - start).days < 32 else str(start.year)
            if not re.search(r"\d{4}", m[1]):
                self.spec.assumptions.append(f"'{m[1]}' was read as {label}, the most recent one in the data.")
            return self._set_period(start, end, label)
        return False

    @staticmethod
    def _int(raw: str) -> int:
        return int(raw.replace(",", "")) if raw[0].isdigit() else NUMBER_WORDS[raw]

    # ---------------------------------------------------------------- values stored in the database
    def _values(self) -> None:
        """Link words to real column values, e.g. 'Pune' -> orders.shipping_city."""
        found: dict[str, list[tuple[str, str, str]]] = {}
        for t in self.snapshot.tables:
            if t.table not in ALIAS:
                continue
            for c in t.columns:
                if c.name in ("first_name", "last_name"):
                    continue
                for v in c.distinct_values:
                    found.setdefault(v.lower(), []).append((t.table, c.name, v))
        payments = self.has(r"payments?|transactions?|paid")
        for low in sorted(found, key=len, reverse=True):
            pattern = re.escape(re.sub(r"\s+", " ", low))
            if low == "cancelled":
                pattern = "cancel(?:l?ed|s)?"
            elif low == "failed":
                pattern = "fail(?:ed|s|ing)?"
            elif low in ("consumer", "small business"):
                pattern = rf"{pattern}(?:e?s)?"
            sources = found[low]
            columns = {c for _, c, _ in sources}
            if low == "delhi" and self.has("new delhi"):
                continue
            suffix = {"category_name": r"(?: (?:category|products?|items?))?", "order_status": r"(?: status)?", "state": r"(?: state| region)?",
                      "customer_segment": r"(?: segment| customers?)?"}
            tail = next((suffix[c] for c in suffix if c in columns), "")
            keep = "customers?" if "customer_segment" in columns else "products?|items?" if "category_name" in columns else None
            while m := self.take(pattern + tail):
                if keep and (k := re.search(rf"(?:{keep})$", m[0])):  # leave the noun for entity detection
                    self.used[m.start() + k.start():m.end()] = [False] * (m.end() - m.start() - k.start())
                table, column, value = self._pick(sources, payments, m)
                same = next((f for f in self.spec.filters if f.column == f"{ALIAS[table]}.{column}"), None)
                if same:
                    values = (same.value if isinstance(same.value, list) else [same.value]) + [value]
                    same.op, same.value, same.label = "IN", list(dict.fromkeys(values)), ", ".join(dict.fromkeys(values))
                else:
                    self.spec.filters.append(Filter(table, f"{ALIAS[table]}.{column}", "=", value, value))
        if self.take("out of stock|sold out|unavailable|no stock"):
            self.spec.filters.append(Filter("products", "p.stock_quantity", "=", 0, "out of stock"))
        elif self.take("(?<!units )(?<!items )in stock"):
            self.spec.filters.append(Filter("products", "p.stock_quantity", ">", 0, "in stock"))

    def _pick(self, sources, payments: bool, m: re.Match):
        by_column = {c: (t, c, v) for t, c, v in sources}
        if "payment_status" in by_column and "order_status" in by_column:
            near = self.text[max(0, m.start() - 25):m.end() + 12]
            return by_column["payment_status" if payments and not re.search(r"\borders?\b", near) else "order_status"]
        if "state" in by_column and re.search(r"(state|region)", m[0]):
            return by_column["state"]
        for column in ("shipping_city", "city", "state", "country"):
            if column in by_column:
                return by_column[column]
        return sources[0]

    def _resolve_city_scope(self) -> None:
        """'Customers in Pune' is about home city; 'orders/revenue in Pune' is about delivery city."""
        s = self.spec
        about_people = (s.entity == "customers" and s.shape in ("list", "anti") and not s.metric) or (s.metric == "customer_count" and not s.prefer_orders)
        if about_people:
            s.dims = ["home_city" if d == "city" else d for d in s.dims]
            for f in s.filters:
                if f.column == "o.shipping_city":
                    f.table, f.column = "customers", "c.city"
        if s.metric in ("payment_count",) or (s.entity == "payments" and s.shape == "list"):
            s.dims = ["payment_status" if d == "order_status" else d for d in s.dims]

    # ---------------------------------------------------------------- special shapes
    def _anti(self) -> bool:
        s = self.spec
        negative = r"(?:never|not|nobody(?: has| have| ever)*|no one(?: has| ever)*|no|without(?: any)?|haven t|have not|has not|hasn t|didn t|did not|zero|yet to|don t have|do not have|don t|inactive)"
        noun = self.take(r"products?|items?|customers?|categories|buyers?|who", consume=False)
        if not noun or not self.has(negative):
            return False
        entity = {"p": "products", "i": "products", "b": "customers", "w": "customers"}.get(noun[0][0]) or ("categories" if noun[0].startswith("cat") else "customers")
        action = r"(?:orders?|ordered|purchas\w*|bought|buy|sold|sales?|sell|reviews?|reviewed)"
        m = self.take(rf"{negative}(?: (?:been|had|have|has|any|an|a|made|placed|yet|received|gotten|got|left|single|to|written|with)){{0,4}} {action}(?: any| a)?(?: (?:products?|orders?|purchases?|reviews?|anything|items?|sales))?(?: yet| at all)?") \
            or self.take(r"inactive|unsold")
        if not m:
            return False
        if self.take("how many|number of|count of|count"):
            s.count_only = True
        self.take({"products": "products?|items?", "customers": "customers?|buyers?|who", "categories": "categories"}[entity])
        s.shape, s.entity = "anti", entity
        s.anti_target = "reviews" if "review" in m[0] else "orders"
        if entity == "customers" and s.anti_target == "orders" and s.period:
            s.assumptions.append("Customers who never ordered are included, with no last order date.")
        if any(f.table not in _closure(entity, self.snapshot) | ({"orders"} if entity == "customers" else set()) for f in s.filters):
            raise NotUnderstood("I can list records without activity, but not combined with that filter. Could you simplify the question?")
        return True

    def _repeat(self) -> bool:
        if not self.take(r"(repeat|returning|loyal) (customers?|buyers?)|(customers?|buyers?|who) (?:who |that )?(?:have |has )?(placed |ordered |bought |purchased )(?:orders? )?(more than once|multiple (?:times|orders)|again)"):
            return False
        s = self.spec
        s.shape, s.entity = "repeat", "customers"
        s.count_only = bool(self.take("how many|number of|count of"))
        s.assumptions.append("A repeat customer has two or more completed orders.")
        return True

    # ---------------------------------------------------------------- numbers
    def _thresholds(self) -> None:
        num = rf"(?:₹|rs\.? ?|inr ?|\$)?(\d[\d,]*(?:\.\d+)?|{'|'.join(NUMBER_WORDS)})"
        ops = {r"more than|over|above|greater than|exceeding|higher than": ">", r"at least|minimum(?: of)?": ">=",
               r"less than|under|below|cheaper than|fewer than|lower than": "<", r"at most|up to|no more than": "<=", r"exactly": "="}
        for pattern, op in ops.items():
            while m := self.take(rf"(?:(?:have |having |with )?(?:an? )?(?:average |avg )?(?:rating|price) |costing |priced |with (?:a )?stock |spent |spending )?(?:is |are |of )?(?:{pattern}) {num}(?: (orders?|reviews?|units?|stars?|rupees|inr|items|products|customers))?(?: in (stock))?"):
                raw = m[1].replace(",", "")
                value = float(raw) if raw[0].isdigit() else float(NUMBER_WORDS[raw])
                value = int(value) if value == int(value) else value
                unit, words = (m[2] or "").rstrip("s"), m[0]
                s = self.spec
                if unit == "order":
                    s.having.append(("order_count", op, value))
                elif unit == "review":
                    s.having.append(("review_count", op, value))
                elif m[3] or "stock" in words or (unit in ("unit", "item") and self.has("stock")):
                    s.filters.append(Filter("products", "p.stock_quantity", op, value, f"stock {op} {value}"))
                elif unit == "unit" or unit == "item":
                    s.having.append(("units_sold", op, value))
                elif unit == "star" or "rating" in words or self.has("rated|ratings?"):
                    s.having.append(("average_rating", op, value))
                elif self.has(r"spen[dt]\w*|revenue|sales"):
                    s.having.append(("revenue", op, value))
                elif self.has(r"orders?") and not self.has("products?"):
                    s.filters.append(Filter("orders", "o.total_amount", op, value, f"order total {op} {value}"))
                elif self.has(r"products?|items?|price\w*|cost\w*"):
                    s.filters.append(Filter("products", "p.price", op, value, f"price {op} {value}"))
                elif self.has("payments?"):
                    s.filters.append(Filter("payments", "pay.amount", op, value, f"amount {op} {value}"))
                else:
                    raise NotUnderstood(f"What should be {m[0].strip()}? For example price, order total or number of orders.")
                self.take("pric(e|es|ed|ing)|cost(s|ing)?")

    # ---------------------------------------------------------------- metric, ranking, dimensions
    def _attribute(self) -> None:
        for pattern, entity, column, direction in ATTRIBUTES:
            if entity and not self.has(ENTITIES[entity][0]):
                continue
            if m := self.take(pattern):
                s = self.spec
                s.shape, s.order = "list", direction
                if entity is None:
                    noun = re.search(r"(order|payment|review|customer|product)", self.text[m.end():])[1]
                    entity = next(e for e in ENTITIES if e.startswith(noun))
                    column = DATE_COLUMN[entity]
                s.entity, s.order_column = entity, column
                self.take("ones?")
                return

    def _metric(self) -> None:
        s = self.spec
        if s.order_column:
            return
        matches = []
        for rank, (name, metric) in enumerate(METRICS.items()):
            if m := self.take(metric.pattern, consume=False):
                matches.append((rank, name, m))
        if not matches:
            if s.having:
                s.metric = s.having[0][0]
            return
        # A money metric and a count can both be mentioned ("customers with more orders"); the first listed wins.
        _, s.metric, chosen = matches[0]
        # "how many orders", "total sales" and similar superlative wording also sets the sort direction.
        if m := re.search(r"\b(most|highest|best|top|fewest|least|lowest|worst)\b", chosen[0]):
            s.order = "ASC" if m[1] in ("fewest", "least", "lowest", "worst") else "DESC"
        self.mark(chosen)
        second = [n for _, n, m in matches[1:] if m.end() <= chosen.start() or m.start() >= chosen.end()]
        extra = [n for n in second if n not in ("order_count", "customer_count", "product_count", "units_sold", "revenue", "gross_profit")
                 or re.search(r"\b(and|versus|vs|compared (to|with))\b", self.text)]
        if extra and not s.having:
            raise NotUnderstood(f"I can answer one measure at a time. Do you want {METRICS[s.metric].label} or {METRICS[extra[0]].label}?")
        if s.metric in ("customer_count", "product_count") and self.has(r"ordered|bought|purchased|placed|buying|sold|sell"):
            s.prefer_orders = True
            self.take("(?:who )?(?:have |has )?(?:ordered|bought|purchased)")

    def _ranking(self) -> None:
        s = self.spec
        num = rf"(\d+|{'|'.join(NUMBER_WORDS)})"
        noun = r"(?:products?|customers?|categories|category|cities|city|regions?|states?|countries|orders?|items?|months?|buyers?|spenders?|clients?|payments?|reviews?|best|top|most|highest|lowest|cheapest|payment methods?|segments?|sellers|selling|days?|quarters?)"
        if m := self.take(rf"(top|bottom|best|first|worst) {num}"):
            s.limit, direction = self._int(m[2]), "ASC" if m[1] in ("bottom", "worst") else "DESC"
            s.order = s.order or direction
        elif m := self.take(rf"{num}(?= (?:\w+ )?{noun})"):
            s.limit = self._int(m[1])
        if s.limit == 0:
            raise NotUnderstood("How many rows would you like? The number must be at least 1.")
        if self.take(r"highest|most|largest|biggest|greatest|leading|top|maximum|max|strongest"):
            s.order = s.order or "DESC"
        elif self.take(r"lowest|least|smallest|fewest|bottom|minimum|min|weakest|worst"):
            s.order = "ASC"
        elif s.metric and self.take("best"):
            s.order = s.order or "DESC"

    def _dimensions(self) -> None:
        s = self.spec
        if s.order_column:
            return
        found = []
        for name, d in DIMENSIONS.items():
            if name in ("product", "customer") and s.metric in ("product_count", "customer_count") and name in s.metric:
                continue
            m = self.take(rf"(?:(?:by|per|for|in|across|between|with|among|from|of|and|(?:for |in )?each|every) )?(?:the |each |every |different |our |all )*(?:{d.pattern})", consume=False)
            if m:
                found.append((m.start(), name, m))
        found.sort(key=lambda f: f[0])
        filtered = {f.column for f in s.filters}
        explicit = r"^(by|per|across|between|each|every|for each|in each|for every)\b"
        for _, name, m in found:
            if any(self.used[m.start():m.end()]):
                continue
            d = DIMENSIONS[name]
            is_by = re.search(explicit, m[0]) is not None or (m[0].startswith("and ") and bool(s.dims)) or re.search(r"\b(monthly|quarterly|yearly|annual|annually|daily|(month|quarter|year) (by|to) \2)\b", m[0])
            # "revenue in Electronics category" or "orders with status completed": noun only names the filter.
            if not is_by and any(expr in filtered for expr, _ in d.select):
                self.mark(m)
                continue
            if name in TIME_DIMS and not is_by and not (s.order or self.has("trends?|compare|over time")):
                continue
            subject = name in ("customer", "product") and s.metric and not is_by and not s.order and not s.having \
                and re.search(rf"\b(do|does|did) (our |the )?(\w+ ){{0,2}}(?:{d.pattern})\b", self.text)
            value_noun = name in ("product", "customer") and s.metric and not is_by and not s.order and not s.having and any(
                self.text[:m.start()].endswith(str(f.value).lower() + " ") for f in s.filters) \
                and not re.search(r"\b(which|who|list|show)\b", self.text)      # "margin on Beauty products" is one number
            if subject or value_noun or (name == "customer" and "segment" in s.dims):   # "what do customers spend": who, not a grouping
                self.mark(m)
                continue
            if name not in s.dims:
                s.dims.append(name)
            self.mark(m)
        if s.metric in (None, "units_sold") and "payment_method" in s.dims and s.order and self.has("popular|used?|using|common|preferred"):
            self.take("common|preferred")
            s.metric = "order_count"
            s.assumptions.append("Popularity of a payment method is measured by the number of orders paid with it.")
        if len(s.dims) > 2:
            raise NotUnderstood("I can break a number down by at most two things at once. Which two matter most?")

    def _shape(self) -> None:
        s = self.spec
        if self.take(r"(month over month|month on month|mom|year over year|yoy|quarter over quarter|qoq)?\s?(growth( rate)?|growing|grew|grow|change over time|changed?|evolved?|percent(age)? change)|month over month|month on month|mom"):
            s.shape = "growth"
            s.metric = s.metric or "revenue"
            s.dims = [d for d in s.dims if d in TIME_DIMS] or ["month"]
            if len(s.dims) > 1 or s.dims[0] == "day":
                raise NotUnderstood("Growth can be shown by month, quarter or year. Which one would you like?")
            return
        if self.take(r"(what )?(percentages?|percent|share|proportion|fraction|ratio|%)( share)?( of)?|cancellation rate|refund rate"):
            status = [f for f in s.filters if f.op in ("=", "IN") and f.column in ("o.order_status", "pay.payment_status")]
            if s.dims:
                s.shape = "share"
                s.metric = s.metric or "revenue"
            elif status or self.has("cancellation rate|refund rate"):
                s.shape = "rate"
                if not status:
                    value = "cancelled" if self.has("cancellation rate") else "refunded"
                    s.filters.append(Filter("orders", "o.order_status", "=", value, value))
                self.take("orders?|payments?|transactions?")
            else:
                raise NotUnderstood("What should the percentage be split by, for example category, region or order status?")
            return
        self.take(r"trends?( of| in| for)?|over time")
        if self.has(r"trends?|over time") and s.metric and not s.dims:
            s.dims = ["month"]
        self.take(r"compare|comparison|versus|vs|compared (to|with)|difference between")

    # ---------------------------------------------------------------- conversation context
    def _follow_up(self, previous: QuerySpec | None) -> bool:
        s = self.spec
        singular = self.take(r"(?:that|this|its|it|the same)(?: (city|region|state|country|product|category|customer|month|segment|one))?")
        plural = self.take(r"(?:those|these|they|them)(?: (?:\d+ )?(cities|regions|states|countries|products|categories|customers|months|segments|ones))?") \
            or (previous and self.take("their"))
        opener = self.take(r"(?:and|now|what about|how about|only|just)(?= )") if previous else None
        self.take("contribut(ed|es|e|ing|ions?)")  # "which city contributed the most" measures whatever came before
        lookup = self.take("belongs?|belong to|fall (?:under|into)")
        has_content = bool(s.metric or s.order_column or s.entity)
        bare = not has_content and bool(s.dims or s.filters or s.period or s.order)
        listing = any(self.take(p[0], consume=False) for p in ENTITIES.values())
        reference = bool(singular or plural)
        if not (reference or lookup or opener or (bare and not listing and (s.order or not s.dims or previous))):
            return False
        if previous is None:
            if reference or lookup:
                word = (singular or plural or lookup)[0]
                raise NotUnderstood(f"I am not sure what '{word}' refers to, because there is no earlier result in this conversation. Could you name it?")
            return False
        if s.shape in ("anti", "repeat") or (has_content and not reference and not lookup and s.dims):
            return False

        prior: dict[str, list] = self.state.get("entities") or {}
        named = (singular and singular[1]) or (plural and plural[1])
        if named and named not in ("one", "ones"):
            key = next((k for k, d in DIMENSIONS.items() if re.fullmatch(d.pattern, named)), None)
            prior = {k: v for k, v in prior.items() if k == key or (key == "city" and k == "home_city")}
            if not prior and not any(_matches_dim(f, key) for f in previous.filters):
                raise NotUnderstood(f"The previous answer did not list a {named}. Which {named} do you mean?")
        carried: list[Filter] = []
        if reference or lookup:
            for dim, values in prior.items():
                if not values or dim in TIME_DIMS:
                    continue
                if singular and len(values) > 1:
                    raise NotUnderstood(f"The previous answer listed {len(values)} results, so '{singular[0]}' could be any of them. "
                                        f"Which one do you mean: {', '.join(map(str, values[:5]))}?")
                column = "c.customer_id" if dim == "customer" else DIMENSIONS[dim].select[0][0]
                keys = self.state.get("keys", {}).get(dim) or values
                if dim == "customer" and not self.state.get("keys", {}).get(dim):
                    continue
                carried.append(Filter(DIMENSIONS[dim].table, column, "IN" if len(keys) > 1 else "=", keys if len(keys) > 1 else keys[0],
                                      ", ".join(map(str, values[:5])) + ("…" if len(values) > 5 else "")))
        if lookup or (not s.metric and s.dims and prior and plural and not s.order):
            source = next(iter(prior), None)
            if source is None or not s.dims:
                raise NotUnderstood("What should I look up for the previous result?")
            s.shape, s.dims = "lookup", [source] + [d for d in s.dims if d != source]
            s.filters = carried + s.filters
            return True
        own = {f.column for f in s.filters + carried}
        inherited = [f for f in previous.filters if f.column not in own]
        s.filters = inherited + carried + s.filters
        s.metric = s.metric or previous.metric
        if s.metric and s.shape == "aggregate" and previous.shape in ("growth", "share") and not s.dims:
            s.shape = previous.shape
        if s.metric is None and previous.entity:
            s.shape, s.entity, s.anti_target = previous.shape, previous.entity, previous.anti_target
        if not s.dims and not carried:
            s.dims = list(previous.dims)
            s.order, s.limit = s.order or previous.order, s.limit or previous.limit
        if not s.period:
            s.start, s.end, s.period = previous.start, previous.end, previous.period
        if not s.having and not s.dims:
            s.having = previous.having
        return True

    # ---------------------------------------------------------------- finishing
    def _entity(self, settled: bool) -> None:
        s = self.spec
        nouns = []
        for entity, (pattern, *_rest) in ENTITIES.items():
            if m := self.take(pattern, consume=False):
                nouns.append((m.start(), entity, m))
        nouns.sort(key=lambda n: n[0])
        dim_entities = [e for e, d in ENTITY_DIM.items() if d in s.dims]
        if settled or s.shape == "rate":
            for _, _, m in nouns:
                self.mark(m)
            return
        if s.order_column:                       # "most expensive product"
            for _, entity, m in nouns:
                if entity == s.entity:           # any other noun ("in each category") must be understood, not dropped
                    self.mark(m)
            return
        if s.metric is None and s.filters and self.has("how much"):
            s.metric = "revenue"                 # "how much have we refunded"
        if s.metric is None:
            candidates = [n[1] for n in nouns]
            entity = next((e for e in ("orders", "payments", "reviews") if e in candidates), None)
            entity = entity or next((e for e in ("products", "customers", "categories") if e in candidates + dim_entities), None)
            if entity is None:
                if not (s.dims or s.filters or s.order or s.period):
                    raise NotUnderstood("I could not find a business question in that. Try asking about sales, orders, customers, products, payments or reviews.")
                if s.dims and not s.order and all(d not in TIME_DIMS for d in s.dims):
                    s.shape = "values"           # "which countries do we have"
                    return
                raise NotUnderstood("Which measure should I use? For example revenue, number of orders, units sold or average rating.")
            others = {"product": "products", "customer": "customers", "category": "categories"}
            acted = self.take(r"(?:who |that |which )?(?:have |has |were |was |are )?(?:been )?(?:bought|purchased|ordered|sold|buying|ordering)(?: from us| by customers)?")
            if acted and entity in ("customers", "products", "categories"):   # activity, so use orders and order dates
                for _, _, m in nouns:
                    self.mark(m)
                s.metric, s.dims, s.order = ("order_count" if entity == "customers" and not any(f.table in ("products", "categories") for f in s.filters) else "units_sold"), [ENTITY_DIM[entity]], None
                return
            if s.period and entity in ("customers", "products"):
                s.assumptions.append(f"The period was applied to the date the {entity} were {'registered' if entity == 'customers' else 'added to the catalogue'}.")
            bought = entity == "customers" and any(f.table in ("products", "categories") for f in s.filters)
            for _, _, m in nouns:
                self.mark(m)
            if bought:                           # "customers who bought Aurora Laptop 14"
                s.metric, s.dims = "units_sold", ["customer"]
                return
            if s.order or [d for d in s.dims if others.get(d) not in (entity, *candidates) and d not in ("category", "customer")]:
                names = {"products": "revenue, units sold, price or rating", "customers": "total spending or number of orders"}.get(entity, "revenue or number of orders")
                raise NotUnderstood(f"What should I rank or measure the {entity} by? For example {names}.")
            s.shape, s.entity, s.dims = "list", entity, []
            return
        for _, entity, m in nouns:               # nouns that merely restate the metric's subject
            self.mark(m)

    def _singular_limit(self) -> None:
        """'Which city ...' asks for one row; 'which cities ...' and 'top cities' ask for several."""
        s = self.spec
        if s.limit or not s.order or s.shape not in ("aggregate", "list"):
            return
        if s.shape == "aggregate" and not s.dims:
            return
        superlative = r"(top|highest|most|best|lowest|least|worst|largest|biggest|smallest|fewest)"
        single = r"(product|customer|category|city|region|state|country|month|segment|quarter|year|day|payment method|item|buyer|client|spender|seller)"
        if re.search(rf"\b{superlative}( \w+){{0,2}} {single}\b(?! (values?|sizes?|segments|names))", self.text) and not re.search(rf"\b{superlative} \w+ (by|per|for each|in each) ", self.text):
            s.limit = 1
            return
        plural = r"(products|customers|categories|cities|regions|states|countries|orders|items|months|methods|segments|clients|buyers|payments|reviews|quarters|years|days|spenders|sellers|modes|types)"
        if re.search(rf"\b(which|what|top|highest|most|list|show|the|best|lowest|least|recent|latest|expensive|cheapest|selling|rated|its|largest|biggest|oldest|newest|spending|common|popular)( \w+){{0,2}} {plural}\b", self.text) \
                and not re.search(r"\b(which|what) (is |was )?(the )?(single )?(product|customer|category|city|region|state|country|month|payment method|segment|quarter|year|day)\b", self.text):
            s.limit = 10
            s.assumptions.append("Showing the top 10 because no number was given.")
        elif re.search(r"\b(by|per|each|every|compare|across)\b", self.text) and not re.search(r"\b(which|who|what)\b", self.text):
            return
        else:
            s.limit = 1

    def _check_leftovers(self) -> None:
        while self.spec.metric and self.take(METRICS[self.spec.metric].pattern):
            pass                                 # the same measure said twice, e.g. "top selling ... by units sold"
        if self.spec.metric in ("collected_amount", "revenue"):
            self.take("money|cash")
        words = [(m.group(), m.start()) for m in re.finditer(r"[\w₹$%&+-]+", self.text) if not all(self.used[m.start():m.end()])]
        unknown = [w for w, _ in words if w not in STOPWORDS and not re.fullmatch(r"[&+-]+", w)]
        if {"best", "worst", "good", "bad", "better", "performing", "performer", "performers", "important", "valuable"} & set(unknown):
            raise NotUnderstood("Best or worst by which measure? For example revenue, units sold, number of orders or average rating.")
        if unknown:
            shown = ", ".join(f"'{w}'" for w in dict.fromkeys(unknown))
            places = next((c.distinct_values for t in self.snapshot.tables if t.table == "customers" for c in t.columns if c.name == "city"), [])
            hint = ""
            if places and re.search(rf"\b(in|from|to|for|near) (the )?{re.escape(unknown[0])}\b", self.text):
                hint = f" If it is a place, the data covers: {', '.join(places)}."
            raise NotUnderstood(f"I did not understand {shown}, and I would rather ask than guess.{hint} Could you rephrase the question?")

    def _finish(self, follow_up: bool) -> None:
        s = self.spec
        if s.shape == "aggregate" and s.metric and not s.dims:
            # "Electronics and Fashion revenue": show each value, never one merged total.
            several = [f for f in s.filters if f.op == "IN" and len(f.value) < 8]
            if len(several) == 1 and not follow_up:
                s.dims = [d for d in DIMENSIONS if _matches_dim(several[0], d)][:1]
        if s.shape == "aggregate" and s.metric is None and not s.having:
            raise NotUnderstood("Which measure should I use? For example revenue, number of orders or units sold.")
        for metric, _, _ in s.having:
            if metric != s.metric and s.metric in ("customer_count", "product_count"):
                s.count_only = True              # "how many customers have more than 5 orders"
                s.dims = s.dims or ["customer" if s.metric == "customer_count" else "product"]
                s.metric = metric
        if s.having and not s.dims:
            s.dims = [ENTITY_DIM.get(s.entity or "", "customer")] if s.entity != "products" and not self.has("products?") else ["product"]
            s.shape, s.metric = "aggregate", s.metric or s.having[0][0]
        if s.having and s.dims in (["customer"], ["product"]) and self.has(rf"^how many (different )?{s.dims[0]}s"):
            s.count_only = True                  # "how many products sold in more than 40 orders"
        if s.order and s.shape == "aggregate" and not s.dims:
            if self.has(r"payment (methods?|modes?)"):
                s.dims = ["payment_method"]
            else:
                raise NotUnderstood(f"Highest or lowest {METRICS[s.metric].label} by what? For example by product, customer, category, city or month.")
        if s.metric and s.metric != "revenue" and follow_up is False and s.metric == "gross_profit":
            s.assumptions.append(METRICS[s.metric].note)


def _matches_dim(f: Filter, dim: str | None) -> bool:
    return dim is not None and dim in DIMENSIONS and any(f.column == expr for expr, _ in DIMENSIONS[dim].select)


# --------------------------------------------------------------------------- compiler
def _closure(base: str, snapshot: SchemaSnapshot) -> set[str]:
    """Tables reachable from `base` through many-to-one links only, so joins never multiply rows."""
    return set(_paths(base, snapshot))


def _paths(base: str, snapshot: SchemaSnapshot) -> dict[str, list]:
    paths, queue = {base: []}, deque([base])
    while queue:
        node = queue.popleft()
        for r in snapshot.relationships:
            if r.from_table == node and r.to_table not in paths:
                paths[r.to_table] = paths[node] + [r]
                queue.append(r.to_table)
    return paths


class SQLCompiler:
    def __init__(self, spec: QuerySpec, snapshot: SchemaSnapshot):
        self.s, self.snapshot = spec, snapshot
        self.params: dict[str, Any] = {}
        self.dialect = snapshot.dialect

    def compile(self) -> GeneratedSQL:
        s = self.s
        sql, explanation = getattr(self, f"_{s.shape}")()
        missing = [t for t in re.findall(r"(?:FROM|JOIN) (\w+) ", sql) if t in ALIAS and t not in self.snapshot.table_names]
        if missing:
            raise NotUnderstood(f"The table '{missing[0]}' is not available in this database.", "missing_data", [missing[0]], [f"a {missing[0]} table"])
        used = sorted({t for t, a in ALIAS.items() if re.search(rf"\b{t} {a}\b", sql)})
        reverse = {a: t for t, a in ALIAS.items()}
        columns = sorted({f"{reverse[a]}.{c}" for a, c in re.findall(r"\b(\w+)\.([a-z_]+)\b", sql) if a in reverse})
        assumptions = list(s.assumptions)
        if s.metric and METRICS[s.metric].note and METRICS[s.metric].note not in assumptions and not self._explicit_status():
            assumptions.append(METRICS[s.metric].note)
        if s.period and re.search(r"last|this|today|yesterday", s.period):
            assumptions.append(f"Relative dates are counted from {self.snapshot.reference_date}, the reference date of the data.")
        kind = "time_series" if any(d in TIME_DIMS for d in s.dims) else "ranking" if s.dims and s.shape not in ("lookup", "values") else \
            "scalar" if s.count_only or (s.shape == "aggregate" and not s.dims) or s.shape == "rate" else "table"
        return GeneratedSQL(sql=sql, params=[QueryParam(name=k, value=v) for k, v in self.params.items()], explanation=explanation,
                            tables_used=used, columns_used=columns, assumptions=assumptions, expected_result_type=kind)

    # ------------------------------------------------------------------ pieces
    def _bind(self, name: str, value: Any) -> str:
        key, n = name, 2
        while key in self.params:
            key, n = f"{name}_{n}", n + 1
        self.params[key] = value
        return f":{key}"

    def _where(self, f: Filter) -> str:
        name = f.column.split(".")[1]
        if f.op == "IN":
            return f"{f.column} IN ({', '.join(self._bind(name, v) for v in f.value)})"
        return f"{f.column} {f.op} {self._bind(name, f.value)}"

    def _dates(self, column: str) -> list[str]:
        out = []
        if self.s.start:
            out.append(f"{column} >= {self._bind('start_date', self.s.start)}")
        if self.s.end:
            out.append(f"{column} < {self._bind('end_date', self.s.end)}")
        return out

    def _period_expr(self, dim: str, column: str) -> str:
        if self.dialect == "sqlite":
            return {"day": column, "month": f"STRFTIME('%Y-%m', {column})", "year": f"STRFTIME('%Y', {column})",
                    "quarter": f"STRFTIME('%Y', {column}) || '-Q' || ((CAST(STRFTIME('%m', {column}) AS INTEGER) + 2) / 3)"}[dim]
        return {"day": column, "month": f"TO_CHAR({column}, 'YYYY-MM')", "year": f"TO_CHAR({column}, 'YYYY')",
                "quarter": f"EXTRACT(YEAR FROM {column}) || '-Q' || EXTRACT(QUARTER FROM {column})"}[dim]

    def _from(self, base: str, needed: set[str]) -> str:
        paths, lines, joined = _paths(base, self.snapshot), [f"FROM {base} {ALIAS[base]}"], {base}
        for table in sorted(needed - {base}, key=lambda t: (len(paths[t]), t)):
            for r in paths[table]:
                if r.to_table not in joined:
                    joined.add(r.to_table)
                    lines.append(f"JOIN {r.to_table} {ALIAS[r.to_table]} ON {ALIAS[r.to_table]}.{r.to_column} = {ALIAS[r.from_table]}.{r.from_column}")
        return "\n".join(lines)

    def _explicit_status(self) -> bool:
        return any(f.column == "o.order_status" for f in self.s.filters)

    def _core(self, metric_name: str | None = None) -> dict:
        """FROM/WHERE/GROUP pieces for a metric at a grain that cannot double count."""
        s, name = self.s, metric_name or self.s.metric
        metric = METRICS[name]
        needed = set(metric.needs) | {f.table for f in s.filters} | {DIMENSIONS[d].table for d in s.dims if DIMENSIONS[d].table}
        for other, _, _ in s.having:
            needed |= set(METRICS[other].needs)
        grain = None
        for g in metric.grains:
            if g.base in ("customers", "products") and s.prefer_orders:
                continue
            reach = _closure(g.base, self.snapshot)
            if g.base not in self.snapshot.table_names or not needed <= reach:
                continue
            if not all(any(h.base == g.base for h in METRICS[m].grains) or m == name for m, _, _ in s.having):
                continue
            grain = g
            break
        if grain is None:
            raise NotUnderstood(f"The data cannot break down {metric.label} that way without double counting. "
                                "Could you ask about a different measure or grouping?")
        reach = _closure(grain.base, self.snapshot)
        date_column = DATE_COLUMN.get(grain.base)
        if (s.start or s.end or any(d in TIME_DIMS for d in s.dims)):
            if date_column is None or grain.base == "products":
                raise NotUnderstood(f"The {metric.label} has no history over time in this database; only the current value is stored.", "missing_data",
                                    [f"{metric.label} over time"], [f"a dated history of {metric.label}"])
            needed.add("orders" if date_column.startswith("o.") else grain.base)
        conditions = [self._where(f) for f in s.filters]
        payment_status_given = any(f.column == "pay.payment_status" for f in s.filters)
        if grain.where and not payment_status_given:
            conditions.append(grain.where)
        sold = name == "product_count" and s.prefer_orders
        if (metric.completed_only or sold) and "orders" in reach and not self._explicit_status() and "order_status" not in s.dims:
            conditions.append("o.order_status = 'completed'")
            needed.add("orders")
        if "o." in grain.expr:
            needed.add("orders")
        conditions += self._dates(date_column) if date_column else []
        select, group = [], []
        for d in s.dims:
            if d in TIME_DIMS:
                expr = self._period_expr(d, date_column)
                select.append((expr, d))
                group.append(expr)
            else:
                select += list(DIMENSIONS[d].select)
                group += list(DIMENSIONS[d].group)
        expr = f"ROUND({grain.expr}, {metric.round_to})" if metric.round_to is not None else grain.expr
        return {"from": self._from(grain.base, needed), "where": conditions, "select": select, "group": group, "expr": expr,
                "raw": grain.expr, "base": grain.base, "name": name}

    @staticmethod
    def _assemble(select: list[tuple[str, str]], core: dict, tail: str = "") -> str:
        columns = ",\n       ".join(e if e.split(".")[-1] == a else f"{e} AS {a}" for e, a in select)
        sql = f"SELECT {columns}\n{core['from']}"
        if core["where"]:
            sql += "\nWHERE " + "\n  AND ".join(core["where"])
        if core["group"]:
            sql += "\nGROUP BY " + ", ".join(core["group"])
        return sql + tail

    def _having(self, core: dict) -> str:
        parts = []
        for metric, op, value in self.s.having:
            expr = core["raw"] if metric == self.s.metric else next(g.expr for g in METRICS[metric].grains if g.base == core["base"])
            parts.append(f"{expr} {op} {self._bind(f'min_{metric}' if '>' in op else f'max_{metric}', value)}")
        return "\nHAVING " + " AND ".join(parts) if parts else ""

    # ------------------------------------------------------------------ shapes
    def _aggregate(self):
        s, core = self.s, self._core()
        metric = METRICS[s.metric]
        select = core["select"] + [(core["expr"], s.metric)]
        labels = _order_keys(core["select"])
        tail = self._having(core)
        if s.count_only:
            inner = self._assemble([(core["group"][0], "entity_id")], core, tail)
            return f"SELECT COUNT(*) AS matching_count\nFROM (\n{inner}\n) matches", f"Counts each {DIMENSIONS[s.dims[0]].label} that meets the condition."
        if s.dims:
            if s.order:
                tail += f"\nORDER BY {s.metric} {s.order}, " + ", ".join(labels)
            elif any(d in TIME_DIMS for d in s.dims):
                tail += "\nORDER BY " + ", ".join(sorted(labels, key=lambda a: a not in TIME_DIMS))
            else:
                tail += f"\nORDER BY {s.metric} DESC, " + ", ".join(labels)
        if s.limit and s.dims:
            tail += f"\nLIMIT {int(s.limit)}"
        by = " and ".join(DIMENSIONS[d].label for d in s.dims)
        text = f"Calculates {metric.label}" + (f" for each {by}" if by else "") + (f" in {s.period}" if s.period else "")
        text += {"DESC": ", highest first", "ASC": ", lowest first"}.get(s.order or "", "") if s.dims else ""
        return self._assemble(select, core, tail), text + "."

    def _growth(self):
        s, core = self.s, self._core()
        dim, m = s.dims[0], s.metric
        cte = self._assemble(core["select"] + [(core["expr"], m)], core)
        previous = f"LAG({m}) OVER (ORDER BY {dim})"
        sql = (f"WITH periods AS (\n{cte}\n)\nSELECT {dim},\n       {m},\n       {previous} AS previous_{m},\n"
               f"       ROUND(100.0 * ({m} - {previous}) / NULLIF({previous}, 0), 2) AS growth_pct\nFROM periods\nORDER BY {dim}")
        return sql, f"Calculates {METRICS[m].label} per {dim} and the percentage change from the previous {dim}."

    def _share(self):
        s, core = self.s, self._core()
        if s.metric in ("average_order_value", "average_rating", "gross_margin_pct", "average_price", "average_discount"):
            raise NotUnderstood(f"A share of {METRICS[s.metric].label} is not meaningful because averages do not add up. Did you mean revenue?")
        labels = _order_keys(core["select"])
        select = core["select"] + [(core["expr"], s.metric), (f"ROUND(100.0 * {core['raw']} / SUM({core['raw']}) OVER (), 2)", "share_pct")]
        return (self._assemble(select, core, f"\nORDER BY {s.metric} DESC, " + ", ".join(labels)),
                f"Calculates each {DIMENSIONS[s.dims[0]].label}'s {METRICS[s.metric].label} and its percentage of the total.")

    def _rate(self):
        s = self.s
        target = next(f for f in s.filters if f.column in ("o.order_status", "pay.payment_status"))
        base = target.table
        others = [f for f in s.filters if f is not target]
        if not {f.table for f in others} <= _closure(base, self.snapshot):
            raise NotUnderstood("I cannot combine that percentage with that filter. Could you simplify the question?")
        core = {"from": self._from(base, {base} | {f.table for f in others}), "group": []}
        expr = f"ROUND(100.0 * SUM(CASE WHEN {self._where(target)} THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2)"
        core["where"] = [self._where(f) for f in others] + self._dates(DATE_COLUMN[base])
        label = re.sub(r"\W+", "_", str(target.label)).lower()
        return self._assemble([(expr, f"{label}_pct")], core), f"Calculates the percentage of {base} that are {target.label}."

    def _list(self):
        s = self.s
        _, columns, default_order, extra = ENTITIES[s.entity]
        needed = {s.entity, *extra} | {f.table for f in s.filters}
        reach = _closure(s.entity, self.snapshot)
        if not needed <= reach:
            raise NotUnderstood(f"I cannot filter {s.entity} that way directly. Could you ask for a measure, such as revenue or number of orders?")
        core = {"from": self._from(s.entity, needed), "group": [], "where": [self._where(f) for f in s.filters]}
        if s.start or s.end:
            if s.entity not in DATE_COLUMN:
                raise NotUnderstood(f"{s.entity.capitalize()} have no dates in this database.")
            core["where"] += self._dates(DATE_COLUMN[s.entity])
        tail = "\nORDER BY " + (f"{s.order_column} {s.order}, {default_order.split(',')[-1].strip().split(' ')[0]}" if s.order_column else default_order)
        if s.limit:
            tail += f"\nLIMIT {int(s.limit)}"
        return self._assemble(list(columns), core, tail), f"Lists {s.entity}" + (f" from {s.period}" if s.period else "") + " that match the question."

    def _values(self):
        s = self.s
        select = [c for d in s.dims for c in DIMENSIONS[d].select]
        tables = {DIMENSIONS[d].table for d in s.dims}
        base = next((t for t in ("categories", "products", "customers", "orders", "payments") if tables <= _closure(t, self.snapshot)), None)
        if base is None:
            raise NotUnderstood("Which measure should I use? For example revenue or number of orders.")
        core = {"from": self._from(base, tables), "group": [], "where": [self._where(f) for f in s.filters if f.table in _closure(base, self.snapshot)]}
        sql = self._assemble(select, core).replace("SELECT ", "SELECT DISTINCT ", 1) + "\nORDER BY " + ", ".join(_order_keys(select))
        return sql, f"Lists every {' and '.join(DIMENSIONS[d].label for d in s.dims)} in the data."

    def _lookup(self):
        s = self.s
        tables = {DIMENSIONS[d].table for d in s.dims} | {f.table for f in s.filters}
        base = next((t for t in ("products", "customers", "orders", "order_items") if tables <= _closure(t, self.snapshot)), None)
        if base is None or any(d in TIME_DIMS for d in s.dims):
            raise NotUnderstood("I cannot look that up for the previous result. Could you ask the full question?")
        select = [c for d in s.dims for c in DIMENSIONS[d].select]
        core = {"from": self._from(base, tables), "group": [], "where": [self._where(f) for f in s.filters]}
        sql = self._assemble(select, core, "\nORDER BY " + ", ".join(_order_keys(select)))
        if base != DIMENSIONS[s.dims[0]].table:
            sql = sql.replace("SELECT ", "SELECT DISTINCT ", 1)
        return sql, f"Looks up the {DIMENSIONS[s.dims[-1]].label} for each {DIMENSIONS[s.dims[0]].label} in the previous result."

    def _anti(self):
        s, a = self.s, ALIAS[self.s.entity]
        filters = [f for f in s.filters]
        where = [self._where(f) for f in filters]
        source = self._from(s.entity, {s.entity} | {f.table for f in filters} | ({"categories"} if s.entity == "products" and not s.count_only else set()))
        if s.entity == "customers" and s.anti_target == "orders" and s.period and not s.count_only:
            on = f"LEFT JOIN orders o ON o.customer_id = c.customer_id"
            sql = (f"SELECT c.customer_id, c.first_name, c.last_name, MAX(o.order_date) AS last_order_date\n{source}\n{on}"
                   + ("\nWHERE " + "\n  AND ".join(where) if where else "")
                   + "\nGROUP BY c.customer_id, c.first_name, c.last_name\nHAVING COUNT(CASE WHEN "
                   + " AND ".join(self._dates("o.order_date")) + " THEN 1 END) = 0\nORDER BY last_order_date, c.customer_id")
            return sql, f"Finds customers with no order in {s.period}, with the date of their last order."
        key = {"customers": "customer_id", "products": "product_id", "categories": "category_id"}[s.entity]
        if s.anti_target == "reviews":
            if s.entity == "categories":
                raise NotUnderstood("Reviews are stored per product. Do you want products without reviews?")
            inner, date_column = f"FROM reviews r\n    WHERE r.{key} = {a}.{key}", "r.review_date"
        elif s.entity == "customers":
            inner, date_column = "FROM orders o\n    WHERE o.customer_id = c.customer_id", "o.order_date"
        elif s.entity == "products":
            join = "\n    JOIN orders o ON o.order_id = oi.order_id" if s.period else ""
            inner, date_column = f"FROM order_items oi{join}\n    WHERE oi.product_id = p.product_id", "o.order_date"
        else:
            join = "\n    JOIN orders o ON o.order_id = oi.order_id" if s.period else ""
            inner, date_column = f"FROM products p\n    JOIN order_items oi ON oi.product_id = p.product_id{join}\n    WHERE p.category_id = cat.category_id", "o.order_date"
        inner += "".join(f" AND {d}" for d in self._dates(date_column))
        where.append(f"NOT EXISTS (\n    SELECT 1 {inner}\n)")
        columns = [("COUNT(*)", f"{DIMENSIONS[ENTITY_DIM[s.entity]].label}_count")] if s.count_only else list(ENTITIES[s.entity][1])
        sql = self._assemble(columns, {"from": source, "where": where, "group": []}, "" if s.count_only else f"\nORDER BY {ENTITIES[s.entity][2]}")
        what = "reviews" if s.anti_target == "reviews" else "orders"
        return sql, f"Finds {s.entity} with no {what}" + (f" in {s.period}" if s.period else "") + " using NOT EXISTS, so NULLs cannot hide rows."

    def _repeat(self):
        s = self.s
        s.metric, s.dims = "order_count", ["customer"]
        s.having = [("order_count", ">=", 2)]
        if not self._explicit_status():
            s.filters.append(Filter("orders", "o.order_status", "=", "completed", ""))
        s.order = "DESC"
        return self._aggregate()


def _order_keys(select: list[tuple[str, str]]) -> list[str]:
    """ORDER BY terms. `customer_id` alone is ambiguous on SQLite when joined tables share it, so keep the table prefix."""
    return [expr if expr.endswith(f".{alias}") else alias for expr, alias in select]


def follow_up_state(spec: QuerySpec, columns: list[str], rows: list[list]) -> dict[str, Any]:
    """Remember which entities an answer listed, so 'that city' or 'they' can be resolved later."""
    found: dict[str, list] = {}
    keys = {}
    if "customer_id" in columns:
        keys["customer"] = list(dict.fromkeys(r[columns.index("customer_id")] for r in rows))[:50]
    for dim in spec.dims or ([ENTITY_DIM[spec.entity]] if spec.entity in ENTITY_DIM else []):
        name = "customer_name" if dim == "customer" else (DIMENSIONS[dim].select[0][1] if DIMENSIONS[dim].select else dim)
        if name in columns:
            values = [r[columns.index(name)] for r in rows]
        elif dim == "customer" and {"first_name", "last_name"} <= set(columns):
            i, j = columns.index("first_name"), columns.index("last_name")
            values = [f"{r[i]} {r[j]}" for r in rows]
        else:
            continue
        found[dim] = list(dict.fromkeys(v for v in values if v is not None))[:50]
    return {"spec": spec.to_dict(), "entities": found, "keys": keys}
