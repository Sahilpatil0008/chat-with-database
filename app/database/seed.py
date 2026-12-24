"""Create the schema, deterministic demo data and the read-only role.

    python -m app.database.seed               # create and fill if empty
    python -m app.database.seed --reset       # drop the seven tables and rebuild
    python -m app.database.seed --emit-schema # rewrite app/database/schema.sql from the models
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from datetime import date, timedelta
from pathlib import Path

from sqlalchemy import Engine, create_engine, insert, inspect, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.schema import CreateIndex, CreateTable, SetColumnComment, SetTableComment

from app.config import ROOT, get_settings
from app.database.connection import admin_engine
from app.database.models import (Base, Category, Customer, Order, OrderItem, Payment, PAYMENT_METHODS, Product,
                                 Review, SEGMENTS)

SEED = 20261130
START, END = date(2025, 6, 1), date(2026, 11, 30)

CATALOGUE: dict[str, tuple[str, list[tuple[str, int, float]]]] = {
    # category: (description, [(product, price, cost ratio)])
    "Electronics": ("Phones, computers, audio and accessories.", [
        ("Aurora Laptop 14", 62990, .78), ("Nova Smartphone X", 34990, .74), ("Vertex 27in Monitor", 18990, .70),
        ("Pulse Wireless Earbuds", 3490, .52), ("Echo Bluetooth Speaker", 2790, .50), ("Orbit Fast Charger", 1290, .42)]),
    "Home & Kitchen": ("Furniture, cookware and home essentials.", [
        ("Drift Ergonomic Chair", 11990, .60), ("Terra Dinner Set", 3290, .48), ("Lumen Desk Lamp", 1890, .44),
        ("Brew Coffee Maker", 5490, .56), ("Breeze Air Purifier", 9990, .63), ("Oak Bookshelf", 7490, .58)]),
    "Fashion": ("Clothing, footwear and bags.", [
        ("Atlas Backpack", 2490, .43), ("Meridian Wool Coat", 5990, .47), ("Stride Running Shoes", 4290, .49),
        ("Indigo Denim Jacket", 3190, .45), ("Cotton Kurta Set", 1790, .40)]),
    "Beauty": ("Skincare, haircare and personal care.", [
        ("Glow Vitamin C Serum", 890, .31), ("Silk Hair Mask", 690, .30), ("Clay Face Cleanser", 450, .28),
        ("Sun Shield SPF 50", 590, .33), ("Rose Body Lotion", 390, .29)]),
    "Sports & Fitness": ("Exercise equipment and activewear.", [
        ("Apex Yoga Mat", 1290, .38), ("Titan Resistance Bands", 890, .34), ("Hydra Steel Bottle", 790, .36),
        ("Iron Dumbbell Pair", 2990, .55), ("Sprint Skipping Rope", 390, .30)]),
    "Books": ("Business, fiction and self-improvement titles.", [
        ("Data Stories", 599, .45), ("The Quiet Market", 399, .42), ("Learning SQL by Example", 799, .47),
        ("Habits That Scale", 499, .44)]),
    "Toys & Games": ("Board games, puzzles and children's toys.", [
        ("Galaxy Puzzle 1000", 990, .39), ("Strategy Board Game", 1690, .41), ("Wooden Train Set", 1490, .43),
        ("Robot Building Kit", 2890, .50)]),
    "Garden": ("Outdoor tools and planters. Newly launched category.", [
        ("Terracotta Planter", 690, .40), ("Pruning Shears", 550, .38), ("Solar Path Light", 1190, .46)]),
}
UNSOLD = {"Oak Bookshelf", "Rose Body Lotion", "Wooden Train Set", "Pruning Shears"}
OUT_OF_STOCK = {"Nova Smartphone X", "Brew Coffee Maker", "Galaxy Puzzle 1000"}

LOCATIONS = [  # city, state, country, weight
    ("Mumbai", "Maharashtra", "India", 16), ("Pune", "Maharashtra", "India", 12), ("Bengaluru", "Karnataka", "India", 15),
    ("Mysuru", "Karnataka", "India", 4), ("New Delhi", "Delhi", "India", 12), ("Hyderabad", "Telangana", "India", 10),
    ("Chennai", "Tamil Nadu", "India", 9), ("Ahmedabad", "Gujarat", "India", 7), ("Kolkata", "West Bengal", "India", 7),
    ("Jaipur", "Rajasthan", "India", 5), ("Dubai", "Dubai", "United Arab Emirates", 4), ("Singapore", "Singapore", "Singapore", 3),
]
FIRST = ("Aarav Aditi Ananya Arjun Bhavna Chirag Deepa Devansh Diya Farhan Gauri Harsh Isha Ishaan Karan Kavya Lakshmi "
         "Manish Meera Mohit Naina Neha Nikhil Pooja Pranav Priya Rahul Riya Rohan Saanvi Sameer Sara Shreya Siddharth "
         "Sneha Tanvi Varun Vikram Yash Zoya").split()
LAST = ("Agarwal Bose Chopra Das Desai Fernandes Ghosh Gupta Iyer Jain Joshi Kapoor Khan Kulkarni Kumar Mehta Menon "
        "Mishra Nair Patel Pillai Rao Reddy Saxena Shah Sharma Singh Thomas Trivedi Verma").split()
REVIEWS = {
    1: ["Stopped working within a week.", "Very disappointed with the quality."],
    2: ["Not as described.", "Below expectations for the price."],
    3: ["Does the job, nothing special.", "Average quality, delivery was fine."],
    4: ["Good value for money.", "Works well, would buy again."],
    5: ["Excellent product, highly recommended!", "Exceeded my expectations."],
}


def generate() -> dict[type, list[dict]]:
    """Build every row in memory. Same SEED, same rows, on any platform."""
    rng = random.Random(SEED)
    rows: dict[type, list[dict]] = {m: [] for m in (Category, Customer, Product, Order, OrderItem, Payment, Review)}

    for cid, (name, (desc, products)) in enumerate(CATALOGUE.items(), 1):
        rows[Category].append(dict(category_id=cid, category_name=name, description=desc))
        for pname, price, ratio in products:
            rows[Product].append(dict(
                product_id=len(rows[Product]) + 1, product_name=pname, category_id=cid, price=price,
                cost=round(price * ratio), stock_quantity=0 if pname in OUT_OF_STOCK else rng.randint(8, 400),
                created_at=START - timedelta(days=rng.randint(10, 300))))

    names = rng.sample([(f, l) for f in FIRST for l in LAST], 130)
    for i, (first, last) in enumerate(names, 1):
        city, state, country, _ = rng.choices(LOCATIONS, [loc[3] for loc in LOCATIONS])[0]
        rows[Customer].append(dict(
            customer_id=i, first_name=first, last_name=last, email=f"{first}.{last}{i}@example.com".lower(),
            city=city, state=state, country=country,
            registration_date=START - timedelta(days=120) + timedelta(days=rng.randint(0, 600)),
            customer_segment=rng.choices(SEGMENTS, [62, 18, 20])[0]))

    # Behaviour: 12 never order, ~30% churned part-way, the rest stay active; a few are heavy buyers.
    buyers = [c for c in rows[Customer] if c["customer_id"] % 11 != 0]
    profile = {}
    for c in buyers:
        begin = max(START, c["registration_date"])
        churned = rng.random() < .30 and (END - begin).days > 200
        last = begin + timedelta(days=rng.randint(30, (END - begin).days - 110)) if churned else END
        profile[c["customer_id"]] = (begin, last, rng.choice([1, 1, 2, 2, 3, 4, 7]))

    sellable = [p for p in rows[Product] if p["product_name"] not in UNSOLD]
    popularity = [rng.uniform(.4, 1.0) * (1.6 if p["price"] < 4000 else .8) for p in sellable]
    span, drafts = (END - START).days, []
    while len(drafts) < 640:
        day = START + timedelta(days=int(span * rng.random() ** .82))  # gentle growth over time
        if day.month not in (10, 11) and rng.random() < .22:            # festive season peak
            continue
        active = [c for c in buyers if profile[c["customer_id"]][0] <= day <= profile[c["customer_id"]][1]]
        if active:
            drafts.append((day, rng.choices(active, [profile[c["customer_id"]][2] for c in active])[0]))
    drafts.append((END, max(buyers, key=lambda c: profile[c["customer_id"]][2])))  # pins the reference date
    drafts.sort(key=lambda d: (d[0], d[1]["customer_id"]))

    def pay(order_id, day, status, amount, method=None):
        rows[Payment].append(dict(
            payment_id=len(rows[Payment]) + 1, order_id=order_id, payment_date=min(day, END), payment_status=status,
            payment_method=method or rng.choices(PAYMENT_METHODS, [40, 24, 14, 10, 12])[0], amount=amount))

    bought: list[tuple[int, int, date]] = []
    for oid, (day, cust) in enumerate(drafts, 1):
        recent = (END - day).days < 12
        status = rng.choices(["completed", "shipped", "pending", "cancelled", "refunded"],
                             [30, 35, 25, 8, 2] if recent else [83, 1, 1, 9, 6])[0]
        total = 0
        count = rng.choices([1, 2, 3, 4], [38, 34, 18, 10])[0]
        chosen: dict[int, dict] = {}
        while len(chosen) < count:
            p = rng.choices(sellable, popularity)[0]
            chosen[p["product_id"]] = p
        for p in chosen.values():
            qty = 1 if p["price"] > 15000 else rng.choices([1, 2, 3, 4], [60, 24, 10, 6])[0]
            # Whole-rupee prices keep line totals exact, so items always reconcile with total_amount.
            unit = round(p["price"] * (0.95 if day < date(2026, 1, 1) else 1.0))
            discount = rng.choices([0, 5, 10, 15, 20], [62, 12, 14, 7, 5])[0]
            total += qty * unit * (100 - discount)
            rows[OrderItem].append(dict(
                order_item_id=len(rows[OrderItem]) + 1, order_id=oid, product_id=p["product_id"], quantity=qty,
                unit_price=unit, discount=discount))
            if status == "completed":
                bought.append((cust["customer_id"], p["product_id"], day))
        amount = total / 100
        ship = cust["city"] if rng.random() < .93 else rng.choice(LOCATIONS)[0]
        rows[Order].append(dict(order_id=oid, customer_id=cust["customer_id"], order_date=day, order_status=status,
                                shipping_city=ship, total_amount=amount))
        if status == "cancelled":
            pay(oid, day, "failed", amount)
        elif status == "refunded":
            pay(oid, day, "refunded", amount)
        elif status == "pending":
            pay(oid, day, "pending", amount)
        else:
            if rng.random() < .07:
                pay(oid, day, "failed", amount)
            pay(oid, day + timedelta(days=rng.choice([0, 0, 0, 1])), "completed", amount)

    for cid, pid, day in sorted(rng.sample(bought, 260), key=lambda b: (b[2], b[0], b[1])):
        rating = rng.choices([1, 2, 3, 4, 5], [4, 7, 17, 38, 34])[0]
        rows[Review].append(dict(
            review_id=len(rows[Review]) + 1, customer_id=cid, product_id=pid, rating=rating,
            review_text=rng.choice(REVIEWS[rating]) if rng.random() < .8 else None,
            review_date=min(day + timedelta(days=rng.randint(2, 25)), END)))
    return rows


def emit_schema() -> str:
    """PostgreSQL DDL rendered from the ORM models."""
    dialect, out = postgresql.dialect(), ["-- Generated by `python -m app.database.seed --emit-schema`. Do not edit by hand.\n"]
    for table in Base.metadata.sorted_tables:
        out.append(re.sub(r"[ \t]+\n", "\n", str(CreateTable(table).compile(dialect=dialect)).strip()) + ";")
        out += [str(CreateIndex(ix).compile(dialect=dialect)) + ";" for ix in sorted(table.indexes, key=lambda i: i.name)]
        out.append(str(SetTableComment(table).compile(dialect=dialect)) + ";")
        out += [str(SetColumnComment(c).compile(dialect=dialect)) + ";" for c in table.columns if c.comment]
        out.append("")
    return "\n".join(out)


def ensure_database(url: str) -> None:
    """Create the PostgreSQL database if it does not exist yet."""
    parsed = make_url(url)
    if parsed.get_backend_name() != "postgresql":
        return
    server = create_engine(parsed.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with server.connect() as conn:
        if not conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": parsed.database}).scalar():
            conn.exec_driver_sql(f"CREATE DATABASE {server.dialect.identifier_preparer.quote(parsed.database)}")
    server.dispose()


def grant_readonly(engine: Engine, readonly_url: str, restricted: set[str]) -> None:
    """Create the least-privilege role: CONNECT, schema USAGE and column-level SELECT only."""
    target = make_url(readonly_url)
    quote = engine.dialect.identifier_preparer.quote
    role, db = quote(target.username), quote(make_url(str(engine.url)).database)
    with engine.begin() as conn:
        if target.username == conn.execute(text("SELECT current_user")).scalar():
            raise RuntimeError("READONLY_DATABASE_URL must use a different user from DATABASE_URL.")
        exists = conn.execute(text("SELECT 1 FROM pg_roles WHERE rolname = :r"), {"r": target.username}).scalar()
        password = (target.password or "").replace("'", "''").replace("%", "%%")
        try:
            with conn.begin_nested():
                conn.exec_driver_sql(f"{'ALTER' if exists else 'CREATE'} ROLE {role} LOGIN NOCREATEDB NOCREATEROLE PASSWORD '{password}'")
                for setting in ("default_transaction_read_only = on", "statement_timeout = '30s'", "search_path = public"):
                    conn.exec_driver_sql(f"ALTER ROLE {role} SET {setting}")
        except ProgrammingError as exc:
            if not exists or getattr(exc.orig, "sqlstate", "") != "42501":
                raise
            # An administrator created this role. Keep its password and settings; the app verifies at startup that it is read-only.
            print(f"Role {target.username} already exists and is managed by another role; only its grants were updated.")
        for stmt in (
            f"REVOKE ALL ON DATABASE {db} FROM PUBLIC",
            f"GRANT CONNECT ON DATABASE {db} TO {role}",
            "REVOKE CREATE ON SCHEMA public FROM PUBLIC",
            f"GRANT USAGE ON SCHEMA public TO {role}",
            f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {role}",
        ):
            conn.exec_driver_sql(stmt)
        for table in Base.metadata.sorted_tables:
            cols = [c.name for c in table.columns if f"{table.name}.{c.name}" not in restricted]
            conn.exec_driver_sql(f"REVOKE ALL ({', '.join(c.name for c in table.columns)}) ON {table.name} FROM {role}")
            conn.exec_driver_sql(f"GRANT SELECT ({', '.join(cols)}) ON {table.name} TO {role}")


def seed(url: str, readonly_url: str | None = None, reset: bool = False, restricted: set[str] = frozenset()) -> dict[str, int]:
    ensure_database(url)
    engine = admin_engine(url)
    if reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        if conn.execute(select(Category.category_id).limit(1)).first() is None:
            for model, rows in generate().items():
                conn.execute(insert(model), rows)
    if engine.dialect.name == "postgresql":
        if readonly_url:
            grant_readonly(engine, readonly_url, set(restricted))
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql("ANALYZE")
    with engine.connect() as conn:
        counts = {t: conn.exec_driver_sql(f"SELECT COUNT(*) FROM {t}").scalar() for t in sorted(inspect(engine).get_table_names())
                  if t in Base.metadata.tables}
    engine.dispose()
    return counts


def export_csv(folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    for model, rows in generate().items():
        with open(folder / f"{model.__tablename__}.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reset", action="store_true", help="drop and recreate the seven business tables")
    ap.add_argument("--emit-schema", action="store_true", help="rewrite schema.sql and exit")
    ap.add_argument("--export-csv", action="store_true", help="write the seed rows to sample_data/*.csv and exit")
    args = ap.parse_args()
    if args.emit_schema:
        (ROOT / "app/database/schema.sql").write_text(emit_schema(), encoding="utf-8")
        return
    if args.export_csv:
        export_csv(ROOT / "sample_data")
        return
    s = get_settings()
    counts = seed(s.database_url, s.readonly_database_url, args.reset, s.restricted_column_set)
    print(f"Seeded {make_url(s.database_url).render_as_string(hide_password=True)}")
    for table, n in counts.items():
        print(f"  {table:<12} {n:>6} rows")


if __name__ == "__main__":
    main()
