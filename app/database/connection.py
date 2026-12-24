"""Engine factories. Owner access (seeding) and read-only access (everything else) are separate."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import QueuePool

_READ_ACTIONS = {
    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE,
    sqlite3.SQLITE_TRANSACTION,
}
_READ_PRAGMAS = {
    "table_info", "table_xinfo", "table_list", "foreign_key_list", "index_list", "index_info", "index_xinfo",
}
_STATUS_PRAGMAS = {"query_only", "read_uncommitted"}  # may be read, never set


def admin_engine(url: str) -> Engine:
    """Owner connection. Used only by the seeding command and tests."""
    parsed = make_url(url)
    if parsed.get_backend_name() == "sqlite" and parsed.database:
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", lambda c, _: c.execute("PRAGMA foreign_keys = ON"))
    return engine


def _sqlite_authorizer(action, arg1, arg2, db_name, trigger):
    if action in _READ_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA:
        pragma = (arg1 or "").lower()
        if pragma in _READ_PRAGMAS or (pragma in _STATUS_PRAGMAS and arg2 is None):
            return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def readonly_engine(url: str, timeout_seconds: float = 10, search_path: str = "public") -> Engine:
    parsed = make_url(url)
    if parsed.get_backend_name() == "sqlite":
        path = Path(parsed.database or "")
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist. Run: python -m app.database.seed")

        def connect():
            conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
            conn.execute("PRAGMA query_only = ON")
            conn.set_authorizer(_sqlite_authorizer)
            return conn

        return create_engine("sqlite://", creator=connect, pool_size=5, max_overflow=5,
                             poolclass=QueuePool)

    ms = int(timeout_seconds * 1000)
    options = (f"-c default_transaction_read_only=on -c statement_timeout={ms} "
               f"-c lock_timeout={ms} -c search_path={search_path}")
    return create_engine(url, pool_pre_ping=True, pool_size=5,
                         connect_args={"options": options, "connect_timeout": 10})


def verify_least_privilege(engine: Engine) -> list[str]:
    """Return problems with the read-only role. An empty list means it is safe to use."""
    if engine.dialect.name == "sqlite":
        with engine.connect() as conn:
            return [] if conn.exec_driver_sql("PRAGMA query_only").scalar() == 1 else ["SQLite query_only is off"]
    problems = []
    with engine.connect() as conn:
        role = conn.execute(text(
            "SELECT rolsuper, rolcreaterole, rolcreatedb, rolbypassrls FROM pg_roles WHERE rolname = current_user")).one()
        if any(role):
            problems.append("role has superuser, createrole, createdb or bypassrls privileges")
        writable = conn.execute(text(
            "SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE c.relkind IN ('r','p') AND n.nspname = 'public' AND ("
            "pg_has_role(c.relowner, 'USAGE') "
            "OR has_table_privilege(c.oid, 'INSERT,UPDATE,DELETE,TRUNCATE'))")).scalar()
        if writable:
            problems.append(f"role owns or can modify {writable} table(s)")
        if conn.execute(text("SELECT has_schema_privilege('public', 'CREATE')")).scalar():
            problems.append("role can create objects in schema public")
    return problems
