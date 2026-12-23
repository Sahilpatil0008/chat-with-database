"""Shared fixtures. Every test runs on SQLite. Tests that use `db` also run on PostgreSQL when
TEST_DATABASE_URL and TEST_READONLY_DATABASE_URL are set (use a throwaway database)."""
from __future__ import annotations

import os

import pytest

from app.config import Settings
from app.database.seed import seed
from app.services.pipeline import ChatWithDatabase

PG = os.getenv("TEST_DATABASE_URL"), os.getenv("TEST_READONLY_DATABASE_URL")


def make_settings(tmp, urls=None, **over) -> Settings:
    url, ro = urls or (f"sqlite:///{tmp / 'business.db'}", None)
    base = dict(database_url=url, readonly_database_url=ro, app_state_url=f"sqlite:///{tmp / 'state.db'}", vector_store_path=str(tmp / "vectors"),
                embedding_provider="hash", sql_engine="rules", reference_date="", allowed_tables="",
                restricted_columns="customers.email", max_rows=1000, max_retries=3, query_timeout_seconds=10, log_level="ERROR")
    return Settings(_env_file=None, **(base | over))


@pytest.fixture(scope="session", params=["sqlite", "postgres"])
def db(request, tmp_path_factory):
    """(tmp folder, urls) of a freshly seeded business database."""
    tmp = tmp_path_factory.mktemp(request.param)
    if request.param == "postgres" and not all(PG):
        pytest.skip("TEST_DATABASE_URL and TEST_READONLY_DATABASE_URL are not set")
    urls = PG if request.param == "postgres" else (f"sqlite:///{tmp / 'business.db'}", None)
    s = make_settings(tmp, urls)
    urls = s.database_url, s.readonly_database_url
    seed(*urls, reset=True, restricted={"customers.email"})
    return tmp, urls


@pytest.fixture(scope="session")
def service(db) -> ChatWithDatabase:
    return ChatWithDatabase(make_settings(*db))


@pytest.fixture
def new_service(db, tmp_path):
    """Build a service with its own state, on the shared business data."""
    def build(model=None, **over) -> ChatWithDatabase:
        service = ChatWithDatabase(make_settings(tmp_path, db[1], **over), model=model)
        if model:
            model.usage = service.usage
        return service
    return build
