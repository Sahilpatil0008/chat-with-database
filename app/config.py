"""Application settings, loaded from environment variables / .env."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


# The search library reports usage to Microsoft unless this is set before it loads.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore", env_ignore_empty=True, protected_namespaces=())

    # --- Trained model (runs on this computer) -------------------------------
    # auto = built-in rules first, trained model for everything they do not understand.
    sql_engine: Literal["auto", "model", "rules"] = "auto"
    model_name: Literal["qwen3.5-4b"] = "qwen3.5-4b"
    model_path: str = ""              # path of another GGUF chat model to use instead
    model_use_gpu: bool = True        # used only if a GPU is present
    model_threads: int = 0            # 0 = one per physical core
    model_context: int = Field(8192, ge=4096)

    # --- Databases ----------------------------------------------------------
    # DATABASE_URL is the owner connection and is used ONLY by the seeding command.
    database_url: str = f"sqlite:///{DATA_DIR / 'business_analytics.db'}"
    # Everything the assistant does goes through READONLY_DATABASE_URL.
    readonly_database_url: str | None = None
    app_state_url: str = f"sqlite:///{DATA_DIR / 'app_state.db'}"

    # --- Retrieval ----------------------------------------------------------
    embedding_provider: Literal["auto", "local", "hash"] = "auto"
    vector_store_path: str = str(DATA_DIR / "vector_store")
    top_k_schema: int = Field(5, ge=1, le=20)
    top_k_examples: int = Field(3, ge=0, le=10)
    min_similarity: float = 0.25

    # --- Safety limits ------------------------------------------------------
    max_rows: int = Field(1000, ge=1, le=1000)
    query_timeout_seconds: float = Field(10, gt=0, le=120)
    max_retries: int = Field(3, ge=0, le=3)
    max_joins: int = 8
    max_subqueries: int = 8
    max_sql_length: int = 8000
    # Comma separated. Empty ALLOWED_TABLES = every table in the business schema.
    allowed_tables: str = ""
    restricted_columns: str = "customers.email"

    # --- Misc ---------------------------------------------------------------
    # "Today" for relative dates. Empty = date of the most recent order, so the
    # fixed demo dataset keeps giving meaningful, reproducible answers.
    reference_date: str = ""
    currency_symbol: str = "₹"
    # For a copy that strangers can open: visitors see only their own conversations,
    # and pages that show or change things for everyone are hidden.
    public_demo: bool = False
    log_level: str = "INFO"

    @field_validator("database_url", "readonly_database_url", "app_state_url")
    @classmethod
    def _psycopg3(cls, v: str | None) -> str | None:
        """Accept plain postgresql:// URLs and resolve relative SQLite paths."""
        if not v:
            return v
        for prefix in ("postgresql://", "postgres://"):
            if v.startswith(prefix):
                return "postgresql+psycopg://" + v[len(prefix):]
        if v.startswith("sqlite:///") and not v.startswith("sqlite:////") and ":memory:" not in v:
            path = Path(v[len("sqlite:///"):])
            return f"sqlite:///{path if path.is_absolute() else ROOT / path}"
        return v

    @property
    def query_url(self) -> str:
        """URL used for all assistant queries. Never silently falls back to an owner role."""
        if self.readonly_database_url:
            return self.readonly_database_url
        if self.database_url.startswith("sqlite"):
            return self.database_url  # opened with mode=ro by connection.py
        raise RuntimeError(
            "READONLY_DATABASE_URL is required for PostgreSQL. The assistant refuses to "
            "query the database with the owner credentials in DATABASE_URL."
        )

    @property
    def dialect(self) -> str:
        return "sqlite" if make_url(self.query_url).get_backend_name() == "sqlite" else "postgres"

    @property
    def allowed_table_set(self) -> set[str]:
        return {t.strip().lower() for t in self.allowed_tables.split(",") if t.strip()}

    @property
    def restricted_column_set(self) -> set[str]:
        return {c.strip().lower() for c in self.restricted_columns.split(",") if c.strip()}


@lru_cache
def get_settings() -> Settings:
    DATA_DIR.mkdir(exist_ok=True)
    return Settings()
