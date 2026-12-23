"""Typed contracts for schema metadata, SQL generation, validation and execution."""
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------------------------------- schema metadata
class ColumnInfo(BaseModel):
    name: str
    type: str
    description: str = ""
    nullable: bool = True
    primary_key: bool = False
    references: str | None = None          # "customers.customer_id"
    sample_values: list[Any] = []
    distinct_values: list[str] = []        # complete list, low-cardinality text columns only
    restricted: bool = False               # exists, but may never be queried


class IndexInfo(BaseModel):
    name: str
    columns: list[str]
    unique: bool = False


class Relationship(BaseModel):
    """Many-to-one link: each source row has exactly one target row."""
    from_table: str
    from_column: str
    to_table: str
    to_column: str

    def __str__(self) -> str:
        return f"{self.from_table}.{self.from_column} -> {self.to_table}.{self.to_column}"


class TableInfo(BaseModel):
    table: str
    description: str = ""
    columns: list[ColumnInfo]
    indexes: list[IndexInfo] = []
    row_count: int = 0

    def column(self, name: str) -> ColumnInfo | None:
        return next((c for c in self.columns if c.name == name), None)


class SchemaSnapshot(BaseModel):
    dialect: Literal["postgres", "sqlite"]
    tables: list[TableInfo]
    relationships: list[Relationship]
    fingerprint: str = ""
    reference_date: str = ""
    refreshed_at: datetime | None = None

    def table(self, name: str) -> TableInfo | None:
        return next((t for t in self.tables if t.table == name), None)

    @property
    def table_names(self) -> list[str]:
        return [t.table for t in self.tables]


# --------------------------------------------------------------------------- generation
class QueryParam(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Placeholder name without the colon")
    value: str | int | float


class GeneratedSQL(BaseModel):
    """Structured output of the SQL generator."""
    model_config = ConfigDict(extra="forbid")
    sql: str = Field("", description="One SELECT statement, or empty when clarification is required")
    params: list[QueryParam] = Field([], description="Values for :named placeholders in the SQL")
    explanation: str = Field("", description="Plain-English explanation of what the SQL does")
    tables_used: list[str] = []
    columns_used: list[str] = Field([], description="Fully qualified, e.g. orders.total_amount")
    assumptions: list[str] = []
    expected_result_type: Literal["scalar", "table", "ranking", "time_series"] = "table"
    requires_clarification: bool = False
    clarification_question: str | None = None


# --------------------------------------------------------------------------- validation
class ErrorCategory(StrEnum):
    UNDEFINED_COLUMN = "undefined_column"
    UNDEFINED_TABLE = "undefined_table"
    AMBIGUOUS_COLUMN = "ambiguous_column"
    INVALID_AGGREGATION = "invalid_aggregation"
    TYPE_MISMATCH = "type_mismatch"
    SYNTAX = "syntax_error"
    UNSAFE_SQL = "unsafe_sql"
    PERMISSION_DENIED = "permission_denied"
    TIMEOUT = "query_timeout"
    RESOURCE_LIMIT = "resource_limit"
    UNAVAILABLE = "database_unavailable"
    OTHER = "other"

    @property
    def recoverable(self) -> bool:
        return self in {self.UNDEFINED_COLUMN, self.UNDEFINED_TABLE, self.AMBIGUOUS_COLUMN,
                        self.INVALID_AGGREGATION, self.TYPE_MISMATCH, self.SYNTAX}


class ValidationResult(BaseModel):
    is_valid: bool = False
    is_read_only: bool = False
    tables_allowed: bool = False
    has_limit: bool = False
    # security = blocked for good; syntax / schema = correctable; complexity = resource limit
    failure_kind: Literal["security", "syntax", "schema", "complexity"] | None = None
    error_category: ErrorCategory | None = None
    safety_errors: list[str] = []
    warnings: list[str] = []
    original_sql: str = ""
    sql: str = ""                          # normalised SQL rebuilt from the approved AST
    tables: list[str] = []
    columns: list[str] = []
    limit_applied: bool = False


# --------------------------------------------------------------------------- execution
class QueryError(BaseModel):
    category: ErrorCategory
    message: str
    recoverable: bool
    source: Literal["validator", "database"]


class ExecutionResult(BaseModel):
    status: Literal["success", "error", "blocked"]
    columns: list[str] = []
    rows: list[list[Any]] = []
    row_count: int = 0
    truncated: bool = False
    execution_time_ms: float = 0
    error: QueryError | None = None


class QueryAttempt(BaseModel):
    """One pass through generate -> validate -> execute."""
    attempt: int
    sql: str
    params: dict[str, Any] = {}
    validation: ValidationResult
    execution: ExecutionResult | None = None
    error: QueryError | None = None
    repair_note: str | None = None
