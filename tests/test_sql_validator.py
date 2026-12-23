import pytest

from app.schemas.sql_schemas import ErrorCategory
from app.services.sql_validator import SQLValidator


@pytest.fixture
def check(service):
    snapshot = service.snapshot()
    return lambda sql: service.validator.validate(sql, snapshot)


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM customers",
    "SELECT product_name FROM products WHERE price > (SELECT AVG(price) FROM products)",
    "WITH t AS (SELECT customer_id, SUM(total_amount) AS spent FROM orders GROUP BY customer_id) SELECT * FROM t ORDER BY spent DESC LIMIT 5",
    "SELECT city FROM customers UNION SELECT shipping_city FROM orders",
    "SELECT c.first_name, o.order_id FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id",
    "SELECT order_id /* a comment */ FROM orders -- another",
])
def test_accepts_read_only_queries(check, sql):
    r = check(sql)
    assert r.is_valid and r.is_read_only and r.tables_allowed and r.has_limit, r.safety_errors


def test_adds_a_limit_when_missing(check):
    r = check("SELECT first_name FROM customers")
    assert r.limit_applied and "LIMIT 1000" in r.sql


def test_lowers_an_excessive_limit_and_keeps_a_small_one(check):
    assert "LIMIT 1000" in check("SELECT first_name FROM customers LIMIT 999999").sql
    assert "LIMIT 7" in check("SELECT first_name FROM customers LIMIT 7").sql


def test_comments_do_not_survive(check):
    assert "secret" not in check("SELECT order_id /* secret */ FROM orders -- secret").sql


@pytest.mark.parametrize("sql, category", [
    ("SELECT revnue FROM orders", ErrorCategory.UNDEFINED_COLUMN),
    ("SELECT * FROM ordrs", ErrorCategory.UNDEFINED_TABLE),
    ("SELECT FROM WHERE", ErrorCategory.SYNTAX),
])
def test_correctable_errors_are_distinct_from_security_errors(check, sql, category):
    r = check(sql)
    assert not r.is_valid and r.error_category == category and r.failure_kind != "security"
    assert category.recoverable


@pytest.mark.parametrize("sql", ["SELECT email FROM customers", "SELECT * FROM customers", "SELECT c FROM customers c",
                                 "SELECT first_name FROM customers WHERE email LIKE 'a%'", "SELECT x.email FROM (SELECT * FROM customers) x"])
def test_restricted_column_cannot_leak(service, check, sql):
    """Rejected, or accepted only as a star expansion that leaves the column out."""
    r = check(sql)
    assert not r.is_valid or "email" not in r.sql.lower()


def test_empty_and_oversized_sql(check):
    assert not check("").is_valid
    assert not check("SELECT 1 " + "x" * 9000).is_valid


def test_table_allowlist(service):
    limited = SQLValidator(service.settings.model_copy(update={"allowed_tables": "products"}))
    assert limited.validate("SELECT product_name FROM products", service.snapshot()).is_valid
    assert not limited.validate("SELECT first_name FROM customers", service.snapshot()).is_valid
