import time

import pytest

from app.schemas.sql_schemas import ErrorCategory


SLOW = """SELECT COUNT(*) FROM order_items a JOIN order_items b ON a.quantity = b.quantity
    JOIN order_items c ON b.quantity = c.quantity JOIN order_items d ON c.quantity = d.quantity"""


def run(service, sql, params=None):
    return service.executor.execute(sql, service.snapshot(), params)


def test_returns_real_rows_and_timing(service):
    r = run(service, "SELECT category_name FROM categories ORDER BY category_name")
    assert r.status == "success" and r.columns == ["category_name"] and r.row_count == 8 and r.execution_time_ms > 0


def test_binds_parameters(service):
    r = run(service, "SELECT COUNT(*) FROM orders WHERE order_status = :s", {"s": "completed"})
    assert r.rows == [[521]]


def test_injection_through_a_parameter_is_only_data(service):
    assert run(service, "SELECT COUNT(*) FROM customers WHERE city = :c", {"c": "x' OR '1'='1"}).rows == [[0]]


def test_colon_inside_a_string_is_not_a_parameter(service):
    assert run(service, "SELECT COUNT(*) FROM customers WHERE city = 'a:b'").rows == [[0]]


def test_row_limit(new_service):
    s = new_service(max_rows=10)
    r = run(s, "SELECT order_id FROM orders")
    assert r.row_count == 10 and r.truncated


def test_empty_result_is_not_an_error(service):
    r = run(service, "SELECT * FROM products WHERE price < 0")
    assert r.status == "success" and r.row_count == 0


def test_timeout_stops_a_slow_query(new_service):
    s = new_service(query_timeout_seconds=0.3)
    started = time.monotonic()
    r = run(s, SLOW)
    assert r.status == "error" and r.error.category == ErrorCategory.TIMEOUT and not r.error.recoverable
    assert time.monotonic() - started < 5


def test_connection_is_usable_after_a_timeout(new_service):
    s = new_service(query_timeout_seconds=0.3)
    assert run(s, SLOW).error.category == ErrorCategory.TIMEOUT
    assert run(s, "SELECT COUNT(*) FROM customers").rows == [[130]]


def test_database_error_is_reported_with_its_category(db, service):
    if service.settings.dialect == "sqlite":
        pytest.skip("SQLite allows ungrouped columns")
    r = run(service, "SELECT city, state, COUNT(*) FROM customers GROUP BY city")
    assert r.status == "error" and r.error.source == "database" and r.error.category == ErrorCategory.INVALID_AGGREGATION
