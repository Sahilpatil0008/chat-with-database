"""Business schema. The `comment=` values are the single source of truth for descriptions:
they become COMMENT ON statements in PostgreSQL and the metadata fallback for SQLite."""
from __future__ import annotations

from datetime import date

from sqlalchemy import CheckConstraint, Date, ForeignKey, Index, Integer, Numeric, String, Text
from sqlalchemy.dialects.sqlite import REAL
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# REAL on SQLite: NUMERIC affinity would store 499.00 as an integer and make SUM/COUNT truncate.
Money = Numeric(12, 2).with_variant(REAL(), "sqlite")
Percent = Numeric(5, 2).with_variant(REAL(), "sqlite")

ORDER_STATUSES = ("completed", "shipped", "pending", "cancelled", "refunded")
PAYMENT_STATUSES = ("completed", "pending", "failed", "refunded")
PAYMENT_METHODS = ("UPI", "Credit Card", "Debit Card", "Net Banking", "Cash on Delivery")
SEGMENTS = ("Consumer", "Corporate", "Small Business")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class Base(DeclarativeBase):
    pass


class Category(Base):
    __tablename__ = "categories"
    __table_args__ = {"comment": "Product categories. Each product belongs to exactly one category."}
    category_id: Mapped[int] = mapped_column(Integer, primary_key=True, comment="Unique identifier for each category.")
    category_name: Mapped[str] = mapped_column(String(80), unique=True, comment="Display name of the category, e.g. Electronics.")
    description: Mapped[str | None] = mapped_column(Text, comment="Short description of what the category contains.")
    products: Mapped[list["Product"]] = relationship(back_populates="category")


class Customer(Base):
    __tablename__ = "customers"
    __table_args__ = (
        CheckConstraint(_in("customer_segment", SEGMENTS), name="ck_customers_segment"),
        Index("ix_customers_state", "state"),
        Index("ix_customers_registration_date", "registration_date"),
        {"comment": "Registered customers, including customers who have never placed an order."},
    )
    customer_id: Mapped[int] = mapped_column(Integer, primary_key=True, comment="Unique identifier for each customer.")
    first_name: Mapped[str] = mapped_column(String(60), comment="Customer first name.")
    last_name: Mapped[str] = mapped_column(String(60), comment="Customer last name.")
    email: Mapped[str] = mapped_column(String(160), unique=True, comment="Customer email address (personal data, restricted).")
    city: Mapped[str] = mapped_column(String(80), comment="City of the customer's home address. Use orders.shipping_city for where orders were delivered.")
    state: Mapped[str] = mapped_column(String(80), comment="State or province of the customer. This is the business meaning of 'region'.")
    country: Mapped[str] = mapped_column(String(80), comment="Country of the customer.")
    registration_date: Mapped[date] = mapped_column(Date, comment="Date the customer registered an account.")
    customer_segment: Mapped[str] = mapped_column(String(30), comment="Customer segment: Consumer, Corporate or Small Business.")
    orders: Mapped[list["Order"]] = relationship(back_populates="customer")


class Product(Base):
    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("price >= 0 AND cost >= 0", name="ck_products_money"),
        CheckConstraint("stock_quantity >= 0", name="ck_products_stock"),
        Index("ix_products_category_id", "category_id"),
        {"comment": "Product catalogue with current list price, unit cost and stock. Includes products never sold."},
    )
    product_id: Mapped[int] = mapped_column(Integer, primary_key=True, comment="Unique identifier for each product.")
    product_name: Mapped[str] = mapped_column(String(120), unique=True, comment="Display name of the product.")
    category_id: Mapped[int] = mapped_column(ForeignKey("categories.category_id"), comment="References the category the product belongs to.")
    price: Mapped[float] = mapped_column(Money, comment="Current list price of one unit in INR. Not the historical selling price; use order_items.unit_price for sales.")
    cost: Mapped[float] = mapped_column(Money, comment="Cost to the company of one unit in INR. Used for gross profit.")
    stock_quantity: Mapped[int] = mapped_column(Integer, comment="Units currently in stock. 0 means out of stock.")
    created_at: Mapped[date] = mapped_column(Date, comment="Date the product was added to the catalogue.")
    category: Mapped[Category] = relationship(back_populates="products")


class Order(Base):
    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint(_in("order_status", ORDER_STATUSES), name="ck_orders_status"),
        Index("ix_orders_customer_id", "customer_id"),
        Index("ix_orders_order_date", "order_date"),
        Index("ix_orders_status", "order_status"),
        {"comment": "Customer purchase orders, one row per order in any status."},
    )
    order_id: Mapped[int] = mapped_column(Integer, primary_key=True, comment="Unique identifier for each order.")
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.customer_id"), comment="References the customer who placed the order.")
    order_date: Mapped[date] = mapped_column(Date, comment="Date the order was placed. Use for all sales and revenue time periods.")
    order_status: Mapped[str] = mapped_column(String(20), comment="Order status: completed, shipped, pending, cancelled or refunded. Only completed orders count as revenue.")
    shipping_city: Mapped[str] = mapped_column(String(80), comment="City the order was delivered to. Use for revenue or orders by city.")
    total_amount: Mapped[float] = mapped_column(Money, comment="Total order amount in INR after item discounts; equals the sum of its order_items net amounts. Use for order-level revenue. Never SUM it after joining order_items or payments, which would double count.")
    customer: Mapped[Customer] = relationship(back_populates="orders")
    items: Mapped[list["OrderItem"]] = relationship(back_populates="order")


class OrderItem(Base):
    __tablename__ = "order_items"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="ck_items_quantity"),
        CheckConstraint("discount >= 0 AND discount <= 100", name="ck_items_discount"),
        Index("ix_order_items_order_id", "order_id"),
        Index("ix_order_items_product_id", "product_id"),
        {"comment": "Line items of orders, one row per product per order. Use for product or category level sales."},
    )
    order_item_id: Mapped[int] = mapped_column(Integer, primary_key=True, comment="Unique identifier for each order line.")
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.order_id"), comment="References the order this line belongs to.")
    product_id: Mapped[int] = mapped_column(ForeignKey("products.product_id"), comment="References the purchased product.")
    quantity: Mapped[int] = mapped_column(Integer, comment="Number of units purchased.")
    unit_price: Mapped[float] = mapped_column(Money, comment="Price of one unit in INR at the time of purchase, before discount.")
    discount: Mapped[float] = mapped_column(Percent, comment="Discount applied to the line, stored as a PERCENTAGE from 0 to 100 (10 means 10% off), not an absolute amount.")
    order: Mapped[Order] = relationship(back_populates="items")


class Payment(Base):
    __tablename__ = "payments"
    __table_args__ = (
        CheckConstraint(_in("payment_status", PAYMENT_STATUSES), name="ck_payments_status"),
        Index("ix_payments_order_id", "order_id"),
        Index("ix_payments_status", "payment_status"),
        {"comment": "Payment attempts for orders. An order can have several rows, e.g. a failed attempt then a completed one."},
    )
    payment_id: Mapped[int] = mapped_column(Integer, primary_key=True, comment="Unique identifier for each payment attempt.")
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.order_id"), comment="References the order being paid.")
    payment_date: Mapped[date] = mapped_column(Date, comment="Date of the payment attempt.")
    payment_method: Mapped[str] = mapped_column(String(30), comment="Payment method: UPI, Credit Card, Debit Card, Net Banking or Cash on Delivery.")
    payment_status: Mapped[str] = mapped_column(String(20), comment="Payment status: completed, pending, failed or refunded.")
    amount: Mapped[float] = mapped_column(Money, comment="Amount of the payment attempt in INR. Only completed payments represent collected money.")


class Review(Base):
    __tablename__ = "reviews"
    __table_args__ = (
        CheckConstraint("rating BETWEEN 1 AND 5", name="ck_reviews_rating"),
        Index("ix_reviews_product_id", "product_id"),
        Index("ix_reviews_customer_id", "customer_id"),
        {"comment": "Product reviews written by customers."},
    )
    review_id: Mapped[int] = mapped_column(Integer, primary_key=True, comment="Unique identifier for each review.")
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.customer_id"), comment="References the customer who wrote the review.")
    product_id: Mapped[int] = mapped_column(ForeignKey("products.product_id"), comment="References the reviewed product.")
    rating: Mapped[int] = mapped_column(Integer, comment="Star rating from 1 (worst) to 5 (best).")
    review_text: Mapped[str | None] = mapped_column(Text, comment="Free-text review. May be NULL when only a rating was left.")
    review_date: Mapped[date] = mapped_column(Date, comment="Date the review was written.")
