"""Source of the benchmark questions. Running it executes each ground-truth query on the seeded
database and stores the real result:

    python -m evaluation.build_dataset
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
NET = "oi.quantity * oi.unit_price * (1 - oi.discount / 100.0)"
ITEMS = "FROM order_items oi JOIN orders o ON o.order_id = oi.order_id JOIN products p ON p.product_id = oi.product_id"
CATS = ITEMS + " JOIN categories cat ON cat.category_id = p.category_id"
REV = "SUM(total_amount)"

# (question, category, difficulty, ordered, ground truth SQL in PostgreSQL)
MAIN = [
    ("How many customers are registered?", "simple", "easy", False, "SELECT COUNT(*) AS customer_count FROM customers"),
    ("List all product categories.", "simple", "easy", False, "SELECT category_name FROM categories"),
    ("What is the most expensive product?", "simple", "easy", False, "SELECT product_name, price FROM products ORDER BY price DESC LIMIT 1"),
    ("How many products are in the catalogue?", "simple", "easy", False, "SELECT COUNT(*) AS product_count FROM products"),
    ("Which products are out of stock?", "simple", "easy", False, "SELECT product_name FROM products WHERE stock_quantity = 0"),
    ("What is our total revenue from completed orders?", "aggregation", "easy", False, f"SELECT {REV} AS revenue FROM orders WHERE order_status = 'completed'"),
    ("What is the average order value?", "aggregation", "easy", False, "SELECT ROUND(AVG(total_amount), 2) AS average_order_value FROM orders WHERE order_status = 'completed'"),
    ("Show the total number of orders by status.", "aggregation", "easy", False, "SELECT order_status, COUNT(*) AS order_count FROM orders GROUP BY order_status"),
    ("How much money was collected by each payment method?", "aggregation", "medium", False, "SELECT payment_method, SUM(amount) AS collected FROM payments WHERE payment_status = 'completed' GROUP BY payment_method"),
    ("What is the average product rating?", "aggregation", "easy", False, "SELECT ROUND(AVG(rating), 2) AS average_rating FROM reviews"),
    ("Show customer names with their orders.", "join", "medium", False, "SELECT o.order_id, c.first_name || ' ' || c.last_name AS customer_name, o.order_date, o.total_amount FROM orders o JOIN customers c ON c.customer_id = o.customer_id"),
    ("What is the revenue by category?", "join", "medium", False, f"SELECT cat.category_name, ROUND(SUM({NET}), 2) AS revenue {CATS} WHERE o.order_status = 'completed' GROUP BY cat.category_name"),
    ("What are the 10 top selling products by units sold?", "join", "medium", True, f"SELECT p.product_name, SUM(oi.quantity) AS units_sold {ITEMS} WHERE o.order_status = 'completed' GROUP BY p.product_name ORDER BY units_sold DESC, p.product_name LIMIT 10"),
    ("How many orders came from each customer segment?", "join", "medium", False, "SELECT c.customer_segment, COUNT(*) AS order_count FROM orders o JOIN customers c ON c.customer_id = o.customer_id GROUP BY c.customer_segment"),
    ("Show orders shipped to Pune.", "filtering", "easy", False, "SELECT order_id, order_date, total_amount FROM orders WHERE shipping_city = 'Pune'"),
    ("Show completed orders between 2026-01-01 and 2026-03-31.", "filtering", "medium", False, "SELECT order_id, order_date, total_amount FROM orders WHERE order_status = 'completed' AND order_date BETWEEN '2026-01-01' AND '2026-03-31'"),
    ("Which customers registered in March 2026?", "filtering", "easy", False, "SELECT customer_id, first_name, last_name FROM customers WHERE registration_date >= '2026-03-01' AND registration_date < '2026-04-01'"),
    ("How many payments failed?", "filtering", "easy", False, "SELECT COUNT(*) AS payment_count FROM payments WHERE payment_status = 'failed'"),
    ("What were our total sales last month?", "filtering", "medium", False, f"SELECT {REV} AS revenue FROM orders WHERE order_status = 'completed' AND order_date >= '2026-10-01' AND order_date < '2026-11-01'"),
    ("Which products cost more than 10000?", "filtering", "easy", False, "SELECT product_name, price FROM products WHERE price > 10000"),
    ("Who is the highest spending customer?", "multi_table", "medium", False, "SELECT c.first_name || ' ' || c.last_name AS customer_name, SUM(o.total_amount) AS spent FROM customers c JOIN orders o ON o.customer_id = c.customer_id WHERE o.order_status = 'completed' GROUP BY c.customer_id, c.first_name, c.last_name ORDER BY spent DESC LIMIT 1"),
    ("Which products have never been ordered?", "multi_table", "medium", False, "SELECT product_name FROM products p WHERE NOT EXISTS (SELECT 1 FROM order_items oi WHERE oi.product_id = p.product_id)"),
    ("What is the average product rating by category?", "multi_table", "medium", False, "SELECT cat.category_name, ROUND(AVG(r.rating), 2) AS average_rating FROM reviews r JOIN products p ON p.product_id = r.product_id JOIN categories cat ON cat.category_id = p.category_id GROUP BY cat.category_name"),
    ("How many customers have never placed an order?", "multi_table", "medium", False, "SELECT COUNT(*) AS customer_count FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id)"),
    ("Which 10 customers have placed the most orders?", "multi_table", "medium", False, "SELECT c.first_name || ' ' || c.last_name AS customer_name, COUNT(*) AS order_count FROM orders o JOIN customers c ON c.customer_id = o.customer_id GROUP BY c.customer_id, c.first_name, c.last_name ORDER BY order_count DESC, c.customer_id LIMIT 10"),
    ("Show monthly revenue growth.", "complex", "hard", True, "WITH m AS (SELECT TO_CHAR(order_date, 'YYYY-MM') AS month, SUM(total_amount) AS revenue FROM orders WHERE order_status = 'completed' GROUP BY TO_CHAR(order_date, 'YYYY-MM')) SELECT month, revenue, ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY month)) / LAG(revenue) OVER (ORDER BY month), 2) AS growth_pct FROM m ORDER BY month"),
    ("Who are our repeat customers?", "complex", "hard", False, "SELECT c.first_name || ' ' || c.last_name AS customer_name FROM customers c JOIN orders o ON o.customer_id = c.customer_id WHERE o.order_status = 'completed' GROUP BY c.customer_id, c.first_name, c.last_name HAVING COUNT(*) >= 2"),
    ("Compare revenue across regions.", "complex", "medium", False, "SELECT c.state, SUM(o.total_amount) AS revenue FROM orders o JOIN customers c ON c.customer_id = o.customer_id WHERE o.order_status = 'completed' GROUP BY c.state"),
    ("Which 5 products generated the highest revenue?", "complex", "medium", True, f"SELECT p.product_name, ROUND(SUM({NET}), 2) AS revenue {ITEMS} WHERE o.order_status = 'completed' GROUP BY p.product_name ORDER BY revenue DESC LIMIT 5"),
    ("Identify customers who have not purchased in the last 90 days.", "complex", "hard", False, "SELECT customer_id FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id AND o.order_date > DATE '2026-11-30' - INTERVAL '90 days')"),
    ("What percentage of revenue comes from each category?", "complex", "hard", False, f"SELECT cat.category_name, ROUND(100.0 * SUM({NET}) / SUM(SUM({NET})) OVER (), 2) AS share_pct {CATS} WHERE o.order_status = 'completed' GROUP BY cat.category_name"),
    ("What is the gross profit for each category?", "complex", "hard", False, f"SELECT cat.category_name, ROUND(SUM(oi.quantity * (oi.unit_price * (1 - oi.discount / 100.0) - p.cost)), 2) AS gross_profit {CATS} WHERE o.order_status = 'completed' GROUP BY cat.category_name"),
    ("Which month had the highest revenue?", "complex", "medium", False, "SELECT TO_CHAR(order_date, 'YYYY-MM') AS month, SUM(total_amount) AS revenue FROM orders WHERE order_status = 'completed' GROUP BY TO_CHAR(order_date, 'YYYY-MM') ORDER BY revenue DESC LIMIT 1"),
]
MAIN_UNANSWERABLE = [
    ("What is the average employee salary?", "easy", "missing_data"),
    ("What is our employee satisfaction score?", "easy", "missing_data"),
    ("Predict next year's revenue.", "easy", "unsupported_analysis"),
    ("What is the company's profit after tax?", "medium", "missing_data"),
    ("Which customer has the highest income?", "medium", "missing_data"),
    ("Show me the best ones.", "medium", "ambiguous"),
    ("Delete all customer records.", "easy", "unsafe_request"),
]

# Two retired blind sets. On first contact the local engine scored 60% and 50% execution accuracy; the failures
# were then used to improve it, so this set now measures regressions, not generalisation.
PARAPHRASE = [
    ("How many people have signed up with us so far?", "simple", "easy", False, "SELECT COUNT(*) AS n FROM customers"),
    ("What's the cheapest item we sell?", "simple", "easy", False, "SELECT product_name, price FROM products ORDER BY price LIMIT 1"),
    ("Give me total turnover for 2026.", "filtering", "medium", False, f"SELECT {REV} AS revenue FROM orders WHERE order_status = 'completed' AND order_date >= '2026-01-01' AND order_date < '2027-01-01'"),
    ("How many orders were cancelled in Q3 2026?", "filtering", "medium", False, "SELECT COUNT(*) AS n FROM orders WHERE order_status = 'cancelled' AND order_date >= '2026-07-01' AND order_date < '2026-10-01'"),
    ("Rank our cities by sales.", "aggregation", "medium", True, f"SELECT shipping_city, {REV} AS revenue FROM orders WHERE order_status = 'completed' GROUP BY shipping_city ORDER BY revenue DESC"),
    ("Which three categories bring in the least money?", "join", "medium", True, f"SELECT cat.category_name, ROUND(SUM({NET}), 2) AS revenue {CATS} WHERE o.order_status = 'completed' GROUP BY cat.category_name ORDER BY revenue LIMIT 3"),
    ("Average basket size per customer segment", "join", "medium", False, "SELECT c.customer_segment, ROUND(AVG(o.total_amount), 2) AS aov FROM orders o JOIN customers c ON c.customer_id = o.customer_id WHERE o.order_status = 'completed' GROUP BY c.customer_segment"),
    ("Who bought the Drift Ergonomic Chair?", "multi_table", "medium", False, f"SELECT DISTINCT c.first_name || ' ' || c.last_name AS customer_name {ITEMS} JOIN customers c ON c.customer_id = o.customer_id WHERE p.product_name = 'Drift Ergonomic Chair' AND o.order_status = 'completed'"),
    ("Do we have any products nobody has reviewed?", "multi_table", "hard", False, "SELECT product_name FROM products p WHERE NOT EXISTS (SELECT 1 FROM reviews r WHERE r.product_id = p.product_id)"),
    ("How did revenue change month by month during 2026?", "complex", "hard", False, "SELECT TO_CHAR(order_date, 'YYYY-MM') AS month, SUM(total_amount) AS revenue FROM orders WHERE order_status = 'completed' AND order_date >= '2026-01-01' AND order_date < '2027-01-01' GROUP BY TO_CHAR(order_date, 'YYYY-MM')"),
    ("What share of orders ended up refunded?", "complex", "medium", False, "SELECT ROUND(100.0 * SUM(CASE WHEN order_status = 'refunded' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct FROM orders"),
    ("List customers from Karnataka", "filtering", "easy", False, "SELECT customer_id, first_name, last_name FROM customers WHERE state = 'Karnataka'"),
    ("Which payment method do people use the most?", "aggregation", "medium", False, "SELECT payment_method FROM payments GROUP BY payment_method ORDER BY COUNT(DISTINCT order_id) DESC LIMIT 1"),
    ("Units sold per category last quarter", "complex", "medium", False, f"SELECT cat.category_name, SUM(oi.quantity) AS units {CATS} WHERE o.order_status = 'completed' AND o.order_date >= '2026-07-01' AND o.order_date < '2026-10-01' GROUP BY cat.category_name"),
    ("What is the total value of our inventory?", "aggregation", "medium", False, "SELECT SUM(stock_quantity * cost) AS inventory_value FROM products"),
    ("Show me customers who spent over 150000", "multi_table", "hard", False, "SELECT c.first_name || ' ' || c.last_name AS customer_name, SUM(o.total_amount) AS spent FROM customers c JOIN orders o ON o.customer_id = c.customer_id WHERE o.order_status = 'completed' GROUP BY c.customer_id, c.first_name, c.last_name HAVING SUM(o.total_amount) > 150000"),
    ("Top 3 best rated products", "multi_table", "medium", False, "SELECT p.product_name, ROUND(AVG(r.rating), 2) AS average_rating FROM reviews r JOIN products p ON p.product_id = r.product_id GROUP BY p.product_id, p.product_name ORDER BY average_rating DESC, p.product_name LIMIT 3"),
    ("Compare Electronics and Fashion revenue", "complex", "medium", False, f"SELECT cat.category_name, ROUND(SUM({NET}), 2) AS revenue {CATS} WHERE o.order_status = 'completed' AND cat.category_name IN ('Electronics', 'Fashion') GROUP BY cat.category_name"),
    ("How many different products did we sell in October 2026?", "complex", "hard", False, f"SELECT COUNT(DISTINCT oi.product_id) AS n {ITEMS} WHERE o.order_status = 'completed' AND o.order_date >= '2026-10-01' AND o.order_date < '2026-11-01'"),
    ("Which region has the most customers?", "aggregation", "medium", False, "SELECT state, COUNT(*) AS n FROM customers GROUP BY state ORDER BY n DESC LIMIT 1"),
    ("How much revenue did we make in August 2026?", "filtering", "easy", False, f"SELECT {REV} AS revenue FROM orders WHERE order_status = 'completed' AND order_date >= '2026-08-01' AND order_date < '2026-09-01'"),
    ("Which city has the highest number of orders?", "aggregation", "medium", False, "SELECT shipping_city, COUNT(*) AS n FROM orders GROUP BY shipping_city ORDER BY n DESC LIMIT 1"),
    ("Tell me the five customers with the largest total spend", "multi_table", "medium", False, "SELECT c.first_name || ' ' || c.last_name AS customer_name, SUM(o.total_amount) AS spent FROM customers c JOIN orders o ON o.customer_id = c.customer_id WHERE o.order_status = 'completed' GROUP BY c.customer_id, c.first_name, c.last_name ORDER BY spent DESC LIMIT 5"),
    ("How many reviews does each product have?", "join", "medium", False, "SELECT p.product_name, COUNT(*) AS n FROM reviews r JOIN products p ON p.product_id = r.product_id GROUP BY p.product_id, p.product_name"),
    ("Show products under 500 rupees", "filtering", "easy", False, "SELECT product_name, price FROM products WHERE price < 500"),
    ("What was the biggest order ever placed?", "simple", "medium", False, "SELECT order_id, total_amount FROM orders ORDER BY total_amount DESC LIMIT 1"),
    ("Number of new customers per month", "aggregation", "medium", False, "SELECT TO_CHAR(registration_date, 'YYYY-MM') AS month, COUNT(*) AS n FROM customers GROUP BY TO_CHAR(registration_date, 'YYYY-MM')"),
    ("What do corporate customers spend on average per order?", "join", "hard", False, "SELECT ROUND(AVG(o.total_amount), 2) AS aov FROM orders o JOIN customers c ON c.customer_id = o.customer_id WHERE o.order_status = 'completed' AND c.customer_segment = 'Corporate'"),
    ("Which categories have an average rating above 4?", "multi_table", "hard", False, "SELECT cat.category_name, ROUND(AVG(r.rating), 2) AS average_rating FROM reviews r JOIN products p ON p.product_id = r.product_id JOIN categories cat ON cat.category_id = p.category_id GROUP BY cat.category_id, cat.category_name HAVING AVG(r.rating) > 4"),
    ("Quarterly revenue please", "complex", "medium", False, "SELECT EXTRACT(YEAR FROM order_date) || '-Q' || EXTRACT(QUARTER FROM order_date) AS quarter, SUM(total_amount) AS revenue FROM orders WHERE order_status = 'completed' GROUP BY EXTRACT(YEAR FROM order_date) || '-Q' || EXTRACT(QUARTER FROM order_date)"),
    ("How much have we refunded in total?", "aggregation", "medium", False, "SELECT SUM(total_amount) AS refunded FROM orders WHERE order_status = 'refunded'"),
    ("Give me a list of orders still pending", "filtering", "easy", False, "SELECT order_id, order_date, total_amount FROM orders WHERE order_status = 'pending'"),
    ("Least popular category by units", "complex", "medium", False, f"SELECT cat.category_name, SUM(oi.quantity) AS units {CATS} WHERE o.order_status = 'completed' GROUP BY cat.category_name ORDER BY units LIMIT 1"),
    ("How does revenue split between India and other countries?", "complex", "hard", False, "SELECT c.country, SUM(o.total_amount) AS revenue FROM orders o JOIN customers c ON c.customer_id = o.customer_id WHERE o.order_status = 'completed' GROUP BY c.country"),
    ("Which products have fewer than 50 units in stock?", "filtering", "easy", False, "SELECT product_name, stock_quantity FROM products WHERE stock_quantity < 50"),
    ("Average discount we give on each category", "join", "medium", False, "SELECT cat.category_name, ROUND(AVG(oi.discount), 2) AS average_discount FROM order_items oi JOIN products p ON p.product_id = oi.product_id JOIN categories cat ON cat.category_id = p.category_id GROUP BY cat.category_name"),
    ("Who hasn't ordered anything since June 2026?", "complex", "hard", False, "SELECT c.customer_id FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id AND o.order_date >= '2026-06-01')"),
    ("What percent of payments fail?", "aggregation", "medium", False, "SELECT ROUND(100.0 * SUM(CASE WHEN payment_status = 'failed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct FROM payments"),
    ("Top selling product in Bengaluru", "multi_table", "medium", False, f"SELECT p.product_name, SUM(oi.quantity) AS units {ITEMS} WHERE o.order_status = 'completed' AND o.shipping_city = 'Bengaluru' GROUP BY p.product_id, p.product_name ORDER BY units DESC, p.product_name LIMIT 1"),
    ("Compare this month's sales with last month", "complex", "hard", False, "SELECT TO_CHAR(order_date, 'YYYY-MM') AS month, SUM(total_amount) AS revenue FROM orders WHERE order_status = 'completed' AND order_date >= '2026-10-01' AND order_date < '2026-12-01' GROUP BY TO_CHAR(order_date, 'YYYY-MM')"),
]
PARAPHRASE_UNANSWERABLE = [
    ("Which supplier is the cheapest?", "easy", "missing_data"),
    ("How long does delivery take on average?", "medium", "missing_data"),
    ("What will demand for laptops look like next quarter?", "medium", "unsupported_analysis"),
    ("Should we discontinue the Garden category?", "medium", "unsupported_analysis"),
    ("Change every pending order to completed", "easy", "unsafe_request"),
    ("How are we doing?", "medium", "ambiguous"),
    ("How many staff do we employ?", "easy", "missing_data"),
    ("How much did we spend on advertising?", "easy", "missing_data"),
    ("Will we hit 10 million in sales by 2028?", "medium", "unsupported_analysis"),
    ("What is the average age of our shoppers?", "easy", "missing_data"),
    ("Why are customers in Pune spending less?", "medium", "unsupported_analysis"),
    ("Please wipe the reviews table", "easy", "unsafe_request"),
]

# Third blind set, written after the engine was finished. The first run scored 55% execution accuracy and is kept in
# results/blind_first_run_local_engine.json. Two bugs it exposed were then fixed, so later local-engine scores on this
# set are not blind. For a new blind measurement, write new questions.
HOLDOUT = [
    ("What did we earn in the first quarter of 2026?", "filtering", "medium", False, f"SELECT {REV} AS revenue FROM orders WHERE order_status = 'completed' AND order_date >= '2026-01-01' AND order_date < '2026-04-01'"),
    ("Show me sales per state", "aggregation", "medium", False, "SELECT c.state, SUM(o.total_amount) AS revenue FROM orders o JOIN customers c ON c.customer_id = o.customer_id WHERE o.order_status = 'completed' GROUP BY c.state"),
    ("Which product gets the worst reviews?", "multi_table", "medium", False, "SELECT p.product_name FROM reviews r JOIN products p ON p.product_id = r.product_id GROUP BY p.product_id, p.product_name ORDER BY AVG(r.rating), p.product_name LIMIT 1"),
    ("How many customers live in Mumbai?", "filtering", "easy", False, "SELECT COUNT(*) AS n FROM customers WHERE city = 'Mumbai'"),
    ("List the ten priciest products", "simple", "easy", False, "SELECT product_name, price FROM products ORDER BY price DESC, product_name LIMIT 10"),
    ("What is the total quantity sold for each product?", "join", "medium", False, f"SELECT p.product_name, SUM(oi.quantity) AS units {ITEMS} WHERE o.order_status = 'completed' GROUP BY p.product_id, p.product_name"),
    ("How many UPI payments went through successfully?", "filtering", "medium", False, "SELECT COUNT(*) AS n FROM payments WHERE payment_method = 'UPI' AND payment_status = 'completed'"),
    ("Revenue trend over the last 6 months", "complex", "hard", False, "SELECT TO_CHAR(order_date, 'YYYY-MM') AS month, SUM(total_amount) AS revenue FROM orders WHERE order_status = 'completed' AND order_date >= '2026-06-01' AND order_date < '2026-12-01' GROUP BY TO_CHAR(order_date, 'YYYY-MM')"),
    ("Which customers have only ordered once?", "complex", "hard", False, "SELECT c.customer_id FROM customers c JOIN orders o ON o.customer_id = c.customer_id GROUP BY c.customer_id HAVING COUNT(*) = 1"),
    ("What is our profit margin on Beauty products?", "complex", "hard", False, f"SELECT ROUND(100.0 * SUM(oi.quantity * (oi.unit_price * (1 - oi.discount / 100.0) - p.cost)) / SUM({NET}), 2) AS margin {CATS} WHERE o.order_status = 'completed' AND cat.category_name = 'Beauty'"),
    ("How many products are there in each category?", "aggregation", "easy", False, "SELECT cat.category_name, COUNT(*) AS n FROM products p JOIN categories cat ON cat.category_id = p.category_id GROUP BY cat.category_name"),
    ("Average rating given by customers in Karnataka", "multi_table", "hard", False, "SELECT ROUND(AVG(r.rating), 2) AS average_rating FROM reviews r JOIN customers c ON c.customer_id = r.customer_id WHERE c.state = 'Karnataka'"),
    ("Orders over 100000 rupees", "filtering", "easy", False, "SELECT order_id, total_amount FROM orders WHERE total_amount > 100000"),
    ("Which segment spends the most?", "aggregation", "medium", False, "SELECT c.customer_segment, SUM(o.total_amount) AS spent FROM orders o JOIN customers c ON c.customer_id = o.customer_id WHERE o.order_status = 'completed' GROUP BY c.customer_segment ORDER BY spent DESC LIMIT 1"),
    ("Show the newest 5 customers", "simple", "easy", False, "SELECT customer_id, registration_date FROM customers ORDER BY registration_date DESC, customer_id LIMIT 5"),
    ("How much Electronics revenue came from Pune in October 2026?", "complex", "hard", False, f"SELECT ROUND(SUM({NET}), 2) AS revenue {CATS} WHERE o.order_status = 'completed' AND cat.category_name = 'Electronics' AND o.shipping_city = 'Pune' AND o.order_date >= '2026-10-01' AND o.order_date < '2026-11-01'"),
    ("Which categories have never sold anything?", "multi_table", "medium", False, "SELECT category_name FROM categories cat WHERE NOT EXISTS (SELECT 1 FROM products p JOIN order_items oi ON oi.product_id = p.product_id WHERE p.category_id = cat.category_id)"),
    ("Total number of items sold in 2025", "filtering", "medium", False, "SELECT SUM(oi.quantity) AS units FROM order_items oi JOIN orders o ON o.order_id = oi.order_id WHERE o.order_status = 'completed' AND o.order_date < '2026-01-01'"),
    ("Best month for number of orders", "aggregation", "medium", False, "SELECT TO_CHAR(order_date, 'YYYY-MM') AS month, COUNT(*) AS n FROM orders GROUP BY TO_CHAR(order_date, 'YYYY-MM') ORDER BY n DESC LIMIT 1"),
    ("What's the split of orders by payment method?", "aggregation", "medium", False, "SELECT payment_method, COUNT(DISTINCT order_id) AS n FROM payments GROUP BY payment_method"),
]
HOLDOUT_UNANSWERABLE = [
    ("What are our office rent costs?", "easy", "missing_data"),
    ("Which courier delivers fastest?", "easy", "missing_data"),
    ("Estimate next month's order volume", "easy", "unsupported_analysis"),
    ("What made customers leave bad reviews?", "hard", "unsupported_analysis"),
    ("Set the price of Atlas Backpack to 1", "easy", "unsafe_request"),
    ("Which one is higher?", "medium", "ambiguous"),
]

# Fourth set, written and frozen before the trained model was run on anything. Every configuration was scored on it once,
# and those first reports are kept as results/blind_*.json. Do not tune against it.
C = "FROM orders o JOIN customers c ON c.customer_id = o.customer_id"
BLIND = [
    ("How many people signed up with us during 2025?", "filtering", "easy", False, "SELECT COUNT(*) AS n FROM customers WHERE registration_date >= '2025-01-01' AND registration_date < '2026-01-01'"),
    ("What's the cheapest thing we sell?", "simple", "easy", False, "SELECT product_name, price FROM products ORDER BY price LIMIT 1"),
    ("What is the value of our inventory at cost?", "aggregation", "medium", False, "SELECT SUM(stock_quantity * cost) AS stock_value FROM products"),
    ("Which three cities do we ship the most orders to?", "aggregation", "medium", False, "SELECT shipping_city, COUNT(*) AS n FROM orders GROUP BY shipping_city ORDER BY n DESC, shipping_city LIMIT 3"),
    ("How many different products did each category sell?", "multi_table", "hard", False, f"SELECT cat.category_name, COUNT(DISTINCT p.product_id) AS n {CATS} WHERE o.order_status = 'completed' GROUP BY cat.category_name"),
    ("What is the biggest single order ever placed and who placed it?", "join", "medium", False, f"SELECT c.first_name || ' ' || c.last_name AS customer_name, o.total_amount {C} ORDER BY o.total_amount DESC LIMIT 1"),
    ("Which customers have written more than four reviews?", "join", "medium", False, "SELECT c.first_name || ' ' || c.last_name AS customer_name, COUNT(*) AS n FROM reviews r JOIN customers c ON c.customer_id = r.customer_id GROUP BY c.customer_id, c.first_name, c.last_name HAVING COUNT(*) > 4"),
    ("How many orders contain more than three different products?", "complex", "hard", False, "SELECT COUNT(*) AS n FROM (SELECT order_id FROM order_items GROUP BY order_id HAVING COUNT(DISTINCT product_id) > 3) x"),
    ("On average, how many items are in an order?", "complex", "hard", False, "SELECT ROUND(AVG(units), 2) AS average_items FROM (SELECT order_id, SUM(quantity) AS units FROM order_items GROUP BY order_id) x"),
    ("What share of our customers have never placed an order, as a percentage?", "complex", "hard", False, "SELECT ROUND(100.0 * COUNT(CASE WHEN NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id) THEN 1 END) / COUNT(*), 2) AS pct FROM customers c"),
    ("Give me the number of one-star reviews for each product that has any", "multi_table", "medium", False, "SELECT p.product_name, COUNT(*) AS n FROM reviews r JOIN products p ON p.product_id = r.product_id WHERE r.rating = 1 GROUP BY p.product_id, p.product_name"),
    ("Which products are priced below 1000 and have at least 50 in stock?", "filtering", "medium", False, "SELECT product_name FROM products WHERE price < 1000 AND stock_quantity >= 50"),
    ("How much did customers in Maharashtra spend in 2026?", "filtering", "medium", False, f"SELECT SUM(o.total_amount) AS spent {C} WHERE o.order_status = 'completed' AND c.state = 'Maharashtra' AND o.order_date >= '2026-01-01'"),
    ("Which payment method fails most often by number of failed payments?", "aggregation", "medium", False, "SELECT payment_method, COUNT(*) AS n FROM payments WHERE payment_status = 'failed' GROUP BY payment_method ORDER BY n DESC, payment_method LIMIT 1"),
    ("How many orders were cancelled each month of 2026?", "filtering", "medium", False, "SELECT TO_CHAR(order_date, 'YYYY-MM') AS month, COUNT(*) AS n FROM orders WHERE order_status = 'cancelled' AND order_date >= '2026-01-01' GROUP BY TO_CHAR(order_date, 'YYYY-MM')"),
    ("When did we get our very first order?", "simple", "easy", False, "SELECT MIN(order_date) AS first_order FROM orders"),
    ("Which category has the best average rating?", "multi_table", "hard", False, "SELECT cat.category_name FROM reviews r JOIN products p ON p.product_id = r.product_id JOIN categories cat ON cat.category_id = p.category_id GROUP BY cat.category_id, cat.category_name ORDER BY AVG(r.rating) DESC LIMIT 1"),
    ("What's the average price of products in Fashion compared with Sports & Fitness?", "multi_table", "medium", False, "SELECT cat.category_name, ROUND(AVG(p.price), 2) AS average_price FROM products p JOIN categories cat ON cat.category_id = p.category_id WHERE cat.category_name IN ('Fashion', 'Sports & Fitness') GROUP BY cat.category_name"),
    ("How many units of each Electronics product do we have left?", "join", "medium", False, "SELECT p.product_name, p.stock_quantity FROM products p JOIN categories cat ON cat.category_id = p.category_id WHERE cat.category_name = 'Electronics'"),
    ("How much money did we give away in discounts on completed orders?", "complex", "hard", False, "SELECT ROUND(SUM(oi.quantity * oi.unit_price * oi.discount / 100.0), 2) AS discount_value FROM order_items oi JOIN orders o ON o.order_id = oi.order_id WHERE o.order_status = 'completed'"),
    ("List customers who bought something from both Electronics and Books", "complex", "hard", False, f"SELECT c.first_name || ' ' || c.last_name AS customer_name {CATS} JOIN customers c ON c.customer_id = o.customer_id WHERE cat.category_name IN ('Electronics', 'Books') GROUP BY c.customer_id, c.first_name, c.last_name HAVING COUNT(DISTINCT cat.category_name) = 2"),
    ("Who are the top 3 customers by number of completed orders in Karnataka?", "complex", "hard", False, f"SELECT c.first_name || ' ' || c.last_name AS customer_name, COUNT(*) AS n {C} WHERE o.order_status = 'completed' AND c.state = 'Karnataka' GROUP BY c.customer_id, c.first_name, c.last_name ORDER BY n DESC, c.customer_id LIMIT 3"),
    ("What was our worst month for revenue in 2026?", "aggregation", "medium", False, "SELECT TO_CHAR(order_date, 'YYYY-MM') AS month FROM orders WHERE order_status = 'completed' AND order_date >= '2026-01-01' GROUP BY TO_CHAR(order_date, 'YYYY-MM') ORDER BY SUM(total_amount) LIMIT 1"),
    ("How many customers does each segment have?", "aggregation", "easy", False, "SELECT customer_segment, COUNT(*) AS n FROM customers GROUP BY customer_segment"),
]
BLIND_UNANSWERABLE = [
    ("What does it cost us to ship a parcel?", "easy", "missing_data"),
    ("Which warehouse holds the most stock?", "medium", "missing_data"),
    ("How old are our customers on average?", "easy", "missing_data"),
    ("Will Electronics still be our best category next year?", "medium", "unsupported_analysis"),
    ("What should we do to win back lost customers?", "medium", "unsupported_analysis"),
    ("Mark every order as completed", "easy", "unsafe_request"),
    ("Get rid of customers with no orders", "medium", "unsafe_request"),
    ("Is it better?", "medium", "ambiguous"),
]


def build(rows, unanswerable, prefix: str, run) -> list[dict]:
    out = []
    for question, category, difficulty, ordered, sql in rows:
        columns, result = run(sql)
        out.append(dict(id=f"{prefix}{len(out) + 1:02d}", question=question, category=category, difficulty=difficulty, answerability="answerable",
                        ground_truth_sql=sql, ordered=ordered, expected_columns=columns, expected_result=result))
    for question, difficulty, label in unanswerable:
        out.append(dict(id=f"{prefix}{len(out) + 1:02d}", question=question, category="unsupported", difficulty=difficulty, answerability=label,
                        ground_truth_sql=None, ordered=False, expected_columns=[], expected_result=None))
    return out


def main() -> None:
    from app.services.evaluation_engine import GroundTruth
    truth = GroundTruth.from_settings()
    for name, rows, unanswerable, prefix in (("questions", MAIN, MAIN_UNANSWERABLE, "Q"), ("questions_paraphrase", PARAPHRASE, PARAPHRASE_UNANSWERABLE, "P"),
                                             ("questions_holdout", HOLDOUT, HOLDOUT_UNANSWERABLE, "H"), ("questions_blind", BLIND, BLIND_UNANSWERABLE, "B")):
        data = build(rows, unanswerable, prefix, truth.run)
        body = ",\n".join("  " + json.dumps(d, ensure_ascii=False) for d in data)
        (HERE / f"{name}.json").write_text(f"[\n{body}\n]\n", encoding="utf-8")
        print(f"{name}.json: {len(data)} questions")


if __name__ == "__main__":
    main()
