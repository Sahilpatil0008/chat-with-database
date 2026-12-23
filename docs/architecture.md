# Architecture

## Path of a question

```
question
  → unsafe-request check ──────────────→ blocked, logged
  → built-in rules (use conversation) ─→ not in the data
  │     ├ understood ───────────────────→ SQL from the rules
  │     └ not understood ─→ retrieval ─→ trained model ─→ SQL, or clarification / not in the data
  → validator ─ security or cost problem → blocked, logged, never retried
  │     └ unknown name or syntax error ─┐
  → executor (validates again)          │
  │     └ database error ───────────────┤
  │                                     └→ repair, up to MAX_RETRIES, back to validator
  → explanation from the returned rows
  → conversation, query log and metrics saved
```

`ChatWithDatabase.ask()` in `app/services/pipeline.py` is the only entry point. It has no Streamlit dependency, so another front end can call it.

## Components

| Module | Responsibility |
|---|---|
| `schema_discovery` | Reads tables, keys, comments, row counts and sample values from the live database |
| `schema_retrieval` | Combines vector similarity with literal name matches, adds tables needed for joins, falls back to the full schema |
| `question_classifier`, `local_engine` | The built-in rules: classify the question, resolve follow-ups, build SQL |
| `sql_generator` | Prompts the trained model, matches filter values to stored values, repairs simple slips |
| `trained_model` | Runs the model in-process with llama.cpp (through `nobodywho`); output is constrained to a JSON schema |
| `model_store` | Downloads the weights without an account and checks their SHA-256 |
| `sql_validator` | Allowlist over the SQLGlot syntax tree |
| `sql_executor` | Read-only session, timeout, row cap, error classification |
| `sql_repair` | Bounded retry loop; stops on unsafe SQL and on repeated SQL |
| `result_explainer` | Answer text built only from the returned rows |
| `state_store` | Conversations, logs, security events and evaluation runs |
| `evaluation_engine` | Runs and scores question sets |

## Decisions

**Allowlist, not blocklist.** The validator rejects any syntax node or function it does not know. New SQL features are blocked until someone allows them.

**Unknown columns stop in the validator.** They are reported as repairable schema errors and never reach the database. Errors only the database can find, such as a bad `GROUP BY`, are captured and repaired too.

**No double counting.** The rules start from the table that holds the measure and only join many-to-one, so a join cannot multiply rows. Tests check that revenue by category adds up to total revenue.

**Rules first, model second.** The rules are instant and refuse rather than guess, so the slower model only handles what they cannot. It is a 4-billion-parameter model because a 2B model gave many more wrong answers in testing, and larger ones are slow without a GPU.

**The model never touches the database.** It returns text. That text is parsed and validated like any other SQL, and unsafe output is logged and never retried.

**Two databases.** Conversations and logs live in a separate SQLite file (`APP_STATE_URL`), so the assistant never needs write access to business data.

**Owner credentials stay out of the app.** With PostgreSQL, only the seed command uses `DATABASE_URL`. In Docker the app container does not receive it.

## Sample schema

```
categories 1─* products 1─* order_items *─1 orders *─1 customers
                      1─* reviews *─1 customers
                                       orders 1─* payments
```

`orders.total_amount` equals the sum of its items after discount. The full DDL with column comments is in `app/database/schema.sql`, generated from `models.py` by `python -m app.database.seed --emit-schema`.
