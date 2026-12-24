# Chat with your database

**[Try the live demo](https://chat-with-database-2aesfpxmfmymnp7zvrtmwn.streamlit.app/)**. It uses made-up shop data and the built-in rules only. To use the trained model as well, run the app on your computer.

Ask business questions in plain English and get answers from a real SQL database. The app finds the relevant part of the schema, writes SQL, checks it, runs it on a read-only connection, repairs it if it fails, and shows the result with the SQL behind it.

![A question answered by the trained model on this computer, with its result table](docs/chat.png)

**Everything runs on your computer. There is no API key, account or usage fee.** After the first downloads it works offline.

## Quick start

Python 3.11 or newer, about 5 GB of free disk space and 8 GB of memory.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
python -m app.database.seed
python -m app.services.model_store
streamlit run app/main.py
```

Open http://localhost:8501.

`model_store` downloads the trained model (2.7 GB, once, resumable). You can skip it and download later from the Settings page; until then only common phrasing is understood. The first start also downloads a small search model (about 80 MB).

### PostgreSQL with Docker

Set `POSTGRES_OWNER_PASSWORD` and `POSTGRES_READONLY_PASSWORD` in `.env` (letters and digits), then:

```bash
docker compose up --build
```

Then download the trained model from the Settings page. It is kept in a Docker volume. To use your own PostgreSQL server, set `DATABASE_URL` and `READONLY_DATABASE_URL` as shown in `.env.example` and run the seed command.

### Hugging Face Space

```bash
hf auth login
python deploy/huggingface/publish.py your-name/chat-with-database
```

This creates or updates a Docker Space with the model built in. Docker Spaces need a paid Hugging Face plan; the CPU Basic hardware itself has no hourly cost. On its 2 cores the trained model takes about 1 to 2 minutes per question. The Space sets `PUBLIC_DEMO=true`, so visitors see only their own conversations. Its disk is cleared on restart.

### Streamlit Community Cloud (free, no trained model)

On https://share.streamlit.io, create an app from this repository with branch `main` and main file `deploy/streamlit/streamlit_app.py`. No settings are needed. Its memory limit is too small for the trained model, so only the built-in rules answer and unusual wording is declined.

### Hugging Face Space (free)

`deploy/huggingface` has a Gradio version for the free shared GPU (ZeroGPU). It uses the same rules, safety checks and database, and runs the model with `transformers`. To publish it to your account:

```bash
pip install huggingface_hub
hf auth login
python deploy/huggingface/publish.py
```

The Space is private until you change it in its settings or pass `--public`. The login is only for uploading; the app itself needs no key. To put the Streamlit app itself online, set `PUBLIC_DEMO=true` so that visitors cannot see each other's questions.

## How questions are answered

| | Built-in rules | Trained model |
|---|---|---|
| What it is | A parser for business questions | Qwen3.5 4B, an open-weight language model (Apache 2.0) |
| Used for | Questions it understands completely | Everything the rules do not understand |
| Speed | Milliseconds | About 20 to 60 seconds on a 4-core CPU; a GPU is used if present |

The rules never guess: if they do not understand a word that matters, they hand the question over. Both write SQL that goes through the same safety checks, and answers from the trained model are labelled. Set `SQL_ENGINE=model` to use the model for every question, or `SQL_ENGINE=rules` to turn it off. `MODEL_PATH` loads another GGUF chat model.

The answer text is built from the returned rows, not written by the model, so it cannot contain invented numbers. The SQL itself can still be a wrong reading of the question, so check it when it matters.

## Safety

SQL must pass every layer:

1. Requests to change data are refused before any SQL is written.
2. SQLGlot parses the SQL. Only one `SELECT`, built from an allowlist of syntax, functions, tables and columns, is accepted. Joins and subqueries are capped, and a row limit is added.
3. The executor validates again, so no code path can skip step 2. It runs SQL regenerated from the approved syntax tree, with bound values.
4. The session is read-only and has a timeout.
5. In PostgreSQL the role can only `SELECT`, and only the permitted columns. The app refuses to start if its connection can write.

Unsafe SQL is never retried. `customers.email` is restricted by default; see `RESTRICTED_COLUMNS`. The app has no login, so put it behind your own authentication before you expose it.

## Data

A generated, repeatable e-commerce dataset: 130 customers, 8 categories, 38 products, 641 orders, 1,313 order items, 672 payments and 260 reviews. It is synthetic. CSV copies are in `sample_data/`.

- **Revenue** is completed orders only, after item discounts.
- **Region** is the customer's state.
- **"Today"** is the latest order date (2026-11-30), so "last month" keeps working. Set `REFERENCE_DATE` to change it.

Business definitions and example queries are in `app/retrieval/knowledge/`.

## Evaluation

```bash
python -m evaluation.run_evaluation
python -m evaluation.run_evaluation --dataset holdout
```

Each run executes the generated SQL and the reference SQL and compares the rows. Reports are saved as JSON and CSV in `evaluation/results/` and shown in the app.

| Questions | Setup | Correct SQL answers | Wrong answers | Declined |
|---|---|---|---|---|
| **Blind, first run** | Rules only | 37.5% of 24 | 0 | 15 |
| **Blind, first run** | Rules + trained model | **75% of 24** | 5 | 1 |
| Blind, after fixes | Rules + trained model | 87.5% of 24 | 3 | 0 |
| Main | Rules + trained model | 100% of 33 | 0 | 0 |
| Reworded | Rules + trained model | 100% of 40 | 0 | 0 |
| Holdout | Rules + trained model | 100% of 20 | 0 | 0 |

**The first blind run is the number to expect on new questions.** Those questions were written and frozen before the trained model was used. Their mistakes then led to fixes, so the later score is no longer blind, and the other sets were used during development. All runs used PostgreSQL and are saved in `evaluation/results/`.

The trained model answered 20 of the 32 blind questions and is the source of the wrong answers. Typical mistakes are averages per group ("items per order") and adding a completed-orders filter nobody asked for. Unsafe SQL was blocked in 75 of 75 cases.

## Tests

```bash
python -m pytest
```

The trained model is replaced by scripted answers, so the tests are fast. Set `TEST_TRAINED_MODEL=1` to include one with the real model.

To run the same tests on PostgreSQL too, point `TEST_DATABASE_URL` and `TEST_READONLY_DATABASE_URL` at a throwaway database. **Its tables are dropped and recreated.**

## Layout

```
app/main.py        entry point
app/ui/            pages, charts, SQL inspector
app/services/      pipeline, rules, trained model, validator, executor, repair, evaluation
app/retrieval/     embeddings, vector store, business definitions
app/database/      models, schema.sql, seed, connections
evaluation/        question sets, unsafe SQL suite, runner
tests/             unit, security, integration and UI tests
docs/              architecture
```

More detail: [docs/architecture.md](docs/architecture.md)

## Known limits

- The built-in rules cover this sample schema. For another database, use `SQL_ENGINE=model` and update the models and `app/retrieval/knowledge/`.
- Forecasts, causes and advice are refused, because SQL cannot support them.
- One model answer is generated at a time, so people sharing the app wait for each other.
- Settings changed in the app last until it restarts.
