# nl2sql-ollama

A fully local natural-language-to-SQL assistant. Ask a question in plain English;
the system retrieves the relevant part of the schema, asks a local Ollama model to
write SQL, validates it with sqlglot, runs it read-only, repairs failures, and
returns the SQL, the result table, a chart suggestion and a short explanation.
No data leaves your machine.

```
question ──▶ schema retrieval ──▶ SQL generation (Ollama)
                     │                    │
                     ▼                    ▼
              ChromaDB / full DDL   AST safety validation (sqlglot)
                                          │
                                          ▼
                              read-only execution (retry ≤ 3)
                                          │
                        ┌─────────────────┴─────────────────┐
                        ▼                                   ▼
                summary (Ollama)                    chart JSON (Ollama)
                        └─────────────────┬─────────────────┘
                                          ▼
                              API / Streamlit chat UI
```

```mermaid
flowchart LR
    Q[User question] --> R[Schema retriever]
    R -->|≤ 8 tables: full DDL| P[Prompt builder]
    R -->|> 8 tables: ChromaDB top-k + FK neighbours| P
    P --> L[Ollama chat model]
    L --> V[Validator: parse, read-only, known tables, LIMIT]
    V -->|invalid| F[Fix prompt with error]
    F --> L
    V -->|valid| E[Executor: read-only + timeout]
    E -->|error| F
    E -->|rows| S[Summary + chart prompts]
    S --> O[Answer: SQL, rows, summary, chart]
```

## Tech stack

- Python 3.11+
- [Ollama](https://ollama.com) (`qwen2.5-coder:7b` by default)
- FastAPI + Uvicorn REST API
- Streamlit chat UI
- sqlglot SQL parsing and safety validation
- SQLAlchemy (SQLite and PostgreSQL)
- ChromaDB + `nomic-embed-text` embeddings for schema retrieval
- pydantic-settings for `.env` configuration
- pytest, ruff and black
- Docker / docker-compose

## Project layout

```
nl2sql-ollama/
├── app/
│   ├── config.py      # pydantic-settings configuration
│   ├── db.py          # engines, read-only SQLite URI, dialect mapping
│   ├── schema.py      # reflection, hidden columns, DDL + samples
│   ├── retriever.py   # full schema or ChromaDB top-k + FK expansion
│   ├── prompts.py     # system, few-shot, fix, summary and chart prompts
│   ├── llm.py         # Ollama wrapper (chat, embeddings, model list)
│   ├── validator.py   # sqlglot safety checks and LIMIT injection
│   ├── executor.py    # read-only execution, timeout, row cap
│   ├── pipeline.py    # retrieve → generate → validate → execute → retry → explain
│   ├── memory.py      # per-session last-5-turn history
│   └── models.py      # Pydantic request/response models
├── api/main.py        # POST /ask, GET /schema, /history, /health
├── ui/streamlit_app.py
├── eval/
│   ├── questions.json # 30 Chinook questions (27 answerable, 3 not)
│   └── run_eval.py    # execution accuracy, attempts, latency
├── tests/             # validator, executor, pipeline, API, eval comparisons
├── data/download_chinook.py
├── docker/init-chinook.sh
├── .env.example
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── LICENSE
└── README.md
```

## Quick start (local)

### 1. Install Ollama and pull models

```bash
# macOS / Linux: https://ollama.com/download
ollama serve            # if not already running as a service
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
```

Any chat model works (`llama3.1:8b`, `mistral`, ...); set `LLM_MODEL` accordingly.
`nomic-embed-text` is only needed when the database has more than 8 tables.

### 2. Set up the project

```bash
git clone https://github.com/YYMASUD/nl2sql-ollama.git
cd nl2sql-ollama

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env
python data/download_chinook.py    # downloads data/chinook.db (pinned v1.4.4)
```

### 3. Run

```bash
make run-api     # http://localhost:8000/docs
make run-ui      # http://localhost:8501
```

Or without make:

```bash
uvicorn api.main:app --reload --port 8000
streamlit run ui/streamlit_app.py
```

The Streamlit UI calls the pipeline directly, so it works without the API.

## Quick start (Docker)

```bash
docker compose up --build
```

This starts:

| Service       | Port  | Purpose                                            |
| ------------- | ----- | -------------------------------------------------- |
| `ollama`      | 11434 | Local model server, models persisted in a volume    |
| `ollama-init` | –     | Pulls `LLM_MODEL` and `EMBED_MODEL` on first run    |
| `postgres`    | –     | PostgreSQL loaded with the Chinook database         |
| `api`         | 8000  | FastAPI (`/docs` for Swagger)                       |
| `ui`          | 8501  | Streamlit chat UI                                   |

Model pulls can take several minutes on the first start. Override models with
`LLM_MODEL=llama3.1:8b docker compose up --build`.

## Example questions (Chinook)

- How many customers are there?
- Top 5 customers by total spending in 2013
- Show monthly revenue for 2013
- Which billing countries generated the most revenue? Show the top 5.
- Top 10 best-selling tracks by total quantity sold.
- List each employee and the name of their manager.
- Which customers have never placed an order?
- What is the average employee salary? → clean `CANNOT_ANSWER` response

Example (abridged) pipeline output:

```json
{
  "question": "Top 5 customers by total spending in 2013",
  "sql": "SELECT c.FirstName, c.LastName, ROUND(SUM(i.Total), 2) AS total_spent ... LIMIT 5",
  "columns": ["customer_name", "total_spent"],
  "rows": [["Helena Holý", 27.84], ["Madalena Sampaio", 24.75]],
  "summary": "In 2013, Helena Holý spent the most, at 27.84, followed by Madalena Sampaio at 24.75.",
  "chart": {"chart": "bar", "x": "customer_name", "y": "total_spent"},
  "attempts": 1,
  "timings": {"retrieval_ms": 4.1, "generation_ms": 2500.0, "total_ms": 2830.4}
}
```

## API

| Method | Path                     | Description                                  |
| ------ | ------------------------ | -------------------------------------------- |
| POST   | `/ask`                   | `{question, session_id?, model?}` → full result |
| GET    | `/schema`                | Tables, columns and foreign keys               |
| GET    | `/history?session_id=`   | Past question/SQL pairs for a session          |
| GET    | `/health`                | Database and Ollama connectivity               |
| GET    | `/docs`                  | OpenAPI UI                                     |

```bash
curl -s localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Top 5 customers by total spending in 2013"}' | jq
```

Errors use standard HTTP codes: `400` invalid input, `422` schema validation,
`503` Ollama/pipeline unavailable, `500` unexpected pipeline failure.

## Tests

```bash
pytest
```

Tests are hermetic: they use a temporary SQLite database and a mocked LLM, so
neither Ollama nor network access is required.

## Evaluation

`eval/questions.json` contains 30 questions over Chinook covering filters,
aggregations, joins, GROUP BY/HAVING, dates, subqueries, top-N and three
unanswerable questions. Execution accuracy compares result sets ignoring row
order unless the gold query uses `ORDER BY`, and ignores column names.

The bundled gold SQL is written for SQLite (`strftime`), so run the evaluation
against the default `data/chinook.db`. The `--db-url` flag is available for
experiments, but it does not translate the gold SQL to another dialect.

```bash
python eval/run_eval.py --models qwen2.5-coder:7b llama3.1:8b
```

The script prints and saves `eval/results.json`:

```
model                              accuracy   avg attempts   avg latency
------------------------------------------------------------------------
qwen2.5-coder:7b                      86.7%           1.10       2310 ms
llama3.1:8b                           80.0%           1.27       2890 ms
```

| Model              | Accuracy | Avg attempts | Avg latency |
| ------------------ | -------- | ------------ | ----------- |
| qwen2.5-coder:7b   | _run_    | _run_        | _run_       |
| llama3.1:8b        | _run_    | _run_        | _run_       |

## Security

Defence in depth, from the outside in:

1. **Prompt rules** — one `SELECT`/`WITH` statement, no writes/DDL, schema-only names.
2. **AST validation with sqlglot** — exactly one statement, `SELECT`/`WITH…SELECT`
   root only, rejects `Insert/Update/Delete/Drop/Alter/Create/Command/Truncate/Merge/
   Grant/Attach/Pragma/Transaction/Into` anywhere in the tree, and rejects unknown
   tables (CTE names are allowed).
3. **LIMIT injection** — a missing outer `LIMIT` is added from `MAX_ROWS`.
4. **Read-only database access** — SQLite is opened with `mode=ro` URI; PostgreSQL
   runs inside `SET TRANSACTION READ ONLY`.
5. **Timeouts** — `QUERY_TIMEOUT_SECONDS` is enforced with a SQLite progress
   handler and PostgreSQL `statement_timeout`.
6. **Hidden columns** — `HIDDEN_COLUMNS` are removed from the schema, prompts and
   result sets (case-insensitive).
7. **Result caps** — at most `MAX_ROWS` rows are materialised and returned.
8. **Local only** — the only network calls are to your own `OLLAMA_HOST`.

## Design decisions

- **Full schema for small databases.** With ≤ 8 tables (configurable via
  `FULL_SCHEMA_TABLE_LIMIT`) the whole DDL is sent to the model; this is cheaper
  and more reliable than retrieval at that size. ChromaDB is used only above the
  threshold.
- **FK expansion is one hop.** Retrieved tables are expanded with directly
  connected tables (both directions) so joins are possible without pulling in the
  entire schema transitively.
- **ChromaDB is optional at runtime.** If Ollama embeddings fail, retrieval falls
  back to deterministic keyword ranking instead of failing the request. For
  databases above the small-schema threshold the index is warmed up at startup
  and rebuilt when the schema hash changes; warm-up failures are non-fatal and
  the index is retried lazily on the next query.
- **Few-shot examples are dialect-aware.** SQLite examples use Chinook's
  CamelCase names and `strftime`; PostgreSQL examples use the snake_case names and
  `DATE`/`TO_CHAR` syntax from the PostgreSQL Chinook dump. The system prompt
  always states the real dialect and schema.
- **`CANNOT_ANSWER` is not an error.** When the model emits
  `-- CANNOT_ANSWER: <reason>`, the pipeline returns `answerable: false` with the
  reason as the summary and performs no execution.
- **Chart fallback.** Chart suggestions are validated as JSON and against the
  actual result columns; anything invalid becomes a `table` suggestion.
- **Summary fallback.** If the summary call fails, a deterministic sentence with
  the row count is returned so results are never lost.
- **Mistakes are retried with context.** Validation and execution errors are fed
  back to the model together with the failing SQL, up to `MAX_RETRIES` total
  attempts, while timings are accumulated per stage.
- **Evaluation uses the real pipeline.** Accuracy is measured end-to-end
  (retrieval + generation + repair + execution), not by comparing SQL strings.
- **In-process memory.** Conversation history is intentionally a process-local
  structure (last 5 turns per session); it is not persisted, which keeps the
  assistant stateless on disk. Multiple API workers would each keep their own.
- **Chinook is pinned to v1.4.4.** Newer Chinook builds move the sample invoice
  dates to the current years; v1.4.4 keeps the canonical 2009–2013 range that the
  README examples and evaluation questions rely on.
- **Evaluation uses the real pipeline.** Accuracy is measured end-to-end
  (retrieval + generation + repair + execution), not by comparing SQL strings.

## Future ideas

- Persistent conversation storage (Redis/SQLite) and multi-user sessions
- Streaming tokens and progress events over SSE/WebSocket
- Human-in-the-loop query review before execution
- Dedicated read-only PostgreSQL roles (the compose stack currently relies on
  transaction-level read-only enforcement plus AST validation)
- Query caching and a curated “verified query” library
- Metric/semantic layer so business definitions are reusable
- Chart rendering with Plotly and exportable results
- Schema comments and column synonyms fed into retrieval
- Support for MySQL, DuckDB and Snowflake dialects

## License

MIT
