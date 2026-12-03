# Contributing

Thanks for taking an interest. This project values small, readable changes with tests, and honest documentation.

## Setup

You need Python 3.12 and, for the database tests, PostgreSQL 16.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

A throwaway PostgreSQL for tests:

```powershell
docker run --rm -d --name grag-test-db -e POSTGRES_PASSWORD=postgres -p 5433:5432 postgres:16
$env:TEST_DATABASE_URL = "postgresql+asyncpg://postgres:postgres@localhost:5433/postgres"
```

The test suite creates and drops its own databases on that server.

## Checks

Run all of these before opening a pull request. CI runs the same ones.

```powershell
ruff check .
ruff format --check .
mypy --strict src
pytest
```

- Without `TEST_DATABASE_URL`, tests marked `db` are skipped. The default run never touches the network.
- Tests marked `live` call the real OpenAI and Pinecone services and are skipped unless `RUN_LIVE=1`. They cost a few cents.

## Style

- Python 3.12, full type hints, `mypy --strict` clean on `src/`.
- Small modules with one responsibility. No global mutable state and no work at import time.
- Errors derive from `GroundedRagError` and carry a stable `code`. Never use a bare `except`, never swallow an exception, and translate to HTTP in `api/errors.py` only.
- Comments explain why, not what. Docstrings only where the contract is not obvious.
- Do not log secrets or, by default, user content.
- Add an interface only when there are two implementations or a test fake, and record the reason in `docs/DECISIONS.md`.
- Documentation is plain and specific. Numbers in documents must come from a real run. Avoid hype and em dashes.

## Tests

Write tests that describe behaviour, with names like `test_returns_cached_response_for_identical_request`. Prefer the fakes in `tests/fakes.py` to mocks. Fix a bug with a regression test. Access control, citation verification, fusion, chunking and budgeting deserve edge cases: empty input, overlapping spans, duplicates.

## Database changes

Change `db/models.py`, then write an Alembic migration by hand in `migrations/versions/`. The migration test runs `alembic check`, so the models and migrations must agree, and it exercises upgrade and downgrade.

## Evaluation changes

A new ablation is a TOML file in `evals/configs/`. A change to a prompt or schema changes cache keys, so rerun the development split. Do not tune against the test split.

## Commits and pull requests

- Use Conventional Commits (`feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `ci`, `build`, `perf`) with an optional scope, imperative mood and fewer than 72 characters.
- Keep a pull request to one concern. Describe what changed and why, and how you checked it.
- Never commit `.env`, API keys, `data/`, or the raw CUAD dataset.
