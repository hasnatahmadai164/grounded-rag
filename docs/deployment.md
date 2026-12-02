# Deployment guide

This guide is deliberately platform-neutral. It describes what to run, what it needs and how to operate it on any host that can run containers. The repository ships a Dockerfile and a Compose file for local operation and contains no files for a particular cloud or orchestrator.

## What runs

| Part | Notes |
|---|---|
| API container | Stateless FastAPI service on port 8000. Built from the `Dockerfile` in two stages, runs as an unprivileged user, has a health check |
| PostgreSQL 16 | The source of truth for document text, chunks, access rules and API keys |
| Pinecone index | Serverless, cosine metric, dimension equal to `EMBEDDING_DIMENSIONS`. External service |
| OpenAI API | Chat and embeddings. External service |
| Migration job | The same image running `alembic upgrade head`, once per release, before the API starts |

The API needs outbound HTTPS to OpenAI and Pinecone and a network path to PostgreSQL. Nothing needs to reach the API except your gateway or load balancer.

## Build

```powershell
docker build -t grounded-rag:0.1.0 .
```

The image contains the package, `alembic.ini` and the migrations. It does not contain tests, documentation, evaluation data or `.env`.

## Configuration

All settings are environment variables. `.env.example` lists every one with a description; the configuration table in the README summarises them. Supply them through your platform's secret and configuration mechanism. Never bake them into the image.

Required for the API: `DATABASE_URL`, `OPENAI_API_KEY`, `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`. Set `LOG_JSON=true` in production.

Check these against your own account before relying on them: the model identifiers (`CHAT_MODEL`, `EMBEDDING_MODEL`), the prices (`CHAT_INPUT_USD_PER_MTOK`, `CHAT_OUTPUT_USD_PER_MTOK`, `EMBEDDING_USD_PER_MTOK`), the Pinecone cloud and region your plan allows, and the plan's limits on indexes, namespaces and storage. The defaults are configuration, not facts the code verifies.

## First start

1. Create the PostgreSQL database and user. The service needs ordinary read and write rights on its own database; it creates no extensions.
2. Run the migration job: `alembic upgrade head` with `DATABASE_URL` set. Run it once per release, before the new API containers start.
3. Create the Pinecone index: `grounded-rag index create`. It is safe to repeat; it reports an existing index.
4. Create at least one API key: `grounded-rag keys create --name analyst --roles legal`. The key is printed once.
5. Ingest documents: `grounded-rag ingest <path> --roles legal`. Run this as a one-off job with the documents mounted, using the same image.
6. Start the API and point your gateway at it.

With Compose on one machine this is:

```powershell
Copy-Item .env.example .env
docker compose up --build -d
docker compose run --rm api grounded-rag index create
docker compose run --rm api grounded-rag keys create --name analyst --roles legal
docker compose run --rm api grounded-rag ingest /data --roles legal
```

Put documents in a `data` folder next to `docker-compose.yml`; it is mounted read-only at `/data`. The Compose file uses fixed local credentials for PostgreSQL and publishes the port on the loopback interface only. Replace them, and do not publish the database, for anything other than local use.

## Health and traffic

- `GET /healthz` returns 200 while the process is running. Use it for liveness.
- `GET /readyz` returns 200 when PostgreSQL answers a query and Pinecone answers a stats call, and 503 with the failing checks otherwise. Use it for readiness, and expect it to flap during provider incidents.
- Terminate TLS in front of the service. Forward `X-API-Key` and `X-Request-ID` unchanged. The service echoes the request id in every response and in every log line for that request.
- Add rate limiting at the gateway. The service has per-request cost and time limits but no per-key rate limit.

## Capacity

- The API holds no state, so add replicas for throughput. Each replica opens up to `DATABASE_POOL_SIZE` connections; keep the total below PostgreSQL's `max_connections`.
- A request spends most of its time waiting on OpenAI. Typical cost per request is a handful of model calls; the evaluation reports measured figures for your configuration.
- `REQUEST_TIMEOUT_SECONDS`, `LLM_TIMEOUT_SECONDS` and `LLM_MAX_RETRIES` bound how long a request can hold resources. Keep your gateway's timeout above `REQUEST_TIMEOUT_SECONDS`.
- `REQUEST_TOKEN_BUDGET` and `REQUEST_COST_BUDGET_USD` bound spend per request.
- Lexical search ranks every matching chunk. That is fine for corpora of thousands of chunks; for much larger ones, plan to add a candidate cap or a different lexical index.

## Observability

Logs are one JSON object per line on standard output. Useful fields: `request_id`, `principal`, `status`, `duration_ms`, and for answered questions `abstained`, `abstain_reason`, `rewrites`, `repairs`, `llm_calls`, `tokens` and `cost_usd`. Questions and answers are not logged unless `LOG_CONTENT=true`.

Suggested alerts:

- Readiness failing for more than a few minutes.
- A rise in 5xx responses, or in 502 and 504 responses in particular, which point at provider trouble.
- A rise in `abstain_reason=budget_exceeded`, which means requests are hitting their limits.
- p95 `duration_ms` on `/v1/query` and the daily sum of `cost_usd`.
- Log lines named `authorization_recheck_rejected_chunk`. They should never appear; each one means the SQL access filter returned a chunk the final check refused.

## Backups and recovery

PostgreSQL holds everything that matters: the document text, chunks, roles and key hashes. Back it up as you would any production database. Pinecone holds derived data. If an index is lost, create it again with `index create` and ingest the original files again; there is no command yet that rebuilds vectors from the stored text.

## Upgrades

1. Build the new image.
2. Run the migration job with the new image.
3. Roll the API containers.

Migrations ship with downgrades (`alembic downgrade -1`). Take a database backup before running either direction.

## Hardening checklist

- PostgreSQL is not reachable from outside the private network, and its credentials are not the Compose defaults.
- Secrets come from a secret store and are injected as environment variables.
- `LOG_CONTENT` is false.
- `MAX_REQUEST_BYTES` suits your largest legitimate question.
- The gateway enforces TLS, rate limits and an upper bound on request time.
- Keys are issued per consumer with the narrowest roles, and revoked with `grounded-rag keys revoke`.
- The image is scanned and rebuilt when the base image or dependencies receive security fixes.

See `docs/security.md` for the threat model.
