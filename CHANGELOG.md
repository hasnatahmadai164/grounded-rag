# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## 0.1.0

First release.

### Added

- FastAPI service with `POST /v1/query`, `GET /v1/documents`, `GET /healthz` and `GET /readyz`, API-key authentication, request ids, one JSON error shape with stable codes, request size and time limits, and a per-request usage report.
- Ingestion of PDF and text files with structure-aware chunking, character offsets, content-hash ids, resumable runs and repeatable deletion.
- Hybrid retrieval: Pinecone vectors and PostgreSQL full-text search merged with reciprocal rank fusion, an LLM listwise reranker and query rewriting.
- Permission-aware retrieval with access checks on the vector query, the lexical query and a final authoritative check in PostgreSQL.
- A LangGraph answer loop that grades context, retries with rewritten queries, generates cited claims, verifies every quote, repairs once and abstains with a reason code when evidence is insufficient.
- Per-request token and cost budgets and a timeout on every provider call.
- Command line for ingestion, deletion, querying, key management, index creation and evaluation.
- Evaluation harness over a CUAD subset: retrieval, answer, faithfulness, abstention, leakage, latency and cost metrics, five ablation configurations, a disk cache, `--dry-run` and `--max-cost`, and JSON and Markdown reports.
- Dockerfile, Docker Compose, Alembic migrations, a CI workflow and documentation for architecture, security, evaluation and deployment.
