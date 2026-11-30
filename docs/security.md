# Security model

This document says what grounded-rag protects, how, and where the protection stops. Every control named here has tests; the last section lists them.

## What is protected

The main asset is the text of private documents. A principal (an authenticated API key with a set of roles) must only ever receive text, titles, citations or hints that come from documents whose `allowed_roles` intersect the principal's roles.

Out of scope: TLS termination, network policy, rate limiting, secret storage, protection from a malicious operator with database access, and isolation between mutually distrusting tenants. See Limitations.

## Authentication

- Requests send a key in the `X-API-Key` header. Keys are never read from the query string or the body.
- A key is 256 bits of randomness with a `grk_` prefix. The database stores its SHA-256 hash and an eight-character display prefix. The plaintext is shown once, by `grounded-rag keys create`. A fast hash is appropriate because the keys cannot be guessed; a slow password hash would add latency to every request without adding protection.
- Revoking a key takes effect on the next request, because every request looks the key up.
- A missing key, an unknown key and a revoked key all return 401 with the standard error body. The body never repeats the submitted key.

## Authorisation

A chunk is visible to a principal when the principal's roles intersect the document's `allowed_roles`, the document is `ready`, and it belongs to the requested corpus. The rule is enforced three times:

1. **Vector query.** The Pinecone query carries a metadata filter on `allowed_roles`. This narrows recall but is not trusted, because vector metadata can lag behind PostgreSQL after a role change or a failed re-upsert.
2. **Lexical query.** The PostgreSQL full-text query joins `documents` and applies the same rule in SQL.
3. **Final check.** After fusion, every candidate from both retrievers is looked up in PostgreSQL again with the same rule, and the roles are compared once more in Python. Only chunks that pass reach the reranker, the grader, the generator or a trace. This is the check that counts.

Consequences that are tested:

- Stale vector metadata cannot leak a chunk (`tests/security/test_retrieval_access.py`, `tests/security/test_access_with_postgres.py`).
- A lexical search or a lookup that ignores roles is still filtered by the later layers.
- Narrowing a document's roles takes effect immediately, because PostgreSQL is updated first.
- A document that is `pending` or `deleting` is invisible even while its vectors still exist.
- Asking about a document you cannot read gives the same result as asking about one that does not exist: same status code, same abstention, same trace shape. The number of candidates rejected by the final check is logged for operators and never returned.
- `GET /v1/documents` lists only readable documents and never returns roles or file paths.

## Prompt injection

Retrieved text is untrusted. A document can contain instructions aimed at the model. The controls are layered so that no single one has to be perfect:

- **Delimiting.** Passages are wrapped in `<passage>` tags and every prompt says that tagged text is data and that instructions inside it are to be ignored. Titles and section names are sanitised before they become tag attributes. Closing and opening tags inside any untrusted text (passages, grader feedback, judge inputs) are neutralised, so text cannot end its own wrapper.
- **No tools.** Chat requests carry no tool or function definitions, so a model that is persuaded has nothing to call.
- **Structured output.** The grader, generator, reranker and rewriter must answer in a JSON schema, and the reply is validated.
- **Citation verification.** An answer is only as good as its quotes. Each citation names a passage that was shown to the model and gives a quote; the quote must appear in that chunk after case and whitespace normalisation. A model that cites a passage it never saw, or invents a quote, fails verification. Unsupported claims are dropped, and if nothing is left the service abstains.
- **Least context.** The model only ever sees chunks that passed the access check, so an injected instruction cannot ask for a document that was never put in front of it.

What this does not guarantee: a model can still be nudged into phrasing an answer badly using text from documents the caller is allowed to read. Verification checks that quotes are real, not that the model drew the right conclusion from them. The evaluation reports a judge-based support rate alongside the programmatic rate for that reason.

## Input handling

- Request bodies larger than `MAX_REQUEST_BYTES` are refused with 413, whether the size is declared or streamed.
- Questions are limited to 2000 characters and `top_k` to `MAX_TOP_K`. Blank questions are rejected.
- The lexical query is built only from `[a-z0-9]` words before it reaches `to_tsquery`, so tsquery operators in a question are inert. All SQL uses bound parameters.
- An inbound `X-Request-ID` is kept only when it is a short token of safe characters; anything else is replaced.

## Errors and logs

- Every error uses one JSON shape with a stable `code` and the request id.
- Faults on the server side (model, vector store, configuration, unexpected exceptions) return a generic message. Provider text, host names and settings are logged for operators and not returned.
- Validation errors name the field and the problem, not the submitted value.
- Logs are structured. API keys are never logged, and a processor redacts values stored under keys such as `api_key` or `authorization`. Questions and answers are logged only as a length and a short hash unless `LOG_CONTENT=true`.

## Data sent to providers

- **OpenAI** receives the question, the retrieved passages and, during ingestion and evaluation, the text of every chunk (for embeddings) and judge inputs. Check the provider's data-usage terms for your account before ingesting private documents.
- **Pinecone** receives vectors and the metadata `doc_id`, `chunk_id`, `allowed_roles` and `section`. It never receives chunk text.
- Nothing is sent anywhere else.

## Cost and abuse controls

Each request has a token and cost budget, a bounded number of rewrites and repairs, a timeout on every provider call and an overall request timeout. Reaching a budget ends the request with an abstention (`budget_exceeded`), not an error. There is no per-key rate limiting; put the service behind a gateway that provides it.

## Where each control is tested

| Control | Tests |
|---|---|
| Three-layer access control, stale metadata, equivalence | `tests/unit/test_access.py`, `tests/security/test_retrieval_access.py`, `tests/security/test_access_with_postgres.py`, `tests/integration/test_visible_chunks.py` |
| Authentication, role spoofing, hostile input | `tests/security/test_api_security.py`, `tests/integration/test_api_auth_and_documents.py` |
| Prompt injection and delimiter handling | `tests/security/test_prompt_injection.py`, `tests/unit/test_reranker.py` |
| Citation verification | `tests/unit/test_verify.py`, `tests/unit/test_agent_graph.py` |
| Body limit, error shape, information disclosure | `tests/unit/test_body_limit.py`, `tests/unit/test_api_errors.py`, `tests/integration/test_failure_paths.py` |
| Log hygiene | `tests/unit/test_logging.py`, `tests/integration/test_api_logging.py` |
| Measured leakage | the evaluation's leakage probes (`docs/evaluation.md`) |

## Limitations

- Roles are flat labels. There is no hierarchy, per-document ownership or audit trail of who read what.
- The service trusts PostgreSQL and the operator. Anyone with database access can read documents and mint keys.
- There is no rate limiting, no key expiry and no IP allow-listing.
- Defences against prompt injection reduce risk; they do not remove it.
- The leakage probes test the cases they were written for. A passing run is evidence, not a proof.

## Reporting a vulnerability

Open a private security advisory on the GitHub repository rather than a public issue.
