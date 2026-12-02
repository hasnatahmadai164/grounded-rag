# Architecture

grounded-rag answers questions over private documents and shows its evidence. PostgreSQL holds the text, the chunks, the access rules and the API keys. Pinecone holds embeddings. OpenAI provides embeddings and the chat model.

## Components

```mermaid
flowchart LR
    client[Client] -->|X-API-Key| api[FastAPI service]
    cli[grounded-rag CLI] --> core
    api --> core[Container: services and repositories]
    core --> pg[(PostgreSQL 16)]
    core --> pine[(Pinecone index)]
    core --> oai[OpenAI API]
    subgraph PostgreSQL
      pg
    end
```

The `Container` in `container.py` is the composition root. The API and the CLI build the same services from the same settings, which keeps behaviour identical between them and lets tests and the evaluation swap providers.

| Layer | Package | Responsibility |
|---|---|---|
| Domain | `domain/` | Plain data: principals, documents, chunks, hits, answers, usage |
| Data | `db/` | SQLAlchemy models, repositories, migrations in `migrations/` |
| Ingestion | `ingestion/` | Loaders, chunker, embedder, idempotent pipeline |
| Vector store | `vectorstore/` | `VectorStore` interface and the Pinecone REST adapter |
| Retrieval | `retrieval/` | Dense, lexical, fusion, access check, reranking, rewriting, service |
| Model access | `llm/` | HTTP transport with retries, chat client, pricing, budget, prompts, disk cache |
| Answer loop | `agent/` | LangGraph graph, nodes, citation verifier, answer assembly |
| API | `api/` | App factory, middleware, auth, routes, error mapping |
| Evaluation | `evals/` | Dataset, metrics, judge, probes, runner, reports |

Retrieval, ingestion and evaluation do not import LangGraph. Only `agent/graph.py` does.

## Data model

```mermaid
erDiagram
    DOCUMENTS ||--o{ CHUNKS : has
    DOCUMENTS {
        text id PK "hash of corpus and content"
        text corpus
        text source
        text title
        text content_hash
        text text "normalised full text"
        text[] allowed_roles
        text status "pending, ready, deleting"
    }
    CHUNKS {
        text id PK "document id and ordinal"
        text doc_id FK
        int ordinal
        text text
        int start_char "offsets into documents.text"
        int end_char
        text section
        text context_header "title and section"
        tsvector search_vector "generated from header and text"
    }
    API_KEYS {
        int id PK
        text name
        text key_hash UK
        text key_prefix
        text[] roles
        timestamptz revoked_at
    }
```

A corpus is a Pinecone namespace and a value in `documents.corpus`. Vector ids equal chunk ids. Vector metadata is `doc_id`, `chunk_id`, `allowed_roles` and `section`; the text stays in PostgreSQL.

## Ingestion

```mermaid
sequenceDiagram
    participant U as CLI
    participant P as Pipeline
    participant DB as PostgreSQL
    participant E as OpenAI embeddings
    participant V as Pinecone
    U->>P: ingest(path, roles, corpus)
    P->>P: load, normalise, hash, chunk
    P->>DB: save document as pending with its chunks
    P->>E: embed context header and chunk text
    P->>V: upsert vectors with role metadata
    P->>DB: mark ready
```

- Ids come from content, so running the same ingestion twice does nothing, and a run that fails halfway is finished by running it again.
- Retrieval only considers `ready` documents, so a half-ingested document is never visible.
- Deletion marks the document `deleting` (which hides it), removes the vectors, then removes the rows. It can be repeated until it succeeds.
- Changing the roles of a ready document updates PostgreSQL first, because it is authoritative, then refreshes the vector metadata.
- Two runs for the same content at once are safe: a document that is already ready is never reopened.

### Chunking

Chunks follow paragraphs and headings. A heading stays with the paragraph below it. Paragraphs are packed up to a target size, and a paragraph over the maximum is split at sentence boundaries with a small overlap. `chunk.text` is always `document.text[start_char:end_char]`, which is what lets a citation point at exact characters. Each chunk also carries a context header (document title and section) that is embedded and indexed with the text, so a question that names a document finds that document's chunks.

## Retrieval

```mermaid
flowchart TD
    q[Question] --> d[Dense search: embed, Pinecone query with role filter]
    q --> l[Lexical search: PostgreSQL full text with role filter]
    d --> f[Reciprocal rank fusion]
    l --> f
    f --> a[Final access check in PostgreSQL]
    a --> u[Collapse repeated passages]
    u --> r{Rerank?}
    r -->|yes| rr[LLM listwise rerank]
    r -->|no| t[Top k]
    rr --> t
```

Dense and lexical search run concurrently. Fusion uses ranks only, so no score calibration is needed. The access check runs over the union of candidates before the reranker or any model sees them. Each stage records its candidates and timing in a trace, restricted to chunks the caller may read.

## Answer loop

```mermaid
flowchart TD
    s([Question]) --> ret[Retrieve]
    ret -->|nothing readable| ab[Abstain]
    ret --> gr[Grade context]
    gr -->|sufficient| gen[Generate cited claims]
    gr -->|insufficient, rewrites left| rw[Rewrite query]
    gr -->|insufficient, none left| ab
    rw -->|new query| ret
    rw -->|repeated query| ab
    gen -->|cannot answer| ab
    gen --> ver[Verify citations]
    ver -->|all verified| fin[Finalize]
    ver -->|failures, repair left| rep[Repair]
    rep --> ver
    ver -->|failures, none left| fin
    fin --> e([Answer with citations])
    ab --> e2([Abstention with reason])
```

- The state is a typed object; every node returns the fields it changed.
- The grader returns a verdict and a reason. A rewrite uses that reason and the queries already tried.
- The generator returns claims, each with citations that name a passage and quote it. Passages are labelled `P1`, `P2`, and so on in the model's view.
- The verifier checks every quote against the exact chunk it names. One repair attempt is allowed. Afterwards unsupported citations are dropped, claims left without a genuine citation are dropped, and if nothing is left the loop abstains.
- Abstention is a result with a reason code (`no_relevant_context`, `insufficient_evidence`, `unsupported_citations`, `budget_exceeded`), not an error.
- Every model call is checked against a per-request token and cost budget and has a timeout. The number of rewrites and repairs is bounded.

## Request lifecycle

1. The middleware assigns or accepts a request id, binds it to the log context and limits the body size.
2. The authentication dependency hashes the key and looks it up.
3. The route validates the body, then runs the answer service under a request timeout.
4. The answer service creates a usage meter and a budget for this request, builds the graph and runs it.
5. The route returns the answer, citations, usage and, if asked, the trace. Errors from any layer are translated to the standard error body in one place, `api/errors.py`.

## Failure behaviour

| Failure | Result |
|---|---|
| Model returns invalid JSON | 502 `llm_invalid_output` |
| Model, embedding or Pinecone call fails after retries | 502, or 504 for timeouts, with a generic message |
| PostgreSQL unavailable | 503 `dependency_unavailable` |
| Request budget reached | 200, abstention `budget_exceeded` |
| Request exceeds `REQUEST_TIMEOUT_SECONDS` | 504 `request_timeout` |
| Ingestion fails halfway | Document stays `pending`; run it again |
| Pinecone lags after ingestion | Evaluation waits for the vectors to become visible |

## Extension points

- A different vector store implements the four methods of `VectorStore`. Only the Pinecone adapter ships.
- A different reranker implements `Reranker`.
- Prompts, schemas and the loop are plain Python; the evaluation configurations in `evals/configs/` show how behaviour is varied without code changes.
