# Contracts: IR Search Engine

This feature exposes two kinds of contracts:

1. **REST/JSON service contracts** — the SOA layer (FR-008). The user-facing surface is
   the **API gateway**; the five backing services share the same shapes. See
   [`gateway.openapi.yaml`](./gateway.openapi.yaml) for the full OpenAPI spec.

2. **`ir_core` module interfaces** — the pure-Python "brain" that services wrap. These
   are internal Python contracts (no web). See
   [`ir_core-interfaces.md`](./ir_core-interfaces.md).

## Service topology (SOA)

```text
Streamlit UI ──HTTP──> API Gateway ──HTTP──> {Preprocessing, Indexing, Retrieval,
                                              Refinement, Evaluation} services
                          every service imports only ir_core (no service imports another's code)
```

- **Gateway** (`/search`, `/evaluate`, `/datasets`, `/index/build`, `/health`) —
  orchestrates a request across services and returns one JSON response.
- **Preprocessing service** — `POST /preprocess` → tokens.
- **Indexing service** — `POST /index/build`, `GET /index/status`.
- **Retrieval service** — `POST /retrieve` (method + params → ranked hits).
- **Refinement service** — `POST /refine` (toggleable components → refined query).
- **Evaluation service** — `POST /evaluate` (method + dataset → metrics over all qrels).

Each service is independently runnable and testable (Constitution II/VII): a service can
be started alone and called directly with the same request body shown in the OpenAPI.

## Conventions

- All bodies are JSON; all responses include `dataset_id` and `method` where applicable.
- `method` ∈ `tfidf | bm25 | embeddings | hybrid_serial | hybrid_parallel`.
- Errors return `{ "error": "<message>", "code": "<machine_code>" }` with an appropriate
  HTTP status (e.g. `409 index_not_built`, `400 empty_query`, `422 dataset_not_allowed`).
- Determinism: identical request ⇒ identical response ordering.
