# Phase 0 Research: IR Search Engine

**Feature**: 001-ir-search-engine | **Date**: 2026-06-20

This document resolves the technical unknowns implied by the spec and Technical Context.
There were no open `[NEEDS CLARIFICATION]` markers in the spec; the items below are
design decisions whose alternatives were weighed.

---

## R1 — Datasets & loading

- **Decision**: Use `ir_datasets` for both `beir/nfcorpus/test` (dev) and
  `beir/quora/test` (prod). Iterate documents/queries/qrels via its streaming iterators;
  cache under `data/`. Dataset ID is read from `ir_core/config.py`.
- **Rationale**: Constitution I/IV require programmatic, cached, config-switchable
  datasets. `ir_datasets` exposes BEIR collections with consistent doc/query/qrel APIs
  and was already validated in Phase 0 (`explore_dataset.py`).
- **Alternatives considered**: Manual BEIR JSON download (rejected — not reproducible,
  more glue); HuggingFace `datasets` (rejected — qrels handling less direct for IR
  metrics).
- **Scale note**: Quora has ~523K docs (>200K requirement ✓). `antique` is banned and
  MUST NOT be referenced anywhere.

## R2 — Preprocessing (FR-001, Constitution V)

- **Decision**: One `preprocess(text) -> list[str]` applied to docs AND queries:
  lowercase/normalize (regex strip punctuation, unify whitespace), tokenize, remove
  NLTK English stopwords, Porter stemming by default with a lemmatization option
  (WordNet). Configurable flags (stem vs. lemmatize, stopword toggle).
- **Rationale**: Query/document symmetry is non-negotiable; a single function guarantees
  it. NLTK is CPU-light and standard.
- **Alternatives considered**: spaCy (rejected — heavier install, slower for this scale);
  separate query/doc paths (rejected — violates Constitution V).

## R3 — TF-IDF / VSM (FR-002a, FR-006)

- **Decision**: `scikit-learn` `TfidfVectorizer` over preprocessed token streams
  (passing a custom analyzer/tokenizer so it reuses `preprocess`). Store the fitted
  vectorizer + sparse doc-term matrix in `artifacts/`. Rank by cosine similarity.
- **Rationale**: Mature, sparse, memory-efficient; cosine on L2-normalized TF-IDF is the
  textbook VSM. Sparse matrices keep Quora within 16GB.
- **Alternatives considered**: Hand-rolled TF-IDF (rejected — reinvents tested code;
  Constitution VIII lets tooling provide standard vectorizers while the author writes the
  matching/cosine logic).

## R4 — BM25 (FR-002c, FR-006)

- **Decision**: `rank_bm25` (`BM25Okapi`) over preprocessed tokens; expose `k1` and `b`
  as adjustable parameters surfaced to the UI.
- **Rationale**: Lightweight, pure-Python, tunable as required by FR-002/FR-009.
- **Alternatives considered**: Custom inverted-index BM25 (viable and educational — the
  author writes scoring; `rank_bm25` is the fallback/cross-check). Elasticsearch
  (rejected — not Python-only, heavy infra).

## R5 — Embeddings + vector search (FR-002b)

- **Decision**: `sentence-transformers` CPU model (default `all-MiniLM-L6-v2`, 384-dim —
  fast, small) to embed docs; persist vectors; search with `faiss-cpu` (flat/IP index).
  Query embedded with the SAME model (Constitution V).
- **Rationale**: MiniLM gives strong quality at low CPU cost — critical on a no-GPU 16GB
  laptop. FAISS flat index is exact and fits in RAM for these sizes; build is a one-time
  offline step persisted to `artifacts/`.
- **Alternatives considered**: Larger BERT models (rejected — too slow on CPU for 523K
  docs); brute-force numpy cosine (acceptable for nfcorpus, but FAISS scales better for
  Quora); Chroma/Qdrant (rejected — extra service, unnecessary at this scale).

## R6 — Hybrid retrieval (FR-002d)

- **Decision**: Two modes, author-written fusion logic:
  - **Serial**: BM25 (fast) produces a top-N shortlist → embeddings re-rank that
    shortlist by cosine. Cheap and effective.
  - **Parallel**: BM25 + embeddings run independently; fuse with Reciprocal Rank Fusion
    (`score = Σ 1/(k + rank_i)`, default k=60). May fuse >1 embedding model.
- **Rationale**: RRF is rank-based, scale-free (no score normalization headaches), and
  standard. Serial re-rank limits expensive embedding work to a shortlist — important for
  Quora on CPU.
- **Alternatives considered**: Weighted score linear combination (rejected as default —
  needs per-method normalization/tuning; may be offered as a variant); learned fusion
  (out of scope).

## R7 — Indexing & persistence (FR-003, Constitution IV)

- **Decision**: Per-dataset `artifacts/<dataset_id>/` holding: fitted TF-IDF vectorizer +
  sparse matrix, BM25 state, embedding matrix, FAISS index, and a doc-id mapping. Build
  once, load on startup. Streaming iteration during build to avoid loading the whole
  corpus into memory at peak.
- **Rationale**: Persisted indexes make dataset scaling a config change and keep retrieval
  interactive. Memory safety on 16GB.
- **Alternatives considered**: Rebuild-per-run (rejected — too slow for Quora);
  in-memory-only (rejected — exceeds RAM, not reusable across services).

## R8 — Query refinement (FR-005, FR-007)

- **Decision**: A toggleable pipeline with three independently switchable components:
  (1) synonym expansion via WordNet, (2) spelling correction (e.g. `pyspellchecker` /
  SymSpell), (3) history-based term weighting from the session's prior queries. Off by
  default so before/after metrics are comparable.
- **Rationale**: FR-005 + Constitution VII require independent on/off testing and
  before/after measurement (FR-007).
- **Alternatives considered**: LLM query rewriting (out of scope / not offline-friendly);
  always-on refinement (rejected — prevents clean before/after comparison).

## R9 — Evaluation (FR-007, Constitution III) — PRIMARY DELIVERABLE

- **Decision**: Author-written `evaluation.py` computing MAP, Recall, Precision@10, and
  nDCG over **ALL** queries present in the dataset's qrels (no sampling). Print the
  evaluated query count. Present in `notebooks/evaluation.ipynb` with matplotlib bar
  charts comparing representations, run before and after extra features. Optionally
  cross-check a subset against `pytrec_eval`.
- **Rationale**: Evaluation is the #1 graded item; writing the metrics by hand
  demonstrates understanding (Constitution VIII) and the all-qrels + printed-count rule
  prevents silent subsetting.
- **Alternatives considered**: Rely solely on a library (rejected for the learning goal,
  but kept as a correctness cross-check).

## R10 — SOA, gateway & UI (FR-008, FR-009)

- **Decision**: Five thin FastAPI services (preprocessing, indexing, retrieval,
  refinement, evaluation), each importing only `ir_core`, behind a `gateway.py` that
  orchestrates a search request and exposes a single REST/JSON surface. Streamlit
  dashboard calls the gateway. Architecture diagram produced for the report.
- **Rationale**: Constitution II — independent, loosely-coupled, single-responsibility
  services with logic/web separation. Streamlit is the lightest way to satisfy FR-009.
- **Alternatives considered**: Monolith with internal modules (rejected — fails SOA
  requirement); React/Flask SPA (rejected — heavier than needed for a demo dashboard).

## R11 — Reproducibility & environment (Constitution I)

- **Decision**: `requirements.txt` with pinned versions; fixed random seeds everywhere
  nondeterminism could appear (embeddings are deterministic on CPU); documented
  one-command setup + run in README/quickstart. Target Python 3.12 in `.venv`.
- **Rationale**: Graders and teammates must reproduce results exactly.
- **Alternatives considered**: Conda environment (acceptable; pip+venv chosen as lighter
  and already in use from Phase 0).

---

**Outcome**: All Technical Context unknowns resolved. No blocking clarifications remain.
Ready for Phase 1 design.
