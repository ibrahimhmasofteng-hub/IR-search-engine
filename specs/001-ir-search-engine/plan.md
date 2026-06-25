# Implementation Plan: IR Search Engine

**Branch**: `001-ir-search-engine` | **Date**: 2026-06-20 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/001-ir-search-engine/spec.md`

## Summary

Build a Service-Oriented Information Retrieval search engine that returns ranked
documents for natural-language queries. Core retrieval logic lives in a pure
`ir_core` Python package (preprocessing, four representations — TF-IDF/VSM, BM25,
embeddings, and serial+parallel hybrid — indexing, matching/ranking, query refinement,
and evaluation). Thin FastAPI services wrap `ir_core` behind an API gateway, and a
Streamlit dashboard drives the system. Everything is built and validated on the tiny
`beir/nfcorpus/test` dataset first, then scaled to `beir/quora/test` (≥200K docs) by
configuration only. Evaluation (MAP, Recall, P@10, nDCG over ALL qrels, with charts and
before/after-extras comparison) is the primary deliverable.

## Technical Context

**Language/Version**: Python 3.12 (single-language project per Constitution I)

**Primary Dependencies**:
- Data: `ir_datasets` (programmatic dataset load + local cache)
- Text: `nltk` (stopwords, stemming, lemmatization), regex normalization
- TF-IDF/VSM: `scikit-learn` (`TfidfVectorizer`, cosine similarity)
- BM25: `rank_bm25` (tunable k1, b)
- Embeddings: `sentence-transformers` (BERT-family, CPU); `faiss-cpu` for vector search
- Hybrid: custom RRF fusion + serial shortlist→re-rank (pure Python/numpy)
- Services: `FastAPI` + `uvicorn`; `httpx`/`requests` for gateway↔service calls
- UI: `Streamlit`
- Evaluation: custom metric implementations (MAP, Recall, P@10, nDCG); optional
  `pytrec_eval` cross-check
- Numerics: `numpy`, `scipy` (sparse matrices)

**Storage**: Filesystem only. `data/` = `ir_datasets` cache; `artifacts/<dataset>/` =
persisted indexes, TF-IDF matrices, BM25 state, embeddings, FAISS indexes. No database.

**Testing**: `pytest` — unit tests for `ir_core` modules (preprocessing symmetry,
ranking, fusion, metrics), plus per-service smoke/contract tests.

**Target Platform**: Local Windows 10 laptop, 16GB RAM, no GPU (optional GPU, e.g.
Colab, for embedding build). CPU-only embeddings are supported but slow on large
datasets; large-dataset index/embed builds run as a one-time offline step (may run
overnight or use GPU) and are persisted.

**Project Type**: Web-style multi-service application + reusable library core
(`ir_core` library + `services` REST layer + `ui` Streamlit front end).

**Performance Goals**: Interactive query latency on the dev dataset (results in a few
seconds) once indexes are loaded; large-dataset index build is offline/one-time.
Retrieval must stream/persist so it stays within the memory envelope.

**Constraints**: 16GB RAM, GPU optional (Colab allowed for embedding build step).
Required production dataset `beir/quora/test` (≥200K docs); `antique` banned. Datasets
loaded via `ir_datasets` only; runs deterministic (fixed seeds). Dataset switch is a
config change, not a rewrite.

**Scale/Scope**: Dev = `beir/nfcorpus/test` (~3,633 docs). Prod = `beir/quora/test`
(~523K docs, >200K). Four representations × evaluation over all qrels queries; ≥1 extra
feature.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| # | Principle | How this plan complies | Status |
|---|-----------|------------------------|--------|
| I | Python-Only & Reproducible | Python 3.12 throughout; pinned deps; `ir_datasets` cache; fixed seeds; one-command setup | ✅ |
| II | Service-Oriented Architecture | Pure `ir_core` (no web imports) + thin FastAPI services + gateway over REST/JSON; architecture diagram in report | ✅ |
| III | Evaluation-First (NON-NEGOTIABLE) | Custom evaluator over ALL qrels, prints query count, notebook charts, before/after extras | ✅ |
| IV | Develop-Small-Then-Scale | nfcorpus first; dataset ID is config; data streamed, indexes persisted | ✅ |
| V | Query/Document Symmetry | Single shared `preprocess()`; query encoded with same vectorizer/model as docs | ✅ |
| VI | Clean, Best-Practice Code | Documented structure (`ir_core`/`services`/`ui`), type hints, small functions, DRY | ✅ |
| VII | Independently-Testable Features | Each representation + refinement + extra is toggleable and unit-tested in isolation | ✅ |
| VIII | Incremental Human-Led Implementation | Core IR logic hand-written by author; tooling scaffolds services/UI/glue; phase-by-phase | ✅ |

**Gate result**: PASS — no violations. Complexity Tracking left empty.

## Project Structure

### Documentation (this feature)

```text
specs/001-ir-search-engine/
├── plan.md              # This file (/speckit-plan output)
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/           # Phase 1 output (REST + module contracts)
│   ├── README.md
│   ├── gateway.openapi.yaml
│   └── ir_core-interfaces.md
├── checklists/
│   └── requirements.md  # from /speckit-specify
└── tasks.md             # /speckit-tasks output (NOT created here)
```

### Source Code (repository root)

```text
project/
├── data/                          # ir_datasets cache (gitignored)
├── artifacts/                     # persisted indexes/embeddings per dataset (gitignored)
│   └── <dataset_id>/
├── src/
│   ├── ir_core/                   # THE BRAIN — pure logic, NO web imports
│   │   ├── config.py              # dataset IDs, paths, params (dev/prod switch)
│   │   ├── datasets.py            # ir_datasets loading + streaming
│   │   ├── preprocessing.py       # ONE preprocess() for docs AND queries
│   │   ├── representations/
│   │   │   ├── base.py            # common Representation interface
│   │   │   ├── tfidf.py
│   │   │   ├── bm25.py
│   │   │   ├── embeddings.py
│   │   │   └── hybrid.py          # serial (re-rank) + parallel (RRF)
│   │   ├── indexing.py            # build/persist/load indexes
│   │   ├── retrieval.py           # matching + ranking (cosine / BM25)
│   │   ├── query_refinement.py    # synonyms / spelling / history (toggleable)
│   │   └── evaluation.py          # MAP, Recall, P@10, nDCG over ALL qrels
│   ├── services/                  # SOA — thin FastAPI wrappers around ir_core
│   │   ├── preprocessing_service.py
│   │   ├── indexing_service.py
│   │   ├── retrieval_service.py
│   │   ├── refinement_service.py
│   │   ├── evaluation_service.py
│   │   └── gateway.py             # API gateway / orchestrator
│   └── ui/
│       └── app.py                 # Streamlit dashboard
├── notebooks/
│   └── evaluation.ipynb           # metrics + charts, before/after extras
├── tests/
│   ├── unit/                      # ir_core unit tests
│   └── services/                  # per-service smoke/contract tests
├── requirements.txt               # pinned deps
└── README.md
```

**Structure Decision**: Library-core + service-layer split. `src/ir_core` holds all
retrieval logic with no framework dependencies (satisfies Constitution II/VI and keeps
logic reusable/testable). `src/services` are thin FastAPI adapters; `src/ui` is the
Streamlit front end; `notebooks/` hosts the graded evaluation. This grows incrementally
from the existing Phase-0 setup per `PLAN.md` — not all directories are created at once.

## Complexity Tracking

> No Constitution Check violations — section intentionally empty.
