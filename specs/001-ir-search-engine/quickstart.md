# Quickstart & Validation Guide: IR Search Engine

**Feature**: 001-ir-search-engine | **Date**: 2026-06-20

This guide proves the feature works end-to-end. It validates against the spec's user
stories and success criteria. Implementation details live in `tasks.md` and the code, not
here. All commands assume the repo root and an activated `.venv` (Python 3.12).

## Prerequisites

- Python 3.12 in `.venv` (already created in Phase 0).
- Dependencies installed: `pip install -r requirements.txt`.
- Disk space for `data/` (dataset cache) and `artifacts/` (indexes/embeddings).
- Start on the **dev** dataset `beir/nfcorpus/test`; only scale to `beir/quora/test`
  after dev validation passes (Constitution IV).

## Setup

```bash
# from repo root, with .venv active
pip install -r requirements.txt
# config selects the active dataset (dev first)
# src/ir_core/config.py -> DATASET_ID = "beir/nfcorpus/test"
```

## Validation 1 — Core ranked search (User Story 1, FR-001/003/004/006, SC-001)

1. Build the BM25 index for the dev dataset (one-time):
   ```bash
   python -m ir_core.indexing --dataset beir/nfcorpus/test --method bm25
   ```
2. Run a sample query (CLI or via the retrieval service `POST /retrieve`).
3. **Expected**: a ranked list of doc IDs, best match first; top results are on-topic for
   the query. Re-running the same query gives identical ordering (deterministic).

## Validation 2 — All four representations + tuning (User Story 3, FR-002, SC-003)

1. Build each method: `tfidf`, `bm25`, `embeddings`, `hybrid_serial`, `hybrid_parallel`.
2. Search the same query under each method; confirm each returns ranked hits.
3. Change BM25 `k1`/`b` (params) and confirm the BM25 ranking changes.
4. Switch hybrid mode serial↔parallel and confirm the strategy/result changes.
5. **Expected**: all four representations return sensible rankings; parameter and
   mode changes visibly affect results.

## Validation 3 — Evaluation over ALL qrels (User Story 2, FR-007, SC-002/003/004)

1. Run evaluation for every method on the dev dataset:
   ```bash
   python -m ir_core.evaluation --dataset beir/nfcorpus/test --method all
   ```
2. **Expected**:
   - MAP, Recall, Precision@10, nDCG printed per method.
   - The **evaluated query count is printed** and equals the number of qrels queries.
   - Metrics are non-trivial (not ~0).
   - `notebooks/evaluation.ipynb` renders comparison bar charts across methods.

## Validation 4 — Query refinement toggle (User Story 4, FR-005, SC-005)

1. Submit a misspelled query with all refinement off → note results.
2. Submit the same query with `use_spellcheck=true` (and/or synonyms/history) → note
   results.
3. Re-run evaluation with refinement off (`phase=before_extras`) then on
   (`phase=after_extras`).
4. **Expected**: refinement changes the query and results; before/after metrics are both
   reported and comparable.

## Validation 5 — SOA services + gateway end-to-end (User Story 5, FR-008/009, SC-006)

1. Start each service independently and hit its endpoint directly (e.g. retrieval service
   `POST /retrieve`) — confirm it works **without** the other services running.
2. Start all services + the gateway; from the Streamlit UI:
   ```bash
   streamlit run src/ui/app.py
   ```
   pick the dataset, type a query, adjust BM25 sliders, choose hybrid mode, toggle
   basic vs basic+extra, and submit.
3. **Expected**: the gateway routes the request through the services and returns ranked
   results in the UI; each service also works in isolation.

## Validation 6 — Scale to production dataset (FR constraints, SC-007/008)

1. Change only the config: `DATASET_ID = "beir/quora/test"` (no code edits).
2. Build indexes (large; embeddings/FAISS build may run offline/overnight, persisted).
3. Confirm `doc_count >= 200_000` is reported.
4. Run search + full evaluation.
5. **Expected**: the same pipeline runs to completion within 16GB RAM (GPU optional for embedding build); switching
   datasets required configuration only.

## Success mapping

| Validation | User Story | Success Criteria |
|-----------|-----------|------------------|
| 1 | US1 | SC-001 |
| 2 | US3 | SC-003 |
| 3 | US2 | SC-002, SC-003, SC-004 |
| 4 | US4 | SC-005 |
| 5 | US5 | SC-006 |
| 6 | constraints | SC-007, SC-008 |

> Antique dataset MUST NOT be used at any step (banned by the brief; rejected in config).
