---
description: "Task list for IR Search Engine implementation"
---

# Tasks: IR Search Engine

**Input**: Design documents from `specs/001-ir-search-engine/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/

**Tests**: INCLUDED — `plan.md` explicitly specifies a `pytest` suite (preprocessing
symmetry, ranking, fusion, metrics) plus per-service smoke tests, and Constitution VII
requires independently-testable features. Test tasks are targeted, not exhaustive.

**Organization**: Tasks are grouped by user story (from spec.md) for independent
implementation and testing. Priorities: US1 (P1), US2 (P1), US3 (P2), US4 (P2), US5 (P3).

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: US1–US5 maps to spec.md user stories; Setup/Foundational/Polish have none
- All paths follow `plan.md` structure (`src/ir_core`, `src/services`, `src/ui`, `tests/`)

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project skeleton, dependencies, configuration (Constitution I — reproducible)

- [x] T001 Create project structure (`src/ir_core/representations/`, `src/services/`, `src/ui/`, `notebooks/`, `tests/unit/`, `tests/services/`, `data/`, `artifacts/`) per plan.md
- [x] T002 Create `requirements.txt` with pinned deps (ir_datasets, scikit-learn, rank_bm25, sentence-transformers, faiss-cpu, fastapi, uvicorn, httpx, streamlit, numpy, scipy, nltk, pyspellchecker, matplotlib, pytest) and `pip install -r requirements.txt`
- [x] T003 [P] Add `.gitignore` (`.venv/`, `data/`, `artifacts/`, `__pycache__/`, `.ipynb_checkpoints/`)
- [x] T004 [P] Create `src/ir_core/config.py` (DATASET_ID dev/prod, ALLOWED_DATASETS, artifact paths, default params k1/b/rrf_k/top_k, fixed RANDOM_SEED)
- [x] T005 [P] Create `src/ir_core/nltk_setup.py` to bootstrap NLTK resources (stopwords, punkt, wordnet)

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core infrastructure all stories depend on — data loading, preprocessing,
representation interface, index persistence

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [x] T006 Implement `src/ir_core/datasets.py`: load/stream documents, queries, and `load_qrels()`; enforce ALLOWED_DATASETS and **reject `antique`** with a clear error (data-model: Dataset rules)
- [x] T007 Implement `src/ir_core/preprocessing.py`: single `preprocess()` (normalize → tokenize → stopword removal → stem, lemmatize option) applied to BOTH docs and queries (FR-001/FR-004, Constitution V)
- [x] T008 [P] Define `src/ir_core/representations/base.py`: `Representation` protocol (`build`/`load`/`search`) + `Hit` dataclass (contracts/ir_core-interfaces.md)
- [x] T009 Implement `src/ir_core/indexing.py`: `build_index`/`index_status`/`load_index` dispatch + `artifacts/<dataset_id>/<method>/` persistence layout (FR-003)
- [x] T010 [P] Unit test preprocessing query/document symmetry in `tests/unit/test_preprocessing.py` (empty/stopword-only → `[]`)

**Checkpoint**: Data + preprocessing + index scaffold ready — user stories can begin

---

## Phase 3: User Story 1 - Core ranked search (Priority: P1) 🎯 MVP

**Goal**: A user picks a method, submits a natural-language query, and gets a ranked list
of documents (best match first) on the dev dataset.

**Independent Test**: Build a TF-IDF (or BM25) index for `beir/nfcorpus/test`, run a
sample query, confirm an on-topic ranked list; re-running yields identical ordering.

### Tests for User Story 1

- [x] T011 [P] [US1] Unit test ranking determinism + descending-score ordering in `tests/unit/test_retrieval.py`

### Implementation for User Story 1

- [x] T012 [P] [US1] TF-IDF/VSM representation in `src/ir_core/representations/tfidf.py` (TfidfVectorizer reusing `preprocess`, persist sparse matrix, cosine-similarity search) (FR-002a, FR-006)
- [x] T013 [P] [US1] BM25 representation in `src/ir_core/representations/bm25.py` (rank_bm25, adjustable k1/b, persist state) (FR-002c, FR-006)
- [x] T014 [US1] Retrieval orchestration in `src/ir_core/retrieval.py`: preprocess query → `representation.search` → ranked `Hit`s; raise `IndexNotBuilt` when absent (depends on T012, T013)
- [x] T015 [US1] Empty/stopword-only query → empty result handling in `src/ir_core/retrieval.py` (edge case)
- [x] T016 [US1] CLI demo: `python -m ir_core.cli build/search` build + query runner printing ranked hits

**Checkpoint**: A complete working search engine on the dev dataset (MVP) — US1 testable alone

---

## Phase 4: User Story 2 - Evaluation & comparison (Priority: P1)

**Goal**: Run each representation over ALL qrels queries and obtain MAP, Recall, P@10,
nDCG, with the evaluated query count printed and charts comparing methods.

**Independent Test**: `python -m ir_core.evaluation --dataset beir/nfcorpus/test
--method all` prints non-trivial metrics per method and the evaluated query count; the
notebook renders comparison charts.

### Tests for User Story 2

- [x] T017 [P] [US2] Unit tests for metric correctness (MAP, Recall, P@10, nDCG) on hand-computed toy data in `tests/unit/test_evaluation.py`

### Implementation for User Story 2

- [x] T018 [US2] Implement metrics in `src/ir_core/evaluation.py`: `precision_at_k`, `recall`, `average_precision`, `ndcg` (FR-007)
- [x] T019 [US2] Implement `evaluate(dataset_id, method, depth)` over **ALL** qrels queries, print `evaluated_query_count`, return `EvaluationReport` (FR-007, Constitution III; depends on T014, T018)
- [x] T020 [US2] CLI `python -m ir_core.cli eval --method all` printing per-method metrics + query count
- [x] T021 [US2] Create evaluation visualization/reporting: FastAPI + Streamlit dashboard runs current methods, bar charts comparing MAP/Recall/P@10/nDCG, print query count (dashboard/API used instead of notebook for now)

**Checkpoint**: Every representation is measurable and comparable — US2 testable alone

---

## Phase 5: User Story 3 - Tune & choose retrieval behavior (Priority: P2)

**Goal**: Add embeddings + hybrid (serial/parallel) methods and expose tunable params
(BM25 k1/b, RRF k, shortlist size, hybrid mode) so the user can choose retrieval behavior.

**Independent Test**: Change BM25 k1/b and re-run a query (ranking changes); switch hybrid
serial↔parallel (strategy/results change).

### Tests for User Story 3

- [x] T022 [P] [US3] Unit test RRF fusion + serial re-rank ordering in `tests/unit/test_hybrid.py`

### Implementation for User Story 3

- [x] T023 [P] [US3] Embeddings representation in `src/ir_core/representations/embeddings.py` (sentence-transformers MiniLM on CPU, persist vectors, FAISS index, query encoded with SAME model) (FR-002b, Constitution V)
- [x] T024 [US3] Hybrid **serial** (BM25 shortlist → embedding re-rank) in `src/ir_core/representations/hybrid.py` (FR-002d; depends on T013, T023)
- [x] T025 [US3] Hybrid **parallel** RRF fusion in `src/ir_core/representations/hybrid.py` (FR-002d; depends on T013, T023)
- [x] T026 [US3] Surface tunable params (k1, b, rrf_k, shortlist_size, top_k, hybrid mode) through `src/ir_core/retrieval.py` + `config.py` (FR-002, FR-009)

**Checkpoint**: All four representations work; behavior is tunable — US3 testable alone

---

## Phase 6: User Story 4 - Query refinement (Priority: P2)

**Goal**: Improve weak/misspelled queries via toggleable refinement (synonyms, spelling,
history weighting), with before/after-extras evaluation.

**Independent Test**: Submit a misspelled query with refinement off (poor) then on
(corrected/expanded); confirm the toggle changes behavior and metrics.

### Tests for User Story 4

- [x] T027 [P] [US4] Unit test refinement toggles (all-off = unchanged; each component independently) in `tests/unit/test_refinement.py`

### Implementation for User Story 4

- [x] T028 [P] [US4] Implement `src/ir_core/query_refinement.py`: WordNet synonym expansion, spell correction (pyspellchecker), session history weighting — each independently toggleable, all-off passthrough (FR-005, Constitution VII)
- [x] T029 [US4] Integrate optional refinement into `src/ir_core/retrieval.py` (applied before representation search; depends on T028, T014)
- [x] T030 [US4] Add `phase` (before_extras/after_extras) to `evaluate()` and report both in `notebooks/evaluation.ipynb` (FR-007)

**Checkpoint**: Refinement on/off comparison works end-to-end — US4 testable alone

---

## Phase 7: User Story 5 - SOA services, gateway & UI (Priority: P3)

**Goal**: Expose capabilities as independent REST/JSON services behind a gateway, driven
by a Streamlit dashboard; each service runnable in isolation.

**Independent Test**: Start one service alone and call its endpoint directly; then start
all + gateway and complete a query-to-results flow in the UI.

### Tests for User Story 5

- [x] T031 [P] [US5] Per-service smoke/contract tests (request/response shapes from contracts/gateway.openapi.yaml) in `tests/services/`

### Implementation for User Story 5

- [x] T032 [P] [US5] Preprocessing service in `src/services/preprocessing_service.py` (`POST /preprocess`)
- [x] T033 [P] [US5] Indexing service in `src/services/indexing_service.py` (`POST /index/build`, `GET /index/status`)
- [x] T034 [P] [US5] Retrieval service in `src/services/retrieval_service.py` (`POST /retrieve`)
- [x] T035 [P] [US5] Refinement service in `src/services/refinement_service.py` (`POST /refine`)
- [x] T036 [P] [US5] Evaluation service in `src/services/evaluation_service.py` (`POST /evaluate`)
- [x] T037 [US5] API gateway in `src/services/gateway.py` (`/search`, `/evaluate`, `/datasets`, `/index/build`, `/health`) per contracts/gateway.openapi.yaml (FR-008; depends on T032–T036)
- [x] T038 [US5] Streamlit dashboard in `src/ui/app.py`: dataset picker, query box, ranked results, BM25 sliders, hybrid-mode selector, basic vs basic+extra toggle (FR-009; depends on T037)
- [ ] T039 [P] [US5] Architecture diagram in `docs/architecture.md` (or image) for the report (FR-008)

**Checkpoint**: Full SOA + UI end-to-end; each service runs independently — US5 testable alone

---

## Phase 8: Extra Feature (FR-010)

**Purpose**: At least one extra feature (team of 5), independently testable & toggleable

- [x] T040 Document clustering extra in `src/ir_core/representations/clustering.py` (k-means on embedding vectors, search nearest clusters → fewer comparisons; reuses embeddings `vectors.npy`); appears as a selectable method (FR-010, Constitution VII)
- [x] T041 [P] Test clustering in isolation in `tests/unit/test_clustering.py` (nearest-cluster search + build/load round-trip)
- [ ] T042 Evaluate before/after the extra feature and add the comparison to `notebooks/evaluation.ipynb` (FR-007)

---

## Phase 9: Polish & Cross-Cutting Concerns

**Purpose**: Scale to production dataset, docs, final validation

- [ ] T043 Scale to `beir/quora/test`: switch DATASET_ID in `config.py` only, confirm `doc_count >= 200_000`, build indexes (offline/overnight, persisted), re-run evaluation (SC-007/SC-008, quickstart V6)
- [ ] T044 [P] Write `README.md` (setup, run services + UI, results summary)
- [ ] T045 Run all `quickstart.md` validations 1–6 and record outcomes
- [ ] T046 [P] Consolidate `notebooks/evaluation.ipynb`: before/after-extras charts across all representations (FR-007/SC-005)
- [x] T047 Code cleanup: type hints, DRY, verify `src/ir_core/*` has NO web-framework imports (Constitution II/VI) — done in the refactor passes; no web imports confirmed in `ir_core`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: no dependencies — start immediately
- **Foundational (Phase 2)**: depends on Setup — BLOCKS all user stories
- **User Stories (Phase 3–7)**: all depend on Foundational
  - US1 and US2 are both P1; US2 evaluation needs ≥1 representation from US1 (T014) to score
  - US3, US4 depend on US1 retrieval (T014); US4 before/after needs US2 evaluate (T019)
  - US5 wraps existing `ir_core` capabilities (US1–US4) but services can be stubbed/added incrementally
- **Extra Feature (Phase 8)**: depends on a working search + evaluation (US1, US2)
- **Polish (Phase 9)**: depends on all desired stories complete

### User Story Dependencies

- **US1 (P1)**: after Foundational — no dependency on other stories (MVP)
- **US2 (P1)**: after US1 (needs a representation to evaluate); evaluation logic itself is independent
- **US3 (P2)**: after US1 (extends representations + retrieval)
- **US4 (P2)**: after US1 (retrieval integration); before/after metrics use US2
- **US5 (P3)**: after US1–US4 capabilities exist (wraps them); independently testable per service

### Within Each User Story

- Tests (where included) written to fail first, then implementation
- Representations/models before retrieval/services before endpoints/UI
- Story complete and validated before moving to next priority

### Parallel Opportunities

- Setup: T003, T004, T005 in parallel
- Foundational: T008, T010 in parallel with T006/T007 progress
- US1: T012 and T013 (different files) in parallel; T011 alongside
- US3: T023 parallel with hybrid stubs; T022 test alongside
- US5: T032–T036 (five separate service files) all in parallel, then T037 gateway
- Polish: T044, T046 in parallel

---

## Parallel Example: User Story 1

```bash
# Different files, no shared dependencies — run together:
Task: "TF-IDF/VSM representation in src/ir_core/representations/tfidf.py"
Task: "BM25 representation in src/ir_core/representations/bm25.py"
Task: "Unit test ranking determinism in tests/unit/test_retrieval.py"
# Then (sequential): retrieval.py orchestration depends on both representations
```

## Parallel Example: User Story 5 (services)

```bash
# Five independent FastAPI service files — fully parallel:
Task: "preprocessing_service.py (POST /preprocess)"
Task: "indexing_service.py (POST /index/build, GET /index/status)"
Task: "retrieval_service.py (POST /retrieve)"
Task: "refinement_service.py (POST /refine)"
Task: "evaluation_service.py (POST /evaluate)"
# Then: gateway.py (depends on all five), then ui/app.py (depends on gateway)
```

---

## Implementation Strategy

### MVP First (User Story 1)

1. Phase 1 Setup → 2. Phase 2 Foundational → 3. Phase 3 US1 (TF-IDF + BM25 search)
4. **STOP & VALIDATE**: a working ranked-search engine on `beir/nfcorpus/test`
5. Demo the MVP.

### Incremental Delivery (aligned with PLAN.md tiers)

1. Setup + Foundational → foundation ready
2. **US1** core search → MVP (Phase 1–3 of PLAN.md MUST tier)
3. **US2** evaluation → the #1 graded deliverable (metrics + charts)
4. **US3** embeddings + hybrid → full representation coverage
5. **US4** query refinement → before/after extras
6. **US5** SOA services + gateway + UI → architecture requirement
7. Extra feature → Scale to Quora → Polish

### Parallel Team Strategy (team of 5)

After Foundational: split US1/US2 (core+eval), US3 (embeddings/hybrid), US4 (refinement),
US5 (services/UI). Author hand-writes core IR logic (preprocessing, ranking, fusion,
metrics) per Constitution VIII; tooling scaffolds services/UI/glue.

---

## Notes

- [P] = different files, no incomplete-task dependencies
- Evaluation (US2) MUST use ALL qrels queries with the count printed (Constitution III) —
  never subsample
- Dataset switch (nfcorpus → quora) is config-only (Constitution IV); `antique` is banned
- `src/ir_core/*` must contain NO web-framework imports (Constitution II) — verified in T047
- Commit after each task or logical group; stop at any checkpoint to validate a story
