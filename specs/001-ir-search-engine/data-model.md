# Phase 1 Data Model: IR Search Engine

**Feature**: 001-ir-search-engine | **Date**: 2026-06-20

Entities are derived from the spec's Key Entities. This is a retrieval system over
read-only corpora, so most "entities" are in-memory/persisted artifacts rather than
mutable database rows. Field types are conceptual (language-agnostic).

---

## Dataset

Represents a retrievable corpus plus its evaluation ground truth.

| Field | Type | Notes |
|-------|------|-------|
| `dataset_id` | string | `ir_datasets` ID, e.g. `beir/nfcorpus/test`, `beir/quora/test` |
| `documents` | iterable[Document] | streamed from `ir_datasets` |
| `queries` | iterable[Query] | the dataset's query set |
| `qrels` | collection[RelevanceJudgment] | ground-truth relevance |
| `doc_count` | int | total documents |
| `query_count` | int | total queries with qrels (printed during eval) |

**Rules**: `dataset_id` MUST be one of the allowed datasets; `antique` is forbidden
(validation rejects it). Switching dataset = changing `dataset_id` in config only
(FR + Constitution IV). Production dataset MUST have `doc_count >= 200_000`.

## Document

| Field | Type | Notes |
|-------|------|-------|
| `doc_id` | string | stable identifier from the dataset |
| `text` | string | raw content (may combine title + body for nfcorpus/quora) |
| `tokens` | list[string] | derived via `preprocess()` (not persisted raw; lives in index) |

**Rules**: `doc_id` unique within a dataset. `tokens` produced by the SAME `preprocess()`
used for queries (Constitution V).

## Query

| Field | Type | Notes |
|-------|------|-------|
| `query_id` | string | dataset query ID (for evaluation) or `null` for ad-hoc UI queries |
| `text` | string | natural-language information need |
| `tokens` | list[string] | via `preprocess()` |
| `refined_text` | string | optional, set when refinement is enabled |

**Rules**: An empty/stopword-only query yields an empty result set (edge case).
`refined_text` is only populated when query refinement is toggled on (FR-005).

## RelevanceJudgment (qrel)

| Field | Type | Notes |
|-------|------|-------|
| `query_id` | string | references Query |
| `doc_id` | string | references Document |
| `relevance` | int | graded relevance (≥1 relevant); 0/absent = not relevant |

**Rules**: Ground truth — read-only. Evaluation uses ALL qrels queries (FR-007). Queries
without any qrel are excluded from metric averages (edge case).

## Representation / Index

A persisted searchable form of a Dataset under one retrieval approach.

| Field | Type | Notes |
|-------|------|-------|
| `dataset_id` | string | which corpus |
| `method` | enum | `tfidf` \| `bm25` \| `embeddings` \| `hybrid_serial` \| `hybrid_parallel` |
| `artifact_path` | path | `artifacts/<dataset_id>/<method>/...` |
| `params` | map | method params (e.g. BM25 `k1`,`b`; embedding `model_name`; RRF `k`) |
| `built_at` | timestamp | when persisted |

**State transitions**: `absent → building → built (persisted) → loaded`. Retrieval
against an `absent` index returns a "build index first" signal (edge case), never wrong
results.

**Rules**: Each `method` is independently buildable/testable (Constitution VII). BM25
`k1`/`b` adjustable (FR-002). Hybrid references the underlying bm25 + embeddings indexes.

## RetrievalResult

| Field | Type | Notes |
|-------|------|-------|
| `query_id` | string \| null | echoes the request |
| `method` | enum | representation used |
| `hits` | list[Hit] | ranked, best-first |

**Hit**: `{ doc_id: string, score: float, rank: int, text_snippet: string }`.

**Rules**: `hits` sorted by descending score; `rank` is 1-based and contiguous. Same
query+method+dataset+params ⇒ identical ordering (deterministic, SC/edge case).

## EvaluationReport

| Field | Type | Notes |
|-------|------|-------|
| `dataset_id` | string | corpus evaluated |
| `method` | enum | representation evaluated |
| `evaluated_query_count` | int | printed; equals number of qrels queries scored |
| `map` | float | Mean Average Precision |
| `recall` | float | Recall (over all relevant) |
| `p_at_10` | float | Precision@10 |
| `ndcg` | float | nDCG |
| `phase` | enum | `before_extras` \| `after_extras` |

**Rules**: Computed over ALL qrels queries (FR-007/Constitution III). `phase` enables
before/after-extras comparison. Reports for all methods are charted together.

## SearchHistory

| Field | Type | Notes |
|-------|------|-------|
| `session_id` | string | local demo session |
| `entries` | list[{text, timestamp}] | prior queries in this session |

**Rules**: Scoped to the local session (Assumptions), used only to weight refinement
(FR-005) when the history component is toggled on. Not a persistent cross-user store.

---

## Relationships

```text
Dataset 1───* Document
Dataset 1───* Query
Dataset 1───* RelevanceJudgment ──references── Query, Document
Dataset 1───* Representation/Index   (one per method)
Query  + Representation ──produces──> RetrievalResult ──*── Hit
Representation + Dataset(qrels) ──produces──> EvaluationReport
SearchHistory ──influences──> Query.refined_text (when refinement on)
```

## Validation summary (from FRs)

- Same `preprocess()` for Document.tokens and Query.tokens (FR-001/FR-004, Const. V).
- BM25 `params.k1`,`params.b` must be adjustable (FR-002, FR-009).
- Hybrid serial = shortlist→re-rank; parallel = RRF fusion (FR-002).
- Evaluation over 100% of qrels queries, count printed (FR-007, SC-004).
- Refinement components independently toggleable (FR-005, Const. VII).
- `antique` rejected; prod dataset ≥200K docs (Constraints).
