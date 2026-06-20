# Spec Kit inputs (ready to paste)

Paste block A after `/speckit-constitution`, and block B after `/speckit-specify`.

---

## BLOCK A — for `/speckit-constitution`

Establish the governing principles for this Information Retrieval project. The non-negotiable principles are:

1. **Python-only & reproducible.** All code is Python. Runs are deterministic and re-runnable. Datasets are loaded via `ir_datasets` and cached locally. Dependencies are pinned.

2. **Service-Oriented Architecture (SOA).** The system is split into independent services — Preprocessing, Indexing, Retrieval, Ranking & Evaluation, Query Refinement, and an API Gateway / UI. Services have a single responsibility, are loosely coupled, can be run and tested independently, and communicate over REST/JSON. Core IR logic is kept separate from the web/service layer (clean architecture, reusability, maintainability).

3. **Evaluation-first.** No representation or feature is considered done until it is measured. Every representation is evaluated with MAP, Recall, Precision@10, and nDCG over ALL queries in the qrels file (never a subset). The number of evaluated queries is printed and visible. Results are presented in a notebook with charts, and computed both before and after extra features.

4. **Develop small, then scale.** Build and verify everything on a tiny dataset (`beir/nfcorpus/test`) first, then scale to the real dataset (`beir/quora/test`, ≥200K docs) by changing configuration, not by rewriting. Code streams data and persists indexes/representations to disk so scaling is safe on a 16GB, no-GPU laptop.

5. **Query/document symmetry.** Queries are preprocessed and represented with the exact same pipeline as documents, so they are always comparable.

6. **Clean, best-practice code.** Self-documenting names, minimal comments (only when truly necessary), DRY, type hints, small testable functions.

7. **Independently testable features.** Each extra feature can be toggled on/off and tested in isolation (e.g. search with and without it).

8. **Incremental, human-led implementation.** Work is delivered in small reviewable increments. The human author writes the core IR logic to learn it; tooling scaffolds plumbing (services, UI, glue).

---

## BLOCK B — for `/speckit-specify`

Build an Information Retrieval search engine that retrieves relevant documents from a text dataset in response to natural-language queries, per the Damascus University IR 2026 brief.

**Primary user story:** A user selects a dataset, types a natural-language query, chooses a retrieval method, and receives a ranked list of the most relevant documents.

**Functional requirements:**
- FR1 — Preprocessing: normalize, tokenize, remove stopwords, and stem text (with a lemmatization option). The same pipeline is applied to both documents and queries.
- FR2 — Representations: represent documents and queries using (a) TF-IDF / Vector Space Model, (b) Embeddings (BERT / sentence-transformers), (c) BM25, and (d) Hybrid retrieval in two forms — Serial (a fast method shortlists, a stronger method re-ranks) and Parallel (multiple methods run, then their scores are fused, e.g. Reciprocal Rank Fusion). BM25 parameters (k1, b) must be adjustable. The parallel hybrid may combine more than one embedding model.
- FR3 — Indexing: build an efficient index per dataset (e.g. an inverted index) for fast retrieval, choosing indexing terms efficiently.
- FR4 — Query processing: process and represent the query with the same techniques used for documents.
- FR5 — Query refinement: improve queries to increase result quality — synonym expansion, spelling correction, and weighting by the user's prior search history. Must be toggleable on/off.
- FR6 — Matching & ranking: match the query representation against documents and rank by similarity, using the method appropriate to each representation (cosine similarity for VSM/embeddings, BM25 scoring).
- FR7 — Evaluation: compute MAP, Recall, Precision@10, and nDCG for each representation on each dataset, over ALL qrels queries, printing the query count, with charts, both before and after extra features. Include analysis comparing representations.
- FR8 — Service-Oriented Architecture: expose the capabilities as independent services with an API gateway, communicating over REST/JSON, documented with an architecture diagram.
- FR9 — User interface: a simple dashboard to choose the dataset, enter a query, view ranked results, adjust BM25 parameters, choose the hybrid mode (serial/parallel), and toggle basic vs basic+extra execution.
- FR10 — Extra feature(s): at least one extra feature (team of 5), each independently testable.

**Success criteria:**
- Returns sensible, relevant ranked results for sample queries.
- Evaluation metrics are reasonable for the dataset (not near-zero or nonsensical).
- Every representation is measured and compared against the others.
- Each service can run independently; the UI works end-to-end.

**Constraints / scope:**
- One dataset is required: `beir/quora/test` (≥200K docs, has qrels). The `antique` dataset is banned. Development is done first on the tiny `beir/nfcorpus/test`.
- Must run on a 16GB-RAM, no-GPU laptop. Python only.
- A second dataset, and extra features beyond the first, are bonus / out of initial scope.
