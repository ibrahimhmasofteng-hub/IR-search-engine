# IR Project — Build Plan (Phases)

> Goal: build a Service-Oriented IR search engine that meets the course brief, while learning each step.
> Strategy: build a thin end-to-end slice on a TINY dataset first, get evaluation working early, then add
> representations, then scale to the real dataset, then wrap in services + UI, then extras.

---

## Key facts driving the plan
- **Dataset:** ONE required (2 = bonus). Real dataset = `beir/quora/test` (~523K docs, >200K ✓, has qrels ✓).
  Develop on tiny `beir/nfcorpus/test` (3,633 docs) first — SAME code, just a different ID.
- **Must use ALL qrels queries in evaluation**, print the query count, show it in a NOTEBOOK with charts.
- **Evaluation is the #1 graded thing.** Metrics: MAP, Recall, P@10, nDCG — per representation. Before & after extras.
- **SOA required:** independent services + API gateway + architecture diagram in the report.
- **UI:** simple Streamlit — pick dataset, query, results, BM25 sliders, hybrid mode, basic vs basic+extra.
- **Team = 5 → 1 extra feature** (early submission may need 0). Pick the extra near the end.
- **Hardware:** 16GB RAM, no GPU, C: ~21GB free → one dataset, embed locally (overnight if slow). No Colab needed.
- **Who writes:** YOU hand-write the IR core logic (the "brain"); I scaffold plumbing (services, UI, glue).

---

## Target project structure (we GROW into this — not all at once)
```
project/
├── data/                     # datasets cache (ir_datasets)
├── artifacts/                # saved indexes, embeddings, vectors
├── src/
│   ├── ir_core/              # THE BRAIN — pure logic, no web
│   │   ├── preprocessing.py
│   │   ├── representations/  # tfidf.py, bm25.py, embeddings.py, hybrid.py
│   │   ├── indexing.py
│   │   ├── retrieval.py
│   │   ├── query_refinement.py
│   │   └── evaluation.py
│   ├── services/             # SOA — thin FastAPI wrappers around ir_core
│   │   └── ... + gateway.py
│   └── ui/app.py             # Streamlit dashboard
├── notebooks/evaluation.ipynb
└── README.md
```
Why: `ir_core` (logic) is separate from `services` (web) → clean architecture, loose coupling, reusable. Good SOA marks.

---

## Phases

### Phase 0 — Setup & Data  ✅ DONE
- venv (Python 3.12), installed `ir_datasets`, wrote `explore_dataset.py`, saw the 3 record types.
- **Output:** working data layer on the tiny dataset.

### Phase 1 — Preprocessing  ⬅ NEXT   (Req #1, #4)
- Clean text → tokens: normalize, tokenize, remove stopwords, stem (+ note lemmatization).
- ONE `preprocess()` reused for BOTH documents and queries (keeps them compatible).
- **You write.** Output: `preprocessing.py`.

### Phase 2 — First end-to-end slice: TF-IDF + Index + Retrieval + Evaluation   (Req #2a, #3, #4, #6, #8)
- TF-IDF/VSM representation (scikit-learn). Build the index. Cosine matching + ranking.
- Evaluation notebook: MAP, Recall, P@10, nDCG over ALL queries, print count, charts.
- **Milestone: a complete working search engine with real metrics.**
- **You write core (cosine/ranking); we do the notebook together.**

### Phase 3 — BM25   (Req #2c)
- `rank_bm25`, tunable k1 & b. Evaluate, compare vs TF-IDF.
- **You write.**

### Phase 4 — Embeddings + Vector store   (Req #2b; bonus #11 nearly free)
- `sentence-transformers` (BERT) to embed docs; FAISS to search vectors. Evaluate.
- **I scaffold the embed pipeline; you understand it.**

### Phase 5 — Hybrid retrieval: Serial + Parallel   (Req #2d)
- Parallel = run BM25 + embeddings, fuse scores (RRF). Serial = BM25 shortlist → embedding re-rank.
- **You write the fusion logic.** Evaluate both.

### Phase 6 — Query refinement   (Req #5)
- Synonyms / spell-correction / search-history weighting. Must be independently on/off testable.
- **You write.**

### Phase 7 — Scale to Quora   (the real dataset)
- Switch ID to `beir/quora/test`, confirm >200K, run full pipeline, re-evaluate. Handle embed compute time.

### Phase 8 — SOA services + API gateway   (Req #7)
- Wrap `ir_core` modules as independent FastAPI services + a gateway; REST/JSON between them. Architecture diagram.
- **I scaffold; you understand.**

### Phase 9 — UI dashboard (Streamlit)   (Req #9)
- Pick dataset, enter query, show results, BM25 sliders, choose hybrid mode, basic vs basic+extra toggle.
- **I scaffold.**

### Phase 10 — Evaluation finalized: before/after extras   (Req #8)
- Consolidate all representations × all metrics into the notebook with comparison charts. The key deliverable.

### Phase 11 — Extra feature ×1   (Req #10-19)
- Pick one (candidates: vector store [have it], clustering, RAG+chat UI, topic detection). Independently testable.

### Phase 12 — Report + delivery
- Arabic report (design, dataset description, per-service description, architecture diagram, evaluation charts,
  work split), runnable demo, GitHub repo + README.

---

## Priority tiers (if time gets tight)
- **MUST (core):** Phases 1, 2, 3 + evaluation. A working TF-IDF+BM25 engine with metrics = a passing project.
- **SHOULD:** Phases 4, 5, 6, 8, 9 (embeddings, hybrid, refinement, services, UI) — full requirement coverage.
- **NICE:** Phases 7 (Quora scale), 11 (extra), second dataset (bonus).

## Progress log
- [x] Phase 0 — setup & data
- [ ] Phase 1 — preprocessing
- [ ] Phase 2 — TF-IDF end-to-end + evaluation
- [ ] (rest pending)
