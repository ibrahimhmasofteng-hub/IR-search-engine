# Feature Specification: IR Search Engine

**Feature Branch**: `001-ir-search-engine`

**Created**: 2026-06-20

**Status**: Draft

**Input**: User description: "the full system spec: the user story + FR1–FR10 (preprocessing, the 4 representations incl. serial+parallel hybrid, indexing, query processing, refinement, matching/ranking, evaluation, SOA, UI, extra feature) + success criteria + constraints (Quora ≥200K, Antique banned, 16GB no-GPU laptop)."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Search a dataset and get ranked results (Priority: P1)

A user selects a dataset, types a natural-language query, chooses a retrieval
method, and receives a ranked list of the most relevant documents, best match first.

**Why this priority**: This is the core purpose of the product — without it there is
no search engine. It is the minimum viable slice that delivers user value and is the
foundation every other story builds on.

**Independent Test**: Load the development dataset, enter a sample query, choose one
retrieval method, and confirm a ranked list of documents is returned with the most
relevant items near the top. Delivers value as a standalone search tool.

**Acceptance Scenarios**:

1. **Given** a dataset is loaded and a retrieval method is selected, **When** the user
   submits a natural-language query, **Then** the system returns a ranked list of
   documents ordered by relevance to the query.
2. **Given** a query with no relevant documents in the collection, **When** the user
   submits it, **Then** the system returns an empty or clearly-empty result set without
   error.
3. **Given** the same query and method run twice on the same dataset, **When** results
   are compared, **Then** the ranked results are identical (deterministic).

---

### User Story 2 - Compare retrieval methods by measured quality (Priority: P1)

A user (the project team / evaluator) runs every retrieval representation against a
dataset's relevance judgments and obtains standard quality metrics, so methods can be
compared objectively.

**Why this priority**: Evaluation is the primary graded outcome and the only way to
prove a method "works". It is co-critical with basic search.

**Independent Test**: Run evaluation for a representation on the development dataset
over all judged queries; confirm MAP, Recall, Precision@10, and nDCG are produced, the
number of evaluated queries is printed, and results render as charts.

**Acceptance Scenarios**:

1. **Given** a representation and a dataset with relevance judgments, **When**
   evaluation runs, **Then** MAP, Recall, Precision@10, and nDCG are computed over ALL
   judged queries and the evaluated query count is printed.
2. **Given** evaluation has run for two or more representations, **When** the user views
   the results, **Then** the metrics are presented side-by-side in charts for
   comparison.
3. **Given** an extra feature can be toggled, **When** evaluation is run with it off and
   then on, **Then** before-and-after metrics are both reported.

---

### User Story 3 - Tune and choose retrieval behavior (Priority: P2)

A user adjusts retrieval behavior — BM25 parameters, the hybrid mode (serial or
parallel), and basic vs. basic+extra execution — and immediately sees the effect on
results.

**Why this priority**: Differentiates the engine from a single fixed method and
supports the comparison/analysis goals, but depends on P1 search existing first.

**Independent Test**: From the interface, change a BM25 parameter and the hybrid mode,
re-run the same query, and confirm the ranked results change accordingly.

**Acceptance Scenarios**:

1. **Given** BM25 retrieval is selected, **When** the user adjusts the k1 and b
   parameters, **Then** the ranking reflects the new parameters on the next query.
2. **Given** hybrid retrieval is available, **When** the user selects serial vs.
   parallel fusion, **Then** the corresponding hybrid strategy is used and results
   reflect the choice.
3. **Given** a basic-vs-extra toggle, **When** the user switches it, **Then** the query
   runs with or without the extra feature as selected.

---

### User Story 4 - Improve weak queries via refinement (Priority: P2)

A user with a poorly-phrased or misspelled query benefits from query refinement
(synonym expansion, spelling correction, history-based weighting) to get better
results, and can turn refinement off to compare.

**Why this priority**: Materially improves result quality and is an explicit
requirement, but is an enhancement on top of core search.

**Independent Test**: Submit a misspelled query with refinement off (poor results),
then on (corrected/expanded, better results), confirming the toggle changes behavior.

**Acceptance Scenarios**:

1. **Given** refinement is enabled, **When** the user submits a misspelled query,
   **Then** the query is corrected and/or expanded before retrieval.
2. **Given** the same query, **When** refinement is toggled off, **Then** the raw query
   is used unchanged, allowing a direct comparison.

---

### User Story 5 - Run capabilities as independent services (Priority: P3)

An operator runs the system's capabilities as independent services behind a single
gateway, so components can be developed, deployed, and tested in isolation.

**Why this priority**: Required architecture for grading and maintainability, but it is
a structural wrapper around capabilities delivered in P1–P2.

**Independent Test**: Start a single service in isolation and exercise it directly;
confirm it responds correctly without the other services running, and that the gateway
routes a query end-to-end when all are up.

**Acceptance Scenarios**:

1. **Given** the services are running, **When** a query is sent to the gateway, **Then**
   the gateway coordinates the relevant services and returns ranked results.
2. **Given** one service is started alone, **When** it is called directly, **Then** it
   fulfills its single responsibility without requiring the others.

---

### Edge Cases

- What happens when the query is empty or only stopwords/punctuation? System returns an
  empty result set (or a clear "no query" signal) rather than erroring.
- How does the system handle a query whose terms never appear in the collection? Returns
  an empty ranked list without error.
- How does the system behave when a dataset has no relevance judgment for a submitted
  query? That query is excluded from metric averages, and evaluation still reports the
  count of judged queries actually scored.
- What happens when the large dataset cannot fit in memory at once? Data is streamed and
  indexes/representations are persisted to disk so processing succeeds within the
  hardware limit.
- How does refinement behave when no synonym or correction applies? The query passes
  through unchanged.
- What happens when a requested representation has not been built/indexed yet for the
  chosen dataset? The system reports that the index must be built first rather than
  returning wrong results.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Preprocessing)**: System MUST transform raw text into searchable tokens by
  normalizing, tokenizing, removing stopwords, and stemming, with a lemmatization
  option. The SAME preprocessing pipeline MUST be applied to both documents and queries.
- **FR-002 (Representations)**: System MUST represent documents and queries using four
  retrieval approaches: (a) TF-IDF / Vector Space Model, (b) Embeddings
  (sentence-transformer / BERT-family), (c) BM25 with adjustable k1 and b parameters,
  and (d) Hybrid retrieval in two forms — **Serial** (a fast method produces a
  shortlist that a stronger method re-ranks) and **Parallel** (multiple methods run and
  their scores are fused, e.g. Reciprocal Rank Fusion). The parallel hybrid MAY combine
  more than one embedding model.
- **FR-003 (Indexing)**: System MUST build and persist an efficient per-dataset index
  (e.g. an inverted index) enabling fast retrieval, selecting indexing terms efficiently.
- **FR-004 (Query processing)**: System MUST process and represent the query using the
  same techniques applied to documents, so query and document representations are
  directly comparable.
- **FR-005 (Query refinement)**: System MUST support query refinement to improve result
  quality — synonym expansion, spelling correction, and weighting informed by the user's
  prior search history — and refinement MUST be independently toggleable on/off.
- **FR-006 (Matching & ranking)**: System MUST match the query representation against
  documents and rank them by similarity using the method appropriate to each
  representation (cosine similarity for VSM/embeddings, BM25 scoring for BM25).
- **FR-007 (Evaluation)**: System MUST compute MAP, Recall, Precision@10, and nDCG for
  each representation on each dataset, over ALL queries in the relevance-judgments file
  (never a subset), MUST print the number of evaluated queries, MUST present results as
  charts, and MUST report metrics both before and after extra features. It MUST include
  a comparative analysis across representations.
- **FR-008 (Service-Oriented Architecture)**: System MUST expose its capabilities as
  independent, loosely-coupled, single-responsibility services coordinated by an API
  gateway, communicating over REST/JSON, and MUST be documented with an architecture
  diagram. Core retrieval logic MUST be usable independently of the service layer.
- **FR-009 (User interface)**: System MUST provide a simple dashboard allowing the user
  to choose the dataset, enter a query, view ranked results, adjust BM25 parameters,
  choose the hybrid mode (serial/parallel), and toggle basic vs. basic+extra execution.
- **FR-010 (Extra feature)**: System MUST include at least one extra feature beyond the
  core requirements, and each extra feature MUST be independently testable (able to be
  exercised and toggled in isolation).

### Key Entities *(include if feature involves data)*

- **Dataset**: A collection of documents to be searched, plus its queries and relevance
  judgments (qrels). Has an identifier; the required production dataset is the large
  one, with a tiny development dataset used first.
- **Document**: A unit of retrievable text with an identifier and content; the thing
  ranked and returned to the user.
- **Query**: A natural-language information need submitted by the user; preprocessed and
  represented identically to documents; may be refined before retrieval.
- **Relevance Judgment (qrel)**: A recorded judgment linking a query to documents known
  to be relevant; the ground truth used for evaluation.
- **Representation / Index**: The persisted searchable form of a dataset under a given
  retrieval approach (VSM, BM25, embeddings, hybrid).
- **Retrieval Result**: A ranked list of documents with relevance scores produced for a
  query under a chosen method.
- **Evaluation Report**: The set of metric values (MAP, Recall, Precision@10, nDCG) for
  a representation on a dataset, with the evaluated query count, used for comparison.
- **Search History**: The record of a user's prior queries used to weight/refine
  subsequent queries.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: For sample queries, the top-ranked results are sensibly relevant — a
  reviewer judges the leading results as on-topic for the query.
- **SC-002**: Every one of the four representations produces evaluation metrics that are
  reasonable for the dataset (clearly non-trivial, not near-zero or nonsensical).
- **SC-003**: All four representations are evaluated and compared against one another on
  the same dataset using the same metric set.
- **SC-004**: Evaluation is computed over 100% of the queries present in the dataset's
  relevance-judgments file, and the count of evaluated queries is displayed.
- **SC-005**: At least one extra feature can be toggled off and on, and the
  before-and-after metric comparison is reported.
- **SC-006**: Each service can be started and exercised independently, and the user
  interface completes a full query-to-results flow end-to-end.
- **SC-007**: The full pipeline runs to completion on the required large dataset within
  the target hardware envelope (16GB RAM, GPU optional). CPU-only nightly builds are
  acceptable; GPU (e.g. Colab) may be used for the embedding build step.
- **SC-008**: Switching from the development dataset to the production dataset is a
  configuration change only, requiring no rewrite of retrieval logic.

## Assumptions

- The required production dataset is `beir/quora/test` (≥200K documents, includes
  relevance judgments); development is done first on the tiny `beir/nfcorpus/test`. The
  `antique` dataset is explicitly out of scope (banned by the brief).
- Datasets are obtained programmatically and cached locally; the project is Python-only
  and runs are deterministic/re-runnable.
- A second dataset, and any extra features beyond the first, are bonus and out of the
  initial scope (the team size of 5 requires at least one extra feature).
- The user is a single local user / small team (course project); no multi-tenant
  authentication, accounts, or concurrency-at-scale requirements are implied.
- "Search history" for refinement is scoped to the local session/user of the demo, not a
  persistent cross-user profile store.
- Long index/embedding builds on the large dataset MAY run as a one-time offline step
  (e.g. overnight) and are persisted to disk for fast subsequent retrieval.
- The user interface is a simple single-page dashboard sufficient for demonstration, not
  a production web application.
