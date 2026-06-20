<!--
SYNC IMPACT REPORT
==================
Version change: (template / unversioned) → 1.0.0
Bump rationale: First concrete ratification of the constitution from the template
  placeholders. Establishes the initial governing principle set (8 principles),
  so this is the initial baseline release rather than an amendment.

Modified principles: N/A (initial population — all placeholders replaced)
Added principles:
  I.   Python-Only & Reproducible
  II.  Service-Oriented Architecture (SOA)
  III. Evaluation-First (NON-NEGOTIABLE)
  IV.  Develop-Small-Then-Scale
  V.   Query/Document Symmetry
  VI.  Clean, Best-Practice Code
  VII. Independently-Testable Features
  VIII.Incremental Human-Led Implementation
Added sections: Additional Constraints; Development Workflow; Governance
Removed sections: None (all template placeholder sections were populated)

Templates requiring updates:
  ✅ .specify/templates/plan-template.md   — "Constitution Check" gate aligns with
       these principles; no token changes required (gate is dynamically derived).
  ✅ .specify/templates/spec-template.md   — no constitution references; no change needed.
  ✅ .specify/templates/tasks-template.md  — no constitution references; no change needed.
  ✅ .specify/templates/checklist-template.md — no constitution references; no change needed.

Follow-up TODOs: None. Ratification date set to project setup date (2026-06-20).
-->

# SOA IR Search Engine Constitution

## Core Principles

### I. Python-Only & Reproducible

All source code MUST be written in Python (3.12). Dependencies MUST be pinned and
installable into a fresh virtual environment from a declared manifest (e.g.
`requirements.txt`); a clean checkout MUST run end-to-end with documented commands and
no manual, undocumented steps. Datasets MUST be obtained programmatically (via
`ir_datasets`) rather than hand-placed, and any random behavior MUST use a fixed seed.

**Rationale**: The project is graded on a runnable demo and a reproducible repo. A
single language and a one-command setup keep results verifiable by graders and
teammates on commodity hardware (16GB RAM, no GPU).

### II. Service-Oriented Architecture (SOA)

The system MUST be decomposed into independent services that communicate over
REST/JSON through an API gateway. Core IR logic MUST live in a pure `ir_core` package
with NO web-framework imports; services (FastAPI) MUST be thin wrappers that call
`ir_core`. Services MUST be loosely coupled — replacing or restarting one MUST NOT
require changing another's internals — and an architecture diagram MUST accompany the
report.

**Rationale**: SOA with a clean logic/web split is an explicit course requirement and
yields reusable, testable, independently deployable components.

### III. Evaluation-First (NON-NEGOTIABLE)

Every retrieval representation MUST be evaluated on MAP, Recall, P@10, and nDCG using
ALL qrels queries for the dataset; the evaluated query count MUST be printed. Results
MUST be presented in a notebook with comparison charts, and extras MUST report
before/after numbers. No representation or extra feature is considered "done" until its
metrics are produced and recorded.

**Rationale**: Evaluation is the single most graded deliverable. Measuring on the full
qrels set with the count shown prevents silent sampling and makes comparisons honest.

### IV. Develop-Small-Then-Scale

New capabilities MUST first be built and validated on the tiny dataset
(`beir/nfcorpus/test`, 3,633 docs) and only then scaled to the real dataset
(`beir/quora/test`, ~523K docs). Switching datasets MUST be a configuration change
(a dataset ID), not a code rewrite — the SAME pipeline MUST run on both.

**Rationale**: Fast feedback on a tiny corpus catches bugs cheaply before paying the
embedding/compute cost at scale, and dataset-as-config proves the pipeline is general.

### V. Query/Document Symmetry

Queries and documents MUST pass through the SAME preprocessing path (one shared
`preprocess()` function). Any representation MUST embed/encode queries with the same
transformation used for documents, so query and document spaces stay compatible.

**Rationale**: Asymmetric preprocessing silently degrades ranking quality; a single
shared path guarantees comparable term/vector spaces and reproducible matching.

### VI. Clean, Best-Practice Code

Code MUST favor clarity: descriptive names, small focused functions, separation of
concerns, and no dead or duplicated logic. Modules MUST match the surrounding style and
the documented project structure (`ir_core`, `services`, `ui`). Configuration MUST be
explicit rather than hidden in scattered constants.

**Rationale**: Clean structure is graded directly and is the prerequisite for the SOA,
testability, and reproducibility principles to hold in practice.

### VII. Independently-Testable Features

Each feature (a representation, query refinement, an extra) MUST be exercisable in
isolation and MUST be switchable on/off without code edits (config/flag/parameter).
Turning a feature off MUST NOT break the rest of the pipeline, and its effect MUST be
measurable via the evaluation harness (Principle III).

**Rationale**: Independent toggling enables honest before/after evaluation and lets the
team add the bonus extra near the end without destabilizing the core engine.

### VIII. Incremental Human-Led Implementation

The IR core logic (the "brain": preprocessing, matching, ranking, fusion, refinement)
MUST be authored and understood by the human author. Tooling and assistants MAY scaffold
plumbing (services, UI, glue, notebooks) but MUST NOT silently author core algorithmic
logic. Work MUST proceed phase-by-phase per the build plan, keeping a working slice at
each step.

**Rationale**: This is a learning project; the human owning the core ensures
defensible understanding in the report and viva, while scaffolding keeps momentum.

## Additional Constraints

- **Datasets**: One BEIR dataset is required (`beir/quora/test`, >200K docs, with qrels);
  a second is bonus. Development uses `beir/nfcorpus/test`.
- **Hardware envelope**: Must run on 16GB RAM, no GPU, ~21GB free disk. Embeddings are
  computed locally; long jobs MAY run overnight. No external compute (e.g. Colab) is
  required to reproduce results.
- **UI**: A simple Streamlit dashboard (dataset picker, query box, results, BM25
  sliders, hybrid-mode selector, basic vs basic+extra toggle).
- **Required representations**: TF-IDF/VSM, BM25, embeddings (BERT/FAISS), and hybrid
  (serial re-rank + parallel RRF fusion). Query refinement is a required feature.
- **Deliverables**: Arabic report (design, dataset description, per-service description,
  architecture diagram, evaluation charts, work split), runnable demo, GitHub repo +
  README.

## Development Workflow

- Work proceeds through the numbered phases in `PLAN.md`; each phase MUST leave a
  working, evaluable slice (Priority tiers: MUST = Phases 1–3 + evaluation).
- A new representation or extra is not merged until its evaluation metrics
  (Principle III) are produced on the active dataset.
- Build small first (Principle IV): a capability is validated on `nfcorpus` before being
  run on `quora`.
- Core logic changes are human-authored (Principle VIII); scaffolding may be tool-assisted
  but must be reviewed and understood before use.

## Governance

This constitution supersedes ad-hoc practices for this project. All non-trivial changes
(new representations, services, or features) MUST be checked against these principles,
and any deviation MUST be justified in the relevant plan's Complexity Tracking section.

**Amendment procedure**: Propose the change, update this file, and increment the version.
Amendments MUST update the Sync Impact Report and re-validate dependent templates
(`plan-template.md`, `spec-template.md`, `tasks-template.md`).

**Versioning policy** (semantic):
- MAJOR — backward-incompatible removal or redefinition of a principle/governance rule.
- MINOR — a new principle or section, or materially expanded guidance.
- PATCH — clarifications, wording, or non-semantic refinements.

**Compliance review**: Plans and reviews MUST verify principle compliance before
implementation proceeds; the evaluation notebook is the system of record for
Principle III. Use `PLAN.md` for phase-level runtime guidance.

**Version**: 1.0.0 | **Ratified**: 2026-06-20 | **Last Amended**: 2026-06-20
