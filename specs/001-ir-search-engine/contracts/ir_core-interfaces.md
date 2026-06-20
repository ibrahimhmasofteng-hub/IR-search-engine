# `ir_core` Module Interfaces (internal contracts)

These are the pure-Python contracts the SOA services wrap. No web framework imports
appear here (Constitution II). Signatures are conceptual; the human author implements the
core logic (Constitution VIII). Type hints are illustrative.

## `ir_core.preprocessing`

```python
def preprocess(text: str, *, stem: bool = True, lemmatize: bool = False,
               remove_stopwords: bool = True) -> list[str]:
    """Normalize → tokenize → (stopword removal) → stem/lemmatize.
    The SAME function is used for documents AND queries (Constitution V)."""
```

**Contract**: Deterministic. Empty/stopword-only input ⇒ `[]`. `stem` and `lemmatize`
are mutually exclusive (lemmatize wins if both true, or raise).

## `ir_core.datasets`

```python
def load_dataset(dataset_id: str) -> Dataset          # streams docs/queries/qrels
def iter_documents(dataset_id: str) -> Iterator[Document]
def load_qrels(dataset_id: str) -> dict[str, dict[str, int]]   # query_id -> {doc_id: rel}
```

**Contract**: Rejects disallowed datasets (`antique`) with a clear error. Streams to stay
within memory.

## `ir_core.representations` (one class per method, shared base)

```python
class Representation(Protocol):
    method: str
    def build(self, dataset_id: str, params: dict) -> None      # persists to artifacts/
    def load(self, dataset_id: str, params: dict) -> None
    def search(self, query: str, top_k: int) -> list[Hit]       # ranked, best-first
```

Implementations: `TfidfVSM` (cosine), `BM25` (k1,b), `Embeddings` (sentence-transformer +
FAISS), `HybridSerial` (BM25 shortlist → embedding re-rank), `HybridParallel` (RRF fuse).

**Contract**: `search` before `build`/`load` raises `IndexNotBuilt`. Query is embedded/
vectorized with the same transform as documents. Deterministic ordering.

## `ir_core.indexing`

```python
def build_index(dataset_id: str, method: str, params: dict) -> IndexMeta
def index_status(dataset_id: str, method: str) -> str   # absent | building | built
def load_index(dataset_id: str, method: str, params: dict) -> Representation
```

## `ir_core.retrieval`

```python
def retrieve(dataset_id: str, query: str, method: str, params: dict,
             top_k: int = 10) -> RetrievalResult
```

**Contract**: Orchestrates preprocess → (optional refine, caller-supplied) → representation
search → ranked hits.

## `ir_core.query_refinement`

```python
def refine(text: str, *, use_synonyms: bool = False, use_spellcheck: bool = False,
           use_history: bool = False, history: list[str] | None = None) -> RefineResult
```

**Contract**: Each component independently toggleable (Constitution VII). All-off ⇒ text
returned unchanged. Returns the applied component list for transparency.

## `ir_core.evaluation`

```python
def evaluate(dataset_id: str, method: str, params: dict) -> EvaluationReport
def map_score(ranked: list[str], relevant: set[str]) -> float
def recall(ranked: list[str], relevant: set[str]) -> float
def precision_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float
def ndcg(ranked: list[str], rels: dict[str, int]) -> float
```

**Contract (NON-NEGOTIABLE, FR-007 / Constitution III)**: `evaluate` scores **every**
query present in the qrels (no sampling), returns `evaluated_query_count`, and that count
is printed/surfaced. Metrics averaged only over queries that have qrels.
