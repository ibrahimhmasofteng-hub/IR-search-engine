from __future__ import annotations

from pathlib import Path

DEV_DATASET = "beir/arguana"
PROD_DATASET = "beir/quora/test"
DATASET_ID = DEV_DATASET

ALLOWED_DATASETS = {DEV_DATASET, PROD_DATASET, "beir/nfcorpus/test"}


def validate_dataset(dataset_id: str) -> str:
    if dataset_id not in ALLOWED_DATASETS:
        allowed = ", ".join(sorted(ALLOWED_DATASETS))
        raise ValueError(f"Dataset '{dataset_id}' not allowed. Allowed: {allowed}.")
    return dataset_id


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def artifact_path(dataset_id: str, method: str) -> Path:
    return ARTIFACTS_DIR / dataset_id.replace("/", "__") / method


METHODS = ("tfidf", "bm25", "embeddings", "hybrid_serial", "hybrid_parallel", "clustering")

BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
SHORTLIST_SIZE = 100
TOP_K = 10

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# FAISS HNSW (approximate nearest-neighbor) — scales to the large dataset.
# Inner-product metric on normalized vectors = cosine similarity (higher = better).
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 128

# Clustering extra feature: group docs into N_CLUSTERS topics, search the
# N_PROBE nearest clusters instead of the whole corpus. 12 = broad, explainable
# topics for the demo (tune up for finer topics / more search-speed).
N_CLUSTERS = 12
N_PROBE = 2

RANDOM_SEED = 42
