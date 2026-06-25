from __future__ import annotations

from pathlib import Path

DEV_DATASET = "beir/nfcorpus/test"
PROD_DATASET = "beir/quora/test"
DATASET_ID = DEV_DATASET

ALLOWED_DATASETS = {DEV_DATASET, PROD_DATASET}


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


BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
SHORTLIST_SIZE = 100
TOP_K = 10

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RANDOM_SEED = 42

USE_SYNONYMS = False
USE_SPELLCHECK = False
USE_HISTORY = False
