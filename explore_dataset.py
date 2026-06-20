import os
from pathlib import Path

DATA_HOME = Path(__file__).resolve().parent / "data"
DATA_HOME.mkdir(parents=True, exist_ok=True)
os.environ["IR_DATASETS_HOME"] = str(DATA_HOME)

import ir_datasets

DATASET_ID = "beir/nfcorpus/test"


def count_iter(iterator) -> int:
    return sum(1 for _ in iterator)


def main() -> None:
    dataset = ir_datasets.load(DATASET_ID)

    print(f"Dataset: {DATASET_ID}")
    print(f"Documents: {dataset.docs_count():,}")
    print(f"Queries:   {count_iter(dataset.queries_iter()):,}")
    print(f"Qrels:     {count_iter(dataset.qrels_iter()):,}")

    print("\n--- one document ---")
    print(next(dataset.docs_iter()))

    print("\n--- one query ---")
    print(next(dataset.queries_iter()))

    print("\n--- one qrel ---")
    print(next(dataset.qrels_iter()))


if __name__ == "__main__":
    main()
