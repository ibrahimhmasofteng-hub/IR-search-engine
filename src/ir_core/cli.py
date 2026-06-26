import argparse

from . import config, datasets, indexing
from .evaluation import evaluate
from .retrieval import retrieve

ALL_METHODS = ["tfidf", "bm25", "embeddings", "hybrid_serial", "hybrid_parallel"]


def _build(args):
    print(f"Building '{args.method}' index for {args.dataset} ...")
    indexing.build_index(args.dataset, args.method)
    print("Done. Status:", indexing.index_status(args.dataset, args.method))


def _search(args):
    import time
    t0 = time.perf_counter()
    hits = retrieve(args.query, method=args.method, dataset_id=args.dataset, top_k=args.top_k)
    elapsed = (time.perf_counter() - t0) * 1000
    if not hits:
        print(f"No results. ({elapsed:.1f} ms)")
        return
    texts = datasets.get_docs(args.dataset, {h.doc_id for h in hits})
    for h in hits:
        print(f"{h.rank:>2}  {h.score:7.3f}  {h.doc_id}  {texts.get(h.doc_id, '')[:80]}")
    print(f"({elapsed:.1f} ms)")


def _eval(args):
    if args.method == "all":
        methods = [m for m in ALL_METHODS if indexing.index_status(args.dataset, m) == "built"]
    else:
        methods = [args.method]

    reports = [evaluate(args.dataset, m, args.depth) for m in methods]
    print()
    print(f"{'method':16} {'MAP':>8} {'Recall':>8} {'P@10':>8} {'nDCG':>8}")
    for r in reports:
        print(f"{r.method:16} {r.map:8.4f} {r.recall:8.4f} {r.p_at_10:8.4f} {r.ndcg:8.4f}")


def main():
    parser = argparse.ArgumentParser(description="IR search engine")
    parser.add_argument("--dataset", default=config.DATASET_ID)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build an index")
    build.add_argument("--method", default="bm25")
    build.set_defaults(func=_build)

    search = sub.add_parser("search", help="run a query")
    search.add_argument("query")
    search.add_argument("--method", default="bm25")
    search.add_argument("--top-k", type=int, default=config.TOP_K)
    search.set_defaults(func=_search)

    ev = sub.add_parser("eval", help="evaluate methods over all qrels")
    ev.add_argument("--method", default="all")
    ev.add_argument("--depth", type=int, default=100)
    ev.set_defaults(func=_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
