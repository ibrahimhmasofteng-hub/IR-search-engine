import argparse

from . import config, datasets, indexing
from .retrieval import retrieve


def _build(args):
    print(f"Building '{args.method}' index for {args.dataset} ...")
    indexing.build_index(args.dataset, args.method)
    print("Done. Status:", indexing.index_status(args.dataset, args.method))


def _search(args):
    hits = retrieve(args.query, method=args.method, dataset_id=args.dataset, top_k=args.top_k)
    if not hits:
        print("No results.")
        return
    texts = dict(datasets.iter_docs(args.dataset))
    for h in hits:
        print(f"{h.rank:>2}  {h.score:7.3f}  {h.doc_id}  {texts.get(h.doc_id, '')[:80]}")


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

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
