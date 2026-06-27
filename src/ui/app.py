import uuid
from urllib.parse import urljoin

import httpx
import matplotlib.pyplot as plt
import streamlit as st

from ir_core import config

ALL_METHODS = config.METHODS
METRICS = ("map", "recall", "p_at_10", "ndcg")

st.set_page_config(page_title="IR Search Engine", layout="wide")
st.title("IR Search Engine")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

with st.sidebar:
    gateway_url = st.text_input("Gateway URL", "http://localhost:8000")
    dataset_id = st.selectbox(
        "Dataset",
        sorted(config.ALLOWED_DATASETS),
        index=sorted(config.ALLOWED_DATASETS).index(config.DATASET_ID),
    )

    st.divider()
    st.subheader("BM25 Tuning")
    k1 = st.slider("k1 (term saturation)", 0.1, 3.0, config.BM25_K1, 0.1)
    b = st.slider("b (length normalization)", 0.0, 1.0, config.BM25_B, 0.05)

    st.divider()
    st.subheader("Query Refinement")
    use_synonyms = st.checkbox("Synonyms (WordNet)", value=False)
    use_spellcheck = st.checkbox("Spellcheck", value=False)
    use_history = st.checkbox("History weighting", value=False)

tab_search, tab_eval, tab_clusters, tab_topics = st.tabs(["Search", "Evaluation", "Clusters", "Topics"])


def _post(path, payload, timeout=120.0):
    response = httpx.post(urljoin(gateway_url, path), json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _build_params():
    return {}


with tab_search:
    left, right = st.columns([2, 1])
    with left:
        query = st.text_input("Query", "treatment for high cholesterol")
    with right:
        method = st.selectbox("Method", ALL_METHODS)
        top_k = st.number_input("Top K", min_value=1, max_value=50, value=10)

    build_col, search_col = st.columns([1, 1])
    with build_col:
        if st.button("Build Index", use_container_width=True):
            try:
                result = _post(
                    "/index/build",
                    {"dataset_id": dataset_id, "method": method, "k1": k1, "b": b},
                    timeout=600.0,
                )
                st.success(f"{result['method']} index status: {result['status']}")
            except httpx.HTTPError as exc:
                st.error(str(exc))

    with search_col:
        run_search = st.button("Search", type="primary", use_container_width=True)

    if run_search:
        payload = {
            "dataset_id": dataset_id,
            "method": method,
            "query": query,
            "top_k": int(top_k),
            "params": _build_params(),
        }
        if use_synonyms or use_spellcheck or use_history:
            payload["refine"] = {
                "use_synonyms": use_synonyms,
                "use_spellcheck": use_spellcheck,
                "use_history": use_history,
            }
            payload["session_id"] = st.session_state.session_id

        try:
            result = _post("/search", payload)
            st.caption(f"{result.get('elapsed_ms', '?')} ms  |  {result.get('rss_mb', '?')} MB RAM  |  {len(result['hits'])} hits")
            if result.get("refined_query") and result["refined_query"] != query:
                st.info(f"Refined query: **{result['refined_query']}**")

            rows = [
                {
                    "rank": hit["rank"],
                    "doc_id": hit["doc_id"],
                    "score": hit["score"],
                    "cluster": hit.get("cluster"),
                    "snippet": hit["text_snippet"],
                }
                for hit in result["hits"]
            ]
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.write("No results.")
        except httpx.HTTPStatusError as exc:
            st.error(exc.response.text)
        except httpx.HTTPError as exc:
            st.error(str(exc))

with tab_eval:
    eval_methods = st.multiselect("Methods", ALL_METHODS, default=["bm25", "tfidf"])
    depth = st.number_input("Evaluation depth", min_value=10, max_value=1000, value=100)

    eval_params = _build_params()
    if use_synonyms or use_spellcheck:
        eval_params["use_synonyms"] = use_synonyms
        eval_params["use_spellcheck"] = use_spellcheck

    phase = st.selectbox("Phase", ["before_extras", "after_extras"])

    if st.button("Run Evaluation", type="primary"):
        reports = []
        for eval_method in eval_methods:
            try:
                payload = {
                    "dataset_id": dataset_id,
                    "method": eval_method,
                    "depth": int(depth),
                    "phase": phase,
                }
                if eval_params:
                    payload["params"] = eval_params
                reports.append(_post("/evaluate", payload, timeout=1200.0))
            except httpx.HTTPStatusError as exc:
                st.error(f"{eval_method}: {exc.response.text}")
            except httpx.HTTPError as exc:
                st.error(f"{eval_method}: {exc}")

        if reports:
            st.dataframe(reports, use_container_width=True, hide_index=True)
            counts = {r["method"]: r["evaluated_query_count"] for r in reports}
            st.write("Evaluated query count:", counts)
            chart_rows = [
                {"method": r["method"], "metric": metric, "value": r[metric]}
                for r in reports
                for metric in METRICS
            ]
            st.bar_chart(chart_rows, x="metric", y="value", color="method")

with tab_clusters:
    st.caption("Documents grouped into topics by k-means on embeddings (t-SNE to 2D). Needs the 'clustering' index built.")
    sample = st.number_input("Sample size", min_value=200, max_value=10000, value=2000, step=200)
    if st.button("Show cluster map", type="primary"):
        try:
            data = _post("/clusters", {"dataset_id": dataset_id, "sample": int(sample)}, timeout=600.0)
            points = data["points"]
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.scatter(
                [p["x"] for p in points],
                [p["y"] for p in points],
                c=[p["cluster"] for p in points],
                cmap="tab20",
                s=6,
            )
            ax.set_xlabel("t-SNE-1")
            ax.set_ylabel("t-SNE-2")
            ax.set_title(f"{len(points)} docs, colored by topic cluster")
            st.pyplot(fig)
        except httpx.HTTPStatusError as exc:
            st.error(exc.response.text)
        except httpx.HTTPError as exc:
            st.error(str(exc))

with tab_topics:
    st.caption("Topics discovered by labeling each cluster with its distinctive words (c-TF-IDF). Needs the 'clustering' index.")
    topic_query = st.text_input("Detect the topic of a query (optional)", "")
    if st.button("Discover topics", type="primary"):
        try:
            payload = {"dataset_id": dataset_id}
            if topic_query.strip():
                payload["query"] = topic_query
            data = _post("/topics", payload, timeout=600.0)
            if data.get("detected"):
                d = data["detected"]
                st.info(f"Query topic → cluster #{d['cluster']}: **{d['topic']}**")
            rows = [{"cluster": c, "topic": words} for c, words in sorted(data["topics"].items(), key=lambda kv: int(kv[0]))]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        except httpx.HTTPStatusError as exc:
            st.error(exc.response.text)
        except httpx.HTTPError as exc:
            st.error(str(exc))
