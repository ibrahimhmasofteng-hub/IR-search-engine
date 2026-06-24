import httpx
import streamlit as st

from ir_core import config


METHODS = ("bm25", "tfidf")
METRICS = ("map", "recall", "p_at_10", "ndcg")


st.set_page_config(page_title="IR Search Engine", layout="wide")

st.title("IR Search Engine")

with st.sidebar:
    gateway_url = st.text_input("Gateway URL", "http://localhost:8000")
    dataset_id = st.selectbox(
        "Dataset",
        sorted(config.ALLOWED_DATASETS),
        index=sorted(config.ALLOWED_DATASETS).index(config.DATASET_ID),
    )

tab_search, tab_eval = st.tabs(["Search", "Evaluation"])


def _post(path, payload, timeout=120.0):
    response = httpx.post(f"{gateway_url}{path}", json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


with tab_search:
    left, right = st.columns([2, 1])
    with left:
        query = st.text_input("Query", "treatment for high cholesterol")
    with right:
        method = st.selectbox("Method", METHODS)
        top_k = st.number_input("Top K", min_value=1, max_value=50, value=10)

    build_col, search_col = st.columns([1, 1])
    with build_col:
        if st.button("Build Index", use_container_width=True):
            try:
                result = _post(
                    "/index/build",
                    {"dataset_id": dataset_id, "method": method},
                    timeout=600.0,
                )
                st.success(f"{result['method']} index status: {result['status']}")
            except httpx.HTTPError as exc:
                st.error(str(exc))

    with search_col:
        run_search = st.button("Search", type="primary", use_container_width=True)

    if run_search:
        try:
            result = _post(
                "/search",
                {
                    "dataset_id": dataset_id,
                    "method": method,
                    "query": query,
                    "top_k": int(top_k),
                },
            )
            rows = [
                {
                    "rank": hit["rank"],
                    "doc_id": hit["doc_id"],
                    "score": hit["score"],
                    "snippet": hit["text_snippet"],
                }
                for hit in result["hits"]
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        except httpx.HTTPStatusError as exc:
            st.error(exc.response.text)
        except httpx.HTTPError as exc:
            st.error(str(exc))

with tab_eval:
    eval_methods = st.multiselect("Methods", METHODS, default=list(METHODS))
    depth = st.number_input("Evaluation depth", min_value=10, max_value=1000, value=100)
    if st.button("Run Evaluation", type="primary"):
        reports = []
        for eval_method in eval_methods:
            try:
                reports.append(
                    _post(
                        "/evaluate",
                        {
                            "dataset_id": dataset_id,
                            "method": eval_method,
                            "depth": int(depth),
                            "phase": "before_extras",
                        },
                        timeout=1200.0,
                    )
                )
            except httpx.HTTPStatusError as exc:
                st.error(f"{eval_method}: {exc.response.text}")
            except httpx.HTTPError as exc:
                st.error(f"{eval_method}: {exc}")

        if reports:
            st.dataframe(reports, use_container_width=True, hide_index=True)
            counts = {r["method"]: r["evaluated_query_count"] for r in reports}
            st.write("Evaluated query count", counts)
            chart_rows = [
                {"method": r["method"], "metric": metric, "value": r[metric]}
                for r in reports
                for metric in METRICS
            ]
            st.bar_chart(chart_rows, x="metric", y="value", color="method")
