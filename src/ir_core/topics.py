from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config, datasets
from .preprocessing import preprocess
from .retrieval import get_index

_cache = {}


def topics(dataset_id=config.DATASET_ID, top_n=5):
    """Label each cluster with its most distinctive words (c-TF-IDF).

    Treats each cluster as one document, runs TF-IDF across clusters, and keeps
    the top_n highest-weighted terms per cluster — the BERTopic-style approach.
    """
    if dataset_id in _cache:
        return _cache[dataset_id]

    clustered = get_index(dataset_id, "clustering")
    label_of = dict(zip(clustered.doc_ids, clustered.labels))

    buckets = defaultdict(list)
    for doc_id, text in datasets.iter_docs(dataset_id):
        label = label_of.get(doc_id)
        if label is not None:
            buckets[label].append(text)

    cluster_ids = sorted(buckets)
    cluster_docs = [" ".join(buckets[c]) for c in cluster_ids]
    vectorizer = TfidfVectorizer(analyzer=preprocess)
    matrix = vectorizer.fit_transform(cluster_docs)
    terms = vectorizer.get_feature_names_out()

    result = {}
    for cluster_id, row in zip(cluster_ids, matrix):
        weights = row.toarray().ravel()
        top = weights.argsort()[::-1][:top_n]
        result[int(cluster_id)] = ", ".join(terms[i] for i in top)

    _cache[dataset_id] = result
    return result


def detect_topic(query, dataset_id=config.DATASET_ID, top_n=5):
    clustered = get_index(dataset_id, "clustering")
    q = clustered._encode(query)
    cluster = int(np.argmax(clustered.centroids @ q))
    return {"cluster": cluster, "topic": topics(dataset_id, top_n).get(cluster, "")}
