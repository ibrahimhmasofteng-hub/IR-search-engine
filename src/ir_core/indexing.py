from . import config

_REGISTRY = {}


def register(method, factory):
    _REGISTRY[method] = factory


def _make(method):
    if method not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY)) or "(none registered yet)"
        raise ValueError(f"Unknown method '{method}'. Registered: {known}.")
    return _REGISTRY[method]()


def build_index(dataset_id=config.DATASET_ID, method="tfidf", **params):
    rep = _make(method)
    for key, value in params.items():
        if hasattr(rep, key):
            setattr(rep, key, value)
    rep.build(dataset_id)
    return rep


def load_index(dataset_id=config.DATASET_ID, method="tfidf"):
    rep = _make(method)
    rep.load(dataset_id)
    return rep


def index_status(dataset_id=config.DATASET_ID, method="tfidf"):
    path = config.artifact_path(dataset_id, method)
    if path.exists() and any(path.iterdir()):
        return "built"
    return "absent"


# Auto-import representations so every method registers itself the first time
# `indexing` is used (otherwise the registry stays empty for callers that don't
# also import `retrieval`, e.g. the build notebook).
from . import representations as _representations  # noqa: F401,E402
