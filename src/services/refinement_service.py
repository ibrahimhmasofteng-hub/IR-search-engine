from fastapi import FastAPI
from pydantic import BaseModel

from ir_core.query_refinement import refine

app = FastAPI(title="IR Refinement Service")

_session_history: dict[str, list[str]] = {}


class RefineRequest(BaseModel):
    text: str
    use_synonyms: bool = False
    use_spellcheck: bool = False
    use_history: bool = False
    session_id: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/refine")
def refine_text(request: RefineRequest):
    history = None
    if request.use_history and request.session_id:
        history = _session_history.get(request.session_id, [])

    result = refine(
        request.text,
        use_synonyms=request.use_synonyms,
        use_spellcheck=request.use_spellcheck,
        use_history=request.use_history,
        history=history,
    )

    if request.use_history and request.session_id:
        _session_history.setdefault(request.session_id, []).append(request.text)

    return {
        "original": request.text,
        "refined": result.refined,
        "applied": result.applied,
    }
