from fastapi import FastAPI
from pydantic import BaseModel

from ir_core.preprocessing import preprocess

app = FastAPI(title="IR Preprocessing Service")


class PreprocessRequest(BaseModel):
    text: str
    stem: bool = True
    lemmatize: bool = False
    remove_stopwords: bool = True


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/preprocess")
def preprocess_text(request: PreprocessRequest):
    tokens = preprocess(
        request.text,
        lemmatize=request.lemmatize,
        remove_stopwords=request.remove_stopwords,
    )
    return {"tokens": tokens}
