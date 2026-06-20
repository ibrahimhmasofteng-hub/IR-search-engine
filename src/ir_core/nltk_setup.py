import nltk

RESOURCES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "omw-1.4": "corpora/omw-1.4",
}


def ensure_nltk() -> None:
    for name, path in RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


if __name__ == "__main__":
    ensure_nltk()
    print("NLTK resources ready.")
