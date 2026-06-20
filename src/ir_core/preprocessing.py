import re

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from .nltk_setup import ensure_nltk

ensure_nltk()

_STOPWORDS = set(stopwords.words("english"))
_stemmer = PorterStemmer()
_lemmatizer = WordNetLemmatizer()
_token_pattern = re.compile(r"[a-z]+")


def preprocess(text, lemmatize=False, remove_stopwords=True):
    tokens = _token_pattern.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]
    if lemmatize:
        return [_lemmatizer.lemmatize(t) for t in tokens]
    return [_stemmer.stem(t) for t in tokens]
