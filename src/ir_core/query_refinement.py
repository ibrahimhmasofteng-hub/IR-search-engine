from dataclasses import dataclass, field

from nltk.corpus import wordnet

from .nltk_setup import ensure_nltk
from .preprocessing import preprocess

ensure_nltk()

MAX_SYNONYMS_PER_WORD = 3

_spell = None
_correction_cache = {}


def _correct(word):
    # One SpellChecker instance, cached per word: correcting the same word
    # millions of times across queries/methods is the eval bottleneck otherwise.
    global _spell
    if _spell is None:
        from spellchecker import SpellChecker
        _spell = SpellChecker()
    if word not in _correction_cache:
        _correction_cache[word] = _spell.correction(word) or word
    return _correction_cache[word]


_synonym_cache = {}


def _synonyms(word):
    # WordNet lookup cached per word (deduped across all queries/methods).
    if word not in _synonym_cache:
        names = []
        for synset in wordnet.synsets(word):
            for lemma in synset.lemmas():
                name = lemma.name().replace("_", " ")
                if name.lower() != word.lower() and name not in names:
                    names.append(name)
        _synonym_cache[word] = names
    return _synonym_cache[word]


@dataclass
class RefineResult:
    refined: str
    applied: list[str] = field(default_factory=list)


def refine(text, *, use_synonyms=False, use_spellcheck=False, use_history=False, history=None, known_words=None):
    if not text:
        return RefineResult(refined="", applied=[])

    applied = []
    words = text.split()

    # 1. Spellcheck — correct misspelled words, but leave valid domain terms alone
    if use_spellcheck:
        corrected = []
        changed = False
        for word in words:
            if known_words and any(stem in known_words for stem in preprocess(word)):
                corrected.append(word)
                continue
            candidate = _correct(word)
            if candidate != word:
                corrected.append(candidate)
                changed = True
            else:
                corrected.append(word)
        if changed:
            applied.append("spellcheck")
        words = corrected

    # 2. Synonyms — expand with WordNet synonyms, preserving original words
    if use_synonyms:
        extra = []
        present = {w.lower() for w in words}
        for word in words:
            count = 0
            for name in _synonyms(word):
                if name.lower() not in present:
                    extra.append(name)
                    present.add(name.lower())
                    count += 1
                    if count >= MAX_SYNONYMS_PER_WORD:
                        break
        if extra:
            applied.append("synonyms")
        text = " ".join(words) + (" " + " ".join(extra) if extra else "")
    else:
        text = " ".join(words)

    # 3. History — append relevant terms from past queries
    if use_history and history:
        hist_words = set()
        for hq in history:
            if hq:
                hist_words.update(hq.split())
        current_words = set(text.split())
        new_terms = [w for w in hist_words if w.lower() not in {x.lower() for x in current_words}]
        if new_terms:
            text = text + " " + " ".join(new_terms)
            applied.append("history")

    return RefineResult(refined=text, applied=applied)
