from dataclasses import dataclass, field

from nltk.corpus import wordnet

from .nltk_setup import ensure_nltk
from .preprocessing import preprocess

ensure_nltk()

MAX_SYNONYMS_PER_WORD = 3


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
        from spellchecker import SpellChecker

        spell = SpellChecker()
        corrected = []
        changed = False
        for word in words:
            if known_words and any(stem in known_words for stem in preprocess(word)):
                corrected.append(word)
                continue
            candidate = spell.correction(word)
            if candidate is not None and candidate != word:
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
        syn_found = False
        for word in words:
            count = 0
            for synset in wordnet.synsets(word):
                for lemma in synset.lemmas():
                    name = lemma.name().replace("_", " ")
                    if name.lower() != word and name.lower() not in {w.lower() for w in words + extra}:
                        extra.append(name)
                        syn_found = True
                        count += 1
                        if count >= MAX_SYNONYMS_PER_WORD:
                            break
                if count >= MAX_SYNONYMS_PER_WORD:
                    break
        if syn_found:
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
