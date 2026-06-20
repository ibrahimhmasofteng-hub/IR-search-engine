from ir_core.preprocessing import preprocess


def test_same_text_gives_same_tokens():
    text = "Running studies on Cancer Drugs!"
    assert preprocess(text) == preprocess(text)


def test_query_and_document_share_tokens():
    query = preprocess("Do statin drugs cause cancer?")
    document = preprocess("Statin drugs and cancer research.")
    assert "statin" in query and "statin" in document
    assert "drug" in query and "drug" in document


def test_lowercase_and_punctuation_removed():
    assert preprocess("CANCER, cancer; Cancer!") == ["cancer", "cancer", "cancer"]


def test_stopwords_removed():
    assert "the" not in preprocess("the cancer is here")


def test_empty_and_stopword_only_return_empty():
    assert preprocess("") == []
    assert preprocess("the is a of") == []


def test_lemmatize_differs_from_stem():
    assert preprocess("studies") == ["studi"]
    assert preprocess("studies", lemmatize=True) == ["study"]
