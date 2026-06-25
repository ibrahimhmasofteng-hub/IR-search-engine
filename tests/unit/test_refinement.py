from ir_core.query_refinement import refine


def test_all_off_returns_text_unchanged():
    result = refine("heart disease treatment", use_synonyms=False, use_spellcheck=False, use_history=False)
    assert result.refined == "heart disease treatment"
    assert result.applied == []


def test_all_off_with_history_unchanged():
    result = refine("heart", use_synonyms=False, use_spellcheck=False, use_history=False, history=["blood pressure"])
    assert result.refined == "heart"
    assert result.applied == []


def test_spellcheck_alone():
    result = refine("colestorol treatment", use_synonyms=False, use_spellcheck=True, use_history=False)
    assert "cholesterol" in result.refined
    assert "spellcheck" in result.applied


def test_spellcheck_correct_spelling_passthrough():
    result = refine("cholesterol treatment", use_synonyms=False, use_spellcheck=True, use_history=False)
    assert result.refined == "cholesterol treatment"
    assert result.applied == []


def test_synonyms_alone():
    result = refine("heart treatment", use_synonyms=True, use_spellcheck=False, use_history=False)
    assert "heart" in result.refined
    assert "synonyms" in result.applied


def test_spellcheck_and_synonyms_together():
    result = refine("colestorol heart", use_synonyms=True, use_spellcheck=True, use_history=False)
    assert "cholesterol" in result.refined
    assert "spellcheck" in result.applied
    assert "synonyms" in result.applied


def test_each_component_independent():
    only_spell = refine("colestorol", use_synonyms=False, use_spellcheck=True, use_history=False)
    only_syn = refine("heart", use_synonyms=True, use_spellcheck=False, use_history=False)
    only_history = refine("heart", use_synonyms=False, use_spellcheck=False, use_history=True, history=["blood pressure"])
    assert only_spell.applied == ["spellcheck"]
    assert only_syn.applied == ["synonyms"]
    assert only_history.applied == ["history"]


def test_empty_string_returns_empty():
    result = refine("", use_synonyms=True, use_spellcheck=True)
    assert result.refined == ""
