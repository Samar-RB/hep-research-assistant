"""Unit tests for Step 5. A fake searcher and a fake language model are used,
so these tests need neither Ollama nor the internet."""

import rag
from rag import (NO_ANSWER, answer_question, build_prompt, check_citations,
                 extract_citations, strip_thinking)

PAPERS = [
    {"title": "Higgs discovery", "abstract": "A new boson at 125 GeV.", "year": 2012, "url": "u1"},
    {"title": "Higgs properties", "abstract": "Spin and couplings.", "year": 2013, "url": "u2"},
]


class FakeSearcher:
    def __init__(self, papers):
        self.papers = papers

    def search(self, query, k):
        return self.papers[:k]


# ---------- prompt ----------
def test_prompt_numbers_the_sources_and_contains_the_question():
    prompt = build_prompt("What was found?", PAPERS)
    assert "[1] Higgs discovery (2012)" in prompt
    assert "[2] Higgs properties (2013)" in prompt
    assert "QUESTION: What was found?" in prompt


def test_long_abstracts_are_shortened(monkeypatch):
    monkeypatch.setattr(rag, "MAX_ABSTRACT_CHARS", 20)
    paper = {"title": "T", "abstract": "word " * 50, "year": 2020}
    prompt = build_prompt("q", [paper])
    assert "..." in prompt
    assert prompt.count("word") < 10


# ---------- citations ----------
def test_extract_citations_in_different_styles():
    assert extract_citations("A [1]. B [2][3]. C [1, 4]. D [2].") == [1, 2, 3, 4]
    assert extract_citations("no citations here") == []


def test_invented_citations_are_detected():
    valid, invalid = check_citations("True [1], made up [7].", n_sources=5)
    assert valid == [1]
    assert invalid == [7]


def test_strip_thinking():
    assert strip_thinking("<think>let me think...\nok</think>\nThe answer [1].") == "The answer [1]."


# ---------- full pipeline ----------
def test_answer_question_passes_sources_to_the_model():
    seen = {}

    def fake_llm(prompt):
        seen["prompt"] = prompt
        return "A boson at 125 GeV was observed [1]. Its spin was measured [2]."

    result = answer_question("What was found?", FakeSearcher(PAPERS), llm=fake_llm, k=2)
    assert "Higgs discovery" in seen["prompt"]
    assert result["cited"] == [1, 2]
    assert result["invalid"] == []
    assert len(result["sources"]) == 2


def test_no_search_results_gives_no_answer_without_calling_the_model():
    def llm_must_not_be_called(prompt):
        raise AssertionError("the language model should not be called")

    result = answer_question("anything", FakeSearcher([]), llm=llm_must_not_be_called)
    assert result["answer"] == NO_ANSWER
    assert result["sources"] == []
