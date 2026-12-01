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


# ---------- online API backend ----------
class FakeHTTPResponse:
    def __init__(self, status, payload=None):
        self.status_code = status
        self.payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


def test_ask_api_sends_key_and_returns_text(monkeypatch):
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, headers=headers, body=json)
        return FakeHTTPResponse(200, {"choices": [{"message": {"content": "Answer [1]."}}]})

    monkeypatch.setattr(rag.requests, "post", fake_post)
    text = rag.ask_api("PROMPT", api_key="secret", model="m", base_url="https://x.ai/v1/")
    assert text == "Answer [1]."
    assert seen["url"] == "https://x.ai/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer secret"
    assert seen["body"]["messages"][0]["content"] == rag.SYSTEM_PROMPT
    assert seen["body"]["max_tokens"] <= 800
    assert "reasoning_effort" not in seen["body"]        # only for gpt-oss models


def test_ask_api_rate_limit(monkeypatch):
    monkeypatch.setattr(rag.requests, "post", lambda *a, **kw: FakeHTTPResponse(429))
    try:
        rag.ask_api("p", "k", "m", "https://x")
        assert False, "should raise"
    except rag.RateLimited:
        pass


def test_ask_api_bad_key(monkeypatch):
    monkeypatch.setattr(rag.requests, "post", lambda *a, **kw: FakeHTTPResponse(401))
    try:
        rag.ask_api("p", "k", "m", "https://x")
        assert False, "should raise"
    except RuntimeError as e:
        assert "key" in str(e)


def test_ask_api_gpt_oss_uses_low_reasoning(monkeypatch):
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(body=json)
        return FakeHTTPResponse(200, {"choices": [{"message": {"content": "Hi [1]."}}]})

    monkeypatch.setattr(rag.requests, "post", fake_post)
    rag.ask_api("p", "k", "openai/gpt-oss-20b", "https://x")
    assert seen["body"]["reasoning_effort"] == "low"


def test_ask_api_empty_answer_is_an_error(monkeypatch):
    monkeypatch.setattr(rag.requests, "post", lambda *a, **kw: FakeHTTPResponse(
        200, {"choices": [{"message": {"content": None}}]}))
    try:
        rag.ask_api("p", "k", "m", "https://x")
        assert False, "should raise"
    except RuntimeError as e:
        assert "empty" in str(e)


def test_off_topic_question_skips_search_and_model():
    def must_not_call(*args, **kwargs):
        raise AssertionError("should not be called")

    class NoSearch:
        search = must_not_call

    result = answer_question("chocolate cake?", NoSearch(), llm=must_not_call,
                             on_topic=lambda q: False)
    assert result["answer"] == NO_ANSWER and result["sources"] == []


def test_prompt_tells_the_model_not_to_overclaim():
    prompt = rag.SYSTEM_PROMPT.lower()
    assert "proposed, not established" in prompt
    assert "do not conclude more than the sources say" in prompt


def test_prompt_allows_partial_answers_and_forbids_outside_facts():
    prompt = rag.SYSTEM_PROMPT.lower()
    assert "even true and well-known ones" in prompt
    assert "answer that part" in prompt
    assert "$h \\to \\gamma\\gamma$" in prompt
