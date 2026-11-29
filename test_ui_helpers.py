"""Unit tests for the web app helpers (no browser, no Ollama needed)."""

import requests

import ui_helpers
from ui_helpers import YearFilteredSearcher, ollama_status, paper_meta_line, short_abstract


class RecordingSearcher:
    def search(self, query, k, from_year=None):
        self.call = (query, k, from_year)
        return []


def test_year_filter_is_passed_to_the_searcher():
    inner = RecordingSearcher()
    YearFilteredSearcher(inner, 2015).search("higgs", 5)
    assert inner.call == ("higgs", 5, 2015)


def test_short_abstract():
    assert short_abstract("short text") == "short text"
    long = "word " * 100
    result = short_abstract(long, max_chars=30)
    assert result.endswith(" ...")
    assert len(result) <= 34


def test_paper_meta_line():
    paper = {"year": 2012, "citation_count": 17873, "score": 0.8234}
    assert paper_meta_line(paper) == "2012 · 17,873 citations · score 0.82"
    assert paper_meta_line({"year": None}) == "year unknown"


class FakeResponse:
    def __init__(self, models):
        self.models = models

    def raise_for_status(self):
        pass

    def json(self):
        return {"models": [{"name": m} for m in self.models]}


def test_ollama_running_with_model(monkeypatch):
    monkeypatch.setattr(ui_helpers.requests, "get", lambda *a, **kw: FakeResponse(["qwen3.5:4b"]))
    ok, message = ollama_status("qwen3.5:4b")
    assert ok and "running" in message


def test_ollama_running_but_model_missing(monkeypatch):
    monkeypatch.setattr(ui_helpers.requests, "get", lambda *a, **kw: FakeResponse(["llama3.2:3b"]))
    ok, message = ollama_status("qwen3.5:4b")
    assert not ok and "ollama pull qwen3.5:4b" in message


def test_ollama_not_running(monkeypatch):
    def refuse(*a, **kw):
        raise requests.ConnectionError()
    monkeypatch.setattr(ui_helpers.requests, "get", refuse)
    ok, message = ollama_status("qwen3.5:4b")
    assert not ok and "not running" in message


# ---------- safety limits ----------
from datetime import date

from ui_helpers import DailyLimiter, llm_settings, validate_question


def test_validate_question():
    assert validate_question("  ")[0] is False
    assert validate_question("x" * 301)[0] is False
    assert validate_question("How was the Higgs found?") == (True, "")


def test_daily_limiter_stops_at_limit_and_resets_next_day():
    today = [date(2026, 12, 1)]
    limiter = DailyLimiter(limit=2, today=lambda: today[0])
    assert limiter.try_use() and limiter.try_use()
    assert not limiter.try_use()
    assert limiter.remaining() == 0
    today[0] = date(2026, 12, 2)          # next day
    assert limiter.try_use()
    assert limiter.remaining() == 1


def test_llm_settings_uses_api_only_when_a_key_exists():
    assert llm_settings({}) == {"backend": "ollama"}
    assert llm_settings(None) == {"backend": "ollama"}
    s = llm_settings({"LLM_API_KEY": "k", "LLM_MODEL": "m", "LLM_BASE_URL": "u"})
    assert s == {"backend": "api", "api_key": "k", "model": "m", "base_url": "u"}
