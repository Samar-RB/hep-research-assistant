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
    assert paper_meta_line(paper) == "2012, cited 17,873 times"
    assert paper_meta_line({"year": 1999, "citation_count": 1}) == "1999, cited 1 time"
    assert paper_meta_line({"year": None}) == "Year unknown"


def test_paper_html_escapes_text_and_marks_cited():
    from ui_helpers import paper_html
    paper = {"title": "A <b>bold</b> claim", "abstract": "x < y & z", "year": 2020,
             "citation_count": 5, "url": "https://inspirehep.net/literature/1"}
    out = paper_html(paper, 3, cited=True)
    assert "&lt;b&gt;bold&lt;/b&gt;" in out and "<b>bold" not in out
    assert "x &lt; y &amp; z" in out
    assert '<div class="num">3</div>' in out
    assert "Cited" in out
    assert "Cited" not in paper_html(paper, 3, cited=False)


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
    assert s == {"backend": "api", "api_key": "k", "model": "m", "base_url": "u",
                 "check_model": "m"}           # no check model given: use the same one
    s = llm_settings({"LLM_API_KEY": "k", "LLM_MODEL": "m", "LLM_BASE_URL": "u",
                      "LLM_CHECK_MODEL": "big"})
    assert s["check_model"] == "big"


def test_answers_left_uses_the_smaller_limit():
    from ui_helpers import answers_left
    assert answers_left(used_by_visitor=1, left_today=60, per_visitor=5) == 4
    assert answers_left(used_by_visitor=0, left_today=2, per_visitor=5) == 2
    assert answers_left(used_by_visitor=7, left_today=60, per_visitor=5) == 0


def test_latex_for_markdown_turns_brackets_into_dollars():
    from ui_helpers import latex_for_markdown
    text = r"decays \(H\to\gamma\gamma\) and \[\Delta m^2\] seen [1]."
    assert latex_for_markdown(text) == r"decays $H\to\gamma\gamma$ and $$\Delta m^2$$ seen [1]."
    assert latex_for_markdown("no math [2]") == "no math [2]"
