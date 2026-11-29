"""
Small helpers for the web app (app.py).
Kept separate from Streamlit so they can be unit-tested without a browser.
"""

from datetime import date

import requests

OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"

EXAMPLE_QUESTIONS = [
    "How was the Higgs boson discovered?",
    "What could dark matter be made of?",
    "How is machine learning used in particle physics?",
    "Why do neutrinos change flavour?",
]


class YearFilteredSearcher:
    """Wraps a searcher so RAG only uses papers from `from_year` onwards."""

    def __init__(self, searcher, from_year: int | None):
        self.searcher = searcher
        self.from_year = from_year

    def search(self, query: str, k: int = 10) -> list[dict]:
        return self.searcher.search(query, k, self.from_year)


def ollama_status(model: str, url: str = OLLAMA_TAGS_URL, timeout: float = 2.0) -> tuple[bool, str]:
    """
    Is Ollama running, and is the model downloaded?
    Returns (ok, message for the user).
    """
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException:
        return False, "Ollama is not running. Open the Ollama app, then refresh this page."

    names = {m.get("name", "") for m in response.json().get("models", [])}
    if model in names or f"{model}:latest" in names:
        return True, f"Ollama is running with {model}."
    return False, f"Model '{model}' is not downloaded. Run:  ollama pull {model}"


def short_abstract(text: str, max_chars: int = 300) -> str:
    """First part of an abstract, cut at a word boundary."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " ..."


def paper_meta_line(paper: dict) -> str:
    """'2012 · 17,873 citations · score 0.82'"""
    parts = [str(paper.get("year") or "year unknown")]
    if paper.get("citation_count") is not None:
        parts.append(f"{paper['citation_count']:,} citations")
    if "score" in paper:
        parts.append(f"score {paper['score']:.2f}")
    return " · ".join(parts)


# ---------------------------------------------------------------------------
# Safety limits for the public website
# ---------------------------------------------------------------------------
MAX_QUESTION_CHARS = 300
ANSWERS_PER_VISITOR = 5
ANSWERS_PER_DAY = 100


def validate_question(question: str, max_chars: int = MAX_QUESTION_CHARS) -> tuple[bool, str]:
    question = question.strip()
    if not question:
        return False, "Type a question first, or click an example."
    if len(question) > max_chars:
        return False, f"Please keep the question under {max_chars} characters."
    return True, ""


class DailyLimiter:
    """Counts generated answers for the whole website; resets every day."""

    def __init__(self, limit: int = ANSWERS_PER_DAY, today=date.today):
        self.limit = limit
        self.today = today
        self.day = today()
        self.count = 0

    def _reset_if_new_day(self) -> None:
        if self.today() != self.day:
            self.day, self.count = self.today(), 0

    def try_use(self) -> bool:
        """True (and counts one use) if still under the limit today."""
        self._reset_if_new_day()
        if self.count >= self.limit:
            return False
        self.count += 1
        return True

    def remaining(self) -> int:
        self._reset_if_new_day()
        return self.limit - self.count


def llm_settings(secrets) -> dict:
    """
    Decide which language model to use.
    If an API key is configured (public website) -> online API.
    Otherwise (your own computer)                 -> local Ollama.
    """
    key = secrets.get("LLM_API_KEY", "") if secrets else ""
    if key:
        return {
            "backend": "api",
            "api_key": key,
            "model": secrets.get("LLM_MODEL", ""),
            "base_url": secrets.get("LLM_BASE_URL", ""),
        }
    return {"backend": "ollama"}
