"""Unit tests for Step 1 (no internet needed). Run with:  pytest -v"""

import sqlite3

from fetch_papers import create_database, parse_hit, save_paper


def make_hit(record_id=123, title="A paper", abstract="Some abstract", date="2020-05-01"):
    return {
        "id": record_id,
        "metadata": {
            "titles": [{"title": title}],
            "abstracts": [{"value": abstract, "source": "arXiv"}],
            "earliest_date": date,
            "citation_count": 42,
            "arxiv_eprints": [{"value": "2005.00001"}],
        },
    }


def test_parse_valid_hit():
    paper = parse_hit(make_hit(), topic="dark matter")
    assert paper["id"] == 123
    assert paper["title"] == "A paper"
    assert paper["abstract"] == "Some abstract"
    assert paper["year"] == 2020
    assert paper["citation_count"] == 42
    assert paper["arxiv_id"] == "2005.00001"
    assert paper["url"] == "https://inspirehep.net/literature/123"
    assert paper["topic"] == "dark matter"


def test_skip_paper_without_abstract():
    hit = make_hit()
    hit["metadata"]["abstracts"] = []
    assert parse_hit(hit, topic="x") is None


def test_skip_paper_without_title():
    assert parse_hit(make_hit(title="   "), topic="x") is None


def test_missing_optional_fields():
    hit = {"id": 7, "metadata": {"titles": [{"title": "T"}], "abstracts": [{"value": "A"}]}}
    paper = parse_hit(hit, topic="x")
    assert paper["year"] is None
    assert paper["arxiv_id"] is None
    assert paper["citation_count"] is None


def test_duplicates_are_not_saved_twice():
    conn = create_database(":memory:")
    paper = parse_hit(make_hit(), topic="x")
    assert save_paper(conn, paper) is True
    assert save_paper(conn, paper) is False
    assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1


class FakeResponse:
    def __init__(self, hits):
        self.status_code = 200
        self._hits = hits

    def raise_for_status(self):
        pass

    def json(self):
        return {"hits": {"hits": self._hits}}


class FakeSession:
    """Pretends to be the INSPIRE API and remembers the requested page size."""
    def __init__(self, hits):
        self.hits = hits
        self.sizes = []

    def get(self, url, params, timeout):
        self.sizes.append(params["size"])
        return FakeResponse(self.hits)


def test_collect_topic_counts_and_page_size(monkeypatch):
    import fetch_papers
    monkeypatch.setattr(fetch_papers, "SECONDS_BETWEEN_CALLS", 0)

    conn = create_database(":memory:")
    no_abstract = make_hit(record_id=2)
    no_abstract["metadata"]["abstracts"] = []
    session = FakeSession([make_hit(record_id=1), no_abstract])

    # first topic: 1 new, 1 without abstract
    counts = fetch_papers.collect_topic("a", 200, conn, session)
    assert counts == {"new": 1, "missing_text": 1, "duplicate": 0}
    assert session.sizes == [200]          # asks for exactly 200, not 250

    # second topic returns the same paper -> counted as duplicate
    counts = fetch_papers.collect_topic("b", 200, conn, session)
    assert counts["duplicate"] == 1 and counts["new"] == 0
