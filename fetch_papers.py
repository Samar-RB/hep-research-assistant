"""
Step 1 - Data collection
------------------------
Fetches particle-physics papers from the public INSPIRE-HEP REST API
and stores them in a local SQLite database (papers.db).

Usage:
    python fetch_papers.py                 # default topics, 1000 papers per topic
    python fetch_papers.py --per-topic 200 # smaller test run

API documentation: https://github.com/inspirehep/rest-api-doc
"""

import argparse
import sqlite3
import time
from datetime import datetime, timezone

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_URL = "https://inspirehep.net/api/literature"

# Only the fields we need -> smaller, faster responses
FIELDS = "titles,abstracts,earliest_date,citation_count,arxiv_eprints"

# Topics to collect. Each topic is a separate query
# (INSPIRE returns at most 10,000 results per query).
DEFAULT_TOPICS = [
    "machine learning",
    "Higgs boson",
    "dark matter",
    "neutrino",
    "LHC detector",
    "quark gluon plasma",
]

PAGE_SIZE = 250               # results per request (API max is 1000)
SECONDS_BETWEEN_CALLS = 0.5   # API limit: 15 requests per 5 seconds
WAIT_AFTER_429 = 6            # API rule: wait at least 5s after HTTP 429
MAX_RETRIES = 3

DB_PATH = "papers.db"


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
def create_database(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Create the papers table if it does not exist and return a connection."""
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS papers (
            id              INTEGER PRIMARY KEY,   -- INSPIRE record id
            title           TEXT NOT NULL,
            abstract        TEXT NOT NULL,
            year            INTEGER,
            citation_count  INTEGER,
            arxiv_id        TEXT,
            url             TEXT NOT NULL,
            topic           TEXT,                  -- query that found it
            fetched_at      TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def save_paper(conn: sqlite3.Connection, paper: dict) -> bool:
    """Insert one paper. Returns True if new, False if it was a duplicate."""
    cursor = conn.execute(
        """
        INSERT OR IGNORE INTO papers
            (id, title, abstract, year, citation_count, arxiv_id, url, topic, fetched_at)
        VALUES
            (:id, :title, :abstract, :year, :citation_count, :arxiv_id, :url, :topic, :fetched_at)
        """,
        paper,
    )
    return cursor.rowcount == 1


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def parse_hit(hit: dict, topic: str) -> dict | None:
    """
    Convert one raw API result into a clean dictionary.
    Returns None if the paper has no title or no abstract
    (we cannot search a paper without an abstract).
    """
    metadata = hit.get("metadata", {})

    titles = metadata.get("titles") or []
    title = (titles[0].get("title") or "").strip() if titles else ""

    abstracts = metadata.get("abstracts") or []
    abstract = (abstracts[0].get("value") or "").strip() if abstracts else ""

    if not title or not abstract:
        return None

    date = metadata.get("earliest_date") or ""
    year = int(date[:4]) if date[:4].isdigit() else None

    eprints = metadata.get("arxiv_eprints") or []
    arxiv_id = eprints[0].get("value") if eprints else None

    record_id = hit["id"]

    return {
        "id": int(record_id),
        "title": title,
        "abstract": abstract,
        "year": year,
        "citation_count": metadata.get("citation_count"),
        "arxiv_id": arxiv_id,
        "url": f"https://inspirehep.net/literature/{record_id}",
        "topic": topic,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------
def fetch_page(topic: str, page: int, session: requests.Session,
               page_size: int = PAGE_SIZE) -> list[dict]:
    """Fetch one page of results for a topic, respecting the rate limit."""
    params = {
        "q": topic,
        "sort": "mostcited",
        "size": page_size,
        "page": page,
        "fields": FIELDS,
    }
    for attempt in range(1, MAX_RETRIES + 1):
        response = session.get(API_URL, params=params, timeout=60)

        if response.status_code == 429:  # too many requests
            print(f"  Rate limit reached, waiting {WAIT_AFTER_429}s (attempt {attempt})")
            time.sleep(WAIT_AFTER_429)
            continue

        response.raise_for_status()
        time.sleep(SECONDS_BETWEEN_CALLS)
        return response.json()["hits"]["hits"]

    raise RuntimeError(f"Failed to fetch page {page} for '{topic}' after {MAX_RETRIES} attempts")


def collect_topic(topic: str, per_topic: int, conn, session) -> dict:
    """
    Collect up to `per_topic` results for one topic.
    Returns counts: new papers, papers missing title/abstract, duplicates.
    """
    counts = {"new": 0, "missing_text": 0, "duplicate": 0}
    page_size = min(PAGE_SIZE, per_topic)
    pages = -(-per_topic // page_size)  # ceiling division

    for page in range(1, pages + 1):
        hits = fetch_page(topic, page, session, page_size)
        if not hits:
            break  # no more results

        for hit in hits:
            paper = parse_hit(hit, topic)
            if paper is None:
                counts["missing_text"] += 1   # no title or abstract
            elif save_paper(conn, paper):
                counts["new"] += 1
            else:
                counts["duplicate"] += 1      # already saved under another topic
        conn.commit()
        print(f"  page {page}/{pages}: total new so far = {counts['new']}")

    return counts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch HEP papers from INSPIRE-HEP")
    parser.add_argument("--per-topic", type=int, default=1000,
                        help="max papers to fetch per topic (default 1000)")
    parser.add_argument("--db", default=DB_PATH, help="SQLite database file")
    args = parser.parse_args()

    conn = create_database(args.db)
    session = requests.Session()
    session.headers["User-Agent"] = "hep-research-assistant (student project)"

    for topic in DEFAULT_TOPICS:
        print(f"Topic: {topic}")
        c = collect_topic(topic, args.per_topic, conn, session)
        print(f"  -> {c['new']} new, {c['missing_text']} without abstract, "
              f"{c['duplicate']} duplicates\n")

    total = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    print(f"Done. Database '{args.db}' now contains {total} papers.")
    conn.close()


if __name__ == "__main__":
    main()
