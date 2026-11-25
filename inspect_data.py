"""
Step 2a - Data inspection (read-only)
-------------------------------------
Prints a quality report about the papers collected in Step 1.
Nothing in the database is changed.

Usage:
    python inspect_data.py
"""

import argparse
import re
import sqlite3
import statistics
from collections import Counter

DB_PATH = "papers.db"
SHORT_ABSTRACT_WORDS = 20   # abstracts shorter than this are probably useless

LATEX_PATTERN = re.compile(r"\$|\\[a-zA-Z]+")      # $...$ or \command
MARKUP_PATTERN = re.compile(r'</?[A-Za-z][\w:.-]*(?:\s+[\w:.-]+(?:="[^"]*")?)*\s*/?>')  # <mml:mi>, <p>


def load_papers(conn: sqlite3.Connection) -> list[dict]:
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, title, abstract, year, citation_count, arxiv_id, topic FROM papers"
    ).fetchall()
    return [dict(r) for r in rows]


def build_report(papers: list[dict]) -> dict:
    """Compute all statistics. Kept separate from printing so it can be tested."""
    word_counts = [len(p["abstract"].split()) for p in papers]
    titles = Counter(p["title"].strip().lower() for p in papers)

    return {
        "total": len(papers),
        "per_topic": Counter(p["topic"] for p in papers),
        "per_decade": Counter((p["year"] // 10 * 10) if p["year"] else None for p in papers),
        "words_min": min(word_counts),
        "words_median": statistics.median(word_counts),
        "words_max": max(word_counts),
        "short_abstracts": sum(w < SHORT_ABSTRACT_WORDS for w in word_counts),
        "latex_abstracts": sum(bool(LATEX_PATTERN.search(p["abstract"])) for p in papers),
        "latex_titles": sum(bool(LATEX_PATTERN.search(p["title"])) for p in papers),
        "markup_abstracts": sum(bool(MARKUP_PATTERN.search(p["abstract"])) for p in papers),
        "duplicate_titles": sum(1 for n in titles.values() if n > 1),
        "missing_year": sum(p["year"] is None for p in papers),
        "missing_arxiv": sum(p["arxiv_id"] is None for p in papers),
        "top_cited": sorted(papers, key=lambda p: p["citation_count"] or 0, reverse=True)[:5],
        "shortest": sorted(papers, key=lambda p: len(p["abstract"].split()))[:5],
    }


def pct(part: int, total: int) -> str:
    return f"{part} ({100 * part / total:.1f}%)"


def print_report(r: dict) -> None:
    t = r["total"]
    print("=" * 60)
    print(f"DATA QUALITY REPORT  -  {t} papers")
    print("=" * 60)

    print("\nPapers per topic:")
    for topic, n in r["per_topic"].most_common():
        print(f"  {topic:<22} {n}")

    print("\nPapers per decade:")
    for decade, n in sorted(r["per_decade"].items(), key=lambda x: (x[0] is None, x[0])):
        label = f"{decade}s" if decade else "unknown"
        print(f"  {label:<10} {n}")

    print("\nAbstract length (words):")
    print(f"  min {r['words_min']}  |  median {r['words_median']}  |  max {r['words_max']}")
    print(f"  shorter than {SHORT_ABSTRACT_WORDS} words: {pct(r['short_abstracts'], t)}")

    print("\nText problems to clean in Step 2b:")
    print(f"  abstracts with LaTeX math ($, \\mu ...): {pct(r['latex_abstracts'], t)}")
    print(f"  titles with LaTeX math:                 {pct(r['latex_titles'], t)}")
    print(f"  abstracts with XML/MathML tags:         {pct(r['markup_abstracts'], t)}")
    print(f"  duplicate titles (different records):   {r['duplicate_titles']}")

    print("\nMissing optional fields:")
    print(f"  no year:      {pct(r['missing_year'], t)}")
    print(f"  no arXiv id:  {pct(r['missing_arxiv'], t)}")

    print("\nTop 5 most cited papers:")
    for p in r["top_cited"]:
        print(f"  [{p['citation_count']}] {p['title'][:70]}")

    print("\n5 shortest abstracts:")
    for p in r["shortest"]:
        print(f"  ({len(p['abstract'].split())} words) {p['abstract'][:70]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the quality of papers.db")
    parser.add_argument("--db", default=DB_PATH)
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    print_report(build_report(load_papers(conn)))
    conn.close()


if __name__ == "__main__":
    main()
