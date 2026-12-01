"""
Step 2b - Data cleaning
-----------------------
Reads the raw `papers` table (from Step 1), cleans the text and writes the
result to a new table `papers_clean`. The raw table is never modified,
so the cleaning can always be re-run or improved.

What is cleaned:
  1. XML / MathML tags   <mml:mi>mu</mml:mi>   ->  mu
  2. LaTeX math          $\\sqrt{s}=13$ TeV      ->  sqrt s=13 TeV
  3. Extra whitespace

What is flagged (kept, but marked as not usable for search):
  - abstracts shorter than MIN_WORDS words
  - duplicate titles (only the most cited copy stays usable); titles that differ
    only in spaces or punctuation count as the same title

Usage:
    python clean_data.py
"""

import argparse
import re
import sqlite3

DB_PATH = "papers.db"
MIN_WORDS = 20

# LaTeX commands that only change formatting: drop the command, keep its content
FORMATTING_COMMANDS = {
    "mathrm", "text", "textrm", "rm", "mathbf", "bf", "mathit", "it", "mathcal",
    "emph", "boldsymbol", "bar", "overline", "hat", "tilde", "vec", "rm",
    "left", "right", "displaystyle", "mathbb",
}
# LaTeX commands that produce no useful text at all
DROP_COMMANDS = {"phantom", "rule", "hspace", "vspace", "quad", "qquad", ",", "!"}

# LaTeX symbols with a readable replacement
SYMBOLS = {
    "rightarrow": "->", "to": "->", "leftarrow": "<-",
    "pm": "+-", "mp": "-+", "times": "x", "sim": "~", "approx": "~",
    "simeq": "~", "le": "<=", "leq": "<=", "ge": ">=", "geq": ">=",
    "lesssim": "<~", "gtrsim": ">~", "ll": "<<", "gg": ">>", "infty": "infinity",
    "sqrt": "sqrt", "ell": "l", "cdot": "*", "prime": "'", "circ": "degrees",
}

# A real tag: "<" + tag name (+ attributes) + ">".  Math like "0<pT<20" is NOT matched.
TAG_RE = re.compile(r'</?[A-Za-z][\w:.-]*(?:\s+[\w:.-]+(?:="[^"]*")?)*\s*/?>')
ACCENT_RE = re.compile(r'\\["\'`^~]\{?([A-Za-z])\}?')   # Schr\"odinger -> Schrodinger
ESCAPE_RE = re.compile(r"\\(.)")                          # \% -> %,  \( -> (
COMMAND_RE = re.compile(r"\\([a-zA-Z]+|[,!;])")
SPACE_RE = re.compile(r"\s+")


def remove_tags(text: str) -> str:
    """<mml:mi>mu</mml:mi> -> mu"""
    return TAG_RE.sub(" ", text)


def _replace_command(match: re.Match) -> str:
    name = match.group(1)
    if name in DROP_COMMANDS:
        return " "
    if name in FORMATTING_COMMANDS:
        return ""
    if name in SYMBOLS:
        return f" {SYMBOLS[name]} "
    # Greek letters etc.: \mu -> mu. Add a space if glued to a previous letter,
    # so that  e\gamma -> "e gamma"  (not "egamma")
    start = match.start()
    glued = start > 0 and match.string[start - 1].isalnum()
    return f" {name}" if glued else name


def simplify_latex(text: str) -> str:
    """Turn LaTeX math into readable plain text."""
    # \phantom{...} and \rule{...}{...} contain nothing readable: remove with arguments
    text = re.sub(r"\\(phantom|rule|hspace|vspace)(\{[^{}]*\})+", " ", text)
    text = ACCENT_RE.sub(r"\1", text)
    text = COMMAND_RE.sub(_replace_command, text)
    text = ESCAPE_RE.sub(r"\1", text)      # any other escaped character
    text = re.sub(r"(?<=[\w$}])~(?=\w)", " ", text)  # LaTeX non-breaking space: 7~TeV -> 7 TeV
    text = text.replace("$", " ")
    text = text.replace("{", "").replace("}", "")
    text = text.replace("−", "-")          # unicode minus -> normal minus
    return text


def clean_text(text: str) -> str:
    """Full cleaning pipeline for one title or abstract."""
    text = remove_tags(text)
    text = simplify_latex(text)
    return SPACE_RE.sub(" ", text).strip()


def title_key(title: str) -> str:
    """Compare titles by letters and digits only: 's=7' and 's = 7' are the same."""
    return re.sub(r"[^a-z0-9]", "", title.lower())


def create_clean_table(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS papers_clean")
    conn.execute(
        """
        CREATE TABLE papers_clean (
            id              INTEGER PRIMARY KEY REFERENCES papers(id),
            title           TEXT NOT NULL,
            abstract        TEXT NOT NULL,
            year            INTEGER,
            citation_count  INTEGER,
            url             TEXT NOT NULL,
            topic           TEXT,
            word_count      INTEGER NOT NULL,
            is_usable       INTEGER NOT NULL,   -- 1 = use for search, 0 = skip
            skip_reason     TEXT                -- why is_usable = 0
        )
        """
    )


def clean_all(conn: sqlite3.Connection) -> dict:
    """Clean every paper and fill papers_clean. Returns summary counts."""
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, title, abstract, year, citation_count, url, topic "
        "FROM papers ORDER BY citation_count DESC"   # most cited first
    ).fetchall()

    create_clean_table(conn)
    seen_titles = set()
    counts = {"total": 0, "usable": 0, "too_short": 0, "duplicate_title": 0}

    for row in rows:
        title = clean_text(row["title"])
        abstract = clean_text(row["abstract"])
        word_count = len(abstract.split())
        key = title_key(title)

        skip_reason = None
        if word_count < MIN_WORDS:
            skip_reason = "too_short"
        elif key in seen_titles:
            skip_reason = "duplicate_title"   # a more cited copy is already kept
        seen_titles.add(key)

        conn.execute(
            "INSERT INTO papers_clean VALUES (?,?,?,?,?,?,?,?,?,?)",
            (row["id"], title, abstract, row["year"], row["citation_count"],
             row["url"], row["topic"], word_count,
             0 if skip_reason else 1, skip_reason),
        )
        counts["total"] += 1
        counts[skip_reason or "usable"] += 1

    conn.commit()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean papers.db into papers_clean")
    parser.add_argument("--db", default=DB_PATH)
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    c = clean_all(conn)

    print(f"Cleaned {c['total']} papers into table 'papers_clean':")
    print(f"  usable for search:   {c['usable']}")
    print(f"  too short (<{MIN_WORDS} words): {c['too_short']}")
    print(f"  duplicate titles:    {c['duplicate_title']}")

    print("\nExample (before -> after):")
    conn.row_factory = None
    example = conn.execute(
        "SELECT p.title, c.title FROM papers p JOIN papers_clean c ON p.id = c.id "
        "WHERE p.title LIKE '%$%' LIMIT 3"
    ).fetchall()
    for before, after in example:
        print(f"  BEFORE: {before}\n  AFTER:  {after}\n")
    conn.close()


if __name__ == "__main__":
    main()
