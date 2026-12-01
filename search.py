"""
Step 4 - Search
---------------
Three search engines over the same papers:

  SemanticSearcher  - search by MEANING (SBERT embeddings from Step 3)
  KeywordSearcher   - classic search by WORDS (BM25, the algorithm behind
                      many search engines), used as a baseline to compare against
  HybridSearcher    - combines both with Reciprocal Rank Fusion (the default)

Usage:
    python search.py                         # interactive: type questions
    python search.py "how was the Higgs boson discovered"
    python search.py "dark matter detection" --compare   # all three methods
    python search.py "dark matter detection" --mode semantic
    python search.py "neutrino mass" --from-year 2015
    python search.py "neutrino mass" --model all-MiniLM-L6-v2
"""

import argparse
import math
import re
import sqlite3
from collections import Counter, defaultdict

import numpy as np

from embed_papers import MODEL_NAME, load_embeddings, load_info, model_folder, query_prefix_for

DB_PATH = "papers.db"


# ---------------------------------------------------------------------------
# Shared: paper metadata in the same order as the embeddings
# ---------------------------------------------------------------------------
def load_metadata(conn: sqlite3.Connection, ids) -> list[dict]:
    """Return one dict per id, in exactly the same order as `ids`."""
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, title, abstract, year, citation_count, url FROM papers_clean"
    ).fetchall()
    by_id = {r["id"]: dict(r) for r in rows}
    return [by_id[int(i)] for i in ids]


def _top_k(scores: np.ndarray, papers: list[dict], k: int, from_year: int | None) -> list[dict]:
    """Pick the k best scores (optionally only papers from `from_year` onwards)."""
    scores = scores.astype(float).copy()
    if from_year is not None:
        too_old = np.array([(p["year"] or 0) < from_year for p in papers])
        scores[too_old] = -np.inf
    order = np.argsort(-scores)[:k]
    return [{**papers[i], "score": float(scores[i])} for i in order if np.isfinite(scores[i])]


# ---------------------------------------------------------------------------
# 1) Semantic search (by meaning)
# ---------------------------------------------------------------------------
class SemanticSearcher:
    def __init__(self, vectors: np.ndarray, papers: list[dict], model, query_prefix: str = ""):
        self.vectors = vectors            # normalized, one row per paper
        self.papers = papers              # metadata, same order as vectors
        self.model = model                # anything with SBERT-style .encode()
        self.query_prefix = query_prefix  # instruction some models expect before a question

    def scores(self, query: str) -> np.ndarray:
        query_vector = self.model.encode([self.query_prefix + query], normalize_embeddings=True)[0]
        return self.vectors @ np.asarray(query_vector, dtype=np.float32)   # cosine similarity

    def search(self, query: str, k: int = 10, from_year: int | None = None) -> list[dict]:
        return _top_k(self.scores(query), self.papers, k, from_year)


# ---------------------------------------------------------------------------
# 2) Keyword search (BM25 baseline)
# ---------------------------------------------------------------------------
STOPWORDS = set(
    "a an the of in on at to for from by with and or is are was were be been this that "
    "these those we our it its as into than then using use used how what which can".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class KeywordSearcher:
    """BM25: a paper scores high if it contains the query words often,
    especially rare words, and is not extremely long."""

    def __init__(self, papers: list[dict], k1: float = 1.5, b: float = 0.75):
        self.papers = papers
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)          # word -> [(paper index, count)]
        self.lengths = np.zeros(len(papers))
        for i, p in enumerate(papers):
            tokens = tokenize(f"{p['title']} {p['abstract']}")
            self.lengths[i] = len(tokens)
            for word, count in Counter(tokens).items():
                self.postings[word].append((i, count))
        self.avg_length = self.lengths.mean() if len(papers) else 0.0

    def idf(self, word: str) -> float:
        n = len(self.papers)
        df = len(self.postings.get(word, []))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.papers))
        for word in set(tokenize(query)):
            idf = self.idf(word)
            for i, tf in self.postings.get(word, []):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def search(self, query: str, k: int = 10, from_year: int | None = None) -> list[dict]:
        scores = self.scores(query)
        scores[scores == 0] = -np.inf               # no matching word at all -> not a result
        return _top_k(scores, self.papers, k, from_year)


# ---------------------------------------------------------------------------
# 3) Hybrid search (meaning + words) with Reciprocal Rank Fusion
# ---------------------------------------------------------------------------
def ranks(scores: np.ndarray) -> np.ndarray:
    """Rank of every paper: 1 = best score. Papers with no score get rank infinity."""
    order = np.argsort(-scores, kind="stable")
    result = np.empty(len(scores))
    result[order] = np.arange(1, len(scores) + 1)
    result[~np.isfinite(scores) | (scores <= 0)] = np.inf
    return result


class HybridSearcher:
    """Each paper gets  1/(60 + rank in semantic) + 1/(60 + rank in keyword).
    A paper ranked well by BOTH methods rises to the top. Uses only ranks,
    so the very different score scales (0-1 vs 0-20) do not matter."""

    RRF_K = 60   # standard constant from the original RRF paper

    def __init__(self, semantic: "SemanticSearcher", keyword: "KeywordSearcher"):
        self.semantic, self.keyword = semantic, keyword
        self.papers = semantic.papers

    def scores(self, query: str) -> np.ndarray:
        semantic_ranks = ranks(self.semantic.scores(query))
        keyword_ranks = ranks(self.keyword.scores(query))
        return 1 / (self.RRF_K + semantic_ranks) + 1 / (self.RRF_K + keyword_ranks)

    def search(self, query: str, k: int = 10, from_year: int | None = None) -> list[dict]:
        return _top_k(self.scores(query), self.papers, k, from_year)


# ---------------------------------------------------------------------------
# Relevance guard: is the question about anything in the collection at all?
# ---------------------------------------------------------------------------
# Lowest "meaning" similarity (BGE) of the best paper for a question to count as
# on topic. Calibrated with calibrate_relevance.py: 12 physics questions scored
# 0.676-0.867, 10 unrelated questions scored 0.465-0.563 -> midpoint 0.62.
MIN_RELEVANCE = 0.62


def best_match_score(semantic: "SemanticSearcher", query: str) -> float:
    """Similarity (0-1) between the question and the closest paper, by meaning."""
    return float(np.max(semantic.scores(query)))


def is_on_topic(semantic: "SemanticSearcher", query: str,
                threshold: float = MIN_RELEVANCE) -> bool:
    return best_match_score(semantic, query) >= threshold


# ---------------------------------------------------------------------------
# Building the searchers from the files of Steps 1-3
# ---------------------------------------------------------------------------
def build_searchers(model_name: str = MODEL_NAME, db_path: str = DB_PATH, model=None):
    folder = model_folder(model_name)
    vectors, ids = load_embeddings(folder)
    prefix = load_info(folder).get("query_prefix", query_prefix_for(model_name))
    conn = sqlite3.connect(db_path)
    usable = {r[0] for r in conn.execute("SELECT id FROM papers_clean WHERE is_usable = 1")}
    keep = [i for i, paper_id in enumerate(ids) if int(paper_id) in usable]
    vectors, ids = vectors[keep], [ids[i] for i in keep]   # drop papers flagged after embedding
    papers = load_metadata(conn, ids)
    conn.close()
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
    semantic = SemanticSearcher(vectors, papers, model, prefix)
    keyword = KeywordSearcher(papers)
    return semantic, keyword, HybridSearcher(semantic, keyword)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def print_results(title: str, results: list[dict]) -> None:
    print(f"\n{title}")
    if not results:
        print("  (no results)")
    for rank, r in enumerate(results, 1):
        print(f"  {rank:>2}. [{r['score']:.2f}] {r['title'][:80]} ({r['year']})")
        print(f"      {r['url']}")


def run_query(query, searchers, mode, k, from_year, compare):
    modes = ["hybrid", "semantic", "keyword"] if compare else [mode]
    for m in modes:
        print_results(f"{m.upper()} results for: {query}", searchers[m].search(query, k, from_year))


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the HEP papers")
    parser.add_argument("query", nargs="?", help="your question (leave empty for interactive mode)")
    parser.add_argument("-k", type=int, default=10, help="number of results")
    parser.add_argument("--from-year", type=int, default=None)
    parser.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default="hybrid")
    parser.add_argument("--compare", action="store_true", help="show all three methods")
    parser.add_argument("--model", default=MODEL_NAME, help="which embeddings to use")
    args = parser.parse_args()

    print(f"Loading search engine (model: {args.model})...")
    semantic, keyword, hybrid = build_searchers(args.model)
    searchers = {"semantic": semantic, "keyword": keyword, "hybrid": hybrid}
    print(f"Ready: {len(semantic.papers)} papers.")

    if args.query:
        run_query(args.query, searchers, args.mode, args.k, args.from_year, args.compare)
        return

    print("Type a question (or 'quit' to exit).")
    while True:
        query = input("\n> ").strip()
        if query.lower() in {"quit", "exit", "q"}:
            break
        if query:
            run_query(query, searchers, args.mode, args.k, args.from_year, args.compare)


if __name__ == "__main__":
    main()
