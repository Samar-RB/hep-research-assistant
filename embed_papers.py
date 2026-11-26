"""
Step 3 - Embeddings ("teaching the computer the meaning of each paper")
------------------------------------------------------------------------
Reads the usable papers from `papers_clean` (Step 2), turns each
"title + abstract" into a vector of numbers with SBERT, and saves:

    embeddings.npy        one row of numbers per paper (float32)
    embedding_ids.npy     the paper id for each row (same order)
    embeddings_info.json  which model was used, when, how many papers

Papers with similar meaning get vectors that point in a similar direction,
so later (Step 4) we can find the papers closest to a question.

Usage:
    python embed_papers.py            # embed all usable papers
    python embed_papers.py --check    # also print a quick sanity check
"""

import argparse
import json
import sqlite3
import time
from datetime import datetime, timezone

import numpy as np

DB_PATH = "papers.db"
MODEL_NAME = "all-MiniLM-L6-v2"   # small, fast on a normal laptop CPU, 384 numbers per text
BATCH_SIZE = 64

EMBEDDINGS_FILE = "embeddings.npy"
IDS_FILE = "embedding_ids.npy"
INFO_FILE = "embeddings_info.json"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_usable_papers(conn: sqlite3.Connection) -> list[dict]:
    """Only papers marked usable in Step 2, in a fixed order (by id)."""
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, title, abstract FROM papers_clean WHERE is_usable = 1 ORDER BY id"
    ).fetchall()
    return [dict(r) for r in rows]


def build_text(paper: dict) -> str:
    """The text the model reads: title first (most important), then abstract."""
    return f"{paper['title']}. {paper['abstract']}"


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
def compute_embeddings(model, texts: list[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
    """
    Encode texts into normalized vectors (length 1), so that later
    similarity = a simple dot product (cosine similarity).
    `model` is any object with an SBERT-style .encode() method.
    """
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def save_embeddings(vectors: np.ndarray, ids: list[int], model_name: str, folder: str = ".") -> None:
    np.save(f"{folder}/{EMBEDDINGS_FILE}", vectors)
    np.save(f"{folder}/{IDS_FILE}", np.asarray(ids, dtype=np.int64))
    info = {
        "model": model_name,
        "papers": len(ids),
        "dimensions": int(vectors.shape[1]),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(f"{folder}/{INFO_FILE}", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def load_embeddings(folder: str = ".") -> tuple[np.ndarray, np.ndarray]:
    vectors = np.load(f"{folder}/{EMBEDDINGS_FILE}")
    ids = np.load(f"{folder}/{IDS_FILE}")
    return vectors, ids


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
def most_similar(vectors: np.ndarray, index: int, k: int = 3) -> list[tuple[int, float]]:
    """Return the k rows most similar to row `index` (excluding itself)."""
    scores = vectors @ vectors[index]        # cosine similarity (vectors are normalized)
    scores[index] = -np.inf                  # do not return the paper itself
    best = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in best]


def print_sanity_check(conn: sqlite3.Connection, vectors: np.ndarray, ids: np.ndarray) -> None:
    """Show the 3 closest papers to a few famous ones. If the model works, they make sense."""
    titles = dict(conn.execute("SELECT id, title FROM papers_clean").fetchall())
    probes = conn.execute(
        "SELECT id FROM papers_clean WHERE is_usable = 1 "
        "ORDER BY citation_count DESC LIMIT 3"
    ).fetchall()
    position = {int(pid): row for row, pid in enumerate(ids)}

    print("\nSanity check - closest papers to the 3 most cited ones:")
    for (pid,) in probes:
        print(f"\n  PAPER: {titles[pid][:80]}")
        for row, score in most_similar(vectors, position[pid]):
            print(f"    {score:.2f}  {titles[int(ids[row])][:75]}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Create SBERT embeddings for the papers")
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--check", action="store_true", help="print a sanity check at the end")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    papers = load_usable_papers(conn)
    print(f"Loaded {len(papers)} usable papers from 'papers_clean'.")

    # imported here so the tests can run without loading the big model library
    from sentence_transformers import SentenceTransformer
    print(f"Loading model '{args.model}' (downloaded automatically the first time)...")
    model = SentenceTransformer(args.model)

    start = time.time()
    vectors = compute_embeddings(model, [build_text(p) for p in papers])
    ids = [p["id"] for p in papers]
    save_embeddings(vectors, ids, args.model)

    print(f"\nDone in {time.time() - start:.0f}s: {vectors.shape[0]} papers x "
          f"{vectors.shape[1]} numbers each, saved to '{EMBEDDINGS_FILE}'.")

    if args.check:
        print_sanity_check(conn, vectors, np.asarray(ids))
    conn.close()


if __name__ == "__main__":
    main()
