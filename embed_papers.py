"""
Step 3 - Embeddings ("teaching the computer the meaning of each paper")
------------------------------------------------------------------------
Reads the usable papers from `papers_clean` (Step 2), turns each
"title + abstract" into a vector of numbers with SBERT, and saves them
in a separate folder per model, so different models can be compared:

    embeddings/<model>/embeddings.npy        one row of numbers per paper (float32)
    embeddings/<model>/embedding_ids.npy     the paper id for each row (same order)
    embeddings/<model>/embeddings_info.json  model, date, number of papers, query prefix

Papers with similar meaning get vectors that point in a similar direction,
so later (Step 4) we can find the papers closest to a question.

Usage:
    python embed_papers.py --check                             # default model (BGE)
    python embed_papers.py --model all-MiniLM-L6-v2 --check    # smaller baseline model
"""

import argparse
import json
import os
import sqlite3
import time
from datetime import datetime, timezone

import numpy as np

DB_PATH = "papers.db"
# Default model. Chosen after evaluation (Step 4): BGE reached 65% Precision@10
# vs 52% for all-MiniLM-L6-v2 on plain-language questions.
MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 64
MAX_SEQ_LENGTH = 256              # max tokens read per paper (covers most abstracts)

# Some models are trained to expect an instruction before a SEARCH QUESTION
# (never before the papers themselves).
MODELS = {
    "all-MiniLM-L6-v2": {"query_prefix": ""},
    "BAAI/bge-small-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: ",
    },
}

EMBEDDINGS_ROOT = "embeddings"
EMBEDDINGS_FILE = "embeddings.npy"
IDS_FILE = "embedding_ids.npy"
INFO_FILE = "embeddings_info.json"


def model_folder(model_name: str, root: str = EMBEDDINGS_ROOT) -> str:
    """embeddings/BAAI__bge-small-en-v1.5  ("/" is not allowed in folder names)"""
    return os.path.join(root, model_name.replace("/", "__"))


def query_prefix_for(model_name: str) -> str:
    return MODELS.get(model_name, {}).get("query_prefix", "")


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


def save_embeddings(vectors: np.ndarray, ids: list[int], model_name: str,
                    folder: str | None = None) -> str:
    folder = folder or model_folder(model_name)
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, EMBEDDINGS_FILE), vectors)
    np.save(os.path.join(folder, IDS_FILE), np.asarray(ids, dtype=np.int64))
    info = {
        "model": model_name,
        "papers": len(ids),
        "dimensions": int(vectors.shape[1]),
        "query_prefix": query_prefix_for(model_name),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(folder, INFO_FILE), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return folder


def load_embeddings(folder: str) -> tuple[np.ndarray, np.ndarray]:
    vectors = np.load(os.path.join(folder, EMBEDDINGS_FILE))
    ids = np.load(os.path.join(folder, IDS_FILE))
    return vectors, ids


def load_info(folder: str) -> dict:
    with open(os.path.join(folder, INFO_FILE), encoding="utf-8") as f:
        return json.load(f)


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
    model.max_seq_length = min(model.max_seq_length, MAX_SEQ_LENGTH)

    start = time.time()
    vectors = compute_embeddings(model, [build_text(p) for p in papers])
    ids = [p["id"] for p in papers]
    folder = save_embeddings(vectors, ids, args.model)

    print(f"\nDone in {time.time() - start:.0f}s: {vectors.shape[0]} papers x "
          f"{vectors.shape[1]} numbers each, saved to '{folder}'.")

    if args.check:
        print_sanity_check(conn, vectors, np.asarray(ids))
    conn.close()


if __name__ == "__main__":
    main()
