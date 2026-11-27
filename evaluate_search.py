"""
Step 4b - Evaluation: is semantic search really better than keyword search?
---------------------------------------------------------------------------
We ask questions in everyday language that AVOID the technical keyword
(e.g. "the particle that gives mass" instead of "Higgs").
A result counts as relevant if its title OR abstract contains one of the
expected terms. (Version 1 checked only the title, which was unfair: the CMS
Higgs discovery paper "Observation of a New Boson at a Mass of 125 GeV" has
no "Higgs" in its title.)

Metric: Precision@10 = how many of the top 10 results are relevant (0-100%).

This is a simple, transparent proxy for relevance, not a human judgement.

Usage:
    python evaluate_search.py      # compares every model that has embeddings
"""

import argparse
import os

from embed_papers import model_folder
from search import build_searchers

K = 10

# (question in plain language, title terms that make a result relevant)
TEST_QUERIES = [
    ("the particle that gives mass to other elementary particles",
     ["higgs"]),
    ("invisible matter that holds galaxies together",
     ["dark matter", "wimp", "axion"]),
    ("ghostly particles that change type while travelling long distances",
     ["neutrino"]),
    ("the hot dense state of matter that existed microseconds after the big bang",
     ["quark-gluon plasma", "quark gluon plasma", "qgp"]),
    ("teaching computers to recognise patterns in collision data",
     ["machine learning", "deep learning", "neural", "learning"]),
    ("measuring the age, expansion and contents of the universe",
     ["cosmolog", "planck", "wmap"]),
    ("silicon sensors that record charged particle tracks near the collision point",
     ["tracker", "tracking", "pixel", "vertex", "silicon"]),
    ("particles made of three quarks and how they are bound",
     ["baryon", "proton", "nucleon", "neutron"]),
]


MODELS_TO_COMPARE = {                       # model name -> short column label
    "all-MiniLM-L6-v2": "MiniLM",
    "BAAI/bge-small-en-v1.5": "BGE",
}


def is_relevant(paper: dict, terms: list[str]) -> bool:
    text = f"{paper['title']} {paper.get('abstract', '')}".lower()
    return any(term in text for term in terms)


def precision_at_k(results: list[dict], terms: list[str], k: int = K) -> float:
    if not results:
        return 0.0
    hits = sum(is_relevant(r, terms) for r in results[:k])
    return hits / k


def evaluate(searchers: dict, queries=TEST_QUERIES, k: int = K) -> list[dict]:
    rows = []
    for query, terms in queries:
        row = {"query": query}
        for name, searcher in searchers.items():
            row[name] = precision_at_k(searcher.search(query, k), terms, k)
        rows.append(row)
    return rows


def print_table(rows: list[dict], methods: list[str]) -> None:
    w = 12
    header = "".join(f"{m:>{w}}" for m in methods)
    print(f"\n{'Question':<52}{header}")
    print("-" * (52 + w * len(methods)))
    for r in rows:
        print(f"{r['query'][:50]:<52}" + "".join(f"{r[m]:>{w}.0%}" for m in methods))
    print("-" * (52 + w * len(methods)))
    averages = "".join(f"{sum(r[m] for r in rows) / len(rows):>{w}.0%}" for m in methods)
    print(f"{'AVERAGE Precision@' + str(K):<52}{averages}")


def build_all_searchers(models: dict = MODELS_TO_COMPARE) -> dict:
    """Keyword once, then semantic + hybrid for every model that has embeddings."""
    searchers = {}
    for model_name, label in models.items():
        if not os.path.exists(model_folder(model_name)):
            print(f"  (skipping {model_name}: run embed_papers.py --model {model_name} first)")
            continue
        print(f"  loading {model_name}...")
        semantic, keyword, hybrid = build_searchers(model_name)
        searchers.setdefault("Keyword", keyword)
        searchers[f"Sem-{label}"] = semantic
        searchers[f"Hyb-{label}"] = hybrid
    return searchers


def main() -> None:
    argparse.ArgumentParser(description="Compare search methods and models").parse_args()
    print("Loading search engines...")
    searchers = build_all_searchers()
    print_table(evaluate(searchers), list(searchers))


if __name__ == "__main__":
    main()
