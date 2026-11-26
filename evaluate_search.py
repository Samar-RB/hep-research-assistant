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
    python evaluate_search.py
"""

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


METHODS = ["semantic", "keyword", "hybrid"]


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


def print_table(rows: list[dict], methods=METHODS) -> None:
    header = "".join(f"{m.capitalize():>10}" for m in methods)
    print(f"\n{'Question':<60}{header}")
    print("-" * (60 + 10 * len(methods)))
    for r in rows:
        print(f"{r['query'][:58]:<60}" + "".join(f"{r[m]:>10.0%}" for m in methods))
    print("-" * (60 + 10 * len(methods)))
    averages = "".join(f"{sum(r[m] for r in rows) / len(rows):>10.0%}" for m in methods)
    print(f"{'AVERAGE Precision@' + str(K):<60}{averages}")


def main() -> None:
    print("Loading search engines...")
    semantic, keyword, hybrid = build_searchers()
    searchers = {"semantic": semantic, "keyword": keyword, "hybrid": hybrid}
    print_table(evaluate(searchers))


if __name__ == "__main__":
    main()
