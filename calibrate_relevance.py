"""
Calibrate the relevance guard
-----------------------------
How similar is the closest paper for questions that ARE about particle physics,
compared with questions that are NOT? The threshold should sit between the two.

Usage:
    python calibrate_relevance.py
"""

from evaluate_search import TEST_QUERIES
from search import MIN_RELEVANCE, best_match_score, build_searchers
from ui_helpers import EXAMPLE_QUESTIONS

ON_TOPIC = [q for q, _ in TEST_QUERIES] + EXAMPLE_QUESTIONS

OFF_TOPIC = [
    "What is the best recipe for chocolate cake?",
    "What will the weather be like in Paris tomorrow?",
    "Who won the football world cup?",
    "How do I learn to play the guitar?",
    "Which stocks should I buy this year?",
    "Write a poem about love",
    "What is the capital of Australia?",
    "How do I fix a flat bicycle tyre?",
    "Best pizza restaurants in Rome",
    "How to train a puppy to sit",
]


def score_all(semantic, questions):
    return [(best_match_score(semantic, q), q) for q in questions]


def suggest_threshold(on_scores: list[float], off_scores: list[float]) -> float | None:
    """Midpoint between the groups, or None if they overlap."""
    lowest_on, highest_off = min(on_scores), max(off_scores)
    if lowest_on <= highest_off:
        return None
    return round((lowest_on + highest_off) / 2, 3)


def main() -> None:
    print("Loading search engine...")
    semantic, _, _ = build_searchers()

    on = score_all(semantic, ON_TOPIC)
    off = score_all(semantic, OFF_TOPIC)

    print("\nON TOPIC (should be HIGH)")
    for score, q in sorted(on):
        print(f"  {score:.3f}  {q[:65]}")
    print("\nOFF TOPIC (should be LOW)")
    for score, q in sorted(off, reverse=True):
        print(f"  {score:.3f}  {q[:65]}")

    on_scores, off_scores = [s for s, _ in on], [s for s, _ in off]
    print(f"\nLowest on-topic score:   {min(on_scores):.3f}")
    print(f"Highest off-topic score: {max(off_scores):.3f}")
    threshold = suggest_threshold(on_scores, off_scores)
    if threshold is None:
        print("The groups OVERLAP: no single threshold separates them perfectly.")
    else:
        print(f"Suggested MIN_RELEVANCE: {threshold}   (current value: {MIN_RELEVANCE})")


if __name__ == "__main__":
    main()
