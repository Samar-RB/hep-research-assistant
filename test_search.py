"""Unit tests for Step 4 (no model download needed)."""

import numpy as np

from evaluate_search import evaluate, is_relevant, precision_at_k
from search import HybridSearcher, KeywordSearcher, SemanticSearcher, ranks, tokenize

PAPERS = [
    {"id": 1, "title": "Higgs boson discovery", "abstract": "a new boson at 125 GeV",
     "year": 2012, "citation_count": 100, "url": "u1"},
    {"id": 2, "title": "Dark matter search", "abstract": "wimp detection underground",
     "year": 2018, "citation_count": 50, "url": "u2"},
    {"id": 3, "title": "Neutrino oscillations", "abstract": "neutrino mass and mixing neutrino",
     "year": 1998, "citation_count": 70, "url": "u3"},
]


class FakeModel:
    """Maps words to fixed directions, so meaning-like matching can be tested."""
    WORDS = {"mass": 0, "higgs": 0, "invisible": 1, "dark": 1, "ghost": 2, "neutrino": 2}

    def encode(self, texts, normalize_embeddings=False, **kwargs):
        out = []
        for t in texts:
            v = np.full(3, 0.01)
            for w in t.lower().split():
                if w in self.WORDS:
                    v[self.WORDS[w]] += 1
            out.append(v / np.linalg.norm(v) if normalize_embeddings else v)
        return np.array(out)


def make_semantic():
    vectors = np.eye(3, dtype=np.float32)   # paper i points in direction i
    return SemanticSearcher(vectors, PAPERS, FakeModel())


# ---------- semantic ----------
def test_semantic_finds_paper_by_meaning():
    results = make_semantic().search("ghost particles", k=1)
    assert results[0]["id"] == 3


def test_semantic_results_are_sorted_and_limited():
    results = make_semantic().search("invisible mass", k=2)
    assert len(results) == 2
    assert results[0]["score"] >= results[1]["score"]


def test_from_year_filter():
    results = make_semantic().search("mass", k=3, from_year=2015)
    assert [r["id"] for r in results] == [2]


# ---------- keyword (BM25) ----------
def test_tokenize_removes_stopwords_and_lowercases():
    assert tokenize("The Higgs boson, at the LHC!") == ["higgs", "boson", "lhc"]


def test_bm25_finds_exact_words():
    results = KeywordSearcher(PAPERS).search("neutrino mixing", k=3)
    assert results[0]["id"] == 3


def test_bm25_returns_nothing_without_matching_words():
    assert KeywordSearcher(PAPERS).search("ghostly particles", k=3) == []


def test_bm25_rare_words_count_more():
    ks = KeywordSearcher(PAPERS + [dict(PAPERS[0], id=4, title="boson boson", abstract="x")])
    assert ks.idf("wimp") > ks.idf("boson")


# ---------- evaluation ----------
def test_is_relevant_checks_title_and_abstract():
    assert is_relevant({"title": "Search for the Higgs Boson", "abstract": ""}, ["higgs"])
    # CMS discovery paper: no "Higgs" in the title, but in the abstract
    assert is_relevant({"title": "Observation of a New Boson at 125 GeV",
                        "abstract": "results of searches for the standard model Higgs"}, ["higgs"])
    assert not is_relevant({"title": "Dark matter", "abstract": "wimps"}, ["higgs"])


def test_precision():
    results = [{"title": "Higgs A", "abstract": ""}, {"title": "Other", "abstract": ""}]
    assert precision_at_k(results, ["higgs"], k=2) == 0.5
    assert precision_at_k([], ["higgs"], k=2) == 0.0


def test_evaluate_semantic_beats_keyword_on_paraphrase():
    searchers = {"semantic": make_semantic(), "keyword": KeywordSearcher(PAPERS)}
    rows = evaluate(searchers, queries=[("ghost particles", ["neutrino"])], k=1)
    assert rows[0]["semantic"] == 1.0
    assert rows[0]["keyword"] == 0.0


# ---------- hybrid ----------
def test_ranks():
    r = ranks(np.array([0.2, 0.9, 0.0, 0.5]))
    assert list(r[[1, 3, 0]]) == [1, 2, 3]
    assert r[2] == np.inf                    # zero score -> not ranked


def test_hybrid_prefers_papers_found_by_both_methods():
    hybrid = HybridSearcher(make_semantic(), KeywordSearcher(PAPERS))
    # semantic likes paper 3 (neutrino); keyword also matches "neutrino" -> paper 3 wins
    assert hybrid.search("neutrino ghost", k=1)[0]["id"] == 3


def test_hybrid_still_works_when_keyword_finds_nothing():
    hybrid = HybridSearcher(make_semantic(), KeywordSearcher(PAPERS))
    results = hybrid.search("ghost", k=1)    # no keyword match at all
    assert results[0]["id"] == 3


class RecordingModel(FakeModel):
    def encode(self, texts, **kwargs):
        self.last = texts
        return super().encode(texts, **kwargs)


def test_query_prefix_is_added_to_the_question_only():
    model = RecordingModel()
    searcher = SemanticSearcher(np.eye(3, dtype=np.float32), PAPERS, model, query_prefix="Q: ")
    searcher.search("ghost", k=1)
    assert model.last == ["Q: ghost"]


# ---------- relevance guard ----------
def test_relevance_guard():
    from search import best_match_score, is_on_topic
    semantic = make_semantic()
    # "ghost" points exactly at paper 3 -> high similarity
    assert best_match_score(semantic, "ghost") > 0.9
    assert is_on_topic(semantic, "ghost", threshold=0.5)
    # words the fake model does not know -> almost no similarity
    assert not is_on_topic(semantic, "chocolate cake", threshold=0.9)


def test_calibration_threshold():
    from calibrate_relevance import suggest_threshold
    assert suggest_threshold([0.7, 0.8], [0.3, 0.5]) == 0.6
    assert suggest_threshold([0.4, 0.8], [0.3, 0.5]) is None     # overlapping groups


def test_build_searchers_skips_papers_flagged_after_embedding(tmp_path, monkeypatch):
    """Re-running clean_data can flag more duplicates; search must drop them
    without computing new embeddings."""
    import sqlite3

    import search
    from embed_papers import save_embeddings

    db = tmp_path / "papers.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE papers_clean (id INTEGER, title TEXT, abstract TEXT, year INTEGER,"
                 " citation_count INTEGER, url TEXT, is_usable INTEGER)")
    for p in PAPERS:
        usable = 0 if p["id"] == 2 else 1          # paper 2 became a duplicate
        conn.execute("INSERT INTO papers_clean VALUES (?,?,?,?,?,?,?)",
                     (p["id"], p["title"], p["abstract"], p["year"], p["citation_count"],
                      p["url"], usable))
    conn.commit()
    conn.close()

    folder = save_embeddings(np.eye(3, dtype=np.float32), [1, 2, 3], "fake",
                             folder=str(tmp_path / "emb"))
    monkeypatch.setattr(search, "model_folder", lambda name: folder)

    semantic, keyword, _ = search.build_searchers("fake", str(db), model=FakeModel())
    assert [p["id"] for p in semantic.papers] == [1, 3]
    assert semantic.vectors.shape == (2, 3)
    assert [p["id"] for p in keyword.papers] == [1, 3]
