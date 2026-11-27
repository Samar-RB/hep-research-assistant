"""Unit tests for Step 3. They use a tiny fake model, so no download is needed."""

import json
import os

import numpy as np

from clean_data import clean_all
from embed_papers import (build_text, compute_embeddings, load_embeddings, load_info,
                          load_usable_papers, model_folder, most_similar,
                          query_prefix_for, save_embeddings)
from fetch_papers import create_database, save_paper


class FakeModel:
    """Behaves like SentenceTransformer.encode: one vector per text."""
    def encode(self, texts, normalize_embeddings=False, **kwargs):
        vectors = np.array([[len(t), t.count("a") + 1, 1.0] for t in texts], dtype=float)
        if normalize_embeddings:
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors


LONG = "word " * 30


def make_paper(pid, title, abstract=LONG, citations=0):
    return {"id": pid, "title": title, "abstract": abstract, "year": 2020,
            "citation_count": citations, "arxiv_id": None,
            "url": f"https://inspirehep.net/literature/{pid}",
            "topic": "t", "fetched_at": "now"}


def test_only_usable_papers_are_loaded_in_id_order():
    conn = create_database(":memory:")
    save_paper(conn, make_paper(3, "Third"))
    save_paper(conn, make_paper(1, "First"))
    save_paper(conn, make_paper(2, "Too short", abstract="short"))   # not usable
    clean_all(conn)
    papers = load_usable_papers(conn)
    assert [p["id"] for p in papers] == [1, 3]


def test_build_text_puts_title_first():
    assert build_text({"title": "Higgs", "abstract": "We found it."}) == "Higgs. We found it."


def test_embeddings_are_normalized_float32():
    vectors = compute_embeddings(FakeModel(), ["abc", "a longer text"])
    assert vectors.dtype == np.float32
    assert vectors.shape == (2, 3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_save_and_load_roundtrip(tmp_path):
    vectors = compute_embeddings(FakeModel(), ["abc", "def", "ghi"])
    save_embeddings(vectors, [10, 20, 30], "fake-model", folder=str(tmp_path))

    loaded_vectors, loaded_ids = load_embeddings(folder=str(tmp_path))
    assert np.array_equal(loaded_vectors, vectors)
    assert list(loaded_ids) == [10, 20, 30]

    info = load_info(str(tmp_path))
    assert info == json.loads((tmp_path / "embeddings_info.json").read_text())
    assert info["model"] == "fake-model"
    assert info["query_prefix"] == ""
    assert info["papers"] == 3
    assert info["dimensions"] == 3


def test_most_similar_excludes_itself_and_ranks_correctly():
    vectors = np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    result = most_similar(vectors, index=0, k=2)
    assert [row for row, _ in result] == [1, 2]   # row 1 is closest, never row 0 itself
    assert result[0][1] > result[1][1]


def test_each_model_gets_its_own_folder():
    assert model_folder("all-MiniLM-L6-v2", root="emb") == os.path.join("emb", "all-MiniLM-L6-v2")
    assert "BAAI__bge-small-en-v1.5" in model_folder("BAAI/bge-small-en-v1.5")


def test_save_creates_the_model_folder(tmp_path):
    folder = str(tmp_path / "new" / "model")
    vectors = compute_embeddings(FakeModel(), ["abc"])
    assert save_embeddings(vectors, [1], "BAAI/bge-small-en-v1.5", folder=folder) == folder
    assert load_info(folder)["query_prefix"].startswith("Represent this sentence")


def test_query_prefix_only_for_models_that_need_it():
    assert query_prefix_for("all-MiniLM-L6-v2") == ""
    assert query_prefix_for("BAAI/bge-small-en-v1.5") != ""
    assert query_prefix_for("unknown/model") == ""
