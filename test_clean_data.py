"""Unit tests for Step 2 (no internet needed). Run with:  pytest -v"""

from clean_data import clean_all, clean_text, remove_tags, simplify_latex
from fetch_papers import create_database, save_paper
from inspect_data import build_report


# ---------- text cleaning ----------
def test_remove_mathml_tags():
    assert "mu" in remove_tags("<mml:mi>mu</mml:mi>")
    assert "<" not in remove_tags("<mml:mrow><mml:mi>x</mml:mi></mml:mrow>")


def test_greek_letters_become_words():
    assert clean_text(r"$J/\psi$ Suppression") == "J/psi Suppression"


def test_symbols_are_replaced():
    assert clean_text(r"$\mu \to e\gamma$") == "mu -> e gamma"
    assert clean_text(r"$\nu_\mu$") == "nu_mu"
    assert clean_text(r"$\pm$ 5") == "+- 5"


def test_formatting_commands_are_removed():
    assert clean_text(r"$\sqrt{s}= 13\,\mathrm{TeV}$") == "sqrt s= 13 TeV"


def test_phantom_and_rule_are_removed_completely():
    assert clean_text(r"a\phantom{xx}b\rule{1pt}{2pt}c") == "a b c"


def test_unicode_minus_and_braces():
    assert clean_text("$^{−1}$") == "^-1"


def test_plain_text_is_unchanged():
    text = "Dark matter search at the LHC."
    assert clean_text(text) == text


def test_simplify_latex_keeps_normal_text():
    assert "neutrino" in simplify_latex("the neutrino mass")


# ---------- full cleaning on a small database ----------
def make_paper(pid, title, abstract, citations=0):
    return {"id": pid, "title": title, "abstract": abstract, "year": 2020,
            "citation_count": citations, "arxiv_id": None,
            "url": f"https://inspirehep.net/literature/{pid}",
            "topic": "t", "fetched_at": "now"}


LONG = "word " * 30


def test_clean_all_flags_short_and_duplicates():
    conn = create_database(":memory:")
    save_paper(conn, make_paper(1, "Same Title", LONG, citations=100))
    save_paper(conn, make_paper(2, "same title", LONG, citations=5))     # duplicate
    save_paper(conn, make_paper(3, "Short one", "too short abstract"))  # too short
    save_paper(conn, make_paper(4, r"$\mu$ decay", LONG))               # usable

    counts = clean_all(conn)
    assert counts == {"total": 4, "usable": 2, "too_short": 1, "duplicate_title": 1}

    rows = dict(conn.execute("SELECT id, is_usable FROM papers_clean").fetchall())
    assert rows[1] == 1   # most cited copy is kept
    assert rows[2] == 0   # less cited duplicate is skipped
    assert conn.execute("SELECT title FROM papers_clean WHERE id=4").fetchone()[0] == "mu decay"


def test_raw_table_is_not_modified():
    conn = create_database(":memory:")
    save_paper(conn, make_paper(1, r"$\mu$ decay", LONG))
    clean_all(conn)
    assert conn.execute("SELECT title FROM papers WHERE id=1").fetchone()[0] == r"$\mu$ decay"


# ---------- report ----------
def test_report_counts():
    papers = [
        {"title": r"$\mu$", "abstract": LONG, "year": 2015, "citation_count": 3,
         "arxiv_id": None, "topic": "a"},
        {"title": "B", "abstract": "short", "year": None, "citation_count": 9,
         "arxiv_id": "1", "topic": "b"},
    ]
    r = build_report(papers)
    assert r["total"] == 2
    assert r["short_abstracts"] == 1
    assert r["latex_titles"] == 1
    assert r["missing_year"] == 1
    assert r["top_cited"][0]["title"] == "B"


def test_math_inequalities_are_not_treated_as_tags():
    text = "range 0.5<pT<20 GeV and 2<y<4.5 here"
    assert clean_text(text) == text


def test_long_mathml_tag_with_attributes_is_removed():
    text = 'the standard <math altimg="si238.svg" display="inline">x</math> model'
    assert clean_text(text) == "the standard x model"


def test_latex_escapes_and_accents():
    assert clean_text(r'Schr\"odinger and Sj\"ostrand') == "Schrodinger and Sjostrand"
    assert clean_text(r"only about 20\%") == "only about 20%"
    assert clean_text(r"\((q q)\)") == "((q q))"


def test_latex_non_breaking_space():
    assert clean_text(r"$\sqrt{s}=7$~TeV and 3.3~pb") == "sqrt s=7 TeV and 3.3 pb"


def test_titles_differing_only_in_spaces_are_duplicates():
    from clean_data import title_key
    a = "Measurements ... at sqrt s=7 and 8 TeV"
    b = "Measurements ... at sqrt s = 7 and 8 TeV"
    assert title_key(a) == title_key(b)
    assert title_key("Higgs boson mass") != title_key("Higgs boson width")
