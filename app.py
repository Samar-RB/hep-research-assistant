"""
Step 6 - Web app
----------------
A website on top of Steps 4 and 5.

Usage:
    streamlit run app.py
Then the browser opens at http://localhost:8501
"""

import requests
import streamlit as st

from faithfulness import CHECK_MAX_TOKENS, check_answer, summary
from rag import (LLM_MODEL, OllamaNotRunning, RateLimited, answer_question, ask_api,
                 ask_ollama)
from search import build_searchers, is_on_topic
from ui_helpers import (ANSWERS_PER_VISITOR, EXAMPLE_QUESTIONS, DailyLimiter,
                        YearFilteredSearcher, answers_left, latex_for_markdown, llm_settings,
                        ollama_status, paper_html, validate_question)
from ui_style import CSS, EVENT_DISPLAY_SVG

GITHUB_URL = "https://github.com/Samar-RB/hep-research-assistant"

st.set_page_config(page_title="HEP Research Assistant", page_icon="⚛️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Loading (cached: done once, shared by all visitors)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the papers and the search models...")
def load_searchers():
    semantic, keyword, hybrid = build_searchers()
    return {"Hybrid": hybrid, "Meaning only": semantic, "Keywords only": keyword}


@st.cache_resource
def daily_limiter():
    """One counter shared by all visitors of the website."""
    return DailyLimiter()


def read_secrets() -> dict:
    """Secrets exist only on the public website (or if you create them yourself)."""
    try:
        return dict(st.secrets)
    except Exception:
        return {}


searchers = load_searchers()
papers = searchers["Hybrid"].papers
years = [p["year"] for p in papers if p["year"]]
settings = llm_settings(read_secrets())
if "answers_used" not in st.session_state:
    st.session_state.answers_used = 0
if "question" not in st.session_state:
    st.session_state.question = ""


# ---------------------------------------------------------------------------
# Answer generator: online API on the public site, Ollama on your computer
# ---------------------------------------------------------------------------
if settings["backend"] == "api":
    answers_available = True
    llm = lambda prompt: ask_api(prompt, settings["api_key"], settings["model"], settings["base_url"])
    checker = lambda prompt, system: ask_api(prompt, settings["api_key"], settings["check_model"],
                                             settings["base_url"], system=system,
                                             max_tokens=CHECK_MAX_TOKENS)

    def current_model_note() -> str:
        left = answers_left(st.session_state.answers_used, daily_limiter().remaining())
        return f"Answers are written by {settings['model']}. You can ask for {left} more today."
    model_note = current_model_note()
else:
    answers_available, ollama_message = ollama_status(LLM_MODEL)
    llm = lambda prompt: ask_ollama(prompt, model=LLM_MODEL)
    checker = lambda prompt, system: ask_ollama(prompt, model=LLM_MODEL, system=system)
    model_note = (f"Answers are written by {LLM_MODEL}, running on this computer with Ollama."
                  if answers_available else ollama_message)


# ---------------------------------------------------------------------------
# Sidebar: how it works
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### How it works")
    st.markdown(
        f"1. **{len(papers):,} papers** were collected from INSPIRE-HEP, the main "
        "database of particle-physics research, and their text was cleaned.\n"
        "2. **Search** combines meaning (BGE embeddings) with keywords (BM25).\n"
        "3. **Answers** are written by a language model that may use only the "
        "5 papers found, and must cite them.\n"
        "4. **Every sentence is checked** against the paper it cites, "
        "and problems are shown under the answer."
    )
    st.markdown("### How well it works")
    st.markdown(
        "On 8 test questions written in everyday language, 65% of the top 10 "
        "results were on topic, up from 28% in the first version."
    )
    st.markdown("### Answer generator")
    model_note_slot = st.empty()      # filled at the end, so the counter is never one step behind
    model_note_slot.markdown(model_note)
    st.markdown(f"[Source code and evaluation on GitHub]({GITHUB_URL})")


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
text_col, art_col = st.columns([3, 2], vertical_alignment="center")
with text_col:
    st.markdown(
        '<div class="hero"><h1>HEP Research Assistant</h1>'
        "<p>Ask about particle physics in plain words. "
        "Answers come only from real research papers, with sources.</p></div>",
        unsafe_allow_html=True,
    )
with art_col:
    st.markdown(EVENT_DISPLAY_SVG, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Question
# ---------------------------------------------------------------------------
st.markdown('<p class="examples-label">Try a question</p>', unsafe_allow_html=True)
example_cols = st.columns(len(EXAMPLE_QUESTIONS))
for i, (col, example) in enumerate(zip(example_cols, EXAMPLE_QUESTIONS)):
    if col.button(example, key=f"example_{i}", use_container_width=True):
        st.session_state.question = example

question = st.text_input("Your question", key="question",
                         placeholder="How was the Higgs boson discovered?")

find_col, answer_col, _ = st.columns([1.1, 1.5, 3])
do_search = find_col.button("Find papers", type="primary", use_container_width=True)
do_answer = answer_col.button("Answer with sources", use_container_width=True,
                              disabled=not answers_available,
                              help=None if answers_available else model_note)

with st.expander("Search settings", expanded=True):
    method = st.radio("Search by", list(searchers), horizontal=True,
                      help="Hybrid combines meaning and keywords. It gave the most reliable answers.")
    k = st.slider("Number of papers to show", 5, 20, 10)
    from_year = st.slider("Only papers from", min(years), max(years), min(years))
    from_year = None if from_year == min(years) else from_year

searcher = searchers[method]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def section(title: str, note: str = "") -> None:
    st.markdown(f'<h2 class="section">{title}</h2>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<p class="section-note">{note}</p>', unsafe_allow_html=True)


def show_check(check: dict) -> None:
    """Show which sentences the cited papers do not fully support."""
    counts = summary(check)
    checked = counts["supported"] + counts["partly"] + counts["unsupported"]
    section("Source check",
            "Each sentence was compared with the abstract it cites, or with all five "
            "abstracts if it has no citation. The check is done by a language model too, "
            "so it can also be wrong.")
    if checked:
        note = f"{counts['supported']} of {checked} sentences are fully supported."
    else:
        note = "No sentence could be checked."
    if counts["unchecked"]:
        note += f" {counts['unchecked']} got no verdict."
    st.markdown(note)
    labels = {"partly": "Partly supported", "unsupported": "Not supported"}
    for item in check["sentences"]:
        if item["verdict"] in labels:
            label = labels[item["verdict"]] + ("" if item["cited"] else " (no citation)")
            with st.container(key=f"flag-{item['verdict']}-{item['id']}"):
                st.markdown(f"**{label}:** {latex_for_markdown(item['text'])}")
                if item["missing"]:
                    st.caption("Not found in the source: " + "; ".join(item["missing"]))
                if item["reason"]:
                    st.caption(item["reason"])


def show_papers(results: list[dict], cited: list[int] | None = None) -> None:
    rows = "".join(paper_html(p, n, bool(cited and n in cited)) for n, p in enumerate(results, 1))
    st.markdown(rows, unsafe_allow_html=True)


valid, problem = validate_question(question)

if (do_search or do_answer) and not valid:
    st.info(problem)

elif (do_search or do_answer) and not is_on_topic(searchers["Meaning only"], question):
    section("This question is outside the collection",
            "The papers here are about particle physics, such as the Higgs boson, dark matter, "
            "neutrinos, detectors and machine learning in physics. "
            "Try one of the example questions above.")

elif do_search:
    results = searcher.search(question, k, from_year)
    if not results:
        section("No papers found",
                "Try different words, or switch the search to Meaning only in the settings.")
    else:
        section(f"{len(results)} papers found", "Ordered from most to least relevant.")
        show_papers(results)

elif do_answer:
    # Safety limits apply only to the public website (online API)
    if settings["backend"] == "api":
        if st.session_state.answers_used >= ANSWERS_PER_VISITOR:
            st.warning("You have used all answers for this visit. Find papers still works.")
            st.stop()
        if not daily_limiter().try_use():
            st.warning("Today's answer limit for this free demo is reached. "
                       "Come back tomorrow, or use Find papers.")
            st.stop()
        st.session_state.answers_used += 1
        model_note_slot.markdown(current_model_note())   # show the new number right away

    with st.spinner("Reading the 5 most relevant papers and writing an answer..."):
        try:
            result = answer_question(question, YearFilteredSearcher(searcher, from_year), llm=llm)
        except RateLimited as error:
            st.warning(f"{error} Find papers still works.")
            st.stop()
        except (OllamaNotRunning, RuntimeError, requests.RequestException) as error:
            st.error(f"No answer was written: {error}")
            st.stop()

    section("Answer", "Written only from the sources below. Check the original papers for details.")
    with st.container(key="answer"):
        st.markdown(latex_for_markdown(result["answer"]))
    if result["invalid"]:
        st.warning(f"The answer cites sources that do not exist: {result['invalid']}. "
                   "Treat those parts with care.")

    # Step 7: check every cited sentence against the abstract it cites
    try:
        with st.spinner("Checking every sentence against the paper it cites..."):
            check = check_answer(result["answer"], result["sources"], checker)
    except (RateLimited, OllamaNotRunning, RuntimeError, requests.RequestException):
        check = None
        st.info("The source check could not run right now. Compare the answer with the papers below.")
    if check:
        show_check(check)

    section("Sources", "Numbers match the citations in the answer.")
    show_papers(result["sources"], result["cited"])

