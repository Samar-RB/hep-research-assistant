"""
Step 6 - Web app
----------------
A simple website on top of Steps 4 and 5.

Usage:
    streamlit run app.py
Then the browser opens at http://localhost:8501
"""

import requests
import streamlit as st

from rag import (LLM_MODEL, OllamaNotRunning, RateLimited, answer_question, ask_api,
                 ask_ollama)
from search import build_searchers
from ui_helpers import (ANSWERS_PER_VISITOR, EXAMPLE_QUESTIONS, DailyLimiter,
                        YearFilteredSearcher, llm_settings, ollama_status, paper_meta_line,
                        short_abstract, validate_question)

st.set_page_config(page_title="HEP Research Assistant", page_icon="🔬", layout="wide")


# ---------------------------------------------------------------------------
# Load the search engines once (cached between clicks)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the search engine (first time only)...")
def load_searchers():
    semantic, keyword, hybrid = build_searchers()
    return {"Hybrid": hybrid, "Semantic": semantic, "Keyword": keyword}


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
settings = llm_settings(read_secrets())
if "answers_used" not in st.session_state:
    st.session_state.answers_used = 0
papers = searchers["Hybrid"].papers
years = [p["year"] for p in papers if p["year"]]


# ---------------------------------------------------------------------------
# Sidebar: settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    method = st.radio(
        "Search method",
        list(searchers),
        help="Hybrid combines meaning (BGE embeddings) and keywords (BM25).",
    )
    k = st.slider("Number of results", 5, 20, 10)
    from_year = st.slider("Papers from year", min(years), max(years), min(years))
    from_year = None if from_year == min(years) else from_year

    st.divider()
    st.subheader("✍️ Answer generator")
    if settings["backend"] == "api":
        ok = True
        llm = lambda prompt: ask_api(prompt, settings["api_key"],
                                     settings["model"], settings["base_url"])
        left = ANSWERS_PER_VISITOR - st.session_state.answers_used
        st.success(f"Online model: {settings['model']}")
        st.caption(f"Free demo: {max(left, 0)} answers left for you today.")
    else:
        llm_model = st.text_input("Ollama model", LLM_MODEL)
        ok, message = ollama_status(llm_model)
        (st.success if ok else st.warning)(message)
        llm = lambda prompt: ask_ollama(prompt, model=llm_model)

    st.divider()
    st.caption(
        f"**{len(papers):,} papers** from INSPIRE-HEP  \n"
        "Embeddings: BAAI/bge-small-en-v1.5  \n"
        "Precision@10 on test questions: 65%"
    )


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("🔬 HEP Research Assistant")
st.write(
    "Ask a question about particle physics in plain language. "
    "**Search** finds the most relevant papers; **Explain** writes a short answer "
    "using only those papers, with numbered sources."
)

if "question" not in st.session_state:
    st.session_state.question = ""

st.write("Try an example:")
columns = st.columns(len(EXAMPLE_QUESTIONS))
for column, example in zip(columns, EXAMPLE_QUESTIONS):
    if column.button(example, use_container_width=True):
        st.session_state.question = example

question = st.text_input("Your question", key="question",
                         placeholder="e.g. How was the Higgs boson discovered?")
search_clicked, explain_clicked = st.columns([1, 1, 4])[:2]
do_search = search_clicked.button("🔍 Search", type="primary", use_container_width=True)
do_explain = explain_clicked.button("✍️ Explain", use_container_width=True, disabled=not ok)

searcher = searchers[method]


def show_papers(results: list[dict], cited: list[int] | None = None) -> None:
    for n, paper in enumerate(results, 1):
        star = "⭐ " if cited and n in cited else ""
        with st.container(border=True):
            st.markdown(f"**{star}[{n}] [{paper['title']}]({paper['url']})**")
            st.caption(paper_meta_line(paper))
            with st.expander(short_abstract(paper["abstract"], 200)):
                st.write(paper["abstract"])


valid, problem = validate_question(question)

if (do_search or do_explain) and not valid:
    st.info(problem)

elif do_search:
    results = searcher.search(question, k, from_year)
    st.subheader(f"📚 {len(results)} papers ({method} search)")
    if not results:
        st.info("No papers found. Try other words or the Semantic method.")
    show_papers(results)

elif do_explain:
    # Safety limits apply only to the public website (online API)
    if settings["backend"] == "api":
        if st.session_state.answers_used >= ANSWERS_PER_VISITOR:
            st.warning("You have used all free answers for this visit. "
                       "Search still works without limits.")
            st.stop()
        if not daily_limiter().try_use():
            st.warning("The free daily answer limit of this demo is reached. "
                       "Please come back tomorrow. Search still works.")
            st.stop()
        st.session_state.answers_used += 1

    rag_searcher = YearFilteredSearcher(searcher, from_year)
    with st.spinner("Reading the 5 most relevant papers and writing an answer..."):
        try:
            result = answer_question(question, rag_searcher, llm=llm)
        except RateLimited as error:
            st.warning(f"{error} Search still works.")
            st.stop()
        except (OllamaNotRunning, RuntimeError, requests.RequestException) as error:
            st.error(f"Could not generate an answer: {error}")
            st.stop()

    st.subheader("✍️ Answer")
    with st.container(border=True):
        st.markdown(result["answer"])
    if result["invalid"]:
        st.warning(f"The model cited sources that do not exist: {result['invalid']}")
    st.caption("The answer is generated from the sources below only. "
               "Always check the original papers.")

    st.subheader("📚 Sources (⭐ = cited in the answer)")
    show_papers(result["sources"], result["cited"])
