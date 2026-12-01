"""
Step 5 - RAG: answer questions with sources
-------------------------------------------
RAG = Retrieval-Augmented Generation:
  1. RETRIEVE  the 5 papers closest to the question (our search engine, Step 4)
  2. AUGMENT   a prompt with those papers, numbered [1]..[5]
  3. GENERATE  an answer with a local language model (Ollama), which must
               use ONLY those papers and cite them like [1], [2]

The model runs on your own computer through Ollama (free, no account).

Setup (once):
    1. Install Ollama from https://ollama.com
    2. ollama pull qwen3.5:4b

Usage:
    python rag.py "how was the Higgs boson discovered"
    python rag.py                      # interactive mode
"""

import argparse
import re

import requests

from search import build_searchers, is_on_topic

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen3.5:4b"
TOP_K = 5                      # papers given to the language model
MAX_ABSTRACT_CHARS = 1200      # keep the prompt short so a small model stays fast

NO_ANSWER = "The retrieved papers do not contain enough information to answer this question."

SYSTEM_PROMPT = f"""You are a research assistant for particle physics.
Answer the question using ONLY the numbered sources provided.
Rules:
- Cite every claim with the source number in square brackets, like [1] or [2][3].
- Do not use outside knowledge. Do not invent sources. Leave out facts that
  are not written in the sources, even true and well-known ones.
- Ignore sources that are not about the question.
- Keep each source's level of certainty. If a source proposes a hypothesis or a
  model, say it is proposed, not established. Never call it evidence or proof.
- Do not conclude more than the sources say. Do not combine sources into a
  stronger claim than any single source makes.
- If the sources answer only part of the question, answer that part and say
  what the sources do not cover.
- Write formulas in LaTeX between $ signs, like $H \\to \\gamma\\gamma$.
- Only if no source helps at all, reply exactly: "{NO_ANSWER}"
- Be clear and concise: at most 150 words, plain language."""


# ---------------------------------------------------------------------------
# Prompt building and answer checking (pure functions, easy to test)
# ---------------------------------------------------------------------------
def shorten_abstract(abstract: str) -> str:
    """The model sees at most MAX_ABSTRACT_CHARS of each abstract."""
    if len(abstract) > MAX_ABSTRACT_CHARS:
        abstract = abstract[:MAX_ABSTRACT_CHARS].rsplit(" ", 1)[0] + " ..."
    return abstract


def build_prompt(question: str, papers: list[dict]) -> str:
    """Numbered sources + the question."""
    blocks = []
    for n, p in enumerate(papers, 1):
        blocks.append(f"[{n}] {p['title']} ({p['year']})\n{shorten_abstract(p['abstract'])}")
    sources = "\n\n".join(blocks)
    return f"SOURCES:\n\n{sources}\n\nQUESTION: {question}\n\nANSWER (with citations):"


def strip_thinking(text: str) -> str:
    """Some models write hidden reasoning in <think>...</think>; remove it."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_citations(answer: str) -> list[int]:
    """[1] [2][3] [1, 4] -> [1, 2, 3, 4] (sorted, unique)."""
    numbers = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(numbers)


def check_citations(answer: str, n_sources: int) -> tuple[list[int], list[int]]:
    """Split cited numbers into valid ones and invented ones (outside 1..n)."""
    cited = extract_citations(answer)
    valid = [c for c in cited if 1 <= c <= n_sources]
    invalid = [c for c in cited if not 1 <= c <= n_sources]
    return valid, invalid


# ---------------------------------------------------------------------------
# Talking to Ollama
# ---------------------------------------------------------------------------
class OllamaNotRunning(RuntimeError):
    pass


def ask_ollama(prompt: str, model: str = LLM_MODEL, url: str = OLLAMA_URL,
               system: str = SYSTEM_PROMPT) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,                       # no long hidden reasoning: faster answers
        "options": {"temperature": 0.2},      # low = stick to the sources
    }
    try:
        response = requests.post(url, json=payload, timeout=600)
        if response.status_code == 400 and "think" in response.text.lower():
            payload.pop("think")              # model without a thinking mode
            response = requests.post(url, json=payload, timeout=600)
    except requests.ConnectionError as e:
        raise OllamaNotRunning(
            "Cannot reach Ollama. Open the Ollama app (or run 'ollama serve') and try again."
        ) from e
    if response.status_code == 404:
        raise RuntimeError(f"Model '{model}' not found. Run:  ollama pull {model}")
    response.raise_for_status()
    return strip_thinking(response.json()["message"]["content"])


# ---------------------------------------------------------------------------
# Talking to an online API (used by the public website)
# ---------------------------------------------------------------------------
class RateLimited(RuntimeError):
    """The free API quota is used up for now."""


def ask_api(prompt: str, api_key: str, model: str, base_url: str,
            system: str = SYSTEM_PROMPT, max_tokens: int = 800) -> str:
    """
    Any provider with an OpenAI-compatible endpoint (Groq, Gemini, OpenRouter, ...).
    The key is passed in by the caller and is never stored in the code.
    """
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,       # ~150-word answer (+ short reasoning); limits usage
    }
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"   # reasoning models: think briefly, save quota
    response = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json=body,
        timeout=60,
    )
    if response.status_code == 429:
        raise RateLimited("The free answer quota is used up for now. Please try again later.")
    if response.status_code in (401, 403):
        raise RuntimeError("The API key was rejected. Check the key in the app secrets.")
    response.raise_for_status()
    text = strip_thinking(response.json()["choices"][0]["message"].get("content") or "")
    if not text:
        raise RuntimeError("The online model returned an empty answer. Please try again.")
    return text


# ---------------------------------------------------------------------------
# The full RAG pipeline
# ---------------------------------------------------------------------------
def answer_question(question: str, searcher, llm=ask_ollama, k: int = TOP_K,
                    on_topic=None) -> dict:
    """
    searcher: any object with .search(query, k) (Step 4)
    llm:      function prompt -> text (Ollama by default; a fake one in tests)
    on_topic: optional function question -> bool; if False, no model is called
    """
    if on_topic is not None and not on_topic(question):
        return {"answer": NO_ANSWER, "sources": [], "cited": [], "invalid": []}
    papers = searcher.search(question, k)
    if not papers:
        return {"answer": NO_ANSWER, "sources": [], "cited": [], "invalid": []}
    answer = llm(build_prompt(question, papers))
    valid, invalid = check_citations(answer, len(papers))
    return {"answer": answer, "sources": papers, "cited": valid, "invalid": invalid}


def print_answer(result: dict) -> None:
    print("\n" + "=" * 70)
    print(result["answer"])
    print("=" * 70)
    if result["invalid"]:
        print(f"WARNING: the model cited sources that do not exist: {result['invalid']}")
    print("\nSources:")
    for n, p in enumerate(result["sources"], 1):
        mark = "*" if n in result["cited"] else " "
        print(f" {mark}[{n}] {p['title'][:75]} ({p['year']})")
        print(f"      {p['url']}")
    print("(* = cited in the answer)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions, get answers with sources")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--llm", default=LLM_MODEL, help="Ollama model name")
    # Hybrid chosen after a manual review of RAG answers: semantic-only retrieval
    # missed the key discovery papers for "how was the Higgs boson discovered".
    parser.add_argument("--mode", choices=["semantic", "hybrid"], default="hybrid",
                        help="retrieval method (default: hybrid)")
    args = parser.parse_args()

    print("Loading search engine...")
    semantic, _, hybrid = build_searchers()
    searcher = semantic if args.mode == "semantic" else hybrid
    llm = lambda prompt: ask_ollama(prompt, model=args.llm)

    def ask(question: str) -> None:
        print("Thinking...")
        try:
            print_answer(answer_question(question, searcher, llm,
                                         on_topic=lambda q: is_on_topic(semantic, q)))
        except (OllamaNotRunning, RuntimeError) as e:
            print(f"ERROR: {e}")

    if args.question:
        ask(args.question)
        return

    print("Ask a question (or 'quit'). Answers may take 20-60 seconds on a laptop.")
    while True:
        question = input("\n> ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if question:
            ask(question)

if __name__ == "__main__":
    main()
