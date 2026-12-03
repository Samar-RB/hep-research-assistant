# HEP Research Assistant

Ask questions about particle physics in plain words. The answers come only from
real research papers, with citations, and every sentence is checked against
the paper it cites.

**Live demo:** https://samar-hep-assistant.streamlit.app
*(If the app has been asleep, click "Yes, get this app back up" and wait about a minute.)*

![The HEP Research Assistant home page](docs/home.png)

## What it does

- **Finds papers.** It searches 5,341 particle-physics papers from
  [INSPIRE-HEP](https://inspirehep.net) by meaning and by keywords.
- **Answers with sources.** A language model writes a short answer using only
  the 5 papers found, and cites them as [1], [2] and so on.
- **Checks its own answer.** A second, larger model compares every sentence with
  the abstract it cites. It marks sentences that are only partly supported or
  not supported, and says what is missing.
- **Refuses unrelated questions.** "How do I bake a chocolate cake?" gets no papers
  and no answer.

![An answer about atmospheric neutrinos, where every sentence is supported by its source](docs/answer.png)

![The source check flags sentences that say more than their sources](docs/source-check.png)

## How it works

```mermaid
flowchart LR
    Q[Question] --> G{On topic?}
    G -- no --> R[Outside the collection]
    G -- yes --> S[Hybrid search<br/>BGE embeddings + BM25<br/>Reciprocal Rank Fusion]
    S --> P[Top 5 papers]
    P --> A[Answer model<br/>gpt-oss-20b<br/>cites sources]
    A --> C[Check model<br/>gpt-oss-120b<br/>every sentence vs. its abstract]
    C --> W[Answer + source check<br/>+ papers on the website]
```

The project was built in steps. Each step has its own script and its own tests.

| Step | File | What it does |
|---|---|---|
| 1 | `fetch_papers.py` | Downloads papers on 6 topics from the INSPIRE-HEP API (respects its rate limit) into SQLite |
| 2 | `inspect_data.py`, `clean_data.py` | Finds and removes MathML/LaTeX markup, short abstracts and duplicate titles |
| 3 | `embed_papers.py` | Turns every paper into a 384-number vector with `BAAI/bge-small-en-v1.5` |
| 4 | `search.py`, `evaluate_search.py` | Meaning search, BM25 written from scratch, and hybrid search; measured with Precision@10 |
| 4b | `calibrate_relevance.py` | Sets the on-topic threshold from 12 physics and 10 unrelated questions |
| 5 | `rag.py` | Builds the prompt, calls the model (Ollama locally, Groq online) and checks that citations exist |
| 6 | `app.py`, `ui_helpers.py`, `ui_style.py` | The website, with safety limits |
| 7 | `faithfulness.py`, `evaluate_faithfulness.py` | The sentence-by-sentence source check, and a test of the check itself |

## Results

### Search: are the top 10 papers on topic?

I used 8 test questions in everyday language, without physics terms. For
example, "ghostly particles that change type while travelling" means neutrino
oscillations.

| Method | Precision@10 |
|---|---|
| Keywords (BM25) | 54% |
| Meaning, MiniLM | 52% |
| Meaning, **BGE** | **65%** |
| Hybrid, BGE | 62% |

The first version scored 28%. This was mostly a measurement error: the score
checked only the titles. Checking titles and abstracts, and then switching to
the BGE model, raised it to 65%. For written answers, hybrid search gave better
sources in a manual review, so the website uses hybrid by default.

### Answers: does each sentence say what its source says?

I asked 5 questions on the live website and checked every cited sentence against
the abstract by hand (details in [MANUAL_EVALUATION.md](MANUAL_EVALUATION.md)).

- **Citation validity was 100%.** The answers never cited a paper that did not exist.
- **Citation faithfulness was only 3 out of 5.** The model sometimes added true
  facts that were not in the source. It also presented a theoretical *estimate*
  as an *experimental result*, while every sentence still carried a real citation.
- **Better prompt rules helped, but not every time.** The same question gave a
  better answer on one run and a worse one on another. That is why I built
  step 7.

### The source check: does it find those problems?

The checker is a language model too, so I measured it on 16 sentences labelled
by hand:

| Version | Problems caught | False alarms |
|---|---|---|
| 1: "is this in the source?" | 4 of 6 | 0 of 6 |
| 2: list every detail, then find each one | 6 of 6 | 0 of 6 |
| 4: also uncited and summary sentences | **8 of 8** | 1 of 8 |

Version 1 missed sentences that named specific Higgs decay channels when the
source only said "numerous decay channels". The checker *knew* the channels, so
it accepted them. It made the same mistake as the answer model. Asking for
every detail one by one fixed this. On two new answers it had never seen, it
found all 5 real problems with no false alarms. A third new answer showed a gap:
an uncited summary sentence ("experiments have established...") was never
checked. Version 4 closed that gap.

**Limits:**

- 16 sentences is a small test set.
- I changed the prompt after seeing results on the same set.
- The checker does not always give the same verdict on two runs.

## What I learned

- **Measure before improving.** The search score went from 28% to 65%, and about
  half of that gain came from fixing the measurement, not the search.
- **A valid citation is not a faithful citation.** The most dangerous answer was
  the one that looked best: every sentence was cited, but the meaning was changed.
- **Prompt rules reduce errors but do not remove them.** A separate check that
  can be measured is more reliable than more instructions.
- **Test the deployed system.** Real questions on the live website found
  problems that unit tests could not find, for example duplicate papers whose
  titles differed only by a space.

## Safety and cost

The public website must never cost money and must not expose the API key:

- **The API key is never in the code or on GitHub.** It is kept only in
  Streamlit's secret settings (`.streamlit/secrets.toml` is in `.gitignore`).
- **Free tier only, with no credit card.** If the quota runs out, answers stop
  for the day. Nothing is charged.
- **Answer limits:** 5 per visitor and 60 per day. The answer model and the
  check model each have their own free daily quota.
- **Question limits:** at most 300 characters, and off-topic questions never
  reach the model.

## Run it on your computer

Requires Python 3.12 or newer.

```bash
git clone https://github.com/Samar-RB/hep-research-assistant.git
cd hep-research-assistant
pip install -r requirements.txt
python -m pytest -q              # 88 tests, no internet or model needed
python -m streamlit run app.py   # opens http://localhost:8501
```

The papers and embeddings are included, so search works right away. For written
answers, choose **one** of these:

- **Ollama (free, runs on your machine):** install [Ollama](https://ollama.com),
  then run `ollama pull qwen3.5:4b`.
- **An online API:** create `.streamlit/secrets.toml` with these lines, using
  your own key:
  ```toml
  LLM_API_KEY = "your key"
  LLM_MODEL = "openai/gpt-oss-20b"
  LLM_CHECK_MODEL = "openai/gpt-oss-120b"
  LLM_BASE_URL = "https://api.groq.com/openai/v1"
  ```

To rebuild the data from scratch, run these in order:

```bash
python fetch_papers.py
python clean_data.py
python embed_papers.py
```

## Next steps

- Show the source check *inside* the answer, by marking the sentences there.
- Test the checker on more new answers, and run it several times per sentence to
  measure how stable it is.
- Detect questions with a false premise, for example "what did *experiments*
  show" when the sources are theory papers.

## Credits

Paper data comes from [INSPIRE-HEP](https://inspirehep.net). Built by
**Samar Badran**, B.Sc. student in Information Systems Engineering at
Ben-Gurion University of the Negev.
