"""
Step 7 - Citation-faithfulness check
------------------------------------
A citation can be *valid* (the source exists) but *unfaithful* (the source
does not say what the sentence claims). The manual evaluation found both
problems: facts added from the model's memory, and theory presented as
experiment (see MANUAL_EVALUATION.md).

After an answer is written, this module:
  1. splits the answer into sentences and reads the [n] citations of each one
     (a sentence without a citation is checked against all sources);
  2. sends all cited sentences, with the abstracts they cite, to a language
     model in ONE extra call, and asks for a verdict per sentence (on the
     website a second, larger model: openai/gpt-oss-120b);
  3. returns the verdicts, so the website can mark unsupported sentences.

Verdicts:
  supported    everything the sentence states is in the cited abstracts
  partly       the main point is there, but a detail is not, or the sentence
               is stronger than the source (an estimate called a measurement)
  unsupported  the cited abstracts do not say this

Limitation: the checker is a language model too, so it can be wrong. Its
accuracy is measured with evaluate_faithfulness.py on hand-labelled examples.
"""

import json
import re

from rag import NO_ANSWER, extract_citations, shorten_abstract

VERDICTS = ("supported", "partly", "unsupported")

CHECK_PROMPT = """You check whether sentences are supported by the sources they cite.
For each numbered sentence, read ONLY the sources it cites. A sentence marked
"no citation" is checked against ALL sources. Ignore what you know yourself:
a fact can be true and still be missing from the source.
Only a sentence with no factual claim is "supported" without a source: a pure
introduction like "Two ideas exist:", or a cautious remark like "these are not yet
confirmed". A sentence that says what research or experiments have shown, found,
established or measured IS a factual claim, even when it reads like an introduction
or a summary. Check it like any other sentence.
Steps for each sentence:
1. List its specific details: names, numbers, particles, decay channels, experiments,
   methods, and how certain the claim is (measured, observed, estimated, proposed).
2. For each detail, find the words in the cited sources that state it. A general
   phrase does not support a specific one: "several decay channels" does not support
   "the diphoton channel"; "around 125 GeV" does not support "125.09 GeV".
3. Put every detail you cannot find in "missing".
Verdicts:
- "supported": every detail is written in the cited sources.
- "partly": the main point is in the sources, but some detail is missing, or the
  sentence is more certain than the source (an estimate or proposal presented as a
  measurement, or one study generalised to a whole field).
- "unsupported": the main point is not in the cited sources.
Reply ONLY with JSON, no other text:
{"checks": [{"id": 1, "missing": ["detail not found"], "verdict": "partly", "reason": "one short sentence"}]}"""

CHECK_MAX_TOKENS = 1200


# ---------------------------------------------------------------------------
# 1) Sentences and their citations (pure functions, easy to test)
# ---------------------------------------------------------------------------
_MATH_RE = re.compile(r"\$\$.+?\$\$|\$[^$]+\$|\\\(.+?\\\)|\\\[.+?\\\]", re.S)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"“*])")
_LIST_MARK_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_ABBREVIATION_RE = re.compile(r"(?:\b(?:e\.g|i\.e|cf|vs|al|Fig|Eq|Ref|approx)\.)$", re.I)


def _split_line(line: str) -> list[str]:
    """Split one line at sentence ends, but not after "e.g." or "et al."."""
    parts = []
    for part in _SENTENCE_END_RE.split(line):
        if parts and _ABBREVIATION_RE.search(parts[-1]):
            parts[-1] = f"{parts[-1]} {part}"
        else:
            parts.append(part)
    return [p.strip() for p in parts if p.strip()]


def split_sentences(answer: str) -> list[str]:
    """Split an answer into sentences. Formulas and list items are kept whole."""
    # Hide formulas first, so dots inside them ("0.82") cannot end a sentence
    formulas = []

    def hide(match):
        formulas.append(match.group(0))
        return f"\x00{len(formulas) - 1}\x00"

    hidden = _MATH_RE.sub(hide, answer)
    sentences = []
    for line in hidden.splitlines():
        line = _LIST_MARK_RE.sub("", line).strip()
        if not line:
            continue
        sentences.extend(_split_line(line))
    restore = lambda s: re.sub(r"\x00(\d+)\x00", lambda m: formulas[int(m.group(1))], s)
    return [restore(s) for s in sentences]


def cited_sentences(answer: str) -> list[dict]:
    """[{"id": 1, "text": "...", "cited": [2, 3]}, ...] for every sentence."""
    return [{"id": i, "text": s, "cited": extract_citations(s)}
            for i, s in enumerate(split_sentences(answer), 1)]


# ---------------------------------------------------------------------------
# 2) The check prompt and the model's reply
# ---------------------------------------------------------------------------
def build_check_prompt(items: list[dict], papers: list[dict]) -> str:
    """Each needed source once, then the sentences to check.
    A sentence without a citation is checked against all sources."""
    all_numbers = list(range(1, len(papers) + 1))
    numbers = sorted({n for item in items for n in (item["cited"] or all_numbers)})
    sources = "\n\n".join(
        f"[{n}] {papers[n - 1]['title']} ({papers[n - 1]['year']})\n"
        f"{shorten_abstract(papers[n - 1]['abstract'])}"
        for n in numbers
    )
    def label(item):
        if not item["cited"]:
            return "no citation"
        return "cites " + ", ".join(f"[{n}]" for n in item["cited"])

    sentences = "\n".join(f"Sentence {item['id']} ({label(item)}): {item['text']}" for item in items)
    return f"SOURCES:\n\n{sources}\n\nSENTENCES TO CHECK:\n{sentences}\n\nJSON:"


def parse_verdicts(reply: str) -> dict[int, dict]:
    """{sentence id: {"verdict": ..., "reason": ...}}; anything unreadable is left out."""
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        data = json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return {}
    verdicts = {}
    for check in data.get("checks", []) if isinstance(data, dict) else []:
        try:
            sentence_id = int(check["id"])
            verdict = str(check["verdict"]).strip().lower()
        except (KeyError, TypeError, ValueError):
            continue
        if verdict not in VERDICTS:
            continue
        missing = check.get("missing") or []
        missing = [str(m).strip() for m in missing if str(m).strip()] if isinstance(missing, list) else []
        if verdict == "supported" and missing:
            verdict = "partly"           # the checker itself found a missing detail
        verdicts[sentence_id] = {"verdict": verdict, "missing": missing,
                                 "reason": str(check.get("reason", "")).strip()}
    return verdicts


# ---------------------------------------------------------------------------
# 3) The full check
# ---------------------------------------------------------------------------
def check_answer(answer: str, papers: list[dict], llm) -> dict | None:
    """
    llm: function (prompt, system=...) -> text (the check model).
    Returns None when there is nothing to check (no answer), otherwise:
      {"sentences": [{"id", "text", "cited", "verdict", "reason", "missing"}, ...],
       "complete": True if every cited sentence got a verdict}
    Sentences without a valid citation are checked against all sources
    ("cited" is then empty). verdict is None if the model gave no readable
    verdict for that sentence.
    """
    if not papers or answer.strip() == NO_ANSWER:
        return None
    items = cited_sentences(answer)
    for item in items:
        item["cited"] = [n for n in item["cited"] if 1 <= n <= len(papers)]

    reply = llm(build_check_prompt(items, papers), system=CHECK_PROMPT)
    verdicts = parse_verdicts(reply)

    for item in items:
        found = verdicts.get(item["id"], {})
        item["verdict"] = found.get("verdict")
        item["reason"] = found.get("reason", "")
        item["missing"] = found.get("missing", [])
    complete = all(item["verdict"] is not None for item in items)
    return {"sentences": items, "complete": complete}


def summary(check: dict) -> dict:
    """Counts per verdict, for the website."""
    counts = {"supported": 0, "partly": 0, "unsupported": 0, "unchecked": 0}
    for item in check["sentences"]:
        counts[item["verdict"] or "unchecked"] += 1
    return counts
