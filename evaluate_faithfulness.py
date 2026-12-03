"""
Step 7b - How good is the source check?
---------------------------------------
The source check (faithfulness.py) is a language model judging a language
model, so it must be measured too. This script runs the check on 16
hand-labelled sentences (4 of them have no citation). Most come from the real answers in
MANUAL_EVALUATION.md, and a few were written as clear controls. In about half
of them a human found a problem (see MANUAL_EVALUATION.md). The script reports how
many problems the check finds and how many good sentences it wrongly flags.

The abstracts are read from papers.db by their INSPIRE id, so the check sees
exactly what the website sees.

Usage (needs LLM_API_KEY in .streamlit/secrets.toml; uses 16 small API calls):
    python evaluate_faithfulness.py
"""

import re
import sqlite3
import time

from faithfulness import CHECK_MAX_TOKENS, check_answer
from rag import ask_api
from search import DB_PATH

# INSPIRE ids of the abstracts used below
CMS_PORTRAIT = 2104672       # "A portrait of the Higgs boson by the CMS experiment..."
HIGGS_STATUS = 1121584       # "Higgs After the Discovery: A Status Report"
QGP_SEARCH = 415791          # "The Search for the quark-gluon plasma" (1996)
QGP_SIGNALS = 33794          # "Signals of quark gluon plasma" (1992)
RADIATIVE_LOSS = 451607      # "Radiative energy loss of heavy quarks..." (1997, theory)
ATLAS_SUSY = 1767649         # ATLAS search for compressed SUSY (2019)

# (sentence, {source number: INSPIRE id} = the retrieved sources, problem found by a human?)
CASES = [
    # From real answers
    ("ATLAS and CMS discovered the Higgs boson in July 2012 by observing a new particle with a "
     "mass of about 125 GeV in proton-proton collisions at the CERN Large Hadron Collider [1].",
     {1: CMS_PORTRAIT}, False),
    ("The experiments recorded excesses of events in several decay channels (e.g., H to gamma gamma "
     "and H to ZZ to 4 leptons) that were incompatible with background expectations [1].",
     {1: CMS_PORTRAIT}, True),
    ("The diphoton, four-lepton ZZ*, WW* and b-bbar channels showed invariant-mass peaks "
     "consistent with a single resonance [1][2].",
     {1: CMS_PORTRAIT, 2: HIGGS_STATUS}, True),
    ("Heavy-ion experiments have established a transition to a deconfined phase and measured its "
     "signatures in relativistic collisions at the AGS, SPS, RHIC and LHC [1][2].",
     {1: QGP_SEARCH, 2: QGP_SIGNALS}, True),
    ("Experiments have shown that heavy quarks lose energy predominantly through radiation rather "
     "than collisions while traversing the QGP [3].",
     {3: RADIATIVE_LOSS}, True),
    ("An ATLAS search with 139 fb-1 of 13 TeV data found the data consistent with Standard Model "
     "predictions and set lower limits on chargino and slepton masses [1].",
     {1: ATLAS_SUSY}, False),
    # Written as controls
    ("Reviews from the 1990s discussed lattice simulations and the observables proposed as "
     "signatures of the transition to a quark-gluon plasma [1].",
     {1: QGP_SEARCH}, False),
    ("A calculation estimated that the radiative energy loss of heavy quarks is larger than "
     "the collisional energy loss [1].",
     {1: RADIATIVE_LOSS}, False),
    ("Future experiments at RHIC and the LHC were expected to give a new dimension to the "
     "search for the quark-gluon plasma [1].",
     {1: QGP_SIGNALS}, False),
    ("Combined LHC and Tevatron data were found to be consistent with the Standard Model "
     "Higgs boson [1].",
     {1: HIGGS_STATUS}, False),
    ("The LHC has ruled out supersymmetry [1].",
     {1: ATLAS_SUSY}, True),
    ("CMS measured the Higgs boson mass as 125.09 GeV with a precision of 0.1% [1].",
     {1: CMS_PORTRAIT}, True),
    # Sentences without a citation: checked against all retrieved sources
    ("Heavy-ion experiments have shown that a deconfined quark-gluon plasma is produced in "
     "relativistic nucleus-nucleus collisions.",                  # from a real answer
     {1: QGP_SEARCH, 2: QGP_SIGNALS, 3: RADIATIVE_LOSS}, True),
    ("These papers review the search for the quark-gluon plasma and the signatures proposed "
     "for it.",
     {1: QGP_SEARCH, 2: QGP_SIGNALS, 3: RADIATIVE_LOSS}, False),
    ("Two lines of work are relevant here:",
     {1: QGP_SEARCH, 2: QGP_SIGNALS}, False),
    ("Heavy-ion experiments have established several key properties of the quark-gluon "
     "plasma.",                                    # real answer; missed by version 3
     {1: QGP_SEARCH, 2: QGP_SIGNALS, 3: RADIATIVE_LOSS}, True),
]


def read_secrets(path: str = ".streamlit/secrets.toml") -> dict:
    """Read the three KEY = "value" lines without printing them."""
    secrets = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            match = re.match(r'\s*(\w+)\s*=\s*"(.*)"\s*$', line)
            if match:
                secrets[match.group(1)] = match.group(2)
    return secrets


def load_papers(conn, ids) -> dict[int, dict]:
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        f"SELECT id, title, abstract, year FROM papers_clean WHERE id IN ({','.join('?' * len(ids))})",
        list(ids),
    ).fetchall()
    return {r["id"]: dict(r) for r in rows}


def flagged(check: dict) -> bool:
    """A problem was found if any sentence is not fully supported."""
    return any(s["verdict"] in ("partly", "unsupported") for s in check["sentences"])


def score(results: list[tuple[bool, bool]]) -> dict:
    """results: (human found a problem, check found a problem) per case."""
    caught = sum(h and c for h, c in results)
    false_alarms = sum(c and not h for h, c in results)
    return {
        "problems": sum(h for h, _ in results),
        "caught": caught,
        "good": sum(not h for h, _ in results),
        "false_alarms": false_alarms,
        "agree": sum(h == c for h, c in results),
        "total": len(results),
    }


def main() -> None:
    secrets = read_secrets()
    checker = lambda prompt, system: ask_api(
        prompt, secrets["LLM_API_KEY"], secrets.get("LLM_CHECK_MODEL") or secrets["LLM_MODEL"],
        secrets["LLM_BASE_URL"],
        system=system, max_tokens=CHECK_MAX_TOKENS)

    conn = sqlite3.connect(DB_PATH)
    papers_by_id = load_papers(conn, {i for _, cited, _ in CASES for i in cited.values()})
    conn.close()

    results = []
    print(f"{'Human':<8}{'Check':<14}Sentence")
    print("-" * 100)
    for sentence, cited, human_problem in CASES:
        missing = [i for i in cited.values() if i not in papers_by_id]
        if missing:
            raise SystemExit(f"Papers {missing} are not in {DB_PATH}")
        papers = [papers_by_id[cited[n]] if n in cited else
                  {"title": "-", "year": "", "abstract": "-"} for n in range(1, max(cited) + 1)]
        check = check_answer(sentence, papers, checker)
        verdicts = ",".join(s["verdict"] or "?" for s in check["sentences"])
        results.append((human_problem, flagged(check)))
        print(f"{'problem' if human_problem else 'ok':<8}{verdicts:<14}{sentence[:76]}")
        for s in check["sentences"]:
            if s["missing"]:
                print(f"{'':<22}missing: {'; '.join(s['missing'])[:70]}")
            if s["reason"]:
                print(f"{'':<22}-> {s['reason'][:76]}")
        time.sleep(2)        # stay far below the free requests-per-minute limit

    s = score(results)
    print("-" * 100)
    print(f"Problems caught:   {s['caught']} of {s['problems']}")
    print(f"False alarms:      {s['false_alarms']} of {s['good']} good sentences")
    print(f"Agreement:         {s['agree']} of {s['total']}")


if __name__ == "__main__":
    main()
