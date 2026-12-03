"""Unit tests for Step 7 (no model needed: a fake checker replies with fixed JSON)."""

from faithfulness import (CHECK_PROMPT, build_check_prompt, check_answer, cited_sentences,
                          parse_verdicts, split_sentences, summary)
from rag import NO_ANSWER

PAPERS = [
    {"title": "Search for the plasma", "year": 1996, "abstract": "We review the search."},
    {"title": "Signals of the plasma", "year": 1992, "abstract": "Future experiments at RHIC."},
    {"title": "Energy loss", "year": 1997, "abstract": "We estimate the energy loss."},
]


def test_split_sentences_keeps_numbers_and_formulas_whole():
    answer = ("Data agree with oscillations, with $\\sin^2 2\\theta > 0.82$ at 90% [1]. "
              "A later study found 0.92 [2].")
    assert split_sentences(answer) == [
        "Data agree with oscillations, with $\\sin^2 2\\theta > 0.82$ at 90% [1].",
        "A later study found 0.92 [2].",
    ]


def test_split_sentences_handles_lists_and_abbreviations():
    answer = ("Two ideas exist:\n\n1. **MOND** proposes a new law [2].\n"
              "2. Asymmetric collisions (e.g. Cu+Au) give a dipole [3].")
    assert split_sentences(answer) == [
        "Two ideas exist:",
        "**MOND** proposes a new law [2].",
        "Asymmetric collisions (e.g. Cu+Au) give a dipole [3].",
    ]


def test_cited_sentences_reads_the_numbers_of_each_sentence():
    items = cited_sentences("First claim [1][2]. No source here. Last one [3].")
    assert [i["cited"] for i in items] == [[1, 2], [], [3]]
    assert [i["id"] for i in items] == [1, 2, 3]


def test_check_prompt_lists_each_cited_source_once():
    items = [{"id": 1, "text": "A [1].", "cited": [1]}, {"id": 2, "text": "B [1][3].", "cited": [1, 3]}]
    prompt = build_check_prompt(items, PAPERS)
    assert prompt.count("We review the search.") == 1
    assert "We estimate the energy loss." in prompt
    assert "Future experiments" not in prompt          # source 2 is not cited
    assert "Sentence 2 (cites [1], [3]): B [1][3]." in prompt


def test_a_sentence_without_citation_is_checked_against_all_sources():
    items = [{"id": 1, "text": "Experiments have shown it.", "cited": []}]
    prompt = build_check_prompt(items, PAPERS)
    for paper in PAPERS:
        assert paper["abstract"] in prompt
    assert "Sentence 1 (no citation): Experiments have shown it." in prompt


def test_parse_verdicts_accepts_text_around_the_json_and_skips_bad_entries():
    reply = ('Here you go:\n{"checks": [{"id": 1, "verdict": "Supported", "reason": "ok"},'
             ' {"id": 2, "verdict": "maybe"}, {"verdict": "partly"}]}')
    assert parse_verdicts(reply) == {1: {"verdict": "supported", "missing": [], "reason": "ok"}}
    assert parse_verdicts("not json at all") == {}


def test_check_answer_marks_each_sentence():
    seen = {}

    def fake_llm(prompt, system):
        seen["system"], seen["prompt"] = system, prompt
        return ('{"checks": [{"id": 1, "verdict": "supported", "reason": "in [1]"},'
                ' {"id": 2, "verdict": "unsupported", "reason": "no source says this"},'
                ' {"id": 3, "verdict": "partly", "reason": "[3] is an estimate, not an experiment"}]}')

    answer = ("The plasma was searched for [1]. Experiments proved it exists. "
              "Experiments have shown energy loss [3].")
    check = check_answer(answer, PAPERS, fake_llm)
    assert seen["system"] == CHECK_PROMPT
    assert "Sentence 2 (no citation): Experiments proved it exists." in seen["prompt"]
    assert [s["verdict"] for s in check["sentences"]] == ["supported", "unsupported", "partly"]
    assert check["sentences"][1]["cited"] == []
    assert check["complete"] is True
    assert summary(check) == {"supported": 1, "partly": 1, "unsupported": 1, "unchecked": 0}


def test_check_answer_reports_an_incomplete_check():
    check = check_answer("Claim [1]. Other claim [2].", PAPERS,
                         lambda prompt, system: '{"checks": [{"id": 1, "verdict": "supported"}]}')
    assert check["complete"] is False
    assert summary(check)["unchecked"] == 1


def test_no_model_call_when_there_is_nothing_to_check():
    def must_not_be_called(prompt, system):
        raise AssertionError("the model should not be called")

    assert check_answer(NO_ANSWER, PAPERS, must_not_be_called) is None
    assert check_answer("Some text [1].", [], must_not_be_called) is None


def test_invented_citation_numbers_are_treated_as_no_citation():
    seen = {}

    def fake_llm(prompt, system):
        seen["prompt"] = prompt
        return '{"checks": [{"id": 1, "verdict": "unsupported"}]}'

    check = check_answer("A claim [7].", PAPERS, fake_llm)
    assert check["sentences"][0]["cited"] == []
    assert "Sentence 1 (no citation)" in seen["prompt"]


def test_evaluation_score_counts_caught_problems_and_false_alarms():
    from evaluate_faithfulness import score
    results = [(True, True), (True, False), (False, False), (False, True)]
    assert score(results) == {"problems": 2, "caught": 1, "good": 2, "false_alarms": 1,
                              "agree": 2, "total": 4}


def test_read_secrets_reads_the_three_lines(tmp_path):
    from evaluate_faithfulness import read_secrets
    path = tmp_path / "secrets.toml"
    path.write_text('LLM_API_KEY = "gsk_test"\nLLM_MODEL = "m"\n# comment\n', encoding="utf-8")
    assert read_secrets(str(path)) == {"LLM_API_KEY": "gsk_test", "LLM_MODEL": "m"}


def test_a_missing_detail_turns_supported_into_partly():
    reply = ('{"checks": [{"id": 1, "missing": ["diphoton channel"], "verdict": "supported",'
             ' "reason": "the source mentions decay channels"}]}')
    assert parse_verdicts(reply)[1]["verdict"] == "partly"
    assert parse_verdicts(reply)[1]["missing"] == ["diphoton channel"]


def test_check_prompt_says_summary_claims_must_be_checked():
    prompt = CHECK_PROMPT.lower()
    assert "even when it reads like an introduction" in prompt
