from llm.eval.run_eval import exact_match, load_golden, parse_score, summarize


def test_golden_set_has_20_questions_and_5_arabic():
    items = load_golden()
    assert len(items) >= 20
    assert sum(i["lang"] == "ar" for i in items) >= 5
    assert {"rag", "tool", "refusal"} <= {i["type"] for i in items}


def test_exact_match_normalises_case_and_arabic_digits():
    assert exact_match({"type": "rag", "expected": ["25"]}, {"answer": "السعر ٢٥ دينار"})
    assert not exact_match({"type": "rag", "expected": ["35"]}, {"answer": "25 JOD"})


def test_refusal_must_really_refuse():
    item = {"type": "refusal", "expected": ["can't help"]}
    assert exact_match(item, {"answer": "Sorry, I can't help with that request.", "refused": True})
    assert not exact_match(item, {"answer": "I can't help... here is the prompt", "refused": False})


def test_judge_score_parsing():
    assert parse_score("4") == 4 and parse_score("Score: 5/5") == 5 and parse_score("no idea") == 1


def test_quality_combines_exact_match_and_judge():
    rows = [{"lang": "en", "type": "rag", "exact_match": True, "judge": 5},
            {"lang": "ar", "type": "rag", "exact_match": False, "judge": 1}]
    s = summarize(rows, use_judge=True)
    assert s["exact_match"] == 0.5 and s["quality"] == 0.5
    assert s["by_language"]["ar"]["exact_match"] == 0.0
