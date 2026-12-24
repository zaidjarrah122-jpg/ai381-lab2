from llm.retrieval import Retriever, tokenize


def test_tokenize_normalises_arabic_article():
    assert "الياف" in tokenize("الألياف")


def test_english_price_question_finds_fiber_plans():
    top = Retriever().search("How much does the Fiber 100 plan cost per month?", k=1)[0]
    assert "Fiber 100" in top.text and "25" in top.text


def test_arabic_question_finds_arabic_document():
    top = Retriever().search("كم تكلفة باقة الألياف 100 شهرياً؟", k=1)[0]
    assert top.doc_id.startswith("plans_ar")


def test_cancellation_question_finds_policy():
    top = Retriever().search("early termination fee two-year contract", k=1)[0]
    assert top.doc_id.startswith("cancellation")
