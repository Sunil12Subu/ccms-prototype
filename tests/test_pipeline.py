"""LLM + RAG tests. The model call is faked, so Ollama is not needed."""
from pathlib import Path

from fastapi.testclient import TestClient

from app import llm_rag
from app.extract import template
from app.main import app, models
from app.pipeline import classify_with_llm, combine, retriever

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
KEYS = {"party", "department", "confidence", "needs_review", "evidence", "reason"}

RULE = {"party": "State", "department": "Water Resources", "confidence": 0.6, "needs_review": True,
        "evidence": "Respondent 1: The District Collector", "reason": "respondent 1 is State - review: low confidence"}
LLM = {"party": "State", "department": "Water Resources", "reason": "Collector, tank water.",
       "agrees_with_examples": True, "central_body_mismatch": False, "evidence": "Respondent 1: ..."}


def test_cleared_only_when_everything_agrees():
    assert combine(RULE, LLM)["needs_review"] is False
    assert combine(RULE, {**LLM, "department": "Energy"})["needs_review"] is True
    assert combine(RULE, {**LLM, "agrees_with_examples": False})["needs_review"] is True
    assert combine(RULE, {**LLM, "central_body_mismatch": True})["needs_review"] is True
    contested = {**RULE, "reason": "x - review: Union and State Government are both respondents"}
    assert combine(contested, LLM)["needs_review"] is True


def test_similar_petitions_never_share_the_template():
    request = "release water from the Paramakudi tank for the samba crop"
    for e in retriever().similar("The District Collector, Ramanathapuram", request):
        assert e["template"] != template(request)


def test_contested_sample_stays_in_review():
    fake = lambda _msg: {"party": "Private", "department": "NONE", "reason": "fake"}
    out = classify_with_llm((SAMPLES / "B90-0034.pdf").read_bytes(), models, ask=fake)
    assert set(out) == KEYS and out["needs_review"] is True


def test_without_ollama_the_answer_is_the_rulebook_answer(monkeypatch):
    monkeypatch.setattr(llm_rag, "ollama_running", lambda: False)
    client = TestClient(app)
    for pdf in SAMPLES.glob("*.pdf"):
        a = client.post("/api/classify", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")}).json()
        b = client.post("/api/classify-llm", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")}).json()
        assert set(b) == KEYS
        assert (a["party"], a["department"], a["needs_review"]) == (b["party"], b["department"], b["needs_review"])
