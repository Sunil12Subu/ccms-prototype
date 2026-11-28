"""
Rulebook first. Only when it is unsure do we ask the LLM + RAG second opinion,
and code (not the model) decides if the case can skip human review.

A review case is cleared only when all of these hold:
  - the LLM gives the same answer as the rulebook,
  - the LLM agrees with the majority of the similar past petitions,
  - respondent 1 is not a known Central body answered as non-Central,
  - the rulebook did not flag a pattern where CCMS's own labels disagree.
The model's self-reported confidence is not used: it was 0.90-0.95 on almost
everything, wrong answers included.
"""
from functools import cache

from . import llm_rag
from .classifier import classify
from .extract import parse

# Rulebook review reasons that a person must always look at.
NEVER_CLEAR = ["private party is respondent 1", "Union and State Government are both respondents",
               "could not"]
CLEARED_CONFIDENCE = 0.97  # cleared cases were right 96.8% of the time (scripts/evaluate_llm.py)


@cache
def retriever():
    return llm_rag.Retriever()  # loaded on first use only


def combine(rule, llm):
    """Decide the final answer from the rulebook result and the LLM's second opinion."""
    same_answer = (llm["party"], llm["department"]) == (rule["party"], rule["department"])
    blocked = any(text in rule["reason"] for text in NEVER_CLEAR)
    llm_view = llm["party"] + (f" / {llm['department']}" if llm["department"] else "")

    if same_answer and llm["agrees_with_examples"] and not llm["central_body_mismatch"] and not blocked:
        return {**rule,
                "needs_review": False,
                "confidence": max(rule["confidence"], CLEARED_CONFIDENCE),
                "evidence": llm["evidence"],
                "reason": rule["reason"].split(" - review:")[0] + f"; confirmed by LLM + RAG: {llm['reason']}"}

    # Still needs a person. Keep the rulebook's answer (it is right more often on these)
    # and add the LLM's view so the officer sees both.
    return {**rule, "reason": rule["reason"] + f" | LLM + RAG says {llm_view}: {llm['reason']}"}


def classify_with_llm(data, models, ask=llm_rag.ask_ollama):
    pet = parse(data)
    rule = classify(pet, models)
    if not rule["needs_review"] or not pet.respondents:
        return rule
    if ask is llm_rag.ask_ollama and not llm_rag.ollama_running():
        return {**rule, "reason": rule["reason"] + " | LLM second opinion not available"}
    try:
        llm = llm_rag.second_opinion(pet, retriever(), ask)
    except Exception as exc:
        return {**rule, "reason": rule["reason"] + f" | LLM second opinion failed ({type(exc).__name__})"}
    return combine(rule, llm)
