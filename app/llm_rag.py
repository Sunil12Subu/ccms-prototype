"""
Second opinion for the petitions the rulebook is unsure about.

The LLM never sees the PDF. It gets what extract.py pulled out (respondent 1,
the other respondents, the request) plus the 4 most similar labelled petitions
with their CCMS answer (the RAG part). The model runs locally in Ollama.
"""
import json
import os
import re
import urllib.request
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from . import kb
from .extract import template

RAG_FILE = Path(__file__).resolve().parent.parent / "data" / "rag_examples.jsonl"
# Use 127.0.0.1, not localhost: on Windows localhost adds about 2 s per call.
# (Our own variable name: the Ollama Docker image already sets OLLAMA_HOST to "0.0.0.0:11434".)
OLLAMA = os.environ.get("CCMS_OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("CCMS_LLM_MODEL", "qwen3:4b")

# The model ignored "Central University of Tamil Nadu is Central" in the prompt,
# so we check known Central bodies in code as well.
CENTRAL_BODY = re.compile(
    r"union of india|ministry of|central university|kendriya vidyalaya|railway|income tax|"
    r"provident fund|epfo|postal|bharat sanchar|bsnl|indian oil|life insurance corporation|"
    r"state bank of india", re.I)


class Retriever:
    """Finds the most similar labelled petitions (TF-IDF on respondent 1 + request)."""

    def __init__(self, path=RAG_FILE):
        with open(path, encoding="utf-8") as fh:
            self.rows = [json.loads(line) for line in fh]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.X = self.vec.fit_transform([self._text(r["respondent_1"], r["request"]) for r in self.rows])

    @staticmethod
    def _text(r1, request):
        return f"{r1} {r1} {request}"  # respondent 1 twice: it matters most

    def similar(self, r1, request, k=4):
        scores = (self.X @ self.vec.transform([self._text(r1, request)]).T).toarray().ravel()
        tpl = template(request)
        # Skip petitions with the same template, otherwise the model just copies the answer.
        best = [self.rows[i] for i in scores.argsort()[::-1] if self.rows[i]["template"] != tpl]
        return best[:k]


SYSTEM = (Path(__file__).resolve().parent / "prompt.txt").read_text(encoding="utf-8")
SYSTEM = SYSTEM.replace("{FORMER_NAMES}", "; ".join(f"{k} -> {v}" for k, v in kb.FORMER_NAMES.items()))
SYSTEM += "\n".join(f"- {d}" for d in kb.DEPARTMENTS)

# JSON schema: "reason" first so the answer comes after the model has explained itself.
SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "party": {"enum": ["State", "Central", "Private"]},
        "department": {"enum": kb.DEPARTMENTS + ["NONE"]},
    },
    "required": ["reason", "party", "department"],
}


def build_message(r1, others, request, examples):
    lines = ["SIMILAR PAST PETITIONS (CCMS cell's answer):"]
    for e in examples:
        others_short = "; ".join(e["other_respondents"])[:140] or "(none)"
        lines.append(f"- Respondent 1: {e['respondent_1']} | Others: {others_short} | Asks for: {e['request']}")
        lines.append(f"  -> {e['party']} / {e['department'] or 'NONE'}")
    lines += ["", "NOW THIS PETITION:", "RESPONDENT 1:", f"1. {r1}", "",
              "OTHER RESPONDENTS (never decide the party from these; if RESPONDENT 1 names no department, "
              "a department named here can help, but only if it fits what the petitioner asks for):"]
    lines += [f"{i}. {o}" for i, o in enumerate(others, 2)] or ["(none)"]
    lines += ["", "WHAT THE PETITIONER ASKS FOR:", request]
    return "\n".join(lines)


def ask_ollama(message):
    options = {"temperature": 0, "seed": 0, "num_ctx": 4096}
    if os.environ.get("CCMS_LLM_THREADS"):  # on Cloud Run, match the vCPUs we pay for
        options["num_thread"] = int(os.environ["CCMS_LLM_THREADS"])
    payload = {"model": MODEL, "stream": False, "think": False, "format": SCHEMA, "options": options,
               "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}]}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(json.loads(r.read())["message"]["content"])


def ollama_running():
    try:
        urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=1)
        return True
    except Exception:
        return False


def second_opinion(pet, retriever, ask=ask_ollama):
    """Ask the LLM. Returns its answer and whether it agrees with the similar petitions."""
    r1, others = pet.respondents[0], pet.respondents[1:]
    request = pet.request or pet.subject
    examples = retriever.similar(r1, request)
    answer = ask(build_message(r1, others, request, examples))

    party = answer["party"]
    dept = answer["department"] if party == "State" and answer["department"] != "NONE" else None
    majority = Counter((e["party"], e["department"]) for e in examples).most_common(1)[0][0]
    return {
        "party": party,
        "department": dept,
        "reason": answer["reason"],
        "agrees_with_examples": majority == (party, dept),
        "central_body_mismatch": bool(CENTRAL_BODY.search(r1)) and party != "Central",
        "evidence": f"Respondent 1: {r1} | Request: {request}",
    }
