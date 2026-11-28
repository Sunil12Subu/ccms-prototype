"""
Measure rulebook alone vs rulebook + LLM + RAG, without running the model again.

It takes the rulebook's cross-validated answers (from scripts/evaluate.py) and the
LLM's saved answers (a ccms-hybrid run file), and replays them through the app's
own code: app/llm_rag.second_opinion and app/pipeline.combine.

Usage: python scripts/evaluate_llm.py <dataset-dir> <run.jsonl> [--rulebook reports/eval_predictions_template.csv]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.extract import parse  # noqa: E402
from app.llm_rag import second_opinion  # noqa: E402
from app.pipeline import combine, retriever  # noqa: E402


def is_correct(df, gold):
    """Party right, and for State cases with a labelled department, department right too."""
    dept_needed = (gold.party == "State") & gold.department.notna()
    dept_right = df.department.fillna("-") == gold.department.fillna("-")
    return (df.party == gold.party) & (~dept_needed | dept_right)


def summary(df, gold):
    ok = is_correct(df, gold)
    auto = ~df.needs_review.astype(bool)
    return {"auto-routed": f"{auto.mean():.1%}", "correct among auto": f"{ok[auto].mean():.1%}",
            "wrong but auto-routed": int((~ok & auto).sum()), "fully correct": f"{ok.mean():.1%}"}


ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("run")
ap.add_argument("--rulebook", default=str(ROOT / "reports" / "eval_predictions_template.csv"))
args = ap.parse_args()

rb = pd.read_csv(args.rulebook)
gold = rb[["party", "department"]]
saved = {}
for line in open(args.run, encoding="utf-8"):
    r = json.loads(line)
    if r.get("party"):
        saved[r["file"]] = r

rulebook, llm_alone, combined = [], [], []
for row in rb.itertuples():
    rule = {"party": row.pred_party,
            "department": row.pred_department if isinstance(row.pred_department, str) else None,
            "confidence": row.pred_confidence, "needs_review": bool(row.pred_needs_review),
            "evidence": row.pred_evidence, "reason": row.pred_reason}
    rulebook.append(rule)
    s = saved.get(row.file)
    llm_alone.append({"party": s["party"] if s else None, "department": s["department"] if s else None,
                      "needs_review": s["needs_review"] if s else True})
    if rule["needs_review"] and s:
        pet = parse((Path(args.data) / "petitions" / row.file).read_bytes())
        fake_ask = lambda _msg: {"party": s["party"], "department": s["department"] or "NONE", "reason": s["reason"]}
        rule = combine(rule, second_opinion(pet, retriever(), fake_ask))
    combined.append(rule)

table = pd.DataFrame({
    "rulebook alone": summary(pd.DataFrame(rulebook), gold),
    "LLM + RAG alone": summary(pd.DataFrame(llm_alone), gold),
    "rulebook + LLM + RAG": summary(pd.DataFrame(combined), gold),
}).T
print(f"{len(rb)} petitions, rulebook file {Path(args.rulebook).name}\n")
print(table.to_string())

review = pd.DataFrame(rulebook).needs_review
cleared = review & ~pd.DataFrame(combined).needs_review
ok = is_correct(pd.DataFrame(combined), gold)
print(f"\nrulebook review cases: {review.sum()}, cleared by the LLM: {cleared.sum()}, "
      f"right on cleared: {ok[cleared].mean():.1%}")
