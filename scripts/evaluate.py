"""
Grouped 5-fold cross-validation of the full pipeline (rules + model + review
flag). Petitions with the same prayer subject are always in the same fold, so
every test petition has a prayer the model has not seen. A random split would
mostly measure memorised templates (95% vs 75% for a plain text model).

Usage: python scripts/evaluate.py <path-to-ccms-ai-case-study> [--group subject|template]
  --group subject  (default) petitions with the same prayer subject share a fold (256 groups)
  --group template stricter: the same prayer TEMPLATE (names, places, numbers removed;
                   149 groups) shares a fold - the rule the LLM + RAG evaluation uses
Writes reports/eval_predictions.csv (or eval_predictions_template.csv) and prints the metrics.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.classifier import classify  # noqa: E402
from app.extract import parse, template  # noqa: E402
from app.model import TextModels, features  # noqa: E402


def score(df, party_col, dept_col, title):
    st = df[(df[party_col] == "State") & df[dept_col].notna()]
    joint = (df.pred_party == df[party_col]) & (
        (df[party_col] != "State") | (df.pred_department == df[dept_col]) | df[dept_col].isna())
    print(f"\n== {title}")
    print(f"party      accuracy {accuracy_score(df[party_col], df.pred_party):.3f}   "
          f"macro-F1 {f1_score(df[party_col], df.pred_party, average='macro'):.3f}")
    print(f"department accuracy {accuracy_score(st[dept_col], st.pred_department.fillna('-')):.3f}   "
          f"macro-F1 {f1_score(st[dept_col], st.pred_department.fillna('-'), average='macro'):.3f}"
          f"   (n={len(st)}, State with a department)")
    auto = ~df.needs_review
    print(f"fully correct {joint.mean():.3f} | auto-routed {auto.mean():.1%} of petitions, "
          f"{joint[auto].mean():.1%} correct | sent to review {(~auto).mean():.1%}, {joint[~auto].mean():.1%} correct")
    return joint


def main(data_root: Path, group: str = "subject"):
    lab = pd.read_csv(ROOT / "data" / "labels_clean.csv")
    pets = {f: parse((data_root / "petitions" / f).read_bytes()) for f in lab.file}
    X = np.array([features(pets[f].subject, pets[f].respondents) for f in lab.file])
    groups = lab.subject if group == "subject" else lab.file.map(lambda f: template(pets[f].request))
    print(f"grouped by {group}: {groups.nunique()} groups")

    preds = [None] * len(lab)
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, groups=groups)):
        trd = lab.iloc[tr]
        st = (trd.party == "State") & trd.department.notna()
        models = TextModels().fit(X[tr], trd.party, X[tr][st.values], trd.department[st])
        for i in te:
            preds[i] = classify(pets[lab.file[i]], models)
        print(f"fold {k + 1}/5 done")

    out = pd.concat([lab, pd.DataFrame(preds).add_prefix("pred_")], axis=1)
    out["needs_review"] = out.pred_needs_review
    joint = score(out, "party", "department", "against CLEAN labels")
    score(out, "raw_party", "raw_department", "against RAW labels (as given)")

    out["correct"] = joint
    bins = pd.cut(out.pred_confidence, [0, .5, .6, .7, .8, .9, .95, 1.0])
    print("\ncalibration (clean labels): share correct per confidence band")
    print(out.groupby(bins, observed=True).correct.agg(["count", "mean"]).round(3).to_string())

    conflict_files = set(" ".join(pd.read_csv(ROOT / "data" / "label_conflicts.csv").files).split())
    auto_wrong = out[~joint & ~out.needs_review]
    in_conflict = auto_wrong.file.isin(conflict_files).sum()
    print(f"\nauto-routed but scored wrong: {len(auto_wrong)} - of these, {in_conflict} sit in a group of "
          f"identical petitions that CCMS itself labelled differently (data/label_conflicts.csv)")

    print("\nmost common mistakes (clean labels):")
    wrong = out[~joint]
    print((wrong.party + " / " + wrong.department.fillna("-") + "  ->  " + wrong.pred_party + " / "
           + wrong.pred_department.fillna("-")).value_counts().head(15).to_string())

    (ROOT / "reports").mkdir(exist_ok=True)
    name = "eval_predictions.csv" if group == "subject" else "eval_predictions_template.csv"
    out.drop(columns=["needs_review"]).to_csv(ROOT / "reports" / name, index=False)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--group", choices=["subject", "template"], default="subject")
    a = ap.parse_args()
    main(Path(a.data), a.group)
