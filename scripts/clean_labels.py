"""
Build data/labels_clean.csv from the raw labels.csv, and an audit report of
conflicting labels in data/label_conflicts.csv.

Every change is written with a reason, so the cleaning can be checked (and
undone) by the CCMS cell. Metrics are reported against both raw and clean
labels in scripts/evaluate.py.

Rules that change a label - each rests on a definition or on two independent
signals, never on a vote among labels:
  1. former_name       - department name that has since changed -> current name
  2. all_central       - every respondent is a Union body (Income Tax, LIC,
                         EPFO, Railways...) but the label says Private / State
  3. named_and_subject - respondent 1 names a department, other petitions with
                         the same prayer agree with that department, label does not

Report only (no label is changed):
  label_conflicts.csv  - groups of petitions with the same prayer and the same
                         respondents that were labelled differently. Identical
                         petitions must have the same answer, so at least one
                         label in each group is wrong, but we do not guess which.

Usage: python scripts/clean_labels.py <path-to-ccms-ai-case-study>
"""
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import kb  # noqa: E402
from app.extract import parse  # noqa: E402

OUT = ROOT / "data" / "labels_clean.csv"
CONFLICTS = ROOT / "data" / "label_conflicts.csv"


def subject_key(subject: str) -> str:
    """Prayer subject with numbers removed: groups template-identical prayers."""
    return re.sub(r"\d+", "#", subject).strip().lower()


def main(root: Path):
    raw = pd.read_csv(root / "labels.csv")
    rows = []
    for r in raw.itertuples():
        pet = parse((root / "petitions" / r.file).read_bytes())
        rows.append({
            "file": r.file,
            "court": r.court,
            "labelled_by": r.labelled_by,
            "raw_party": r.party,
            "raw_department": r.department if isinstance(r.department, str) else None,
            "subject": subject_key(pet.subject),
            "respondents_key": re.sub(r"\d", "", pet.respondents_block).strip(),
            "types": "|".join(kb.respondent_type(x) for x in pet.respondents),
            "r1_named": next((kb.named_department(x, pet.subject) for x in pet.respondents
                              if kb.respondent_type(x) == "STATE"), None),
            "pet_subject": pet.subject,
        })
    d = pd.DataFrame(rows)
    d["party"] = d.raw_party
    d["department"] = d.raw_department
    d["change_reason"] = ""

    def change(mask, reason, party=None, dept=None):
        idx = d.index[mask]
        if party is not None:
            d.loc[idx, "party"] = party
        if dept is not None:
            d.loc[idx, "department"] = d.loc[idx].apply(dept, axis=1)
        d.loc[idx, "change_reason"] = (d.loc[idx, "change_reason"] + ";" + reason).str.strip(";")

    # 1. former names
    def current_name(row):
        if row.department == "Industries":
            return kb.resolve_former_industries(row.pet_subject)
        return kb.FORMER_NAMES.get(row.department.lower(), row.department)

    change(d.department.notna() & ~d.department.isin(kb.DEPARTMENTS), "former_name", dept=current_name)

    # 2. all respondents are Union bodies
    all_central = d.types.str.split("|").map(lambda t: set(t) == {"CENTRAL"})
    change(all_central & (d.party != "Central"), "all_central", party="Central", dept=lambda r: None)

    # 3. respondent 1 names a department and the same prayer elsewhere agrees
    state = d[(d.party == "State") & d.department.notna()]
    by_subject = state.groupby("subject").department.agg(Counter)

    def subject_agrees(row):
        c = by_subject.get(row.subject, Counter()).copy()
        c[row.department] -= 1  # leave this petition out
        top = c.most_common(1)
        return bool(top) and top[0][1] > 0 and top[0][0] == row.r1_named

    m = (d.party == "State") & d.department.notna() & d.r1_named.notna() & (d.r1_named != d.department)
    m &= d.apply(subject_agrees, axis=1)
    change(m, "named_and_subject", dept=lambda r: r.r1_named)

    out = d[["file", "court", "labelled_by", "raw_party", "raw_department",
             "party", "department", "change_reason", "subject"]]
    out.to_csv(OUT, index=False)

    # Report: identical petitions, different labels (after the changes above).
    d["label"] = d.party + " | " + d.department.fillna("-")
    groups = []
    for (subject, resp), g in d.groupby(["subject", "respondents_key"]):
        if g.label.nunique() > 1:
            groups.append({
                "subject": subject,
                "respondents": resp,
                "petitions": len(g),
                "labels": "; ".join(f"{k} x{v}" for k, v in Counter(g.label).most_common()),
                "labellers": "; ".join(f"{k} x{v}" for k, v in Counter(g.labelled_by).most_common()),
                "files": " ".join(g.file),
            })
    conflicts = pd.DataFrame(groups).sort_values("petitions", ascending=False)
    conflicts.to_csv(CONFLICTS, index=False)

    changed = out[out.change_reason != ""]
    print(f"wrote {OUT} - {len(changed)} of {len(out)} labels changed")
    print(changed.change_reason.str.split(";").explode().value_counts().to_string())
    print("\nchanges by labeller:\n" + changed.labelled_by.value_counts().to_string())
    print(f"\nwrote {CONFLICTS} - {len(conflicts)} groups of identical petitions with conflicting labels "
          f"({int(conflicts.petitions.sum())} petitions)")
    print("State rows without a department:", int(((out.party == "State") & out.department.isna()).sum()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
