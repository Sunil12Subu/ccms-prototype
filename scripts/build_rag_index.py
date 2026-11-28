"""
Build data/rag_examples.jsonl: the labelled petitions the LLM + RAG step searches.
One line per petition with the extracted fields and its label. No other PDF text is kept.

Usage: python scripts/build_rag_index.py <path-to-ccms-ai-case-study>
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.extract import parse, template  # noqa: E402


def main(data_root: Path):
    lab = pd.read_csv(ROOT / "data" / "labels_clean.csv")
    lab = lab[~((lab.party == "State") & lab.department.isna())]
    n = 0
    with open(ROOT / "data" / "rag_examples.jsonl", "w", encoding="utf-8") as out:
        for f, party, dept in zip(lab.file, lab.party, lab.department):
            pet = parse((data_root / "petitions" / f).read_bytes())
            if not pet.respondents or not pet.request:
                continue
            out.write(json.dumps({"file": f, "respondent_1": pet.respondents[0],
                                  "other_respondents": pet.respondents[1:], "request": pet.request,
                                  "template": template(pet.request), "party": party,
                                  "department": dept if isinstance(dept, str) else None},
                                 ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} examples to data/rag_examples.jsonl")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
