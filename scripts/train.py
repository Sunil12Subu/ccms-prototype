"""
Train the two text models on all cleaned labels and save models/text_models.joblib.

Usage: python scripts/train.py <path-to-ccms-ai-case-study>
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.extract import parse  # noqa: E402
from app.model import MODEL_PATH, TextModels, features  # noqa: E402


def main(data_root: Path):
    lab = pd.read_csv(ROOT / "data" / "labels_clean.csv")
    X = []
    for f in lab.file:
        pet = parse((data_root / "petitions" / f).read_bytes())
        X.append(features(pet.subject, pet.respondents))
    state = ((lab.party == "State") & lab.department.notna()).values
    models = TextModels().fit(X, lab.party, [x for x, s in zip(X, state) if s], lab.department[state])
    models.save()
    print(f"saved {MODEL_PATH} (party on {len(X)} petitions, department on {state.sum()})")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
