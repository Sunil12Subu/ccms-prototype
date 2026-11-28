"""
Two small text classifiers (TF-IDF + logistic regression), trained on the
cleaned labels. They read only the prayer and the respondent list.

They are the "second opinion" next to the rules in classifier.py, and the main
signal when the respondent list names no department (e.g. only "The District
Collector"). Runs on CPU in milliseconds; no document leaves the server.
"""
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from . import kb

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "text_models.joblib"


def features(subject: str, respondents: list) -> str:
    """One string per petition: prayer + typed respondent tokens + respondents."""
    tags = " ".join(f"r{i}_{kb.respondent_type(r).lower()}" for i, r in enumerate(respondents[:4], 1))
    return f"{subject} {tags} {' '.join(respondents)}"


def _pipeline():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
        LogisticRegression(C=10, max_iter=3000, class_weight="balanced"),
    )


class TextModels:
    def __init__(self, party=None, dept=None):
        self.party, self.dept = party, dept

    def fit(self, X, party_y, dept_X, dept_y):
        self.party = _pipeline().fit(X, party_y)
        self.dept = _pipeline().fit(dept_X, dept_y)
        return self

    @staticmethod
    def _top(model, x):
        probs = model.predict_proba([x])[0]
        i = probs.argmax()
        return model.classes_[i], float(probs[i])

    def predict_party(self, x):
        return self._top(self.party, x)

    def predict_dept(self, x):
        return self._top(self.dept, x)

    def save(self, path=MODEL_PATH):
        path.parent.mkdir(exist_ok=True)
        joblib.dump({"party": self.party, "dept": self.dept}, path)

    @classmethod
    def load(cls, path=MODEL_PATH):
        m = joblib.load(path)
        return cls(m["party"], m["dept"])
