# CCMS petition classifier: prototype

Reads a High Court petition PDF as filed and answers two questions for CCMS on the day it is filed:
**who must answer it** (State, Central or Private), and, for a State case, **which of the 38 Tamil Nadu
departments must file the counter affidavit**. It shows the text it relied on, how sure it is, and flags the
cases a person should check.

- **Live page:** https://ccms-classifier-40852825328.asia-south1.run.app
- **API:** `POST https://ccms-classifier-40852825328.asia-south1.run.app/api/classify` (form field `file`)

```bash
curl -X POST -F "file=@samples/B19-0002.pdf" https://ccms-classifier-40852825328.asia-south1.run.app/api/classify
```
```json
{
  "party": "State",
  "department": "Natural Resources",
  "confidence": 0.88,
  "needs_review": false,
  "evidence": "Respondent 1: The District Collector, Ramanathapuram District, Ramanathapuram. | Prayer: ... to close the stone quarry operating near the petitioner's village",
  "reason": "all respondents are State; department matched to the subject of the prayer"
}
```

| Status | When |
|---|---|
| `200` | Answer in the schema above. An unreadable PDF also returns `200`, with `needs_review: true`, so it is never silently dropped. |
| `413` / `415` | File over 20 MB / not a PDF |
| `422` | No `file` field in the form |
| `504` | Reading took longer than 25 s |

---

## 1. What the data showed, and what changed because of it

| Finding | What I changed |
|---|---|
| All 1,500 PDFs have a text layer (no scans, no Tamil script). They are 5–7 pages long, and the cause title and prayer are always on page 2. | `pypdf` text extraction. OCR only as a fallback, which always forces review. |
| Classes are imbalanced: State 60%, Private 25%, Central 16%. | Report macro-F1, not just accuracy. |
| **The file name leaks the label.** `B01`–`B38` map to one department each, `B90` is Private, `B91` is Central. | The model never sees the file name. |
| **Petitions are templated.** There are only 256 distinct prayers. A plain text classifier scores **95%** on a random split but **75%** on prayers it has not seen, because it is memorising templates. | All evaluation uses a **grouped split by prayer subject**. Rules and domain knowledge do the main work; the ML model is only a second opinion. |
| **329 of 884 State cases name no department.** The respondent is only "The District Collector", a board, or an officer. | An officer→department map (Tahsildar → Revenue, TNEB → Energy…) and a subject→department map (ration card → Co-operation, quarry → Natural Resources…). |
| **Later respondents are distractors.** E.g. "Executive Engineer, Water Resources Department" added as a formal party. Using them was wrong **28 times out of 28**. | Only the first State respondent decides the department. |
| **Annexed G.O.s mislead.** For State cases, the attached G.O. names a *different* department 254 times and the right one 91 times. | Only the cause title and the prayer are read; annexures are ignored. |
| **Names mislead.** "Tamil Nadu Mercantile Bank", "TN Hotels / Cricket Association" are private. "Central University of Tamil Nadu" and BSNL are Central. | Explicit patterns in the knowledge base (`app/kb.py`). |
| **43 labels use former department names** (Revenue, P&AR, SW&NMP…). "Industries" means **Natural Resources** for quarry cases. | Mapped to current names. The Industries mapping depends on the subject. |
| **Labels conflict.** 9 groups of identical petitions (170 petitions in total) were labelled differently. CELL-2 shows the most slips. 9 State labels have no department, 4 departments never appear, and 41 labels are dated in the future. | Labels are **not** changed by majority vote. Conflicts are reported in `data/label_conflicts.csv` for the cell to resolve. Changes are made only on definitional grounds (below), and metrics are reported against both raw and cleaned labels. |
| **Some cases are genuinely contested.** With a private respondent first and the Government later, the labels split 14:15. With the Union and the State both respondents, they split about 2:1. | These cases **always go to review**. A rule cannot learn a decision the cell itself has not made consistently. |

Label cleaning (`scripts/clean_labels.py`, 74 labels changed, each with a recorded reason):
- **former_name (43):** an old department name is updated to the current one.
- **all_central (17):** every respondent is a Union body, but the label says otherwise.
- **named_and_subject (15):** respondent 1 names a department, other petitions with the same prayer agree with it, and the label does not.

## 2. How it decides

```
PDF ─► text (pypdf; OCR fallback) ─► cause title + prayer
      ─► type each respondent: State / Central / Private          (app/kb.py)
      ─► party:  one type, or State is respondent 1 → rule
                 mixed list → ML model on the prayer, + review if contested
      ─► department (State only), first source that applies:
                 1. department named by the first State respondent
                 2. department implied by that officer/body
                 3. department implied by the subject of the prayer
                 4. ML model (TF-IDF + logistic regression)
      ─► confidence = rule strength × agreement with the ML model
      ─► needs_review if confidence < 0.80 or a contested pattern
```

## 3. Results

Grouped 5-fold cross-validation: every test petition has a prayer the model never saw in training.

| | Cleaned labels | Labels as given |
|---|---|---|
| Party accuracy / macro-F1 | 96.5% / 0.96 | 95.3% / 0.94 |
| Department accuracy / macro-F1 | 95.6% / 0.95 | 89.4% / 0.76 |
| **Routed automatically** | **82.8%** of petitions | 82.8% |
| **Correct among those** | **98.2%** | 93.9% |
| Sent to review (correct among those) | 17.2% (83.3%) | 17.2% (76.4%) |

- **Confidence is calibrated.** Answers scored above 0.9 are right 98% of the time. Answers between 0.5 and 0.7 are right only 33–46% of the time, and those always go to review.
- **Error analysis.** 22 automatically routed answers are scored as wrong; **11 of them sit in a label-conflict group**.
  - The largest error group (10) is the noon-meal cases, where the Union and the State are both respondents. They are always sent to review.
  - The next (9) are bank and association cases that the label calls State, which they are not.
- **Speed:** about 12 ms per petition on the server; about 80 ms round trip from Chennai.

## 4. Daily use: what could go wrong, and what the prototype does

| Risk | Handling |
|---|---|
| A scanned or damaged PDF | OCR fallback; if it is still unreadable, the answer is `needs_review` with `party: State`. A missed government case costs more than a false alarm. |
| A new respondent or department never seen in training | The rules read department names directly, so even the 4 departments never seen in the labels are handled. If the rules find nothing, the ML model's guess comes with low confidence and goes to review. |
| Distractor respondents, misleading annexures | Only the first State respondent and the prayer are used. |
| A department renamed or split | One-line change in `FORMER_NAMES` in `app/kb.py`; no retraining needed. |
| The same petition tagged differently by different staff | The rules give the same answer every time, and `label_conflicts.csv` shows the cell where it disagreed with itself. |
| Over-trust in the machine | Every answer shows its evidence and its reason. Below 0.80 confidence, or in a contested pattern, it says "Needs review" in plain words. |

## 5. How this changes the CCMS flow, and where a person still decides

**Today:** Registry staff mark a case as a government case by hand → it reaches CCMS days later → the department is picked from the respondent names.
**With this:** the petition is read **on the day it is filed**.
- About 83% are routed straight to the department with the evidence attached.
- About 17% go to a CCMS cell officer, with a suggested answer and the reason it was flagged.

A person still decides:
- every `needs_review` case;
- cases with the Union and the State as co-respondents (both may need to file);
- private-vs-State cases where the Government is a later respondent;
- any department dispute;
- the label conflicts listed in `data/label_conflicts.csv`.

## 6. Where documents go, which model, and why

- **Where documents go:** nowhere outside this service.
  - The PDF is read **in memory inside the container** on Google Cloud Run in **Mumbai (asia-south1)**, and discarded when the response is sent.
  - It is not written to disk, not logged, and not sent to any external AI service.
  - Logs contain only a 10-character hash of the file, the answer and the time taken.
  - Cloud Run keeps standard request logs (time, status, caller IP), and Cloud Build stores the *source code* in the project's bucket.
- **Model:**
  - a hand-written, readable knowledge base (`app/kb.py`);
  - two small open-source scikit-learn models (TF-IDF + logistic regression) trained on the cleaned labels.
- **Why:**
  - It runs on a CPU in milliseconds and costs almost nothing.
  - No document leaves the deployment.
  - Every decision is explainable.
  - A CCMS officer can correct the knowledge base without retraining anything.
  - On this data, an explainable rule beats a black box. The hard cases are hard because the *labels* disagree, not because the language is hard.

## Run it yourself

Requires [uv](https://docs.astral.sh/uv/). Python 3.13 and all packages come from `uv.lock`.

```bash
uv sync                                                # install
uv run pytest                                          # 6 tests
uv run uvicorn app.main:app --reload                   # http://localhost:8000
uv run python scripts/clean_labels.py <path-to-ccms-ai-case-study>
uv run python scripts/evaluate.py     <path-to-ccms-ai-case-study>
uv run python scripts/train.py        <path-to-ccms-ai-case-study>
```

Deploy (Cloud Run, builds from the `Dockerfile`):
```bash
gcloud run deploy ccms-classifier --source . --region asia-south1 --allow-unauthenticated --memory 1Gi --min-instances 1
```

## Repository layout

```
app/
  main.py          FastAPI: /api/classify, upload page, /health
  extract.py       PDF → text → respondent list + prayer
  kb.py            domain knowledge: respondent types, officer/subject → department, former names
  classifier.py    decision logic, confidence, needs_review, evidence
  model.py         TF-IDF + logistic regression (party, department)
  static/index.html  officer upload page
scripts/           inspect_data.py, clean_labels.py, evaluate.py, train.py
data/              departments.csv, labels_clean.csv, label_conflicts.csv
models/            text_models.joblib (trained model)
samples/           5 petitions used in tests and the demo
tests/             API tests
```

## Limits and next steps

- **The parser relies on the layout in this dataset** (`-Vs-`, `... Respondents`, `prays that`). A petition in a different format falls back to the ML model alone and is flagged for review.
  - *Next:* an LLM-based extractor (open-source, self-hosted) for unusual layouts.
- **The knowledge base was written after studying this data,** so the grouped-CV numbers are somewhat optimistic for truly new subjects.
- **Tamil-language petitions and scanned filings were not in the data.** Tesseract OCR with Tamil (`tam`) is the planned fallback.
