# CCMS petition classifier: prototype

[![tests](https://github.com/Sunil12Subu/ccms-prototype/actions/workflows/tests.yml/badge.svg)](https://github.com/Sunil12Subu/ccms-prototype/actions/workflows/tests.yml)

**In one line:** a rulebook for the clear cases; a self-hosted open-source LLM + RAG second opinion for the
hard ones; and code, not the model, decides what a person must check. NLP, RAG and an LLM, each used where it
is the right tool.

Reads a High Court petition PDF as filed and answers two questions for CCMS on the day it is filed:
**who must answer it** (State, Central or Private), and, for a State case, **which of the 38 Tamil Nadu
departments must file the counter affidavit**. It shows the text it relied on, how sure it is, and flags the
cases a person should check.

## Demo

![Demo: petition B26-0015 goes from "Needs review" with the rulebook alone to "Ready to route" with the LLM + RAG second opinion](docs/demo.gif)

Petition B26-0015: the rulebook alone sends it to review (73%); with the LLM + RAG second opinion it is confirmed as Energy and ready to route (97%).

- **Live demo:** on request (recorded demo above). Both services ran on Google Cloud Run (Mumbai) for the review period and are
  now stopped to avoid running costs. They can be redeployed in a few minutes (see "Run it yourself").
- **API:** `POST /api/classify` (form field `file`) - rulebook only, milliseconds
- **LLM + RAG API:** `POST /api/classify-llm` - same schema; rulebook first, LLM + RAG only for review cases
  (Section 7). Without Ollama the endpoint returns the rulebook answer unchanged.

```bash
uv run uvicorn app.main:app --port 8000          # then, in a second terminal:
curl -X POST -F "file=@samples/B19-0002.pdf" http://127.0.0.1:8000/api/classify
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
| **Petitions are templated.** There are only 256 distinct prayers, and only **149 templates** once names, places and numbers are removed ("release water from the *X* tank"). A plain text classifier scores **95%** on a random split but **75%** on prayers it has not seen, because it is memorising templates. | All evaluation uses a **grouped split by prayer template** (`app/extract.py: template()`); numbers for the looser split by exact prayer are given for reference. Rules and domain knowledge do the main work; the ML model is only a second opinion. |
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
PDF ──► 1. NLP EXTRACTION (code) ──► 2. RULEBOOK (code + small ML) ──┬──► confident ──► answer
                                                                    │
                                                                    └──► unsure ──► 3. LLM + RAG ──► 4. DECISION (code)
```

Steps 1-2 in detail (the LLM + RAG steps 3-4 are in Section 7):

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

### Headline: rulebook alone vs rulebook + LLM + RAG

All 1,500 petitions, cleaned labels, grouped 5-fold cross-validation **by prayer template**: no test petition
shares a template with the training data or with the petitions RAG retrieves.

| | Rulebook alone | **Rulebook + LLM + RAG** |
|---|---|---|
| **Routed automatically** | 63.9% | **81.3%** |
| **Correct among those** | 98.4% | **98.1%** |
| Wrong and routed automatically | 15 | 23 |
| Sent to a person | 36.1% | **18.7%** |
| Fully correct (all petitions) | 95.5% | 95.5% |

**What this means:** the LLM + RAG layer takes **261 of the 541 review cases** (48%) off the officer's desk,
and is right on 96.9% of them. Accuracy on what is auto-routed stays at 98%.
Measured with `scripts/evaluate_llm.py`: it replays the saved qwen3:4b answers through the app's own code
(Section 7), so no new model run is needed.

### Rulebook in detail

| | Grouped by template (strict) | Grouped by exact prayer | Labels as given (by prayer) |
|---|---|---|---|
| Party accuracy / macro-F1 | 96.3% / 0.96 | 96.5% / 0.96 | 95.3% / 0.94 |
| Department accuracy / macro-F1 | 95.4% / 0.95 | 95.6% / 0.95 | 89.4% / 0.76 |
| **Routed automatically** | **63.9%** | 82.8% | 82.8% |
| **Correct among those** | **98.4%** | 98.2% | 93.9% |
| Sent to review (correct among those) | 36.1% (90.4%) | 17.2% (83.3%) | 17.2% (76.4%) |

On unseen templates the rulebook stays just as accurate, but it is unsure more often. That is exactly the
gap the LLM + RAG layer fills.

- **Confidence is calibrated.** Answers scored above 0.9 are right 98% of the time. Answers between 0.5 and 0.7 are right only 33–46% of the time, and those always go to review.
- **Error analysis** (grouped by exact prayer). 22 automatically routed answers are scored as wrong; **11 of them sit in a label-conflict group**.
  - The largest error group (10) is the noon-meal cases, where the Union and the State are both respondents. They are always sent to review.
  - The next (9) are bank and association cases that the label calls State, which they are not.
- **Speed:** about 12 ms per petition on the server; about 80 ms round trip from Chennai to the Mumbai deployment.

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
- About 81% are routed straight to the department with the evidence attached (on unseen templates, with the LLM + RAG layer).
- About 19% go to a CCMS cell officer, with a suggested answer, the LLM's view and the reason it was flagged.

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
- **LLM + RAG path:**
  - the model, `qwen3:4b` (open-source, Apache-2.0), is **self-hosted** in Ollama, in the same container / region or on a local PC;
  - the LLM gets only the extracted respondents and request, never the PDF itself;
  - **no document goes to any outside AI service**;
  - the RAG index (`data/rag_examples.jsonl`) holds only extracted fields and labels from the synthetic case-study dataset.
- **Model:**
  - a hand-written, readable knowledge base (`app/kb.py`);
  - two small open-source scikit-learn models (TF-IDF + logistic regression) trained on the cleaned labels;
  - for review cases only: `qwen3:4b` with retrieval of 4 labelled precedents (Section 7).
- **Why:**
  - It runs on a CPU in milliseconds and costs almost nothing.
  - No document leaves the deployment.
  - Every decision is explainable.
  - A CCMS officer can correct the knowledge base without retraining anything.
  - On this data, an explainable rule beats a black box. The hard cases are hard because the *labels* disagree, not because the language is hard.

## 7. LLM + RAG for the hard cases

**Where it sits:** only on petitions the rulebook sends to review. There, a person would otherwise have to
read the petition; that is where a language model adds value. Clear cases never wait for it.

**3. LLM + RAG** (`app/llm_rag.py`)
- **NLP first, code reads:** the LLM never sees the raw page. It gets three labelled pieces from `app/extract.py`:
  - respondent 1;
  - the other respondents, marked "never decide the party from these";
  - the request (the text after "direction to", or after "namely" in appeals and contempt petitions).

  Given the whole page in an earlier experiment, the model read the wrong part (a later respondent, an annexure).
- **RAG:** the 4 most similar labelled petitions (TF-IDF cosine; respondent 1 counted twice + request) go into
  the prompt with the CCMS cell's answer. This teaches the cell's conventions (LIC / SBI / BSNL = Central;
  a "Tamil Nadu ... Association" = Private; which department a Collector case goes to).
  - **Leak-proof:** a petition with the **same template** is never retrieved. Without this, the model copied
    identical cases (templates differing only by place name; appeals repeating the prayer after "namely").
- **LLM:** `qwen3:4b` in Ollama, temperature 0, JSON schema in the order `reason` → `party` → `department`;
  the department must be one of the 38 names or NONE.

**4. Decision by code** (`app/pipeline.py`). The model's own confidence is **not used**: it said 0.90-0.95 on
almost every answer, wrong ones included. A review case is cleared only if **all** of these hold:
- the LLM gives the **same answer as the rulebook**: two independent methods agree;
- the LLM agrees with the majority of the retrieved petitions (it is right 93% of the time when it agrees, 83% when it doesn't);
- respondent 1 is not a known Central body answered as non-Central (the 4B model ignored the explicit
  "Central University of Tamil Nadu is Central" rule, so code backs it up);
- the rulebook did not flag a pattern where CCMS's own labels disagree (private respondent 1 with the
  Government later; Union and State together), and extraction worked.

Otherwise the case stays in review with the rulebook's answer (right 85% of the time on these, against 67% for
the LLM's), and the LLM's view is added to `reason` so the officer sees both.

**Why this rule:** I compared four on the saved run. Requiring agreement with the rulebook cut the wrong
clearances roughly in half for almost no loss in coverage. Adding a token-probability threshold (≥ 0.99)
removed about 50 correct clearances and only 2 wrong ones, so it was dropped.

**End-to-end check** (local PC, RTX 3070, Ollama, `/api/classify-llm`): `B26-0015.pdf` (respondent 1: TNEB) is a rulebook
review case ("model suggests Public Works"); the LLM + RAG confirms Energy and it is cleared, confidence 0.97.
The first request took 3.4 s, including loading the model and building the retrieval index; after that,
about 0.5 s per review case. `B90-0034.pdf` (private respondent 1, Government later) correctly stays in review.

**The LLM + RAG on its own, for reference** (all 1,500, cleaned labels):

| | qwen3:4b + RAG | Rulebook (by template) |
|---|---|---|
| Party accuracy / macro-F1 | 94.5% / 0.93 | 96.3% / 0.96 |
| Department accuracy / macro-F1 | 89.3% / 0.89 | 95.4% / 0.95 |
| Auto-routed / correct among those (its own review rule) | 69.7% / 95.3% | 63.9% / 98.4% |
| Time per petition | 0.5 s GPU (RTX 3070), ~11 s CPU (4 threads) | milliseconds, CPU |

**Models and prompts tried** (code and runs in the `ccms-hybrid` experiment): `qwen3:1.7b` was unusable
(43% fully correct on 100 petitions); `qwen3:8b` was *worse* than `4b` (73% vs 78%) because it over-reasons
("a land dispute, so the State answers"); prompts v2-v4 and a short "rules" prompt were compared on all 1,500.

**Deployed** (`Dockerfile.llm`, `cloudbuild-llm.yaml`, `start-llm.sh`): the same app plus Ollama with
`qwen3:4b` baked into the image, as a second Cloud Run service in Mumbai (4 vCPU / 8 GiB, CPU only).
While it was live, `B26-0015.pdf` was cleared as Energy with "confirmed by LLM + RAG", the same answer as on
the local PC. Measured there: a clear case answered by the rulebook alone took **0.46 s**; a review case that
goes to the LLM took **21.7 s** on 4 vCPU (0.5 s on a local RTX 3070).

## Run it yourself

Requires [uv](https://docs.astral.sh/uv/). Python 3.13 and all packages come from `uv.lock`.

```bash
uv sync                                                # install
uv run pytest                                          # 10 tests (no Ollama needed); also run by GitHub Actions on every push
uv run uvicorn app.main:app --reload                   # http://localhost:8000
uv run python scripts/clean_labels.py <path-to-ccms-ai-case-study>
uv run python scripts/evaluate.py     <path-to-ccms-ai-case-study>
uv run python scripts/train.py        <path-to-ccms-ai-case-study>

# LLM + RAG
ollama pull qwen3:4b                                    # then Ollama serves 127.0.0.1:11434
uv run python scripts/build_rag_index.py <path-to-ccms-ai-case-study>    # data/rag_examples.jsonl
uv run python scripts/evaluate.py <path-to-ccms-ai-case-study> --group template
uv run python scripts/evaluate_llm.py <path-to-ccms-ai-case-study> <ccms-hybrid>/results/runs/qwen3-4b__v4-k4.jsonl
```

On Windows use `http://127.0.0.1:11434`, not `localhost` (that adds ~2 s per call). Override with
`CCMS_OLLAMA_URL` / `CCMS_LLM_MODEL`.

Deploy the rulebook service (Cloud Run, builds from the `Dockerfile`):
```bash
gcloud run deploy ccms-classifier --source . --region asia-south1 --allow-unauthenticated --memory 1Gi --min-instances 1
```

Deploy the LLM + RAG service (image with Ollama and the model, about 7 minutes to build):
```bash
gcloud builds submit --config cloudbuild-llm.yaml --region asia-south1
gcloud run deploy ccms-classifier-llm --image asia-south1-docker.pkg.dev/<project>/cloud-run-source-deploy/ccms-classifier-llm \
  --region asia-south1 --allow-unauthenticated --cpu 4 --memory 8Gi --min-instances 1 --max-instances 1 \
  --concurrency 4 --timeout 300 --cpu-boost --execution-environment gen2
```

## Repository layout

```
app/
  main.py          FastAPI: /api/classify, /api/classify-llm, upload page, /health
  extract.py       PDF → text → respondent list + prayer + request + template()
  pipeline.py      rulebook first, LLM + RAG for review cases, code decides review
  llm_rag.py       finds similar labelled petitions, asks the local LLM
  prompt.txt       the LLM's instructions (plain text, easy to edit)
  kb.py            domain knowledge: respondent types, officer/subject → department, former names
  classifier.py    decision logic, confidence, needs_review, evidence
  model.py         TF-IDF + logistic regression (party, department)
  static/index.html  officer upload page
scripts/           inspect_data.py, clean_labels.py, evaluate.py, train.py,
                   build_rag_index.py, evaluate_llm.py
data/              departments.csv, labels_clean.csv, label_conflicts.csv, rag_examples.jsonl
models/            text_models.joblib (trained model)
samples/           5 petitions used in tests and the demo
tests/             API and pipeline tests
.github/workflows/ tests.yml: runs the tests on every push (GitHub Actions)
```

## Limits and next steps

- **The parser relies on the layout in this dataset** (`-Vs-`, `... Respondents`, `prays that`). A petition in a different format falls back to the ML model alone and is flagged for review.
  - *Next:* an LLM-based extractor (open-source, self-hosted) for unusual layouts.
- **The knowledge base and the LLM prompt's hints were written after studying this data,** so all numbers are somewhat optimistic for truly new subjects.
- **The combined result replays one saved LLM run.** That run retrieved examples from the raw labels; the app retrieves from the cleaned ones. A fresh run may move the numbers a little.
- **Label conflicts** (9 groups, 170 petitions) cap any measured accuracy; they are reported, not relabelled.
- **CPU speed:** the LLM path takes 21.7 s per review case on Cloud Run (4 vCPU, measured) and ~11 s on a 4-thread PC CPU. A GPU makes it 0.5 s. Only review cases (~36% on unseen templates) pay this cost; clear cases stay under a second.
- **The LLM's self-reported confidence is not used** anywhere; review is decided by code.
- *Next for the LLM + RAG layer:* RAG over official TN Government rules on which department handles which subject; case summaries for officers; counter-affidavit outlines.
- **Tamil-language petitions and scanned filings were not in the data.** Tesseract OCR with Tamil (`tam`) is the planned fallback.
