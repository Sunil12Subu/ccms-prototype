"""
Step 1 - Data & domain inspection for the CCMS case study.

Usage:
    pip install pandas pypdf
    python inspect_data.py "C:/path/to/ccms-ai-case-study"

Writes step1_report.txt (paste/share this) and pdf_stats.csv next to this script.
"""
import sys
import re
import random
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

random.seed(42)
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
lines = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def section(t):
    p("\n" + "=" * 20 + f" {t} " + "=" * 20)


# ---------- README ----------
section("README.md")
readme = root / "README.md"
p(readme.read_text(encoding="utf-8", errors="replace")[:5000] if readme.exists() else "README.md not found")

# ---------- labels.csv ----------
section("labels.csv")
lab = pd.read_csv(root / "labels.csv")
p("shape:", lab.shape)
p("columns:", list(lab.columns))
p(lab.head(8).to_string())
p("\nnulls per column:\n" + lab.isna().sum().to_string())


def find_col(df, keys, default=None):
    for c in df.columns:
        if any(k in c.lower() for k in keys):
            return c
    return default


party_col = find_col(lab, ["party"])
dept_col = find_col(lab, ["dep"])
file_col = find_col(lab, ["file", "pdf", "doc", "name", "id"], lab.columns[0])
p(f"\n[guessed] file col={file_col!r} party col={party_col!r} dept col={dept_col!r}")

if party_col:
    p("\nparty distribution:\n" + lab[party_col].value_counts(dropna=False).to_string())
    p("\nparty %:\n" + (lab[party_col].value_counts(normalize=True) * 100).round(1).to_string())

# ---------- departments.csv ----------
section("departments.csv")
dep = pd.read_csv(root / "departments.csv")
p("shape:", dep.shape, "columns:", list(dep.columns))
p(dep.to_string())
dep_name_col = find_col(dep, ["name", "dep"], dep.columns[0])
dep_names = set(dep[dep_name_col].astype(str).str.strip())

if dept_col:
    section("department labels")
    p(lab[dept_col].value_counts(dropna=False).to_string())
    if party_col:
        p("\nparty vs department-is-null:\n" + pd.crosstab(lab[party_col], lab[dept_col].isna()).to_string())
    used = set(lab[dept_col].dropna().astype(str).str.strip())
    p("\nlabel values NOT in departments.csv (exact match):", sorted(used - dep_names) or "none")
    p("departments.csv names never used in labels:", sorted(dep_names - used) or "none")
    # whitespace/case problems
    raw = lab[dept_col].dropna().astype(str)
    p("labels with leading/trailing spaces:", int((raw != raw.str.strip()).sum()))

p("\nduplicate file ids in labels:", int(lab[file_col].duplicated().sum()))
# any extra columns (e.g. split, case_type, notes) are worth knowing about
extra = [c for c in lab.columns if c not in (file_col, party_col, dept_col)]
for c in extra:
    if lab[c].nunique() < 40:
        p(f"\nvalue counts for extra column {c!r}:\n" + lab[c].value_counts(dropna=False).to_string())

# ---------- PDFs ----------
section("PDFs")
pdf_dir = root / "petitions"
pdfs = sorted(pdf_dir.glob("*.pdf")) + sorted(pdf_dir.glob("*.PDF"))
p("pdf count:", len(pdfs))
names = {f.name for f in pdfs} | {f.stem for f in pdfs}
ids = set(lab[file_col].astype(str))
p("label rows with no matching pdf:", len([i for i in ids if i not in names]))
p("pdfs with no label row:", len([f for f in pdfs if f.name not in ids and f.stem not in ids]))

KEYS = {
    "state_of_tn": r"state of tamil\s*nadu",
    "union_of_india": r"union of india",
    "secretary_to_govt": r"secretary to (the )?government",
    "go_ms": r"g\.?\s*o\.?\s*\(?\s*(ms|d|rt|2d)",
    "ministry_of": r"ministry of",
    "respondent_word": r"respondent",
    "collector": r"collector",
    "corporation_board": r"corporation|board|municipal|panchayat|university",
    "bank_ltd": r"\bbank\b|limited|ltd\.?|pvt",
}
TAMIL = re.compile(r"[\u0B80-\u0BFF]")

rows, texts = [], {}
for i, f in enumerate(pdfs):
    try:
        r = PdfReader(str(f))
        pages = [(pg.extract_text() or "") for pg in r.pages]
        txt = "\n".join(pages)
        err = ""
    except Exception as e:  # corrupt / encrypted
        pages, txt, err = [], "", repr(e)[:120]
    n = max(len(pages), 1)
    low = txt.lower()
    row = {
        "pdf_file": f.name,
        "pages": len(pages),
        "chars": len(txt),
        "chars_per_page": len(txt) / n,
        "empty_pages": sum(1 for x in pages if len(x.strip()) < 30),
        "tamil_chars": len(TAMIL.findall(txt)),
        "error": err,
    }
    for k, rx in KEYS.items():
        row[k] = len(re.findall(rx, low))
    rows.append(row)
    texts[f.name] = txt
    if i % 200 == 0:
        print(f"  ...{i}/{len(pdfs)}")

st = pd.DataFrame(rows)
st["likely_scanned"] = st["chars_per_page"] < 100
st.to_csv("pdf_stats.csv", index=False)
p("\npdf stats summary:\n" + st[["pages", "chars", "chars_per_page", "empty_pages", "tamil_chars"]].describe().round(1).to_string())
p("likely scanned (no text layer):", int(st["likely_scanned"].sum()))
p("partially scanned (some empty pages):", int(((st["empty_pages"] > 0) & ~st["likely_scanned"]).sum()))
p("contain Tamil script:", int((st["tamil_chars"] > 20).sum()))
p("unreadable / errors:", int((st["error"] != "").sum()))

# join to labels -> how strong are simple keywords per class?
lab["_key"] = lab[file_col].astype(str)
st["_key"] = st["pdf_file"]
m = st.merge(lab, on="_key", how="inner")
if m.empty:
    st["_key"] = st["pdf_file"].str.replace(r"\.pdf$", "", regex=True, flags=re.I)
    m = st.merge(lab, on="_key", how="inner")
if party_col and not m.empty:
    section("keyword presence (% of docs) by party")
    pres = m[list(KEYS)].gt(0).groupby(m[party_col]).mean().mul(100).round(1)
    p(pres.T.to_string())
    p("\nscanned by party:\n" + pd.crosstab(m[party_col], m["likely_scanned"]).to_string())
    section("tricky combos")
    both = m[(m.state_of_tn > 0) & (m.union_of_india > 0)]
    p("docs mentioning BOTH State of TN and Union of India -> label counts:\n"
      + both[party_col].value_counts().to_string())
    priv_with_state = m[(m[party_col] == "Private") & (m.state_of_tn > 0)]
    p("Private-labelled docs that still mention 'State of Tamil Nadu':", len(priv_with_state))

    # ---------- sample text ----------
    section("SAMPLE TEXT (first 2500 chars) - 3 per party")
    for party, g in m.groupby(party_col):
        for _, r in g.sample(min(3, len(g)), random_state=1).iterrows():
            p(f"\n----- {r['pdf_file']} | party={party} | dept={r.get(dept_col)} | pages={r['pages']} -----")
            p(texts[r["pdf_file"]][:2500])
    hard = m[(m.state_of_tn > 0) & (m.union_of_india > 0)].head(2)
    for _, r in hard.iterrows():
        p(f"\n----- HARD (State+Union) {r['pdf_file']} | party={r[party_col]} | dept={r.get(dept_col)} -----")
        p(texts[r["pdf_file"]][:2500])

Path("step1_report.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nDone -> step1_report.txt and pdf_stats.csv")
