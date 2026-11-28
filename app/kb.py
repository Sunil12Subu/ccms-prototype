"""
Domain knowledge: how to recognise who a respondent is.

Kept as plain lists so a CCMS cell officer can read and correct it without
touching the model. Order matters inside each list: the first match wins, so
specific patterns sit above general ones (e.g. "Central University" before
"University").
"""
import csv
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

with open(DATA_DIR / "departments.csv", encoding="utf-8") as fh:
    DEPARTMENTS = [row["department"].strip() for row in csv.DictReader(fh)]


def norm(text: str) -> str:
    """Lower-case, '&' -> 'and', collapse spaces. Used for all matching."""
    text = text.replace("&", " and ").replace("Dept.", "Department")
    return re.sub(r"\s+", " ", text).strip().lower()


# Names still used in petitions (and in older CCMS labels) for departments
# that have since been renamed or split. Mapped to the current official name.
# "Industries" is deliberately absent: it can mean Natural Resources (mines,
# quarries) or Industries, Investment Promotion and Commerce, so the subject
# has to decide - see FORMER_INDUSTRIES below.
FORMER_NAMES = {
    "revenue": "Revenue and Disaster Management",
    "personnel and administrative reforms": "Human Resource Management",
    "social welfare and nutritious meal programme": "Social Welfare and Women Empowerment",
    "labour and employment": "Labour Welfare and Skill Development",
    "agriculture": "Agriculture and Farmers Welfare",
    "backward classes, most backward classes and minorities welfare": "Backward Classes and Minorities Welfare",
    "public works": "Public Works",
}
MINING_WORDS = re.compile(r"quarr|mine|mining|mineral|granite|sand", re.I)


def resolve_former_industries(subject: str) -> str:
    if MINING_WORDS.search(subject or ""):
        return "Natural Resources"
    return "Industries, Investment Promotion and Commerce"


# ---------------------------------------------------------------------------
# Party patterns. Checked in this order: CENTRAL, STATE, PRIVATE.
# ---------------------------------------------------------------------------
CENTRAL_PATTERNS = [
    r"union of india", r"government of india", r"\bministry of\b",
    r"central university", r"southern railway", r"\brailway", r"passport",
    r"national highways authority", r"\bnhai\b", r"provident fund",
    r"\bepfo\b", r"kendriya vidyalaya", r"indian oil", r"\biocl?\b",
    r"\bbsnl\b", r"bharat sanchar", r"life insurance corporation", r"state bank of india",
    r"income tax", r"\bcustoms\b", r"central gst|cgst", r"post ?master|postal",
    r"reserve bank", r"food corporation of india", r"\bcbse\b", r"\baiims\b",
    r"airports authority", r"\bongc\b", r"\bnlc\b",
]

STATE_PATTERNS = [
    r"government of tamil ?nadu", r"state of tamil ?nadu",
    r"secretary to (the )?government", r"fort st\.? george",
    r"district collector", r"\bcollector\b", r"tahsildar",
    r"revenue divisional officer", r"village administrative officer",
    r"superintendent of police", r"commissioner of police",
    r"inspector of police", r"police station", r"prohibition enforcement",
    r"sub[- ]registrar", r"assistant commissioner \(st\)", r"commercial tax",
    r"district [a-z ]*officer", r"block development officer",
    r"panchayat", r"municipality", r"commissioner, [a-z ]+ corporation",
    r"greater chennai corporation", r"tangedco", r"\btneb\b",
    r"electricity distribution", r"twad", r"housing board",
    r"metropolitan development authority", r"\bcmda\b", r"local planning authority",
    r"sipcot", r"public service commission", r"\btnpsc\b", r"\baavin\b",
    r"co-?operative", r"state transport corporation", r"\btnstc\b",
    r"pollution control board", r"anna university", r"university",
    r"government (arts|medical|polytechnic|higher secondary|hospital|college)",
    r"director(ate)? of", r"director of public instruction", r"\bdpi\b",
    r"hindu religious", r"hr ?(and|&) ?ce", r"arulmigu", r"joint registrar",
    r"regional transport officer", r"executive engineer", r"superintending engineer",
    r"joint director", r"\bdean\b", r"educational officer", r"forest officer",
    r"tamil nadu [a-z ]*(board|corporation|commission|authority)\b",
]

# Bodies that carry "Tamil Nadu" in their name but are not run by the State.
PRIVATE_PATTERNS = [
    r"\bm/s\.?", r"pvt\.?\s*ltd", r"private limited", r"mercantile bank",
    r"association", r"\btrust\b", r"correspondent", r"matriculation",
    r"\bsociety\b(?!.*co-?operative)", r"builders", r"agencies", r"constructions",
    r"textiles", r"\bltd\b", r"limited", r"\bbank\b",
]

# A bare personal name, e.g. "K. Rajammal." or "S. Ganesan".
PERSON_NAME = re.compile(r"^(?:[A-Z]\.\s?){1,3}[A-Z][a-z]+\.?$")


def respondent_type(text: str) -> str:
    """Return CENTRAL / STATE / PRIVATE / UNKNOWN for one respondent entry."""
    t = norm(text)
    if any(re.search(p, t) for p in CENTRAL_PATTERNS):
        return "CENTRAL"
    # Co-operative federations like Aavin are State-run, but a "Ltd." alone is not.
    if any(re.search(p, t) for p in STATE_PATTERNS):
        return "STATE"
    if any(re.search(p, t) for p in PRIVATE_PATTERNS) or PERSON_NAME.match(text.strip()):
        return "PRIVATE"
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# Officer / body -> department, for respondents that do not name a department.
# ---------------------------------------------------------------------------
OFFICE_TO_DEPARTMENT = [
    (r"tahsildar|revenue divisional officer|village administrative officer", "Revenue and Disaster Management"),
    (r"superintendent of police|commissioner of police|inspector of police|police station|prohibition enforcement", "Home, Prohibition and Excise"),
    (r"sub[- ]registrar|assistant commissioner \(st\)|commercial tax", "Commercial Taxes and Registration"),
    (r"district social welfare officer|noon meal", "Social Welfare and Women Empowerment"),
    (r"differently abled", "Welfare of Differently Abled Persons"),
    (r"adi dravidar", "Adi Dravidar and Tribal Welfare"),
    (r"backward classes", "Backward Classes and Minorities Welfare"),
    (r"block development officer|district panchayat officer|panchayat union", "Rural Development and Panchayat Raj"),
    (r"municipality|greater chennai corporation|commissioner, [a-z ]+ corporation|twad|water supply and drainage", "Municipal Administration and Water Supply"),
    (r"housing board|metropolitan development authority|\bcmda\b|local planning authority", "Housing and Urban Development"),
    (r"tangedco|\btneb\b|electricity", "Energy"),
    (r"state transport corporation|\btnstc\b|regional transport officer", "Transport"),
    (r"pollution control board|forest officer", "Environment, Climate Change and Forests"),
    (r"joint registrar of co-?operative|district supply officer|civil supplies", "Co-operation, Food and Consumer Protection"),
    (r"hindu religious|hr ?& ?ce|arulmigu", "Tourism, Culture and Religious Endowments"),
    (r"director of school education|public instruction|\bdpi\b|educational officer", "School Education"),
    (r"collegiate education|university|government arts college", "Higher Education"),
    (r"health services|medical college|\bdean\b|primary health", "Health and Family Welfare"),
    (r"\bpwd\b|public works", "Public Works"),
    (r"water resources", "Water Resources"),
    (r"highways", "Highways and Minor Ports"),
    (r"sipcot", "Industries, Investment Promotion and Commerce"),
    (r"public service commission|\btnpsc\b", "Human Resource Management"),
    (r"\baavin\b|milk producers", "Animal Husbandry, Dairying and Fisheries"),
]


def named_department(text: str, subject: str = ""):
    """
    Return the department a respondent entry names outright
    ("..., School Education Department, ..." or "Department of Home, ...").
    Former names are mapped to current ones. None if no department is named.
    """
    t = norm(text)
    # Longest official names first so "Public Works" doesn't swallow "Public".
    for dept in sorted(DEPARTMENTS, key=len, reverse=True):
        n = norm(dept)
        if f"{n} department" in t or f"department of {n}" in t:
            return dept
    m = re.search(r"([a-z ,]+?) department", t)
    if m:
        name = m.group(1).split(",", 1)[-1].strip() if "secretary" in m.group(1) else m.group(1).strip()
        name = re.sub(r"^(the |its )", "", name)
        if name in FORMER_NAMES:
            return FORMER_NAMES[name]
        if name == "industries":
            return resolve_former_industries(subject)
    return None


def office_department(text: str):
    """Department implied by an officer or body ("The Tahsildar" -> Revenue)."""
    t = norm(text)
    for pattern, dept in OFFICE_TO_DEPARTMENT:
        if re.search(pattern, t):
            return dept
    return None


# ---------------------------------------------------------------------------
# Subject -> department, used only when the respondent list names no
# department and no recognisable office (typically "The District Collector").
# This is standard Tamil Nadu administrative knowledge, not learned weights.
# ---------------------------------------------------------------------------
SUBJECT_TO_DEPARTMENT = [
    (r"quarr|mining|mineral|granite|sand mining", "Natural Resources"),
    (r"liquor|tasmac|arrack|prohibition", "Home, Prohibition and Excise"),
    (r"family card|ration card|fair price shop|civil supplies", "Co-operation, Food and Consumer Protection"),
    (r"scheduled caste|scheduled tribe|adi dravidar|\bsc/st\b|tribal", "Adi Dravidar and Tribal Welfare"),
    (r"elephant|wild animal|forest|tree felling", "Environment, Climate Change and Forests"),
    (r"flood|cyclone|drought|disaster relief", "Revenue and Disaster Management"),
    (r"patta|land encroachment|encroachment|land acquisition|chitta|adangal", "Revenue and Disaster Management"),
    (r"rural housing|panchayat|rural employment|mgnrega|village road", "Rural Development and Panchayat Raj"),
    (r"tank|dam|irrigation|canal|samba crop", "Water Resources"),
    (r"tricycle|differently abled|disability", "Welfare of Differently Abled Persons"),
    (r"noon meal|marriage assistance|widow|old age pension|women", "Social Welfare and Women Empowerment"),
    (r"school|teacher|students?\b", "School Education"),
    (r"hospital|medical|health|doctor|nurse", "Health and Family Welfare"),
]


def subject_department(subject: str):
    s = norm(subject)
    for pattern, dept in SUBJECT_TO_DEPARTMENT:
        if re.search(pattern, s):
            return dept
    return None
