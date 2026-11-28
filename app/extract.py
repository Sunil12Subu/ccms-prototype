"""
PDF -> text, plus the three parts of a petition we actually rely on:
the respondent list, the prayer, and the case header.

Annexures (G.O. copies, representations) are ignored on purpose: in the data
they name a different department from the answering one far more often than
the right one.
"""
import io
import re
from dataclasses import dataclass, field

from pypdf import PdfReader

MIN_CHARS_PER_PAGE = 100  # below this a page is probably a scan


@dataclass
class Petition:
    pages: list
    used_ocr: bool = False
    case_header: str = ""
    respondents: list = field(default_factory=list)  # one string per respondent
    respondents_block: str = ""
    prayer: str = ""
    subject: str = ""          # the prayer with boilerplate removed
    request: str = ""          # like subject, but handles "namely" in appeals
    problems: list = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.pages)


def read_pdf(data: bytes) -> tuple[list, bool]:
    """Return (page texts, used_ocr). OCR only runs if the text layer is empty."""
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        reader.decrypt("")
    pages = [(p.extract_text() or "") for p in reader.pages]
    if pages and sum(len(p) for p in pages) / len(pages) >= MIN_CHARS_PER_PAGE:
        return pages, False
    return _ocr(data) or pages, True


def _ocr(data: bytes):
    """Scanned-PDF fallback. Needs tesseract + pdf2image; returns None if absent."""
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
    except ImportError:
        return None
    images = convert_from_bytes(data, dpi=200, first_page=1, last_page=4)
    return [pytesseract.image_to_string(img, lang="eng") for img in images]


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_respondents(block: str) -> list:
    """'1. Foo, Chennai. 2. Bar.' -> ['Foo, Chennai.', 'Bar.']"""
    parts = re.split(r"(?:^|\s)\d{1,2}\.\s+(?=[A-Z])", block)
    return [p.strip() for p in parts if p.strip()]


def request_text(prayer: str) -> str:
    """What the petitioner asks for. In appeals the original request comes after "namely"."""
    s = re.search(r"\bnamely,?\s+(.*)", prayer) or re.search(r"(?:direction|directed) to (.*)", prayer)
    return (s.group(1) if s else prayer).strip(" ,")


def _norm(s: str) -> str:
    s = s.lower().replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


def template(request: str) -> str:
    """The request without names, places and numbers, so that "release water from the
    Paramakudi tank" and "... the Gudiyatham tank" count as the same template."""
    s = re.sub(r"\b[A-Z][\w.'&-]*", " ", request)
    s = re.sub(r"[\d./-]+", " ", s)
    return _norm(s)


def parse(data: bytes) -> Petition:
    pages, used_ocr = read_pdf(data)
    pet = Petition(pages=pages, used_ocr=used_ocr)
    if used_ocr:
        pet.problems.append("no text layer - read with OCR" if any(pages) else "no readable text")

    text = _flat(pet.text)

    m = re.search(r"((?:W\.P|W\.A|Cont\.P|Crl\.O\.P|C\.R\.P|W\.M\.P)\.?\s?(?:\(MD\))?\s*No\.[^A-Z]{0,30}of \d{4})", text)
    pet.case_header = m.group(1) if m else ""

    # The full cause title repeats on page 2; the index page has a short form
    # ("Government of Tamil Nadu and 1 others"), so take the longest match.
    blocks = re.findall(r"-\s*Vs\.?\s*-(.*?)\.\.\.\s*Respondents?", text, re.I)
    if blocks:
        pet.respondents_block = max(blocks, key=len).strip()
        pet.respondents = split_respondents(pet.respondents_block)
    else:
        pet.problems.append("could not find the respondent list")

    m = re.search(r"prays? that (.*?)(?:,? and pass such|Dated at)", text, re.I)
    if m:
        pet.prayer = m.group(1).strip()
        s = re.search(r"(?:direction|directed) to (.*)", pet.prayer)
        pet.subject = (s.group(1) if s else pet.prayer).strip(" ,")
        pet.request = request_text(pet.prayer)
    else:
        pet.problems.append("could not find the prayer")
    return pet
