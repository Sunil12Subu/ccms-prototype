"""Run with: pytest -q"""
from pathlib import Path

from fastapi.testclient import TestClient

from app.kb import DEPARTMENTS
from app.main import app

client = TestClient(app)
SAMPLES = Path(__file__).resolve().parent.parent / "samples"
KEYS = {"party", "department", "confidence", "needs_review", "evidence", "reason"}


def post(name):
    with open(SAMPLES / name, "rb") as fh:
        return client.post("/api/classify", files={"file": (name, fh, "application/pdf")})


def test_schema_on_every_sample():
    for pdf in SAMPLES.glob("*.pdf"):
        r = post(pdf.name)
        assert r.status_code == 200
        body = r.json()
        assert set(body) == KEYS
        assert body["party"] in {"State", "Central", "Private"}
        assert 0.0 <= body["confidence"] <= 1.0
        assert isinstance(body["needs_review"], bool)
        if body["party"] == "State":
            assert body["department"] in DEPARTMENTS
        else:
            assert body["department"] is None


def test_known_answers():
    assert post("B11-0001.pdf").json()["department"] == "Revenue and Disaster Management"
    assert post("B91-0034.pdf").json()["party"] == "Central"
    assert post("B90-0321.pdf").json()["party"] == "Private"          # "Tamil Nadu Mercantile Bank" is private
    assert post("B19-0002.pdf").json()["department"] == "Natural Resources"  # Collector + quarry
    assert post("B90-0034.pdf").json()["needs_review"] is True        # private R1, Government R2


def test_rejects_non_pdf():
    r = client.post("/api/classify", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_broken_pdf_is_flagged_not_crashed():
    r = client.post("/api/classify", files={"file": ("bad.pdf", b"%PDF-1.4 garbage", "application/pdf")})
    assert r.status_code == 200 and r.json()["needs_review"] is True


def test_missing_file_field():
    assert client.post("/api/classify").status_code == 422


def test_page_and_health():
    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}
