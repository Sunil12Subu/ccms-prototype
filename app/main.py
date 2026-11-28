"""
Web layer: the officer upload page and POST /api/classify.

Privacy: the uploaded PDF is held in memory for the length of the request and
then dropped. It is never written to disk, never logged, and never sent to any
outside service - the whole model runs inside this container. Logs carry only
a short hash of the file, timings and the outcome.
"""
import asyncio
import hashlib
import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from .classifier import classify
from .extract import parse
from . import llm_rag
from .model import TextModels
from .pipeline import classify_with_llm

MAX_BYTES = 20 * 1024 * 1024   # 20 MB; real petitions are far smaller
TIMEOUT_SECONDS = 25           # stay inside any caller's timeout
LLM_TIMEOUT_SECONDS = 120      # the LLM takes ~11 s per case on a CPU
STATIC = Path(__file__).resolve().parent / "static"

log = logging.getLogger("ccms")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="CCMS petition classifier (prototype)", docs_url="/docs", redoc_url=None)
models = TextModels.load()  # loaded once at start-up, not per request


def _run(data: bytes) -> dict:
    return classify(parse(data), models)


def _run_llm(data: bytes) -> dict:
    return classify_with_llm(data, models)


@app.post("/api/classify")
async def classify_pdf(file: UploadFile = File(...)):
    """Rulebook only. Answers in milliseconds."""
    return await _handle(file, _run, TIMEOUT_SECONDS, "rulebook")


@app.post("/api/classify-llm")
async def classify_pdf_llm(file: UploadFile = File(...)):
    """Rulebook, plus an LLM + RAG second opinion on the cases it is unsure about."""
    return await _handle(file, _run_llm, LLM_TIMEOUT_SECONDS, "llm")


async def _handle(file: UploadFile, fn, timeout: float, path: str):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 20 MB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "That file is not a PDF.")

    tag = hashlib.sha256(data).hexdigest()[:10]
    start = time.perf_counter()
    try:
        result = await asyncio.wait_for(run_in_threadpool(fn, data), timeout)
    except asyncio.TimeoutError:
        log.warning("file=%s timeout", tag)
        raise HTTPException(504, "Reading this PDF took too long. Please send it for manual tagging.")
    except Exception as exc:  # corrupt or unusual PDF: answer in the same schema, flagged
        log.warning("file=%s unreadable: %s", tag, type(exc).__name__)
        result = {
            "party": "State", "department": None, "confidence": 0.0, "needs_review": True,
            "evidence": "", "reason": "Could not read this PDF - send it for manual tagging.",
        }
    log.info("path=%s file=%s party=%s review=%s conf=%.2f ms=%d", path, tag, result["party"],
             result["needs_review"], result["confidence"], (time.perf_counter() - start) * 1000)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@app.get("/api/llm-status")
def llm_status():
    """Lets the page show the LLM switch only where Ollama is running."""
    return {"available": llm_rag.ollama_running()}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
