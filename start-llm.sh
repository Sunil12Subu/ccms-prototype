#!/bin/sh
# Start Ollama inside the container, then the web app.
ollama serve &

# Load the model into memory in the background, so the first petition does not wait for it.
python - <<'PY' &
import json, time, urllib.request
for _ in range(120):
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                     data=json.dumps({"model": "qwen3:4b"}).encode())
        urllib.request.urlopen(req, timeout=300)
        break
    except OSError:
        time.sleep(1)
PY

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8080}" --workers 1
