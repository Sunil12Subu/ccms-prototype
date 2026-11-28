FROM python:3.13-slim

# uv binary from the official image, pinned to the version used to make uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /srv

# Dependencies first (cached layer): exact versions from uv.lock, no dev tools.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

COPY app ./app
COPY data/departments.csv ./data/departments.csv
COPY models ./models

# Run as a non-root user; the app never writes to disk.
RUN useradd --create-home ccms
USER ccms
ENV PATH="/srv/.venv/bin:$PATH"

CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1
