FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md BENCHMARKS.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    python scripts/run_diagnostics.py

EXPOSE 8000 8501

CMD ["uvicorn", "retain_causal.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
