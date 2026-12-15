FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml requirements.txt README.md BENCHMARKS.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    python scripts/run_diagnostics.py

EXPOSE 7860

CMD ["sh", "-c", "streamlit run src/retain_causal/ui/app.py --server.port ${PORT:-7860} --server.address 0.0.0.0 --server.headless true"]
