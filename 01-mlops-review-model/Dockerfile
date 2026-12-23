FROM python:3.13-slim

WORKDIR /app

# Install dependencies first: Docker caches this layer, so rebuilds are fast
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src ./src
COPY artifacts ./artifacts

# Run as a normal user, not root (basic container security)
RUN useradd --create-home appuser
USER appuser

ENV MODEL_DIR=/app/artifacts
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
