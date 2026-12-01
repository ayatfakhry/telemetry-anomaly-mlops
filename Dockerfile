FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md constraints.txt ./
COPY src ./src
RUN pip install -c constraints.txt .

COPY models/champion ./models/champion
ENV TELWATCH_MODEL_DIR=/app/models/champion

RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["uvicorn", "telwatch.api:app", "--host", "0.0.0.0", "--port", "8000"]
