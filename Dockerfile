FROM python:3.12-slim

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/srv/data

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app app
COPY evaluation evaluation
COPY .streamlit .streamlit

# Unprivileged user. /srv/data holds app state, the vector store and the embedding model.
RUN useradd --system --no-create-home --uid 10001 app \
    && mkdir -p data && chown -R app data evaluation/results
USER app

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"]
CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.port=8501"]
