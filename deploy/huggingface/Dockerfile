# Hugging Face Space. The model, search model and sample data are built in, because a Space's disk is not kept.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Only the files the download needs, so that other code changes do not download 2.7 GB again.
COPY --chown=user app/__init__.py app/config.py app/
COPY --chown=user app/services/__init__.py app/services/model_store.py app/services/
RUN python -m app.services.model_store | tail -c 200

COPY --chown=user . .
RUN python -m app.database.seed \
    && python -c "from app.retrieval.embeddings import LocalEmbedder; LocalEmbedder()"

# CPU Basic has 2 virtual cores.
ENV PUBLIC_DEMO=true MODEL_THREADS=2
EXPOSE 8501
CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.port=8501"]
