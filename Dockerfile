# PDF RAG Chat: one image for local Docker, Render and Hugging Face Spaces.
#
# Build:  docker build -t rag-app .
# Run:    docker run -p 7860:7860 --env-file .env rag-app   ->  http://localhost:7860
#
# GROQ_API_KEY is read at runtime from the environment; it is never baked into the image.

FROM python:3.12-slim

# Non-root user with UID 1000 (required by Hugging Face Spaces, good practice everywhere)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/user/app/.cache/huggingface
WORKDIR /home/user/app

# 1. CPU-only PyTorch first: the default Linux wheel bundles CUDA (~2.5 GB extra).
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu

# 2. Python dependencies (own layer, so code changes don't reinstall everything).
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# 3. Application code and PDFs (data/). --chown lets the app write uploads and the index.
COPY --chown=user . .

# 4. Download the embedding + reranker models and build the vector index at build time,
#    so the container starts fast and needs no downloads at runtime.
RUN python -c "from ingest import get_embeddings; get_embeddings(); \
from sentence_transformers import CrossEncoder; import config; CrossEncoder(config.RERANKER_MODEL)" \
 && python ingest.py

# Render sets $PORT; Hugging Face Spaces and local runs use 7860.
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\", 7860)}/_stcore/health')" || exit 1
CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT:-7860} --server.address=0.0.0.0 --server.headless=true"]
