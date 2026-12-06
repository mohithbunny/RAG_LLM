"""Central configuration for the RAG pipeline."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "pdf_docs"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Embeddings (local, free, no API key)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Retrieval
RETRIEVAL_MODE = "hybrid"  # "hybrid" | "vector" | "keyword"
TOP_K = 4                  # chunks sent to the LLM
CANDIDATE_K = 10           # chunks fetched from each retriever before fusion
VECTOR_WEIGHT = 0.5        # RRF weight for semantic (embedding) search
KEYWORD_WEIGHT = 0.5       # RRF weight for BM25 keyword search
RRF_K = 60                 # RRF damping constant (60 is the standard value)

# LLM (Groq)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = 0.0
