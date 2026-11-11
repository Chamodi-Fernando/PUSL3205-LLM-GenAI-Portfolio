"""Shared settings for the Lab 05 RAG app."""
from pathlib import Path

# Folders. config.py lives in src/, so BASE_DIR is the Lab-05-RAG-Pipeline folder one level up.
# All paths are built from it, so the scripts work from any working directory.
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "pdfs"    # NSBM PDFs go here
DB_DIR = BASE_DIR / "chroma_db"         # ChromaDB saves its files here
MODELS_DIR = BASE_DIR / "models"        # reranker model is downloaded here
COLLECTION = "nsbm_knowledge"           # name of the "table" inside ChromaDB

# Ollama models
LLM_MODEL = "llama3.2:3b"
EMBED_MODEL = "qwen3-embedding:0.6b"

# Chunking: how the PDF text is cut into pieces
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 250    # characters shared between neighbouring chunks

# Retrieval
RETRIEVE_K = 10        # candidates fetched by vector search (used when reranking)
TOP_K = 4              # chunks finally given to the LLM

# Reranking
USE_RERANKER = False   # True = rerank the RETRIEVE_K candidates with a cross-encoder
RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"   # ONNX version (FastEmbed, no PyTorch)