"""Load PDFs -> split into chunks -> embed -> store in ChromaDB.

Run from the Lab-05-RAG-Pipeline folder:
      python src/ingest.py           (adds new PDFs, skips ones already indexed)
      python src/ingest.py --reset   (clears the database and rebuilds it)
Also used by app.py to index PDFs uploaded in the browser.
"""
import hashlib
import re
import sys
import time
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

import config


def get_vectorstore():
    """Open (or create) the ChromaDB database, using Ollama for embeddings."""
    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL)
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(config.DB_DIR),
    )


def file_hash(data: bytes) -> str:
    """A unique fingerprint of the file's contents (same file = same hash)."""
    return hashlib.sha256(data).hexdigest()


def is_indexed(vectorstore, h: str) -> bool:
    """True if a PDF with this fingerprint is already in the database."""
    return bool(vectorstore.get(where={"file_hash": h}, limit=1)["ids"])


def index_pdf(pdf_path: Path, vectorstore) -> str:
    """Add one PDF (already saved on disk) to the database."""
    h = file_hash(pdf_path.read_bytes())

    # 1. Skip if this exact PDF is already in the database
    if is_indexed(vectorstore, h):
        return f"Skipped (already indexed): {pdf_path.name}"

    # 2. Load: one Document per page, with page number in its metadata
    pages = PyMuPDFLoader(str(pdf_path)).load()

    # 3. Split pages into overlapping chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("no text found - maybe a scanned PDF")

    # 4. Label every chunk with where it came from
    for chunk in chunks:
        chunk.metadata["file_hash"] = h
        chunk.metadata["filename"] = pdf_path.name

    # 5. Embed + store. Stable IDs (hash_0, hash_1, ...) prevent duplicates
    ids = [f"{h}_{i}" for i in range(len(chunks))]
    try:
        vectorstore.add_documents(documents=chunks, ids=ids)
    except Exception:
        vectorstore.delete(ids=ids)   # remove anything half-added
        raise

    return f"Indexed: {pdf_path.name} - {len(pages)} pages, {len(chunks)} chunks"


def ingest_uploaded(uploaded_file) -> str:
    """Save a PDF uploaded in Streamlit to data/pdfs, then index it."""
    data = uploaded_file.getvalue()
    if not data.startswith(b"%PDF-"):
        raise ValueError("not a valid PDF file")

    vectorstore = get_vectorstore()
    h = file_hash(data)
    if is_indexed(vectorstore, h):
        return f"Already indexed: {uploaded_file.name}"

    # Clean the filename: keep only letters, numbers and . _ -
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(uploaded_file.name).name)
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = config.PDF_DIR / name
    # A *different* file with the same name exists -> add part of the hash
    if pdf_path.exists() and pdf_path.read_bytes() != data:
        pdf_path = config.PDF_DIR / f"{h[:8]}_{name}"

    pdf_path.write_bytes(data)
    try:
        return index_pdf(pdf_path, vectorstore)
    except Exception:
        pdf_path.unlink(missing_ok=True)   # don't keep a PDF that failed
        raise


def list_documents() -> list[Path]:
    """All PDFs in the knowledge base folder."""
    return sorted(config.PDF_DIR.glob("*.pdf"))


def ingest_folder(reset: bool = False):
    """Index every PDF in data/pdfs."""
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = list_documents()
    if not pdfs:
        print(f"No PDFs found in {config.PDF_DIR}")
        return

    vectorstore = get_vectorstore()
    if reset:
        vectorstore.delete_collection()
        vectorstore = get_vectorstore()
        print("Database cleared.\n")

    print(f"Found {len(pdfs)} PDF(s). Embedding with {config.EMBED_MODEL}...\n")
    start = time.time()
    for pdf in pdfs:
        try:
            print(index_pdf(pdf, vectorstore))
        except Exception as e:
            print(f"FAILED: {pdf.name} -> {e}")

    total = len(vectorstore.get()["ids"])
    print(f"\nDone in {time.time() - start:.1f}s. Chunks in database: {total}")

    # Show one chunk so I can see what is actually stored
    sample = vectorstore.get(limit=1)
    if sample["ids"]:
        print("\n--- Sample chunk ---")
        print("Metadata:", {k: sample["metadatas"][0].get(k) for k in ("filename", "page")})
        print(sample["documents"][0][:300], "...")


if __name__ == "__main__":
    ingest_folder(reset="--reset" in sys.argv)