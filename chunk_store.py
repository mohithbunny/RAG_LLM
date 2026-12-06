"""Read the chunks stored in Chroma, with a stable per-file chunk number.

Used by the Chunk Explorer and the evaluation, so "chunk N" means the same
chunk everywhere.
"""
from pathlib import Path

from langchain_chroma import Chroma

import config


def load_all_chunks() -> list[dict]:
    """Return every stored chunk, ordered by file, page and position.

    Each chunk dict has: id, source (full path), file (name), page_index
    (0-based, as stored), page (1-based, for display), start, chunk_no
    (1-based within its file) and content. No embedding model is needed.
    """
    if not (config.CHROMA_DIR / "chroma.sqlite3").exists():
        return []
    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        persist_directory=str(config.CHROMA_DIR),
    )
    data = store.get(include=["documents", "metadatas"])

    chunks = []
    for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        meta = meta or {}
        source = meta.get("source", "unknown")
        page_index = meta.get("page", 0)
        chunks.append(
            {
                "id": chunk_id,
                "source": source,
                "file": Path(source).name,
                "page_index": page_index,
                "page": page_index + 1,  # PyPDF pages are 0-indexed
                "start": meta.get("start_index", 0),
                "content": text,
            }
        )

    chunks.sort(key=lambda c: (c["file"], c["page_index"], c["start"]))
    counters: dict[str, int] = {}
    for c in chunks:
        counters[c["file"]] = counters.get(c["file"], 0) + 1
        c["chunk_no"] = counters[c["file"]]
    return chunks


def chunk_key(source: str, page_index: int, start: int) -> tuple:
    """Identity of a chunk that survives re-indexing with the same settings."""
    return (source, page_index, start)
