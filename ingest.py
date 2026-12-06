"""Ingestion: load PDFs -> split into chunks -> embed -> store in Chroma.

Run:  python ingest.py
"""
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def load_documents():
    config.DATA_DIR.mkdir(exist_ok=True)
    loader = PyPDFDirectoryLoader(str(config.DATA_DIR))
    return loader.load()  # one Document per PDF page, with source + page metadata


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(docs)


def build_vector_store() -> dict:
    """Rebuild the vector store from scratch. Returns ingestion stats."""
    docs = load_documents()
    if not docs:
        return {"pages": 0, "chunks": 0, "files": 0}

    chunks = split_documents(docs)

    # Fresh rebuild so removed/changed PDFs don't leave stale chunks behind.
    # Reset through Chroma's API rather than deleting files: on Windows the
    # files stay locked while any open client (e.g. the running app) uses them.
    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
    )
    store.reset_collection()
    store.add_documents(chunks)
    files = {d.metadata.get("source") for d in docs}
    return {"pages": len(docs), "chunks": len(chunks), "files": len(files)}


if __name__ == "__main__":
    stats = build_vector_store()
    if stats["files"] == 0:
        print(f"No PDFs found in {config.DATA_DIR}. Add some and re-run.")
    else:
        print(
            f"Indexed {stats['files']} PDF(s): {stats['pages']} pages -> "
            f"{stats['chunks']} chunks stored in {config.CHROMA_DIR}"
        )
