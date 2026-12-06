"""Streamlit chat UI for the PDF RAG pipeline.

Run:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

import config
from app_state import get_pipeline
from ingest import build_vector_store

st.set_page_config(page_title="PDF RAG Chat", page_icon="📄", layout="wide")


def index_exists() -> bool:
    return config.CHROMA_DIR.exists() and any(config.CHROMA_DIR.iterdir())


# ---------------- Sidebar: document management ----------------
with st.sidebar:
    st.header("📚 Documents")

    uploaded = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if uploaded:
        config.DATA_DIR.mkdir(exist_ok=True)
        for f in uploaded:
            (config.DATA_DIR / f.name).write_bytes(f.getbuffer())
        st.success(f"Saved {len(uploaded)} file(s). Click **Re-index** to include them.")

    pdfs = sorted(config.DATA_DIR.glob("*.pdf")) if config.DATA_DIR.exists() else []
    st.caption(f"{len(pdfs)} PDF(s) in `data/`")
    for p in pdfs:
        st.write(f"• {p.name}")

    if st.button("🧩 Browse chunks", width="stretch"):
        st.switch_page("pages/1_Chunk_Explorer.py")
    if st.button("📊 score_finder", width="stretch"):
        st.switch_page("pages/2_score_finder.py")

    if st.button("🔄 Re-index documents", width="stretch"):
        get_pipeline.clear()  # release the Chroma handle before rebuilding
        with st.spinner("Loading, chunking and embedding PDFs..."):
            stats = build_vector_store()
        if stats["files"] == 0:
            st.warning("No PDFs found in data/.")
        else:
            st.success(
                f"Indexed {stats['files']} file(s): {stats['pages']} pages → "
                f"{stats['chunks']} chunks"
            )

    st.divider()
    st.header("🔎 Retrieval")
    mode_labels = {
        "hybrid": "Hybrid (vector + keyword)",
        "vector": "Vector (semantic)",
        "keyword": "Keyword (BM25)",
    }
    retrieval_mode = st.radio(
        "Search mode",
        options=list(mode_labels),
        format_func=mode_labels.get,
        index=list(mode_labels).index(config.RETRIEVAL_MODE),
    )
    use_rerank = st.toggle(
        "Rerank results (cross-encoder)",
        value=config.RERANK,
        help=f"Rescore the top {config.RERANK_CANDIDATES} chunks with "
        f"`{config.RERANKER_MODEL}` and keep the best {config.TOP_K}.",
    )

    st.divider()
    st.caption(f"LLM: `{config.GROQ_MODEL}` (Groq)")
    st.caption(f"Embeddings: `{config.EMBEDDING_MODEL}`")
    st.caption(f"Reranker: `{config.RERANKER_MODEL}`")
    if st.button("🗑️ Clear chat", width="stretch"):
        st.session_state.messages = []

# ---------------- Main: chat ----------------
st.title("📄 Chat with your PDFs")

if not config.GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing. Add it to a `.env` file and restart the app.")
    st.stop()

if not index_exists():
    st.info("No index yet. Upload PDFs in the sidebar (or drop them in `data/`) and click **Re-index**.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(sources):
    """Outer panel lists the citations; each citation expands on its own."""
    with st.expander(f"📚 Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            tag = f" · `{s['retrieved_by']}`" if s.get("retrieved_by") else ""
            if s.get("rerank_score") is not None:
                tag += f" · rerank {s['rerank_score']:.3f} (was #{s['rrf_rank']})"
            with st.expander(f"{i}. {s['file']} — page {s['page']}{tag}", expanded=False):
                st.text(s["content"])


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        pipeline = get_pipeline()
        try:
            spinner = "Retrieving and reranking chunks..." if use_rerank else "Retrieving relevant chunks..."
            with st.spinner(spinner):
                docs = pipeline.retrieve(question, retrieval_mode, rerank=use_rerank)
            answer = st.write_stream(pipeline.stream_answer(question, docs))
        except Exception as e:  # surface Groq/API errors in the UI
            st.error(f"Error: {e}")
            st.stop()

        sources = [
            {
                "file": Path(d.metadata.get("source", "unknown")).name,
                "page": d.metadata.get("page", 0) + 1,
                "content": d.page_content,
                "retrieved_by": d.metadata.get("retrieved_by", ""),
                "rerank_score": d.metadata.get("rerank_score"),
                "rrf_rank": d.metadata.get("rrf_rank"),
            }
            for d in docs
        ]
        render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
