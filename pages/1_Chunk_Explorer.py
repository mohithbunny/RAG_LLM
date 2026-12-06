"""Chunk Explorer: browse the chunks stored in the vector store, grouped by file."""
import html
import re

import streamlit as st

import config
from chunk_store import load_all_chunks

st.set_page_config(page_title="Chunk Explorer", page_icon="🧩", layout="wide")


def index_version() -> float:
    """Changes whenever the index is rebuilt, so the cache below refreshes."""
    db = config.CHROMA_DIR / "chroma.sqlite3"
    return db.stat().st_mtime if db.exists() else 0.0


@st.cache_data(show_spinner="Loading chunks...")
def load_chunks(_version: float) -> dict[str, list[dict]]:
    """Read every chunk from Chroma (no embedding model needed) and group by file."""
    by_file: dict[str, list[dict]] = {}
    for c in load_all_chunks():  # already sorted by file, page, position
        by_file.setdefault(c["file"], []).append(c)
    return by_file


def highlight(text: str, term: str) -> str:
    """HTML-escape the chunk and wrap search matches in <mark>."""
    escaped = html.escape(text)
    if term:
        pattern = re.compile(re.escape(html.escape(term)), re.IGNORECASE)
        escaped = pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", escaped)
    return f'<div style="white-space: pre-wrap; font-size: 0.9rem;">{escaped}</div>'


# ---------------- Header ----------------
top_left, top_right = st.columns([4, 1])
top_left.title("🧩 Chunk Explorer")
if top_right.button("⬅️ Back to chat", width="stretch"):
    st.switch_page("app.py")

if not (config.CHROMA_DIR / "chroma.sqlite3").exists():
    st.info("No index yet. Add PDFs and click **Re-index** in the chat app first.")
    st.stop()

chunks_by_file = load_chunks(index_version())
if not chunks_by_file:
    st.info("The index is empty. Add PDFs and click **Re-index** in the chat app.")
    st.stop()

total_chunks = sum(len(c) for c in chunks_by_file.values())
m1, m2, m3 = st.columns(3)
m1.metric("Files", len(chunks_by_file))
m2.metric("Chunks", total_chunks)
m3.metric("Chunk size / overlap", f"{config.CHUNK_SIZE} / {config.CHUNK_OVERLAP}")

# ---------------- Filters ----------------
f1, f2 = st.columns([3, 1])
search = f1.text_input("Search chunk text", placeholder="e.g. attention, leave, LSTM...").strip()
files_with_counts = {f"{name} ({len(c)})": name for name, c in chunks_by_file.items()}
picked = f2.selectbox("File", ["All files"] + list(files_with_counts))
selected_files = list(chunks_by_file) if picked == "All files" else [files_with_counts[picked]]

# ---------------- One tab per file ----------------
tabs = st.tabs([f"📄 {name}" for name in selected_files])
for tab, file_name in zip(tabs, selected_files):
    with tab:
        chunks = chunks_by_file[file_name]
        pages = sorted({c["page"] for c in chunks})
        page_choice = st.selectbox(
            "Page", ["All pages"] + pages, key=f"page_{file_name}"
        )

        shown = [
            c
            for c in chunks
            if (page_choice == "All pages" or c["page"] == page_choice)
            and (not search or search.lower() in c["content"].lower())
        ]
        st.caption(
            f"Showing {len(shown)} of {len(chunks)} chunks · {len(pages)} page(s)"
        )
        if not shown:
            st.write("No chunks match.")

        for c in shown:
            hits = c["content"].lower().count(search.lower()) if search else 0
            label = (
                f"Chunk {c['chunk_no']} · Page {c['page']} · "
                f"chars {c['start']}–{c['start'] + len(c['content'])} · "
                f"{len(c['content'])} chars"
                + (f" · {hits} match(es)" if hits else "")
            )
            with st.expander(label, expanded=bool(search)):
                st.markdown(highlight(c["content"], search), unsafe_allow_html=True)
                st.caption(f"ID: `{c['id']}`")
