# PDF RAG Chat (LangChain + Chroma + Groq)

Ask questions about your PDFs. The app retrieves the most relevant chunks and sends them,
together with your question, to a Groq-hosted LLM.

```
PDFs (data/) → PyPDFDirectoryLoader → RecursiveCharacterTextSplitter
            → HuggingFace embeddings (bge-small, local) → Chroma (chroma_db/)

Question → Chroma retriever (top-4) → prompt(context + question) → ChatGroq → answer + sources
```

## Setup (Windows, Python 3.12)

```powershell
py -V:3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your GROQ_API_KEY in .env
```

> Python 3.15 is too new: some dependencies (torch, zstandard) have no wheels for it yet. Use 3.12.

## Usage

1. Put PDFs into `data/` (or upload them from the app sidebar).
2. Build the index:
   ```powershell
   python ingest.py
   ```
   (or click **Re-index** in the app sidebar)
3. Run the app:
   ```powershell
   streamlit run app.py
   ```
4. Quick CLI test without the UI:
   ```powershell
   python rag_chain.py "What is this document about?"
   ```

The first run downloads the embedding model (~130 MB) from Hugging Face. After that it runs offline.

## Files

| File | Purpose |
|---|---|
| `config.py` | Paths, chunk size/overlap, embedding model, top-k, Groq model |
| `ingest.py` | Load → chunk → embed → store in Chroma |
| `rag_chain.py` | Retriever + prompt + ChatGroq chain (`RAGPipeline`) |
| `app.py` | Streamlit chat UI with streaming answers and source citations |

## Tuning

Edit `config.py`:
- `CHUNK_SIZE` / `CHUNK_OVERLAP`: smaller chunks give more precise retrieval; larger chunks give more context.
- `TOP_K`: the number of chunks sent to the LLM.
- `GROQ_MODEL`: any Groq chat model (e.g. `llama-3.1-8b-instant` for speed).

Re-run `python ingest.py` after changing chunk settings or the embedding model.
