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
| `pages/1_Chunk_Explorer.py` | Browse the stored chunks per file, with text search and page filter (open it with **🧩 Browse chunks** in the sidebar) |

## Hybrid search

Retrieval runs two searches and merges the results with Reciprocal Rank Fusion (RRF):

- **Vector** (Chroma + embeddings): matches meaning and synonyms.
- **Keyword** (BM25, built in memory from the chunks stored in Chroma): matches exact terms such as names, codes, acronyms and numbers.

Switch modes in the app sidebar, or from the CLI:
```powershell
python rag_chain.py "doctor note" --mode hybrid    # or vector / keyword
```
Each source shows which retriever found it (`vector`, `keyword` or `vector+keyword`).

See [HYBRID_SEARCH.md](HYBRID_SEARCH.md) for a full explanation, a worked example and tuning tips.

## Tuning

Edit `config.py`:
- `CHUNK_SIZE` / `CHUNK_OVERLAP`: smaller chunks give more precise retrieval; larger chunks give more context.
- `TOP_K`: the number of chunks sent to the LLM.
- `RETRIEVAL_MODE`: the default search mode (`hybrid`, `vector` or `keyword`).
- `CANDIDATE_K`: chunks fetched from each retriever before fusion.
- `VECTOR_WEIGHT` / `KEYWORD_WEIGHT`: raise one to favour semantic or exact-term matches.
- `GROQ_MODEL`: any Groq chat model (e.g. `llama-3.1-8b-instant` for speed).

Re-run `python ingest.py` after changing chunk settings or the embedding model.

---

## Hybrid Search (in detail)

This project retrieves document chunks with **hybrid search**: it runs a semantic (vector) search and a keyword (BM25) search, then merges the two result lists with **Reciprocal Rank Fusion (RRF)**. The merged top chunks are sent to the LLM as context.

### Why hybrid?

| Search type | Good at | Weak at |
|---|---|---|
| **Vector** (embeddings) | Meaning and synonyms: "vacation days" finds "annual leave" | Exact tokens: names, codes, acronyms, numbers ("ISO 27001", "clause 4.3") |
| **Keyword** (BM25) | Exact word matches, rare terms | Synonyms and paraphrases |
| **Hybrid** | Both: a chunk ranked high by either search can reach the LLM | Slightly more computation (negligible at this scale) |

### How it works

```
question
   │
   ├──► Vector search (Chroma)  ─► up to CANDIDATE_K chunks, ranked by meaning
   │
   ├──► Keyword search (BM25)   ─► up to CANDIDATE_K chunks, ranked by word match
   │
   └──► Reciprocal Rank Fusion  ─► merged ranking ─► top TOP_K chunks ─► LLM
```

All of the logic is in [rag_chain.py](rag_chain.py).

#### 1. Vector search: `_vector_search()`

The question is embedded with the same model used at ingestion (`BAAI/bge-small-en-v1.5`), and Chroma returns the `CANDIDATE_K` chunks whose embeddings are closest.

#### 2. Keyword search: `_build_bm25()` and `_keyword_search()`

- **Index:** when the pipeline starts, `_build_bm25()` reads every chunk stored in Chroma (`vector_store.get()`) and builds an in-memory BM25 index from them. Both searches therefore always cover the same chunks, and no extra data is stored on disk.
- **Tokenizing:** `tokenize()` lowercases text and keeps only word characters, so `"LSTM,"` in a PDF matches `"lstm"` in a question.
- **Scoring:** BM25 gives a chunk a higher score when:
  - it contains the question's words several times;  (frequency even if a  word appears many times then rank doesn increases beacuase of dimnishing return(a function this lets happen)
  - those words are rare across all chunks (a match on "doctor" counts more than a match on "the");  (Rarity)
  - it isn't padded with lots of unrelated text. (Length)
  - also if there are unequal lengths in chunks then bm25 normalizes (Length)
  - thus it does focuses on rarity,length,frequency.
- **Filtering:** chunks with a score of 0 (no words shared with the question) are dropped. A nonsense query therefore returns no keyword results instead of filler.

#### 3. Fusion: `reciprocal_rank_fusion()`

Vector distances and BM25 scores are on different scales and can't be added directly. RRF uses only each chunk's **rank position** in each list:

```
score(chunk) = Σ over lists:  weight / (RRF_K + rank)
```

A chunk found by both searches collects score from both lists, so chunks the two searches agree on rise to the top.

**Worked example.** Query: *"doctor note"*, with weights of 0.5 each and `RRF_K = 60`:

| Chunk | Vector rank | Keyword rank | RRF score |
|---|---|---|---|
| sample_leave_policy.pdf p.1 | 2 | 1 | 0.5/62 + 0.5/61 = **0.01626** |
| history_llms.pdf p.4 | 1 | not found | 0.5/61 = 0.00820 |

Vector search alone ranked the wrong page first. Hybrid search puts the leave policy on top because both searches found it.

The fusion step also:
- removes duplicates (a chunk is identified by source file, page, start position and text);
- tags each returned chunk with `retrieved_by` (`vector`, `keyword` or `vector+keyword`) and `rrf_score`.

### Search modes

`retrieve(question, mode)` supports three modes:

| Mode | What runs |
|---|---|
| `hybrid` (default) | Both searches, merged with RRF |
| `vector` | Semantic search only |
| `keyword` | BM25 only |

**In the app:** use the **Search mode** switch in the sidebar. Each source under an answer shows which search found it.

**From the CLI:**
```powershell
python rag_chain.py "doctor note" --mode hybrid
python rag_chain.py "doctor note" --mode vector
python rag_chain.py "doctor note" --mode keyword
```

### Configuration

Settings in [config.py](config.py):

| Setting | Default | Effect |
|---|---|---|
| `RETRIEVAL_MODE` | `"hybrid"` | Default mode (`hybrid`, `vector` or `keyword`) |
| `TOP_K` | `4` | Chunks sent to the LLM after fusion |
| `CANDIDATE_K` | `10` | Chunks fetched from each search before fusion |
| `VECTOR_WEIGHT` | `0.5` | Raise it to favour meaning-based matches |
| `KEYWORD_WEIGHT` | `0.5` | Raise it to favour exact-word matches |
| `RRF_K` | `60` | A higher value flattens the difference between ranks; 60 is the standard value |

None of these settings needs re-indexing. Restart the app after changing them.

**Tuning tips:**
- If your documents are full of codes, IDs or technical terms, try `KEYWORD_WEIGHT = 0.6–0.7`.
- If users tend to ask in their own words rather than the documents' wording, try `VECTOR_WEIGHT = 0.6–0.7`.
- If the right chunk is found but doesn't make the top `TOP_K`, increase `TOP_K` or `CANDIDATE_K`.

### Limitations and next steps

- The BM25 index is held in memory and rebuilt at startup. That is instant for thousands of chunks. For very large collections, a vector database with built-in hybrid search (Qdrant, Weaviate, Elasticsearch) is the next step.
- **Reranking** (optional): a cross-encoder model can rescore the fused candidates for higher precision, at roughly 100 ms extra per query.

---

## Evaluation: Recall@K and MRR (score_finder)

Retrieval quality decides answer quality: if the right chunk never reaches the LLM, the LLM can't give the right answer. The **score_finder** page measures how well retrieval finds the right chunk, using two standard metrics: **Recall@K** and **MRR** (Mean Reciprocal Rank).

### How the test set is built

Judging retrieval needs questions whose correct chunk is known in advance. They are generated automatically:

```
random chunks ──► LLM writes one question per chunk ──► (question, source chunk) pairs
                                                            │
             test_set.json ◄── saved with file, page and chunk number
```

1. **Pick random chunks:** N chunks are sampled from the vector store with a fixed random seed, so the same seed on the same index gives the same chunks. Chunks shorter than 200 characters (headers, page numbers) are skipped.
2. **Generate a question per chunk:** the Groq LLM writes one self-contained question that the chunk answers, in its own words rather than copying the chunk's text.
3. **Ground truth:** the chunk the question came from is the "right answer" for that question. Its file name, page number and chunk number (the same numbering as the Chunk Explorer) are saved with the question in `eval/test_set.json`.

### How scoring works

Each question is run through retrieval in each search mode (hybrid, vector and keyword). The score is the **rank** at which the source chunk comes back: rank 1 means it came back first. If it isn't in the top results, it counts as **not found**. The ranks are then summarised as Recall@K and MRR.

### Recall@K

> **Recall@K = (questions whose source chunk is in the top K results) ÷ (total questions)**

Recall@K answers: *"How often does the right chunk make it into the top K?"*

- In general, Recall@K is *relevant chunks retrieved in the top K ÷ all relevant chunks*. Here every question has exactly one relevant chunk, so it becomes the share of questions where that chunk is in the top K. This is sometimes also called *hit rate@K*.
- It ranges from 0 (never found) to 1 (always found).
- It only checks *whether* the chunk is in the top K, not *where*: rank 1 and rank K count the same.
- A larger K always gives an equal or higher recall, because there are more chances to include the chunk.
- **Recall@TOP_K matters most:** the chat sends the top `TOP_K` (4) chunks to the LLM, so Recall@4 is the share of questions where the LLM actually receives the right chunk.

### MRR (Mean Reciprocal Rank)

> **Reciprocal rank = 1 ÷ rank** of the source chunk (0 if not found)
> **MRR = average of the reciprocal ranks over all questions**

MRR answers: *"How high does the right chunk usually appear?"*

| Rank of the source chunk | Reciprocal rank |
|---|---|
| 1 | 1.000 |
| 2 | 0.500 |
| 3 | 0.333 |
| 5 | 0.200 |
| 10 | 0.100 |
| not found | 0 |

- It ranges from 0 to 1. An MRR of 1.0 means the right chunk was always ranked first.
- It rewards ranking the right chunk **first**: moving it from rank 2 to rank 1 adds as much as moving it from "not found" to rank 2.
- Results are only checked down to the largest K selected, so the page reports it as **MRR@K** (for example, MRR@10). A chunk ranked lower than that counts as not found.

### Worked example

Five test questions. The table shows the rank at which retrieval returned each question's source chunk:

| Question | Rank of source chunk | In top 1? | In top 3? | In top 5? | In top 10? | Reciprocal rank |
|---|---|---|---|---|---|---|
| Q1 | 1 | ✅ | ✅ | ✅ | ✅ | 1/1 = 1.000 |
| Q2 | 3 | ❌ | ✅ | ✅ | ✅ | 1/3 = 0.333 |
| Q3 | 2 | ❌ | ✅ | ✅ | ✅ | 1/2 = 0.500 |
| Q4 | not found | ❌ | ❌ | ❌ | ❌ | 0 |
| Q5 | 6 | ❌ | ❌ | ❌ | ✅ | 1/6 = 0.167 |

**Recall@K:** count the ✅ in each column and divide by 5.

| Metric | Calculation | Result |
|---|---|---|
| Recall@1 | 1 ÷ 5 | **0.20** |
| Recall@3 | 3 ÷ 5 | **0.60** |
| Recall@5 | 3 ÷ 5 | **0.60** |
| Recall@10 | 4 ÷ 5 | **0.80** |

**MRR:** average the last column.

```
MRR = (1.000 + 0.333 + 0.500 + 0 + 0.167) ÷ 5 = 2.0 ÷ 5 = 0.40
```

**Reading the result:**
- Recall@10 = 0.80: the right chunk is somewhere in the top 10 for 4 out of 5 questions.
- Recall@1 = 0.20: it comes first only once.
- MRR = 0.40: on average the right chunk sits at around rank 2–3. With `TOP_K = 4`, the LLM receives the right chunk for 3 out of 5 questions (Q1, Q2, Q3).
- Recall@3 and Recall@5 are equal, so no chunk was found at rank 4 or 5. Q5 at rank 6 would need `TOP_K` of 6 or more to reach the LLM.

**Why use both metrics?** Two retrievers can have the same Recall@5, with one always putting the right chunk first and the other always putting it fifth. MRR tells them apart. Recall@K shows *whether* the right chunk is there, and MRR shows *how high* it is.

### Using score_finder

Open it with **📊 score_finder** in the chat app's sidebar (Streamlit's own page list shows it as "score finder").

1. **Test questions:** choose the number of questions and a random seed, then click **✨ Generate new test set**. This makes one LLM call per question and replaces the saved test set. The table shows each question with its source file, page number, chunk number and chunk text. Use **🔍 View the full source chunk of a question** to read the whole chunk.
2. **Retrieval scores:** choose the search modes and K values, then click **🧮 Calculate Recall@K and MRR**. This runs retrieval only, with no LLM calls. You get:
   - a **summary** table with Recall@K and MRR per search mode, and the best mode by MRR;
   - a **per-question** table with the rank at which each mode found the source chunk (**—** means not found). Use it to see which questions fail and why.

If you change the chunk settings or remove PDFs after generating, some questions may point to chunks that no longer exist. The page warns about this; generate a new test set.

**From the CLI:**
```powershell
python evaluation.py generate --n 20 --seed 42     # new test set (uses the LLM)
python evaluation.py evaluate --k 1 3 5 10          # scores per mode (no LLM calls)
```

### Example result from this project

10 generated questions over the two sample PDFs (18 chunks):

| Mode | Recall@1 | Recall@3 | Recall@4 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|
| Hybrid | 0.70 | 1.00 | 1.00 | 1.00 | 1.00 | 0.833 |
| Vector | 0.50 | 0.90 | 1.00 | 1.00 | 1.00 | 0.708 |
| Keyword | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 | 0.950 |

All three modes get the right chunk to the LLM every time (Recall@4 = 1.00). They differ in how high they rank it, which MRR shows.

### Interpreting results with care

- **Small test sets are noisy.** With 10 questions, one question changes Recall by 0.10. Use 30 or more questions before deciding between modes or settings.
- **LLM-written questions favour keyword search.** The LLM tends to reuse words from the chunk, which BM25 matches directly. Real users often phrase things differently, which is where vector and hybrid search help. That is likely why keyword search scores highest in the example above, along with the very small number of chunks.
- **The metric is strict about the exact chunk.** Chunks overlap by `CHUNK_OVERLAP` characters, so a neighbouring chunk may also contain the answer but still counts as a miss. Real answer quality can be slightly better than the scores suggest.
- **Use it to compare.** The scores are most useful for comparing settings on the same test set. Change one setting in `config.py` (weights, `TOP_K`, `CHUNK_SIZE`), click **Calculate** again and compare. After changing chunk settings you must re-index and generate a new test set, because the chunks themselves change.

### Evaluation files

| File | Purpose |
|---|---|
| `evaluation.py` | Test-set generation, Recall@K and MRR scoring, CLI |
| `chunk_store.py` | Reads all chunks with per-file chunk numbers (shared with the Chunk Explorer) |
| `app_state.py` | One shared cached pipeline for all app pages |
| `pages/2_score_finder.py` | The score_finder page |
| `eval/test_set.json` | The saved test set: questions with file, page, chunk number and chunk text |

---

## Reranking (cross-encoder)

Hybrid search returns chunks in **RRF order**, which is based only on each chunk's *positions* in the vector and keyword result lists. RRF never reads the question and the chunk together, so it can't tell whether a chunk actually *answers* the question. A **reranker** adds a second, more precise step that does exactly that.

### How it works

```
question ─► hybrid / vector / keyword search ─► RRF ─► top RERANK_CANDIDATES (20) chunks
                                                                │
                              cross-encoder scores every (question, chunk) pair
                                                                │
                                     sort by rerank score ─► top TOP_K (4) ─► LLM
```

**Bi-encoder vs cross-encoder:**

| | Bi-encoder (vector search) | Cross-encoder (reranker) |
|---|---|---|
| Input | Question and chunk encoded **separately** into two vectors, then compared | Question and chunk read **together** in one pass |
| Sees word-level interactions between question and chunk | No | Yes |
| Speed | Very fast: chunk vectors are computed once at ingestion | Slower: one model pass per (question, chunk) pair at query time |
| Used for | Searching all chunks | Re-sorting a short list of candidates |

The two are combined: fast search narrows thousands of chunks down to 20, then the accurate cross-encoder picks the best 4.

**Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`, a small model (about 90 MB) trained on Microsoft's MS MARCO search dataset to judge whether a passage answers a query. It runs locally on the CPU, is free, needs no API key and is loaded through LangChain's `HuggingFaceCrossEncoder`.

**Scores:** this model outputs a raw relevance score. **Higher means more relevant**, and scores can be negative. A score above 0 usually means "relevant". Only the order matters for ranking, not the absolute values.

### Example: reranking fixes the order

Query: *"Which architecture introduced in 2017 changed language models?"* (hybrid search, `history_llms.pdf`)

**Before reranking (RRF order):**

| Rank | Chunk | What it contains | RRF score |
|---|---|---|---|
| 1 | p.2, chunk 6 | Header of a "Comparison of Major LLMs" table (*Model, Year, Developer, Architecture...*) | 0.01613 |
| 2 | p.2, chunk 5 | *"The AI Revolution and the Birth of Modern LLMs (2011 - 2017)..."*: **the actual answer** | 0.01566 |
| 3 | p.2, chunk 4 | General intro to the history of LLMs | 0.01564 |
| ... | | | |
| 6 | p.5, chunk 13 | Energy-efficient *architectures* such as sparse expert models | 0.01506 |

RRF put a table header first because it shares many words with the question ("architecture", "language models"), even though it doesn't answer it. The RRF scores are almost equal (0.01613 vs 0.01566), so RRF can barely tell these chunks apart.

**After reranking (cross-encoder order):**

| New rank | Chunk | Rerank score | Was |
|---|---|---|---|
| 1 | p.2, chunk 5: **the answer** | **0.622** | #2 |
| 2 | p.2, chunk 6: table header | -0.042 | #1 |
| 3 | p.5, chunk 13: energy-efficient architectures | -2.548 | #6 |
| 4 | p.2, chunk 4: intro | -2.583 | #3 |

The cross-encoder reads each chunk *with* the question and sees that only chunk 5 talks about the 2017 breakthrough. It moves chunk 5 to the top, with a clear gap in scores (0.622 vs -0.042). The LLM now sees the answer first.

In the chat, each citation shows this information, for example: `1. history_llms.pdf — page 2 · vector+keyword · rerank 0.622 (was #2)`.

### Measured effect (score_finder)

The same 10-question test set as in the evaluation section above, with and without reranking:

| Mode | Recall@1 | Recall@3 | Recall@4 | MRR@10 |
|---|---|---|---|---|
| Hybrid | 0.70 | 1.00 | 1.00 | 0.833 |
| **Hybrid + rerank** | **0.90** | 1.00 | 1.00 | **0.950** |
| Vector | 0.50 | 0.90 | 1.00 | 0.708 |
| **Vector + rerank** | **0.90** | 1.00 | 1.00 | **0.950** |
| Keyword | 0.90 | 1.00 | 1.00 | 0.950 |
| Keyword + rerank | 0.90 | 1.00 | 1.00 | 0.950 |

- Reranking puts the right chunk **first** for 9 out of 10 questions in every mode (Recall@1 = 0.90), up from 7 for hybrid and 5 for vector.
- Recall@4 was already 1.00 everywhere, so the right chunk already reached the LLM. Reranking improves the **order**, which is what MRR measures. That matters because LLMs pay most attention to the first chunks in the context, and because it allows a smaller `TOP_K`.
- With only 10 questions and 18 chunks, treat these numbers as a demonstration. Re-run with 30+ questions on your real documents before relying on them.

### Using it

- **Chat app:** the **Rerank results (cross-encoder)** toggle in the sidebar (on by default). Each citation shows its rerank score and its rank before reranking.
- **score_finder:** choose the `+ rerank` modes (for example, **Hybrid + rerank**) in **Search modes** and click **Calculate** to compare with and without reranking.
- **CLI:**
  ```powershell
  python rag_chain.py "Which architecture introduced in 2017 changed language models?" --rerank
  python rag_chain.py "..." --no-rerank
  python evaluation.py evaluate --modes hybrid hybrid+rerank vector vector+rerank
  ```

### Settings in `config.py`

| Setting | Default | Effect |
|---|---|---|
| `RERANK` | `True` | Rerank by default (the sidebar toggle starts with this value) |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Switch to `BAAI/bge-reranker-base` for higher accuracy (about 1 GB, roughly 5–10× slower on CPU) |
| `RERANK_CANDIDATES` | `20` | Fused chunks the reranker rescores. More candidates can find the right chunk lower down, but each one adds time |

### Cost

- **First use:** the model downloads once (about 90 MB) and loads in a few seconds. It is loaded only when reranking is first used.
- **Per question:** about 0.4 s on a laptop CPU to rescore 20 chunks.
- No re-indexing is needed: reranking happens entirely at query time.

### Reranking files

| File | What changed |
|---|---|
| `rag_chain.py` | `RAGPipeline.rerank()` and the `rerank` setting of `retrieve()`; chunks get `rerank_score` and `rrf_rank` |
| `config.py` | `RERANK`, `RERANKER_MODEL`, `RERANK_CANDIDATES` |
| `app.py` | Sidebar toggle; rerank score and previous rank on each citation |
| `evaluation.py`, `pages/2_score_finder.py` | `+ rerank` evaluation modes |

---

## Deployment with Docker

### Why Docker is needed for deployment

An app that runs on your laptop depends on much more than its code: the operating system, the Python version, hundreds of installed packages, downloaded models and environment variables. A server has none of that set up, and usually runs a different operating system (Linux instead of Windows). Docker packages **all of it** into one **image** that runs the same way everywhere.

**This project has already hit problems Docker prevents:**
- **Wrong Python version:** the machine had Python 3.15, which some dependencies (PyTorch, zstandard) don't support yet, so Python 3.12 had to be installed alongside it. A Docker image pins `python:3.12-slim`, so every machine gets exactly 3.12.
- **Windows vs Linux:** the Windows file-locking problem with re-indexing only exists on Windows. Servers run Linux. With Docker you test locally on the same Linux setup the server uses.
- **Heavy, fragile installs:** PyTorch, sentence-transformers, Chroma and two ML models must all be installed and downloaded correctly. Docker does it once, at build time, and every deployment reuses the result.

**What Docker gives you:**

| Benefit | What it means for this app |
|---|---|
| **Reproducibility** | Same OS, Python, packages and models on every machine: "works on my machine" = works in production |
| **Portability** | One image runs on Render, Hugging Face Spaces, Railway, Fly.io, AWS, Azure, GCP or your own server, with no platform-specific setup |
| **Isolation** | The app's dependencies don't clash with anything else on the server (or on your laptop) |
| **Fast, predictable startup** | Models and the vector index are built into the image, so the app starts without downloading anything |
| **Easy rollback** | Each build is a versioned image; going back means running the previous one |
| **Security** | Runs as a non-root user; secrets such as `GROQ_API_KEY` are passed at runtime, never stored in the image |
| **Scaling** | Platforms can start more identical copies of the same image when traffic grows |

**When Docker isn't required:** platforms with a native Python option (Render's Python runtime, Streamlit Community Cloud) can install `requirements.txt` for you. That's quicker to set up but tied to that platform's environment; see [Render without Docker](#render-without-docker) below. Hugging Face Spaces needs Docker for this app.

**Key terms:**

| Term | Meaning |
|---|---|
| **Dockerfile** | The recipe: step-by-step instructions to build the image |
| **Image** | The built, read-only package: OS + Python + packages + models + code |
| **Container** | A running instance of an image |
| **Layer** | Each Dockerfile step is cached as a layer; unchanged steps aren't rebuilt |
| **Registry** | Where images are stored and shared (Docker Hub, GitHub Container Registry and others) |

### What the Dockerfile does

[Dockerfile](Dockerfile) builds one image that works locally, on Render and on Hugging Face Spaces:

| Step | Why |
|---|---|
| `FROM python:3.12-slim` | Small Linux base image with Python 3.12 |
| Create user `user` (UID 1000) | Runs as a non-root user; required by Hugging Face Spaces |
| Install CPU-only PyTorch first | The default Linux PyTorch includes GPU (CUDA) libraries, adding about 2.5 GB that a CPU server can't use |
| Copy `requirements.txt`, then `pip install` | In its own layer, so code changes don't reinstall all packages |
| Copy the code and `data/` PDFs (`--chown=user`) | Ownership lets the app write uploads and rebuild the index |
| Download the embedding and reranker models, then run `python ingest.py` | Models and the vector index are inside the image: fast startup, no runtime downloads |
| `HEALTHCHECK` on `/_stcore/health` | The platform can tell when the app is up, and restart it if it stops responding |
| Start Streamlit on `$PORT` (default 7860), address `0.0.0.0` | Render provides `$PORT`; Spaces and local runs use 7860; `0.0.0.0` accepts outside connections |

[.dockerignore](.dockerignore) keeps `.venv/`, `.env` (your secret key), `.git/` and `chroma_db/` out of the image. The index is rebuilt inside it.

### Run with Docker locally

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (on Windows, with WSL 2 enabled).

```powershell
docker build -t rag-app .
docker run -p 7860:7860 --env-file .env rag-app
```

Open http://localhost:7860. `--env-file .env` passes your Groq key at runtime. The first build takes several minutes; rebuilds after code changes are much faster thanks to layer caching.

### Deploy to Render (Docker)

1. Commit `Dockerfile` and `.dockerignore` and push to GitHub. Make sure your PDFs in `data/` are committed; the index is built from them.
2. On [render.com](https://render.com): **New → Web Service → connect your GitHub repo**.
3. **Language:** Docker (detected from the `Dockerfile`).
4. **Instance type:** 2 GB RAM or more. The models and PyTorch need about 1–1.5 GB, so the 512 MB free tier will likely run out of memory.
5. **Environment:** add `GROQ_API_KEY`.
6. **Advanced → Health Check Path:** `/_stcore/health`.
7. **Create Web Service.** Every push to the branch rebuilds and redeploys.

#### Render without Docker

Choose **Language: Python 3** instead and set:

| Field | Value |
|---|---|
| Build Command | `pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt && python ingest.py` |
| Start Command | `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` |
| Environment | `GROQ_API_KEY`, `PYTHON_VERSION=3.12.10`, `HF_HOME=/opt/render/project/src/.cache` |

`HF_HOME` keeps the models downloaded during the build inside the project folder, which is the part Render carries over to the running app.

### Deploy to Hugging Face Spaces

The free **CPU basic** hardware has enough RAM for this app. Guide: https://huggingface.co/docs/hub/spaces-sdks-docker

1. Create a Space at https://huggingface.co/new-space with **SDK: Docker → Blank** and **Hardware: CPU basic**. Choose **Private** if your PDFs are confidential.
2. **Settings → Variables and secrets → New secret:** `GROQ_API_KEY`.
3. In the Space repository, `README.md` must start with this header (it configures the Space):
   ```yaml
   ---
   title: PDF RAG Chat
   emoji: 📄
   colorFrom: blue
   colorTo: indigo
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```
4. Push the code. PDFs must go through Git LFS:
   ```powershell
   git lfs install
   git lfs track "*.pdf"
   git add .gitattributes
   git commit -m "Track PDFs with Git LFS"
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git push space master:main
   ```
   Use an HF access token with **Write** permission (https://huggingface.co/settings/tokens) as the password. Don't put it in the remote URL. Alternatively, upload the files in the browser under **Files → Add file → Upload files**.
5. Follow the build in the **Logs** tab. The app runs at `https://<your-username>-<space-name>.hf.space`.

### Things to know when deploying

- **Storage is temporary:** on Render and Spaces, the disk resets on every redeploy or restart. PDFs uploaded through the app and indexes rebuilt with **Re-index** are lost. To make documents permanent, commit them to `data/` and push; the build re-indexes them. For uploads that survive restarts, use the platform's persistent disk/storage (paid) or a hosted vector database.
- **Public apps are public:** anyone with the URL can chat (using your Groq quota), upload PDFs and re-index. Add a login, or hide the upload and re-index controls, before sharing widely.
- **Never commit or bake in secrets:** `.env` is excluded by both `.gitignore` and `.dockerignore`. Set `GROQ_API_KEY` in the platform's settings.
- **File uploads failing on Hugging Face Spaces (error 403):** Spaces show the app inside an iframe, which can trip Streamlit's XSRF protection. A common fix is adding `--server.enableXsrfProtection=false` to the start command, which weakens a security check, so only do it if uploads fail.
