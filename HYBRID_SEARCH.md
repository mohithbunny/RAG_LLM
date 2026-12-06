# Hybrid Search

This project retrieves document chunks with **hybrid search**: it runs a semantic (vector) search and a keyword (BM25) search, then merges the two result lists with **Reciprocal Rank Fusion (RRF)**. The merged top chunks are sent to the LLM as context.

## Why hybrid?

| Search type | Good at | Weak at |
|---|---|---|
| **Vector** (embeddings) | Meaning and synonyms: "vacation days" finds "annual leave" | Exact tokens: names, codes, acronyms, numbers ("ISO 27001", "clause 4.3") |
| **Keyword** (BM25) | Exact word matches, rare terms | Synonyms and paraphrases |
| **Hybrid** | Both: a chunk ranked high by either search can reach the LLM | Slightly more computation (negligible at this scale) |

## How it works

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

### 1. Vector search: `_vector_search()`

The question is embedded with the same model used at ingestion (`BAAI/bge-small-en-v1.5`), and Chroma returns the `CANDIDATE_K` chunks whose embeddings are closest.

### 2. Keyword search: `_build_bm25()` and `_keyword_search()`

- **Index:** when the pipeline starts, `_build_bm25()` reads every chunk stored in Chroma (`vector_store.get()`) and builds an in-memory BM25 index from them. Both searches therefore always cover the same chunks, and no extra data is stored on disk.
- **Tokenizing:** `tokenize()` lowercases text and keeps only word characters, so `"LSTM,"` in a PDF matches `"lstm"` in a question.
- **Scoring:** BM25 gives a chunk a higher score when:
  - it contains the question's words several times;  (frequency even if a  word appears many times then rank doesn increases beacuase of dimnishing return(a function this lets happen)
  - those words are rare across all chunks (a match on "doctor" counts more than a match on "the");  (Rarity)
  - it isn't padded with lots of unrelated text. (Length)
  - also if there are unequal lengths in chunks then bm25 normalizes (Length)
  - thus it does focuses on rarity,length,frequency.
- **Filtering:** chunks with a score of 0 (no words shared with the question) are dropped. A nonsense query therefore returns no keyword results instead of filler.

### 3. Fusion: `reciprocal_rank_fusion()`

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

## Search modes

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

## Configuration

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

## Limitations and next steps

- The BM25 index is held in memory and rebuilt at startup. That is instant for thousands of chunks. For very large collections, a vector database with built-in hybrid search (Qdrant, Weaviate, Elasticsearch) is the next step.
- **Reranking** (optional): a cross-encoder model can rescore the fused candidates for higher precision, at roughly 100 ms extra per query.
