"""Retrieval evaluation: generate test questions from random chunks, then score
retrieval with Recall@K and MRR.

How it works:
  1. Pick N random chunks from the vector store.
  2. Ask the LLM to write one question that each chunk answers.
     That chunk is the "right answer" (ground truth) for the question.
  3. Run each question through retrieval and record the rank at which the
     source chunk comes back (or "not found").
  4. Recall@K = share of questions whose source chunk is in the top K.
     MRR      = average of 1/rank (0 when not found).

CLI:
  python evaluation.py generate --n 20 --seed 42
  python evaluation.py evaluate --k 1 3 5 10
"""
import json
import random
from datetime import datetime
from typing import Callable

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import config
from chunk_store import chunk_key, load_all_chunks

EVAL_DIR = config.BASE_DIR / "eval"
TEST_SET_PATH = EVAL_DIR / "test_set.json"
DEFAULT_KS = sorted({1, 3, config.TOP_K, 5, 10})
MIN_CHUNK_CHARS = 200  # skip tiny chunks (headers, page numbers): poor questions

QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You write test questions for evaluating a document search system.\n"
            "Given a passage, write ONE question that:\n"
            "- is answered by specific information in this passage;\n"
            "- is specific enough that this passage is the best place to find the answer;\n"
            "- is self-contained: never refer to 'the passage', 'the text', 'this document' or 'the author';\n"
            "- sounds like a real user question, in your own words rather than copying long phrases.\n"
            "Return only the question, with no preamble or quotes.",
        ),
        ("human", "Passage (from {file}, page {page}):\n\n{content}"),
    ]
)


# ---------------------------------------------------------------- generation
def generate_test_set(
    n: int = 20,
    seed: int | None = 42,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Sample n random chunks, generate one question each, and save the test set."""
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to the .env file.")

    pool = [c for c in load_all_chunks() if len(c["content"]) >= MIN_CHUNK_CHARS]
    if not pool:
        raise RuntimeError("No chunks found. Index some PDFs first.")
    sample = random.Random(seed).sample(pool, min(n, len(pool)))

    llm = ChatGroq(model=config.GROQ_MODEL, temperature=0.3, api_key=config.GROQ_API_KEY)
    chain = QUESTION_PROMPT | llm | StrOutputParser()

    items = []
    for i, c in enumerate(sample, 1):
        question = chain.invoke(
            {"file": c["file"], "page": c["page"], "content": c["content"]}
        ).strip().strip('"').strip()
        items.append(
            {
                "qid": i,
                "question": question,
                "file": c["file"],
                "source": c["source"],
                "page": c["page"],
                "page_index": c["page_index"],
                "chunk_no": c["chunk_no"],
                "start": c["start"],
                "content": c["content"],
            }
        )
        if progress:
            progress(i, len(sample))

    test_set = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": config.GROQ_MODEL,
        "seed": seed,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "items": items,
    }
    save_test_set(test_set)
    return test_set


def save_test_set(test_set: dict) -> None:
    EVAL_DIR.mkdir(exist_ok=True)
    TEST_SET_PATH.write_text(json.dumps(test_set, indent=2, ensure_ascii=False), encoding="utf-8")


def load_test_set() -> dict | None:
    if not TEST_SET_PATH.exists():
        return None
    return json.loads(TEST_SET_PATH.read_text(encoding="utf-8"))


def missing_items(test_set: dict) -> list[int]:
    """qids whose source chunk is no longer in the index (e.g. after re-chunking)."""
    current = {chunk_key(c["source"], c["page_index"], c["start"]) for c in load_all_chunks()}
    return [
        it["qid"]
        for it in test_set["items"]
        if chunk_key(it["source"], it["page_index"], it["start"]) not in current
    ]


# ---------------------------------------------------------------- scoring
def find_rank(docs, item: dict) -> int | None:
    """1-based rank of the item's source chunk in the retrieved docs, or None."""
    target = chunk_key(item["source"], item["page_index"], item["start"])
    for rank, d in enumerate(docs, start=1):
        m = d.metadata
        if chunk_key(m.get("source"), m.get("page"), m.get("start_index")) == target:
            return rank
    return None


EVAL_MODES = ("hybrid", "vector", "keyword", "hybrid+rerank", "vector+rerank", "keyword+rerank")


def parse_mode(mode: str) -> tuple[str, bool]:
    """'hybrid+rerank' -> ('hybrid', True); 'vector' -> ('vector', False)."""
    base, _, suffix = mode.partition("+")
    return base, suffix == "rerank"


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Share of questions whose source chunk was retrieved in the top k."""
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Average of 1/rank over all questions (a miss counts as 0)."""
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def evaluate(
    pipeline,
    test_set: dict,
    modes: list[str] | tuple[str, ...] = ("hybrid", "vector", "keyword"),
    ks: list[int] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Retrieve for every question in every mode and compute Recall@K and MRR.

    MRR is computed over the top max(ks) results (MRR@max_k): a source chunk
    ranked lower than that counts as not found.
    """
    ks = sorted(set(ks or DEFAULT_KS))
    max_k = ks[-1]
    items = test_set["items"]

    ranks: dict[str, list[int | None]] = {m: [] for m in modes}
    per_question = []
    step, total = 0, len(items) * len(modes)
    for it in items:
        row = {"qid": it["qid"], "question": it["question"], "file": it["file"],
               "page": it["page"], "chunk_no": it["chunk_no"]}
        for mode in modes:
            base_mode, rerank = parse_mode(mode)
            docs = pipeline.retrieve(it["question"], base_mode, top_k=max_k, rerank=rerank)
            rank = find_rank(docs, it)
            ranks[mode].append(rank)
            row[mode] = rank
            step += 1
            if progress:
                progress(step, total)
        per_question.append(row)

    summary = []
    for mode in modes:
        row = {"mode": mode}
        for k in ks:
            row[f"recall@{k}"] = recall_at_k(ranks[mode], k)
        row["mrr"] = mean_reciprocal_rank(ranks[mode])
        row["found"] = sum(r is not None for r in ranks[mode])
        summary.append(row)

    return {"ks": ks, "max_k": max_k, "n": len(items), "summary": summary,
            "per_question": per_question}


# ---------------------------------------------------------------- CLI
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate retrieval with Recall@K and MRR.")
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="generate a new test set with the LLM")
    g.add_argument("--n", type=int, default=20)
    g.add_argument("--seed", type=int, default=42)
    e = sub.add_parser("evaluate", help="score retrieval on the saved test set")
    e.add_argument("--k", type=int, nargs="+", default=DEFAULT_KS)
    e.add_argument("--modes", nargs="+", choices=EVAL_MODES,
                   default=["hybrid", "vector", "keyword", "hybrid+rerank"])
    args = parser.parse_args()

    if args.command == "generate":
        ts = generate_test_set(
            args.n, args.seed, progress=lambda i, t: print(f"  question {i}/{t}", end="\r")
        )
        print(f"\nSaved {len(ts['items'])} questions to {TEST_SET_PATH}")
        for it in ts["items"]:
            print(f"  Q{it['qid']}: {it['question']}  [{it['file']} p.{it['page']} chunk {it['chunk_no']}]")
    else:
        from rag_chain import RAGPipeline

        ts = load_test_set()
        if ts is None:
            raise SystemExit("No test set found. Run: python evaluation.py generate")
        res = evaluate(RAGPipeline(), ts, args.modes, args.k)
        header = f"{'mode':<16}" + "".join(f"R@{k:<6}" for k in res["ks"]) + f"MRR@{res['max_k']}"
        print(f"{res['n']} questions\n{header}")
        for row in res["summary"]:
            print(f"{row['mode']:<16}" + "".join(f"{row[f'recall@{k}']:<8.2f}" for k in res["ks"])
                  + f"{row['mrr']:.3f}")
