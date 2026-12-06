"""Retrieval + generation: hybrid retriever (vector + BM25) -> prompt -> Groq LLM."""
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import config
from ingest import get_embeddings

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that answers questions using ONLY the "
            "provided context from the user's PDF documents.\n"
            "- If the answer is not in the context, say you don't know based on the documents.\n"
            "- Be concise and accurate.\n"
            "- Cite sources inline like [file.pdf, p.3].\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def format_docs(docs) -> str:
    parts = []
    for d in docs:
        src = Path(d.metadata.get("source", "unknown")).name
        page = d.metadata.get("page", 0) + 1  # PyPDF pages are 0-indexed
        parts.append(f"[{src}, p.{page}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def tokenize(text: str) -> list[str]:
    """BM25 tokenizer: lowercase word tokens, so 'LSTM,' matches 'lstm'."""
    return re.findall(r"\w+", text.lower())


def doc_key(d: Document) -> tuple:
    """Stable identity for a chunk, used to merge duplicates across retrievers."""
    m = d.metadata
    return (m.get("source"), m.get("page"), m.get("start_index"), d.page_content)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[Document]], weights: dict[str, float], top_k: int
) -> list[Document]:
    """Merge ranked result lists: score(doc) = sum(weight / (RRF_K + rank))."""
    scores: dict[tuple, float] = {}
    docs: dict[tuple, Document] = {}
    found_by: dict[tuple, list[str]] = {}
    for name, results in ranked_lists.items():
        for rank, d in enumerate(results, start=1):
            key = doc_key(d)
            scores[key] = scores.get(key, 0.0) + weights[name] / (config.RRF_K + rank)
            docs.setdefault(key, d)
            found_by.setdefault(key, []).append(name)

    ranked = sorted(scores, key=scores.get, reverse=True)[:top_k]
    out = []
    for key in ranked:
        d = docs[key]
        out.append(
            Document(
                page_content=d.page_content,
                metadata={
                    **d.metadata,
                    "retrieved_by": "+".join(found_by[key]),
                    "rrf_score": round(scores[key], 5),
                },
            )
        )
    return out


class RAGPipeline:
    MODES = ("hybrid", "vector", "keyword")

    def __init__(self):
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to the .env file.")
        self.vector_store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=str(config.CHROMA_DIR),
        )
        self.bm25 = self._build_bm25()
        llm = ChatGroq(
            model=config.GROQ_MODEL,
            temperature=config.TEMPERATURE,
            api_key=config.GROQ_API_KEY,
        )
        self.generate = PROMPT | llm | StrOutputParser()

    def _build_bm25(self) -> BM25Retriever | None:
        """Build the in-memory BM25 index from the chunks already stored in Chroma."""
        data = self.vector_store.get(include=["documents", "metadatas"])
        chunks = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(data["documents"], data["metadatas"])
        ]
        if not chunks:
            return None
        retriever = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
        retriever.k = config.CANDIDATE_K
        return retriever

    def _vector_search(self, question: str, k: int) -> list[Document]:
        return self.vector_store.similarity_search(question, k=k)

    def _keyword_search(self, question: str) -> list[Document]:
        """Top BM25 matches, skipping chunks that share no words with the question."""
        if not self.bm25:
            return []
        scores = self.bm25.vectorizer.get_scores(tokenize(question))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.bm25.docs[i] for i in ranked[: config.CANDIDATE_K] if scores[i] > 0]

    def retrieve(self, question: str, mode: str | None = None) -> list[Document]:
        """Return the TOP_K chunks using 'hybrid', 'vector' or 'keyword' search."""
        mode = mode or config.RETRIEVAL_MODE
        if mode not in self.MODES:
            raise ValueError(f"Unknown retrieval mode {mode!r}; use one of {self.MODES}")

        ranked_lists, weights = {}, {}
        if mode in ("hybrid", "vector"):
            ranked_lists["vector"] = self._vector_search(question, config.CANDIDATE_K)
            weights["vector"] = config.VECTOR_WEIGHT
        if mode in ("hybrid", "keyword"):
            ranked_lists["keyword"] = self._keyword_search(question)
            weights["keyword"] = config.KEYWORD_WEIGHT
        return reciprocal_rank_fusion(ranked_lists, weights, config.TOP_K)

    def stream_answer(self, question: str, docs):
        """Yield answer tokens from Groq given the question and retrieved docs."""
        yield from self.generate.stream(
            {"context": format_docs(docs), "question": question}
        )

    def ask(self, question: str, mode: str | None = None) -> dict:
        docs = self.retrieve(question, mode)
        answer = self.generate.invoke(
            {"context": format_docs(docs), "question": question}
        )
        return {"answer": answer, "sources": docs}


if __name__ == "__main__":
    import sys

    import argparse

    parser = argparse.ArgumentParser(description="Ask a question about your PDFs.")
    parser.add_argument("question", nargs="*", default=["What is this document about?"])
    parser.add_argument("--mode", choices=RAGPipeline.MODES, default=None)
    args = parser.parse_args()

    result = RAGPipeline().ask(" ".join(args.question), args.mode)
    print(result["answer"])
    print("\nSources:")
    for d in result["sources"]:
        m = d.metadata
        print(
            f" - {Path(m['source']).name} p.{m.get('page', 0) + 1} "
            f"[{m['retrieved_by']}, score={m['rrf_score']}]"
        )
