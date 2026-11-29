"""Retrieval + generation: retriever -> prompt -> Groq LLM."""
from pathlib import Path

from langchain_chroma import Chroma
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


class RAGPipeline:
    def __init__(self):
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to the .env file.")
        self.vector_store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=str(config.CHROMA_DIR),
        )
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": config.TOP_K}
        )
        llm = ChatGroq(
            model=config.GROQ_MODEL,
            temperature=config.TEMPERATURE,
            api_key=config.GROQ_API_KEY,
        )
        self.generate = PROMPT | llm | StrOutputParser()

    def retrieve(self, question: str):
        return self.retriever.invoke(question)

    def stream_answer(self, question: str, docs):
        """Yield answer tokens from Groq given the question and retrieved docs."""
        yield from self.generate.stream(
            {"context": format_docs(docs), "question": question}
        )

    def ask(self, question: str) -> dict:
        docs = self.retrieve(question)
        answer = self.generate.invoke(
            {"context": format_docs(docs), "question": question}
        )
        return {"answer": answer, "sources": docs}


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is this document about?"
    result = RAGPipeline().ask(q)
    print(result["answer"])
    print("\nSources:")
    for d in result["sources"]:
        print(f" - {Path(d.metadata['source']).name} p.{d.metadata.get('page', 0) + 1}")
