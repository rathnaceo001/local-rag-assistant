import json
from typing import Dict, Generator, List, Optional, Tuple

from langchain.schema import Document

from core.llm import get_chat_model, stream_tokens
from core.retriever import format_context, search_chunks
from config import OLLAMA_MODEL, TOP_K

GROUNDED_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided context.

Rules:
- Answer ONLY using information found in the context below.
- If the answer is not present in the context, say: "I don't have enough information in the provided documents to answer this question."
- Cite the source number (e.g. [Source 1]) when referencing information.
- Be concise and accurate.

Context:
{context}

Question: {question}

Answer:"""


def _to_sources(results: List[Tuple[Document, float]]) -> List[Dict]:
    """Convert search results into the source format returned by the API."""
    return [
        {
            "content": chunk.page_content,
            "source": chunk.metadata.get("filename", chunk.metadata.get("source", "unknown")),
            "doc_id": chunk.metadata.get("doc_id", ""),
            "chunk_index": chunk.metadata.get("chunk_index", 0),
            "score": float(distance),
        }
        for chunk, distance in results
    ]


def _sse_event(event: str, **data) -> str:
    """Format one Server-Sent Event."""
    return f"data: {json.dumps({'event': event, **data})}\n\n"


def answer_question(
    question: str,
    top_k: Optional[int] = None,
    filter_source: Optional[str] = None,
) -> Dict:
    """Search, ask the LLM, and return the complete answer with its sources."""
    results = search_chunks(question, top_k=top_k or TOP_K, filter_source=filter_source)
    prompt = GROUNDED_PROMPT.format(context=format_context(results), question=question)
    response = get_chat_model().invoke(prompt)

    return {
        "answer": response.content,
        "sources": _to_sources(results),
        "model_used": OLLAMA_MODEL,
        "chunks_retrieved": len(results),
        "question": question,
    }


def stream_answer(
    question: str,
    top_k: Optional[int] = None,
) -> Generator[str, None, None]:
    """Search, then stream the answer as SSE events: sources, token (repeated), done."""
    results = search_chunks(question, top_k=top_k or TOP_K)

    # Send sources first, so the user sees them while the answer is being written
    yield _sse_event("sources", sources=_to_sources(results))

    prompt = GROUNDED_PROMPT.format(context=format_context(results), question=question)
    for token in stream_tokens(prompt):
        yield _sse_event("token", token=token)

    yield _sse_event("done")
