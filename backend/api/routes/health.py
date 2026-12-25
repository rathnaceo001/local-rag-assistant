from fastapi import APIRouter

from api.models.response import HealthResponse
from config import OLLAMA_MODEL, EMBEDDING_MODEL
from core.llm import is_ollama_reachable
from core.vectorstore import get_chunk_count, is_index_loaded, list_documents

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return the operational status of every system component."""
    ollama_reachable = is_ollama_reachable()
    index_loaded = is_index_loaded()
    total_chunks = get_chunk_count()
    total_docs = len(list_documents())

    if ollama_reachable and index_loaded:
        status = "healthy"
        detail = None
    elif ollama_reachable:
        status = "degraded"
        detail = "Vector store not yet loaded (no documents uploaded)"
    else:
        status = "unhealthy"
        detail = "Cannot reach Ollama service"

    return HealthResponse(
        status=status,
        ollama_connected=ollama_reachable,
        ollama_model=OLLAMA_MODEL,
        embedding_model=EMBEDDING_MODEL,
        total_chunks=total_chunks,
        total_documents=total_docs,
        vectorstore_loaded=index_loaded,
        detail=detail,
    )
