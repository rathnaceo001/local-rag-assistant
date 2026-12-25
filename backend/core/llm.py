import json
from typing import Generator

import requests
from langchain_ollama import ChatOllama

from config import OLLAMA_BASE_URL, OLLAMA_MODEL, LLM_MAX_OUTPUT_TOKENS, LLM_TEMPERATURE


def is_ollama_reachable() -> bool:
    """Return True if the Ollama server responds. Does not check that a model is installed."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


def get_chat_model() -> ChatOllama:
    """Return a LangChain ChatOllama instance."""
    return ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_MODEL,
        temperature=LLM_TEMPERATURE,
        num_predict=LLM_MAX_OUTPUT_TOKENS,
    )


def stream_tokens(prompt: str) -> Generator[str, None, None]:
    """Stream raw tokens from Ollama's /api/generate endpoint.

    Yields individual token strings as they arrive.
    """
    url = f"{OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": LLM_TEMPERATURE,
            "num_predict": LLM_MAX_OUTPUT_TOKENS,
        },
    }

    with requests.post(url, json=payload, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line:
                try:
                    data = json.loads(line)
                    token = data.get("response", "")
                    if token:
                        yield token
                    if data.get("done", False):
                        break
                except json.JSONDecodeError:
                    continue
