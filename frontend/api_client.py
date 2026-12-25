"""All HTTP calls from the UI to the backend. No Streamlit code here."""
import json
from typing import Dict, Generator, List, Optional, Tuple

import requests

from config import (
    DOCUMENTS_URL,
    HEALTH_TIMEOUT,
    HEALTH_URL,
    QUERY_TIMEOUT,
    QUERY_URL,
    STREAM_TIMEOUT,
    STREAM_URL,
    UPLOAD_TIMEOUT,
    UPLOAD_URL,
)


class ApiError(Exception):
    """The backend returned an error or could not be reached."""


def _request(method: str, url: str, **options) -> requests.Response:
    """Send one request. Raise ApiError with a readable message if it fails."""
    try:
        response = requests.request(method, url, **options)
    except requests.RequestException as exc:
        raise ApiError(f"Cannot reach the backend: {exc}") from exc

    if not response.ok:
        try:
            message = response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            message = f"The backend returned status {response.status_code}"
        response.close()
        raise ApiError(str(message))
    return response


def get_health() -> Optional[Dict]:
    """Return the backend status, or None if the backend is not reachable."""
    try:
        return _request("GET", HEALTH_URL, timeout=HEALTH_TIMEOUT).json()
    except ApiError:
        return None


def list_documents() -> List[Dict]:
    return _request("GET", DOCUMENTS_URL, timeout=HEALTH_TIMEOUT).json()


def upload_document(name: str, content: bytes, mime_type: str) -> Dict:
    files = {"file": (name, content, mime_type)}
    return _request("POST", UPLOAD_URL, files=files, timeout=UPLOAD_TIMEOUT).json()


def delete_document(doc_id: str) -> None:
    # Deleting rebuilds the whole index, so it needs the long timeout
    _request("DELETE", f"{DOCUMENTS_URL}/{doc_id}", timeout=UPLOAD_TIMEOUT)


def ask(question: str, top_k: int) -> Dict:
    """Ask a question and wait for the complete answer."""
    body = {"question": question, "top_k": top_k}
    return _request("POST", QUERY_URL, json=body, timeout=QUERY_TIMEOUT).json()


def ask_stream(question: str, top_k: int) -> Generator[Tuple[str, Dict], None, None]:
    """Ask a question and yield (event name, data) as each part arrives."""
    body = {"question": question, "top_k": top_k}
    response = _request("POST", STREAM_URL, json=body, stream=True, timeout=STREAM_TIMEOUT)
    try:
        with response:
            for line in response.iter_lines():
                if line.startswith(b"data: "):
                    data = json.loads(line[len(b"data: "):])
                    yield data["event"], data
    except requests.RequestException as exc:
        raise ApiError(f"The answer was interrupted: {exc}") from exc
