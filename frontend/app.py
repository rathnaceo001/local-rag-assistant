"""Document Assistant UI: an "Ask" tab with an evidence panel, and a "Documents" tab."""
from html import escape
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

import api_client
from api_client import ApiError
from config import DEFAULT_TOP_K, MAX_TOP_K, SUPPORTED_TYPES

PANEL_HEIGHT = 520  # pixels
AVATARS = {"user": ":material/person:", "assistant": ":material/description:"}


# ── Header ─────────────────────────────────────────────────────────────────────

def show_header(health: Optional[Dict]) -> None:
    if health is None:
        status, text = "unhealthy", "Backend not reachable"
    else:
        status = health["status"]
        text = (
            f"{health['total_documents']} documents, {health['total_chunks']} chunks, "
            f"model {health['ollama_model']}"
        )
        if health.get("detail"):
            text += f". {health['detail']}"

    st.html(
        '<div class="app-title">Document Assistant</div>'
        f'<div class="app-status"><span class="dot {escape(status)}"></span>'
        f"{escape(status.capitalize())}: {escape(text)}</div>"
    )


# ── Ask tab ────────────────────────────────────────────────────────────────────

def show_evidence(sources: List[Dict]) -> None:
    """Show the chunks that were given to the LLM for one answer."""
    if not sources:
        st.caption("The text used for the latest answer appears here.")
        return

    for number, source in enumerate(sources, start=1):
        st.html(
            '<div class="evidence">'
            f'<span class="evidence-label">Source {number}</span>'
            f'<span class="evidence-file">{escape(source["source"])}</span>'
            f'<div class="evidence-meta">Chunk {source["chunk_index"]}, '
            f'distance {source["score"]:.3f} (lower is closer)</div>'
            f'<div class="evidence-text">{escape(source["content"])}</div>'
            "</div>"
        )


def get_answer(question: str, top_k: int, streaming: bool, evidence_area) -> Dict:
    """Ask the backend, show the answer, and return it as a chat message."""
    answer = ""
    sources: List[Dict] = []
    answer_area = st.empty()

    try:
        if streaming:
            answer_area.caption("Searching your documents…")
            for event, data in api_client.ask_stream(question, top_k):
                if event == "sources":
                    sources = data["sources"]
                    with evidence_area.container():
                        show_evidence(sources)
                elif event == "token":
                    answer += data["token"]
                    answer_area.markdown(answer + "▌")
        else:
            with st.spinner("Writing the answer…"):
                result = api_client.ask(question, top_k)
            answer, sources = result["answer"], result["sources"]
            with evidence_area.container():
                show_evidence(sources)
    except ApiError as exc:
        answer = f"{answer}\n\n**Error:** {exc}".strip()

    answer = answer or "The model returned an empty answer."
    answer_area.markdown(answer)
    return {"role": "assistant", "content": answer, "sources": sources}


def show_ask_tab() -> None:
    messages = st.session_state.messages
    chat_column, evidence_column = st.columns([3, 2], gap="large")

    with evidence_column:
        st.subheader("Evidence")
        with st.container(height=PANEL_HEIGHT, border=False):
            evidence_area = st.empty()
        latest_sources = messages[-1].get("sources", []) if messages else []
        with evidence_area.container():
            show_evidence(latest_sources)

    with chat_column:
        st.subheader("Conversation")
        conversation = st.container(height=PANEL_HEIGHT)
        question = st.chat_input("Ask a question about your documents")

        settings_column, clear_column = st.columns(2)
        with settings_column.popover("Search settings", use_container_width=True):
            top_k = st.slider("Chunks to retrieve", 1, MAX_TOP_K, DEFAULT_TOP_K)
            streaming = st.toggle("Show the answer while it is written", value=True)
        if clear_column.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with conversation:
        if not messages and not question:
            st.caption("No questions yet. Add a file in the Documents tab, then ask about it.")
        for message in messages:
            with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
                st.markdown(message["content"])

        if question:
            messages.append({"role": "user", "content": question})
            with st.chat_message("user", avatar=AVATARS["user"]):
                st.markdown(question)
            with st.chat_message("assistant", avatar=AVATARS["assistant"]):
                messages.append(get_answer(question, top_k, streaming, evidence_area))


# ── Documents tab ──────────────────────────────────────────────────────────────

def show_upload_form() -> None:
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader("Add a document", type=SUPPORTED_TYPES)
        submitted = st.form_submit_button("Add document", type="primary")

    if not submitted:
        return
    if file is None:
        st.warning("Choose a file first.")
        return

    try:
        with st.spinner(f"Reading and indexing {file.name}…"):
            result = api_client.upload_document(file.name, file.getvalue(), file.type)
    except ApiError as exc:
        st.error(f"Upload failed: {exc}")
        return

    st.session_state.notice = f"Added {result['filename']} ({result['chunk_count']} chunks)."
    st.rerun()


def show_document_list() -> None:
    try:
        documents = api_client.list_documents()
    except ApiError as exc:
        st.error(f"Could not load your documents: {exc}")
        return

    if not documents:
        st.caption("No documents yet.")
        return

    for document in documents:
        with st.container(border=True):
            details, action = st.columns([4, 1], vertical_alignment="center")
            details.text(document["filename"])
            details.caption(
                f"{document['chunk_count']} chunks, "
                f"{document['file_size_bytes'] / 1024:.1f} KB, "
                f"added {document['uploaded_at'][:10]}"
            )
            if action.button("Delete", key=document["doc_id"], use_container_width=True):
                try:
                    with st.spinner("Deleting…"):
                        api_client.delete_document(document["doc_id"])
                except ApiError as exc:
                    st.error(f"Delete failed: {exc}")
                else:
                    st.session_state.notice = f"Deleted {document['filename']}."
                    st.rerun()


def show_documents_tab() -> None:
    upload_column, list_column = st.columns([2, 3], gap="large")
    with upload_column:
        st.subheader("Upload")
        show_upload_form()
    with list_column:
        st.subheader("Your documents")
        show_document_list()


# ── Page ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(page_title="Document Assistant", page_icon="📄", layout="wide")
    css = (Path(__file__).parent / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    st.session_state.setdefault("messages", [])
    if notice := st.session_state.pop("notice", None):
        st.toast(notice)

    show_header(api_client.get_health())
    ask_tab, documents_tab = st.tabs(["Ask", "Documents"])
    # Documents first: answering a question can take a while and would delay this tab
    with documents_tab:
        show_documents_tab()
    with ask_tab:
        show_ask_tab()


main()
