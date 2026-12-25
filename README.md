# Document Assistant

Upload your documents, ask questions about them, and see the text each answer was based on. The language model, embeddings and search all run on your own computer, so documents are not sent to an external AI service.

This is a prototype of Retrieval-Augmented Generation (RAG), built with FastAPI, FAISS, Ollama and Streamlit.

![Ask tab: an answer on the left and the retrieved text on the right](demo/ask.png)

*The Evidence panel shows the retrieved text next to the answer, so you can check it.*

![Documents tab: upload form and list of indexed documents](demo/documents.png)

*Each document is split into chunks and indexed when you upload it.*

## How it works

```mermaid
flowchart LR
    User([Browser]) --> UI[Streamlit UI<br/>port 8501]
    UI -->|HTTP and SSE| API[FastAPI backend<br/>port 8000]
    API --> Search[(FAISS index<br/>MiniLM embeddings)]
    API --> LLM[Ollama LLM<br/>port 11434]
```

**Upload:** extract the text, split it into overlapping chunks, turn each chunk into a vector, and save the vectors in FAISS.

**Question:** turn the question into a vector, find the closest chunks, and send them to the LLM with instructions to answer only from that text. The sources arrive first, then the answer appears as it is written.

## Run it

You need [Docker](https://docs.docker.com/get-docker/) with Docker Compose. The first build downloads several GB.

From the project folder:

```bash
cp .env.example .env
docker compose build
docker compose up -d
docker exec rag_ollama ollama pull qwen2.5:0.5b
```

Open http://localhost:8501, add a file in the **Documents** tab, then ask about it in the **Ask** tab. The API documentation is at http://localhost:8000/docs.

To stop the app, run `docker compose stop`. Your documents and the model are kept.

**File types:** PDF, TXT, MD, HTML and CSV. The upload form also lists DOCX, XLSX and PPTX, but these need extra packages that are not installed yet.

## Design decisions

| Decision | Reason |
|---|---|
| Sources are sent before the answer | The user can read the evidence while the model is still writing |
| CPU-only PyTorch in the backend image | Embeddings run on the CPU, so the large GPU libraries are not needed |
| Embedding model stored in the image | The backend does not download it at startup |
| One backend process with a lock for index changes | The FAISS index lives in memory and cannot be shared between processes |
| Documents, index and LLM in Docker volumes | They are kept when containers are replaced |

## Settings

Change these in `.env`, then run `docker compose up -d`.

| Setting | Value in `.env.example` | Meaning |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:0.5b` | LLM that writes the answers. Pull a new model before using it |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Model that turns text into vectors |
| `CHUNK_SIZE` | `1000` | Maximum characters in a chunk |
| `CHUNK_OVERLAP` | `200` | Characters shared by neighbouring chunks |
| `TOP_K` | `5` | Chunks retrieved when a request does not set its own number |
| `LLM_TEMPERATURE` | `0.1` | Randomness of answers. Not applied to streamed answers yet |
| `MAX_UPLOAD_MB` | `50` | Largest file the backend accepts |

After changing the chunk settings or the embedding model, delete your documents and upload them again.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status of Ollama and the index |
| POST | `/api/documents/upload` | Add a document |
| GET | `/api/documents` | List documents |
| DELETE | `/api/documents/{doc_id}` | Delete a document |
| POST | `/api/query` | Get the complete answer in one response |
| POST | `/api/query/stream` | Get the answer as a stream of events |

## Known limitations

- **Answer quality has not been measured.** The default 0.5B model is small, so it can make mistakes or leave out source numbers.
- **Weak matches are not filtered.** The closest chunks are always sent to the model, even when none of them is relevant. Refusing to answer depends only on the prompt.
- **Scanned PDFs do not work**, because there is no text recognition (OCR).
- **Deleting is slow with many documents**, because the index is rebuilt from the remaining chunks.
- **For local use only.** There is no login, and there are no automated tests yet.

## Next steps

1. Build a set of test questions, including some the documents cannot answer, and measure retrieval and refusals.
2. Use those results to choose a relevance limit and compare language models.
3. Add DOCX, XLSX and PPTX support, automated tests and faster deletion.

## Project structure

```text
backend/
  api/routes/   Endpoints: documents, query, health
  core/         Loading, splitting, embeddings, search, LLM
frontend/
  app.py        User interface
  api_client.py Calls to the backend
docker-compose.yml
```
