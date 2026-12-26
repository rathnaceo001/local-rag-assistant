# Document Assistant

Ask questions about your own documents and check every answer against the text it came from.

The language model, embeddings and search all run on your computer, so your documents are not sent to an external AI service. This is a prototype of Retrieval-Augmented Generation (RAG), built with FastAPI, FAISS, Ollama and Streamlit.

![Ask tab: a question and its answer on the left, the retrieved text on the right](demo/ask.png)

*The answer names its source, and the Evidence panel shows the retrieved text. An email address is covered in this image.*

![Documents tab: the upload form on the left, the list of documents on the right](demo/documents.png)

*Each document is split into chunks and indexed when you add it.*

## How it works

```mermaid
flowchart LR
    User([Browser]) --> UI[Streamlit UI<br/>port 8501]
    UI -->|HTTP and SSE| API[FastAPI backend<br/>port 8000]
    API --> Search[(FAISS index<br/>MiniLM embeddings)]
    API --> LLM[Ollama LLM<br/>port 11434]
```

**When you add a document**, the backend extracts its text, splits it into overlapping chunks, turns each chunk into a vector, and saves the vectors in FAISS.

**When you ask a question**, the backend:

1. turns the question into a vector and finds the closest chunks
2. sends those chunks to the browser, so you can read them immediately
3. asks the LLM to answer only from those chunks, name its sources, and say when the answer is not there
4. streams the answer as it is written

## Run it

You need [Docker](https://docs.docker.com/get-docker/) with Docker Compose. The first build downloads several GB.

From the project folder:

```bash
cp .env.example .env
docker compose up -d --build
docker exec rag_ollama ollama pull qwen2.5:0.5b
```

Open http://localhost:8501, add a file in the **Documents** tab, then ask about it in the **Ask** tab. The API documentation is at http://localhost:8000/docs.

The default model is very small, so it is quick to try. The screenshots use `llama3.2`, a 2 GB download. To use it, set `OLLAMA_MODEL=llama3.2` in `.env`, then run:

```bash
docker exec rag_ollama ollama pull llama3.2
docker compose up -d
```

To stop the app, run `docker compose stop`. Your documents and models are kept.

**File types:** PDF, TXT, MD, HTML and CSV. The upload form also lists DOCX, XLSX and PPTX, but these need extra packages that are not installed yet.

## Design decisions

| Decision | Reason |
|---|---|
| Show the retrieved text beside the answer | The user can check the answer instead of trusting it |
| Send the sources before the answer | The user can read them while the model is still writing |
| Limit the length of each answer | A small model can repeat itself without stopping |
| Install CPU-only PyTorch | Embeddings run on the CPU, so the large GPU libraries are not needed |
| Store the embedding model in the backend image | The backend does not download it at startup |
| Run one backend process, with a lock for index changes | The FAISS index is in memory and cannot be shared between processes |
| Keep documents, index and LLM in Docker volumes | They are not lost when containers are replaced |

## Settings

Change these in `.env`, then run `docker compose up -d`.

| Setting | Value in `.env.example` | Meaning |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:0.5b` | LLM that writes the answers. Pull a new model before using it |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Model that turns text into vectors. Made for English |
| `CHUNK_SIZE` | `1000` | Maximum characters in a chunk |
| `CHUNK_OVERLAP` | `200` | Characters shared by neighbouring chunks |
| `TOP_K` | `5` | Chunks retrieved when a request does not set its own number |
| `LLM_TEMPERATURE` | `0.1` | Randomness of the answers |
| `MAX_UPLOAD_MB` | `50` | Largest file the backend accepts |

After changing the chunk settings or the embedding model, delete your documents and add them again.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status of Ollama and the index |
| POST | `/api/documents/upload` | Add a document |
| GET | `/api/documents` | List documents |
| DELETE | `/api/documents/{doc_id}` | Delete a document |
| POST | `/api/query` | Get the complete answer in one response |
| POST | `/api/query/stream` | Get the sources and answer as a stream of events |

## Known limitations

- **Answer quality has not been measured yet.** The model can make mistakes or leave out its sources.
- **Answers can change.** In testing, the same question was sometimes answered and sometimes refused.
- **Weak matches are not filtered.** The closest chunks always go to the model, even when none is relevant. Refusing to answer depends only on the prompt.
- **Each question is separate.** The model does not see earlier questions, so follow-up questions do not work.
- **Scanned PDFs do not work**, because there is no text recognition (OCR).
- **For local use only.** There is no login, and there are no automated tests.

## Next steps

1. Write test questions, including some the documents cannot answer, and measure retrieval, correct refusals and wrong refusals.
2. Use the results to improve the prompt, choose a relevance limit and compare models.
3. Add automated tests, and support for DOCX, XLSX and PPTX.

## Project structure

```text
backend/
  api/routes/     Endpoints: documents, query, health
  core/           Loading, splitting, embeddings, search, LLM
frontend/
  app.py          User interface
  api_client.py   Calls to the backend
docker-compose.yml
```
