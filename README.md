# 📖 Foliant

**Talk to your documents.**

Foliant is a Retrieval-Augmented Generation (RAG) application that lets you upload a PDF and ask it questions in plain English. It chains together LangChain's document loaders, text splitters, and LCEL runnables with ChromaDB for storage and Google's Gemini models for embeddings and generation — all served through a simple Streamlit interface.

> **Tip**
> Only need to query one document at a time? Foliant is intentionally minimal. If you outgrow it, look at [LangChain's retrieval docs](https://docs.langchain.com/oss/python/langchain/overview) for multi-document indexing, hybrid search, and reranking.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run chat_with_pdf.py
```

Then, in the sidebar:
1. Paste your **Google API key**
2. Upload a **PDF**
3. Start asking questions in the chat box

## Tech Stack

| Layer | Tool |
|---|---|
| Interface | Streamlit |
| Orchestration | LangChain (LCEL) |
| Document parsing | PyMuPDF |
| Vector store | ChromaDB |
| Embeddings | Google `gemini-embedding-001` |
| LLM | Google `gemini-2.5-flash` |

## How It Works

1. **Load** — the PDF is parsed page-by-page with `PyMuPDFLoader`
2. **Split** — text is chunked (1000 chars, 200 overlap) with `RecursiveCharacterTextSplitter`
3. **Embed & store** — chunks are embedded and persisted in a local ChromaDB vector store
4. **Retrieve** — the top 4 most relevant chunks are pulled for each question
5. **Generate** — Gemini answers strictly from the retrieved context, or says it couldn't find the answer, rather than hallucinating

The whole pipeline is one LCEL chain:

```python
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

## Why RAG?

- **Grounded answers** — responses come only from your document, not the model's training data
- **No fine-tuning** — swap in any PDF instantly, no retraining required
- **Composable** — built on LangChain's standard interfaces, so the loader, splitter, vector store, or LLM can each be swapped independently

## Setup

You'll need a [Google AI Studio API key](https://aistudio.google.com/app/apikey). Paste it directly into the sidebar at runtime — it isn't stored or persisted anywhere by this app.

## 🐳 Docker Deployment Guide

The app ships with a `Dockerfile`, `docker-compose.yml`, and `.env.example` for containerized deployment.

### 1. Configure environment variables

```bash
cp .env.example .env
# then edit .env and paste your GOOGLE_API_KEY
```

### 2. Build and run

```bash
docker-compose up --build
```

This builds the image, starts the `foliant` service, and forwards it to `http://localhost:8501`.

### 3. Health checks & ports

| Item | Value |
|---|---|
| App port | `8501` (mapped `8501:8501`) |
| Health endpoint | `http://localhost:8501/_stcore/health` |
| Health check | runs automatically every 30s (`docker ps` shows status) |

Check container health manually:

```bash
docker inspect --format='{{json .State.Health.Status}}' foliant-app
```

### 4. Persisting the vector store

Each PDF you upload gets re-embedded and written to the local Chroma store at `/app/chroma_db` inside the container. This is mapped to a named Docker volume (`chroma_data`) so embeddings survive container restarts and rebuilds:

```bash
docker volume inspect foliant_chroma_data
```

To reset the vector store (e.g. after changing the embedding model), stop the stack and remove the volume:

```bash
docker-compose down
docker volume rm foliant_chroma_data
```

### 5. Stopping the app

```bash
docker-compose down
```

## Resources

- [LangChain Documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Gemini API Documentation](https://ai.google.dev/gemini-api/docs)
