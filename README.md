# RAGFury — Agentic Knowledge Retrieval & Research System

RAGFury is an agentic RAG application that answers questions from private documents and handles general conversations. It combines hybrid retrieval, corrective search, safety guardrails and persistent memory in a modular LangGraph workflow.

## Key Features

- **Agentic routing:** Automatically selects document retrieval or general chat.
- **Hybrid search:** Combines dense embeddings and sparse BM25 search using Qdrant Cloud and Reciprocal Rank Fusion (RRF).
- **Corrective retrieval:** Grades retrieved context, rewrites queries and retries when evidence is insufficient.
- **Groq guardrails:** Checks user input, retrieved documents and generated responses for unsafe content.
- **Persistent memory:** Redis for recent history, Mem0 for long-term memory and PostgreSQL for graph checkpoints.
- **Source citations:** Returns document, page and chunk references with grounded answers.
- **Backend reliability:** Redis caching, rate limiting, background memory jobs and LangSmith tracing.

## Architecture

```mermaid
flowchart TD
    A[Streamlit UI] --> B[FastAPI]
    B --> C[Input guardrail / Rate limit / Cache]
    C --> D[LangGraph router]
    D -->|Document question| E[Qdrant hybrid retrieval]
    E --> F[Retrieval guardrail]
    F --> G[Relevance grader]
    G -->|Relevant| H[Generate grounded answer]
    G -->|Irrelevant| I[Rewrite query]
    I -->|Bounded retry| E
    G -->|Retries exhausted| J[Abstain]
    D -->|General chat| K[Redis + Mem0 memory]
    K --> L[LLM response]
    H --> M[Output guardrail]
    J --> M
    L --> M
    M --> N[Answer and citations when available]
```

PDF ingestion runs separately from query serving. PostgreSQL persists workflow state, while an RQ worker processes background memory jobs.

## Tech Stack

| Layer | Technologies |
| --- | --- |
| AI orchestration | LangGraph, LangChain, Groq |
| Retrieval | Qdrant Cloud, all-MiniLM-L6-v2, BM25, RRF |
| Backend / frontend | FastAPI, Streamlit |
| Memory and infrastructure | Redis, Mem0, PostgreSQL, RQ, Docker |
| Testing and monitoring | pytest, DeepEval, LangSmith |

## Local Setup

**Prerequisites:** Python 3.13+, Git, Docker Desktop and the required API credentials.

### 1. Install dependencies (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-streamlit.txt
python -m nltk.downloader punkt punkt_tab
```

### 2. Configure environment variables

Create a `.env` file in the project root. Set the following core variables and any additional provider settings required by the application configuration:

```dotenv
GROQ_API_KEY=
QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION=ragfury_documents
QDRANT_DENSE_MODEL=sentence-transformers/all-MiniLM-L6-v2
QDRANT_SPARSE_MODEL=Qdrant/bm25
QDRANT_DENSE_VECTOR_NAME=
QDRANT_SPARSE_VECTOR_NAME=langchain-sparse
REDIS_URL=redis://localhost:6379/0
RAGFURY_CHECKPOINT_DATABASE_URL=
RAGFURY_API_URL=http://127.0.0.1:8000
GEMINI_API_KEY=
OPENROUTER_API_KEY=
LANGCHAIN_API_KEY=
```

Use a PostgreSQL connection string matching your Docker Compose credentials and host port `5433`. Configure LangSmith if tracing is needed. The modified guardrails use Groq rather than NVIDIA. Never commit real credentials.

### 3. Start infrastructure and index documents

```powershell
docker compose up -d
```

Place PDFs in `data/` and run the ingestion worker:

```powershell
python -m src.document_ingestion.worker
```

Skip ingestion if the configured Qdrant Cloud collection already contains the required documents.

### 4. Run the application

Open three terminals in the project root and activate `.venv` in each.

**Terminal 1 — Backend**

```powershell
python run_server.py
```

**Terminal 2 — Frontend**

```powershell
$env:RAGFURY_API_URL="http://127.0.0.1:8000"
streamlit run streamlit_app.py
```

**Terminal 3 — Memory worker**

```powershell
rq worker --url redis://localhost:6379/0 --worker-class rq.worker.SimpleWorker memory
```

Open the [application](http://localhost:8501), [API documentation](http://127.0.0.1:8000/docs) or [health check](http://127.0.0.1:8000/health).

## Testing

```powershell
pytest tests/unit
pytest tests/integration
pytest tests/evals
```

The inherited evaluation suite covers retrieval, grading, rewriting and generation, including Precision@K, Recall@K and Hit Rate@K. Some tests require configured external services; compatibility with the modified guardrails has not been fully verified.

## Recent Improvements

- Replaced NVIDIA-dependent guardrails with Groq-based validation.
- Repaired Qdrant Cloud ingestion with batch indexing.
- Updated local Docker/PostgreSQL configuration.
- Verified local application startup and manually tested chat, retrieval, memory and guardrails using an index of 560 document chunks.

## Limitations & Roadmap

Authentication and document-upload UI are not complete. Planned improvements include OpenAI integration, provider fallback, retrieval quality improvements and expanded evaluation.


