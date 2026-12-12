# Enterprise Intelligence
## Autonomous AI Knowledge & Workflow Agent

An AI-powered enterprise knowledge assistant prototype
built using Python, RAG, FAISS, hybrid retrieval,
Cross-Encoder reranking, FastAPI and SQLite.

### Project capabilities

- Document ingestion: PDF, DOCX, TXT and CSV
- Text cleaning and document chunking
- Sentence Transformer embeddings
- FAISS vector search
- Retrieval-Augmented Generation (RAG)
- Hybrid semantic and BM25 retrieval
- Cross-Encoder reranking
- Source citations
- Rule-based agent tool routing
- Read-only SQLite employee analytics
- FastAPI backend
- Streamlit dashboard
- Initial evaluation and input-security checks
- Structured monitoring and event logging

### Architecture

Documents -> Processing -> Embeddings -> FAISS
           -> Hybrid Retrieval -> Reranking
           -> Agent Tools -> FastAPI -> Dashboard

### Project structure

```text
Enterprise_Intelligence/
  data/
    raw/
    processed/
    vector_db/
  src/
    monitoring.py
  app/
    dashboard.py
  tests/
  artifacts/
  logs/
  README.md
  requirements.txt
```

### Current validation

- Stage 8: 14/14 initial validation tests passed.
- Stage 9: 5/5 initial validation tests passed.
- Dashboard manually tested on Android.
- API citations verified.

### Important limitations

This is a portfolio prototype, not a production
enterprise deployment.

The current answer-generation pipeline uses
extractive sentence selection. The agent uses
deterministic tool routing rather than fully
autonomous LLM planning.

The employee analytics data is fictional.
Evaluation uses a small sample document collection.

### Run locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API and dashboard using the project
runtime setup. Configure the API URL for the
environment where the dashboard is running.

### Monitoring

Structured events are stored in:

`logs/agent_events.jsonl`

### Roadmap

Stages 1-9: Initial implementation and validation.
Stage 10: Monitoring, documentation and release.
