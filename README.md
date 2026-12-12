# Enterprise Intelligence
## Autonomous AI Knowledge & Workflow Agent

An AI-powered enterprise knowledge assistant prototype built with Python, Retrieval-Augmented Generation (RAG), FAISS, hybrid search, Cross-Encoder reranking, FastAPI and Streamlit.

[![CI](https://github.com/Mohamedharriszz/enterprise-intelligence-ai-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Mohamedharriszz/enterprise-intelligence-ai-agent/actions)

## Architecture

The following diagram shows the implemented system flow.

```mermaid
flowchart TD
    A[Enterprise Documents<br/>PDF, DOCX, TXT, CSV] --> B[Document Ingestion]
    B --> C[Text Cleaning and Chunking]
    C --> D[Sentence Transformer Embeddings]
    D --> E[FAISS Vector Index]
    C --> F[BM25 Keyword Index]

    E --> G[Hybrid Retrieval]
    F --> G
    G --> H[Cross-Encoder Reranking]
    H --> I[Extractive Answer Selection]
    I --> J[Source Citations]

    K[User Query] --> L[Deterministic Agent Router]
    L --> G
    L --> M[Approved Analytics Tools]
    M --> N[Read-only SQLite Database]

    J --> O[FastAPI Backend]
    N --> O
    O --> P[Streamlit Dashboard]

    L --> Q[Monitoring and Event Logging]
    O --> Q
```

## Main capabilities

- Document ingestion: PDF, DOCX, TXT and CSV.
- Text cleaning, processing and chunking.
- Sentence Transformer embeddings.
- FAISS semantic vector search.
- Hybrid semantic and BM25 retrieval.
- Cross-Encoder reranking.
- Retrieval-Augmented Generation with source citations.
- Deterministic agent tool routing.
- Read-only SQLite employee analytics.
- FastAPI backend with health, tools, ask and analytics endpoints.
- Streamlit dashboard.
- Initial evaluation, input-security checks and monitoring.

## Technology stack

| Area | Technology |
|---|---|
| Language | Python |
| Embeddings | Sentence Transformers |
| Vector search | FAISS |
| Keyword search | BM25 |
| Reranking | Cross-Encoder |
| API | FastAPI |
| Dashboard | Streamlit |
| Analytics | SQLite |
| Monitoring | Structured JSONL logs |
| CI | GitHub Actions |

## Repository structure

```text
enterprise-intelligence-ai-agent/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   └── dashboard.py
├── artifacts/
│   └── stage_reports/
├── src/
│   └── monitoring.py
├── .gitignore
├── README.md
└── requirements.txt
```

Runtime data, vector indexes, databases and logs are generated or maintained separately and are not included in this curated source release.

## Validation

- Stage 4: Initial RAG evaluation completed.
- Stage 5: Hybrid retrieval and reranking evaluated.
- Stage 6: Agent tools and SQLite analytics validated.
- Stage 7: FastAPI endpoints validated.
- Stage 8: 14/14 initial validation tests passed.
- Stage 9: Dashboard initial validation completed.
- Stage 10: Monitoring, documentation and GitHub release work completed.
- Stage 10.2: GitHub Actions CI workflow passed its initial run.

These are project-specific initial validation results, not a claim of production certification.

## Important limitations

This is a portfolio prototype, not a production enterprise deployment.

- Answer generation currently uses extractive sentence selection.
- Agent tool routing is deterministic and keyword-based, not fully autonomous LLM planning.
- Employee analytics records are fictional.
- Evaluation uses a small sample document collection.
- Security checks are prototype-level and do not replace a full security audit.
- The application has not been deployed as a publicly available production service.

## Monitoring

Structured application events are recorded in:

`logs/agent_events.jsonl`

The monitoring module uses a project-relative path so it can work across different project locations.

## Continuous integration

GitHub Actions automatically runs:

1. Repository checkout.
2. Python environment setup.
3. Python syntax validation.
4. Monitoring module test.

The workflow runs on pushes and pull requests targeting `main`.

## Future improvements

- LLM-based answer generation with grounded citations.
- More comprehensive automated evaluation.
- Stronger authentication and authorization.
- Production-grade database and security controls.
- Cloud deployment and observability.
- More robust agent planning and tool orchestration.

## Maintainer

Mohamed Harris

GitHub: https://github.com/Mohamedharriszz


## Enterprise Intelligence 2.0 — Chat with Your PDFs

A document question-answering feature integrated into the project.

Features:
- Upload one PDF at a time.
- Automatic PDF extraction with page tracking.
- Document chunking and indexing.
- Hybrid retrieval using FAISS and BM25.
- Cross-Encoder reranking.
- Evidence-based answers with page citations.
- Automatically suggested document questions.
- Replacing a PDF creates a new document context.

Run:
```bash
pip install -r requirements.txt
streamlit run app/pdf_chat.py
```

Note: This is an extractive document QA prototype, not a production-ready LLM agent.
