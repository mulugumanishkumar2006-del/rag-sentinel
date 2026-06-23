# 🛡️ RAG Sentinel

### Enterprise AI Observability, Evaluation, Cost Monitoring, and Regression Testing Platform

RAG Sentinel is a production-grade MLOps platform designed to monitor, trace, evaluate, and regression test Retrieval-Augmented Generation (RAG) applications. Every query that flows through the system is systematically traced at the span level, evaluated by AI-as-a-Judge agents, cost-tracked based on token metrics, and validated against CI/CD quality gate thresholds.

---

## 🏛️ Architecture & Data Flow

RAG Sentinel is built using a clean architecture split:

```
                  ┌──────────────────────┐
                  │  Streamlit Frontend  │
                  └──────────┬───────────┘
                             │ HTTP Requests (X-API-KEY)
                             ▼
                  ┌──────────────────────┐
                  │   FastAPI Backend    │
                  └──────────┬───────────┘
                             │
     ┌───────────────────────┼───────────────────────┐
     ▼                       ▼                       ▼
┌──────────────┐      ┌──────────────┐      ┌────────────────┐
│   Postgres   │      │  Chroma DB   │      │   Redis Cache  │
│  (Traces/    │      │ (Vector Store│      │ (Rate Limiting │
│ Evaluations) │      │  & Retrieval)│      │    & Cache)    │
└──────────────┘      └──────────────┘      └────────────────┘
```

### Request Lifespan Workflow:
1. **User Query** is received by the FastAPI Web Server (rate-limited via Redis).
2. **Retrieval Span** fetches candidate chunks from ChromaDB.
3. **Reranker Span** scores chunks jointly using a local Cross-Encoder model.
4. **LLM Generation Span** constructs prompts and calls OpenAI (or mock generator fallback).
5. **Evaluation Engine** triggers LLM-as-a-Judge metrics (Faithfulness, Relevance, Groundedness, Hallucination, and Completeness).
6. **Telemetry Ingest** saves spans, chunk inputs, costs, and judge reasoning to PostgreSQL.
7. **Scrape Agent** (Prometheus) feeds real-time request timing graphs to Grafana.

---

## 📂 Codebase Folder Structure

```
rag-observability/
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI Entry point & metrics configuration
│   │   ├── config.py              # Settings loading & Pydantic validation
│   │   ├── api/                   # API Routers
│   │   │   └── v1/
│   │   │       ├── chat.py        # Ingestion & chat execution
│   │   │       ├── traces.py      # Telemetry retrieval & span drilling
│   │   │       ├── metrics.py     # Latency & Cost calculations
│   │   │       ├── evaluations.py # Drift analytics
│   │   │       └── benchmark.py   # Regression runner endpoints
│   │   ├── services/              # Business Logic
│   │   │   ├── rag_pipeline.py    # LangGraph RAG orchestration
│   │   │   ├── trace_logger.py    # Postgres span writer & Langfuse client
│   │   │   ├── cost_tracker.py    # Token counter & pricing calculations
│   │   │   └── evaluator.py       # LLM-as-a-Judge execution
│   │   ├── retrieval/             # Vector Operations
│   │   │   ├── vector_store.py    # ChromaDB connection & embed fallbacks
│   │   │   └── reranker.py        # Sentence-Transformer cross-encoder
│   │   ├── database/              # Connections & seeders
│   │   │   ├── session.py         # SQLAlchemy connection configs
│   │   │   └── seed_benchmark_data.py # Seeds 100 benchmark test cases
│   │   └── models/                # SQLAlchemy Models (SQL schemas)
│   └── tests/
│       └── run_regression_tests.py # CI/CD CLI test suite runner
├── frontend/
│   ├── app.py                     # Streamlit Chat & Indexing page
│   ├── config.py                  # Frontend configurations
│   ├── charts/                    # Reusable Plotly layouts
│   └── pages/                     # Dashboard Pages
├── infra/
│   ├── docker/
│   │   ├── backend.Dockerfile     # Docker container config for FastAPI
│   │   ├── frontend.Dockerfile    # Docker container config for Streamlit
│   │   └── prometheus.yml         # Prometheus scraping config
│   └── docker-compose.yml         # Service orchestration
├── .github/
│   └── workflows/
│       └── quality_gate.yml       # GitHub Actions workflow gates
├── requirements.txt               # Unified python packages manifest
└── .env                           # Environment configuration values
```

---

## ⚡ Quick Start: Running with Docker Compose

Ensure you have **Docker** and **Docker Compose** installed.

1. **Clone the project & initialize configuration**:
   ```bash
   cp .env.example .env
   ```
   *Edit `.env` and fill in your `OPENAI_API_KEY` to run active AI evaluation judges. (If left empty, RAG Sentinel will automatically fall back to local heuristic/mock modes).*

2. **Boot the complete stack**:
   ```bash
   docker compose -f infra/docker-compose.yml up --build -d
   ```
   *This starts:*
   * PostgreSQL (`localhost:5432`)
   * Redis (`localhost:6379`)
   * ChromaDB HTTP Server (`localhost:8001`)
   * Prometheus Collector (`localhost:9090`)
   * Grafana Visualizer (`localhost:3000`, User: `admin` / Password: `admin`)
   * FastAPI Backend Web Service (`localhost:8000`)
   * Streamlit Frontend Dashboard (`localhost:8501`)

3. **Verify running containers**:
   ```bash
   docker ps
   ```

---

## ⚙️ Running Locally (Without Docker)

1. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

2. **Install Python packages**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run local database systems** (make sure local instances of Postgres, Redis, and ChromaDB are active, and update `.env` hosts from `db`, `redis`, `chromadb` to `localhost`).

4. **Launch the Backend API Server**:
   ```bash
   python -m uvicorn backend.app.main:app --reload --port 8000
   ```
   *API documentation is immediately available at http://localhost:8000/docs (Swagger UI).*

5. **Launch the Streamlit Dashboard Application**:
   ```bash
   streamlit run frontend/app.py --server.port=8501
   ```

---

## 📖 API Documentation (Swagger)

FastAPI serves active interactive OpenAPI documentation at `/docs`.

| Method | Endpoint | Description | Auth Header |
| :--- | :--- | :--- | :---: |
| **POST** | `/api/v1/chat/ingest` | Indexes text chunks into ChromaDB | `X-API-KEY` |
| **POST** | `/api/v1/chat/chat` | Main query route; triggers pipeline & evals | `X-API-KEY` |
| **GET** | `/api/v1/traces/` | Fetches a paginated, filterable traces list | `X-API-KEY` |
| **GET** | `/api/v1/traces/{trace_id}` | Detailed trace drill-down and span trees | `X-API-KEY` |
| **GET** | `/api/v1/metrics/summary` | KPI Overview (requests, cost, latency, success) | `X-API-KEY` |
| **GET** | `/api/v1/metrics/latency` | p50, p95, p99 latency timeline logs | `X-API-KEY` |
| **GET** | `/api/v1/metrics/cost` | Cost details, model splits, forecasting | `X-API-KEY` |
| **GET** | `/api/v1/metrics/retrieval` | Retrieval analytics & top failed searches | `X-API-KEY` |
| **GET** | `/api/v1/evaluations/stats` | Quality averages and performance drift data | `X-API-KEY` |
| **POST** | `/api/v1/benchmark/run` | Executes regression benchmark testing suite | `X-API-KEY` |

---

## 🧪 Regression Testing & Quality Gates

The platform contains a database database seeder with exactly 100 QA benchmark cases.

1. **Seed the regression test cases**:
   ```bash
   python backend/app/database/seed_benchmark_data.py
   ```
2. **Execute regression testing**:
   ```bash
   python backend/tests/run_regression_tests.py
   ```
   This CLI script queries the backend to run the 100 cases through the pipeline, performs evaluations against ground truth references, and verifies the following quality gate conditions:
   * `Faithfulness` average score &ge; **0.85**
   * `Hallucination Rate` &le; **10%** (i.e. <= 10% of cases contain hallucinations score > 0.1)
   * `p95 Latency` &le; **4 seconds**
   * `Retrieval Success Rate` &ge; **90%**

   *If all conditions are met, the script exits with `0` (Success). Otherwise, it exits with `1` (Failure), causing automated CI/CD builds to block.*

---

## ☁️ Deployment Guide

### Deploying to Render or Railway
To deploy the decoupled architecture on cloud services:

1. **PostgreSQL Database & Redis Instance**:
   * Deploy managed PostgreSQL and Redis instances on your provider (e.g., Render databases or Railway plugins).
   * Note the connection URLs (`postgresql://...` and `redis://...`).

2. **ChromaDB Web Service**:
   * Deploy a service using the official Docker image `chromadb/chroma:0.5.0`.
   * Configure environment variable `IS_PERSISTENT=TRUE`.

3. **FastAPI Backend (Docker Web Service)**:
   * Deploy backend linking to the repository, pointing Dockerfile to `infra/docker/backend.Dockerfile`.
   * Bind environment variables:
     * `DATABASE_URL` (points to managed Postgres)
     * `REDIS_URL` (points to managed Redis)
     * `CHROMADB_HOST` and `CHROMADB_PORT` (points to Chroma service)
     * `API_KEY` (secret key shared with Streamlit client)
     * `OPENAI_API_KEY` (OpenAI key)

4. **Streamlit Frontend (Docker Web Service)**:
   * Deploy frontend pointing Dockerfile to `infra/docker/frontend.Dockerfile`.
   * Bind environment variables:
     * `BACKEND_URL` (URL of your deployed FastAPI backend)
     * `API_KEY` (matching secret key)
