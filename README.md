# Data Analysis Agent

An intelligent data analysis system built on **LangChain + LangGraph**, **FastAPI**, and **Qdrant**. The agent accepts natural-language queries about uploaded datasets and autonomously plans, executes, and synthesizes analysis using a suite of specialized tools — with multi-level fallback mechanisms ensuring reliability.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Component Breakdown](#component-breakdown)
3. [Tool-Calling System](#tool-calling-system)
4. [Reasoning Loop (ReAct)](#reasoning-loop-react)
5. [Fallback Mechanisms](#fallback-mechanisms)
6. [Qdrant Vector Store Integration](#qdrant-vector-store-integration)
7. [API Reference](#api-reference)
8. [Quick Start](#quick-start)
9. [Configuration](#configuration)
10. [Testing](#testing)
11. [Monitoring](#monitoring)
12. [Project Structure](#project-structure)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                          CLIENT (HTTP/SSE)                          │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────┐
│                        FastAPI Application                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐  │
│  │ /data/upload │  │/analysis/    │  │ /vector/search           │  │
│  │              │  │query         │  │ /health  /metrics        │  │
│  └──────┬───────┘  └──────┬───────┘  └──────────────────────────┘  │
│         │                 │                                         │
│  ┌──────▼─────────────────▼───────────────────────────────────────┐ │
│  │              DataAnalysisAgent (LangGraph)                     │ │
│  │                                                                │ │
│  │  START ──► retrieve_context ──► agent ──► tools ──► agent ... │ │
│  │                   │                │                           │ │
│  │              [Qdrant RAG]    [LLM ReAct]  [Tool Executor]     │ │
│  │                                    └──► END (final answer)    │ │
│  └──────────────────────────────────────────────────────────────-┘ │
└─────────────────────────────────────────────────────────────────────┘
         │                    │                        │
┌────────▼──────┐   ┌─────────▼──────────┐  ┌────────▼────────────┐
│ Qdrant        │   │  OpenAI GPT-4o     │  │ Data Tools          │
│ Vector Store  │   │  (primary LLM)     │  │ (pandas, matplotlib,│
│               │   │  GPT-4o-mini       │  │  scipy, sklearn)    │
│ Contextual    │   │  (fallback LLM)    │  │                     │
│ knowledge     │   └────────────────────┘  └─────────────────────┘
│ retrieval     │
└───────────────┘
```

### Key Design Decisions

| Decision | Rationale |
|---|---|
| **LangGraph** over plain LangChain AgentExecutor | Explicit state graph gives full control over the agent loop, enables streaming, and allows conditional branching |
| **Qdrant** for vector storage | High-performance, production-grade vector DB; supports filtering, HNSW indexing, and gRPC |
| **Pydantic v2 tool schemas** | Structured tool inputs prevent hallucinated arguments; LLM knows exact required types |
| **Multi-level fallback** | Transient failures (rate limits, timeouts) are handled transparently without user impact |
| **FastAPI + SSE** | Enables both synchronous and streaming API patterns for different client needs |

---

## Component Breakdown

### 1. `app/agent/data_agent.py` — LangGraph Agent

The core orchestration layer. Implements a **StateGraph** with three nodes:

```
retrieve_context → agent → tools → agent → ... → END
```

**`AgentState`** carries all conversation context between nodes:
- `messages` — full conversation history (LangChain message types)
- `file_id` — reference to uploaded dataset in memory
- `vector_context` — retrieved Qdrant context
- `reasoning_steps` — structured log of thought/action/observation
- `tool_calls_log` — detailed tool execution history
- `fallback_triggered` / `fallback_reason` — fallback telemetry
- `charts` — base64-encoded chart images
- `iteration` — guards against infinite loops

**Node responsibilities:**

| Node | Responsibility |
|---|---|
| `retrieve_context` | Query Qdrant for past analyses relevant to current query; inject into system prompt |
| `agent` | LLM call with bound tools; decides next action or produces final answer |
| `tools` | Execute tool calls, collect outputs, extract charts, log timing |

### 2. `app/tools/data_tools.py` — Analysis Tools

Eight specialized tools, each with a strict Pydantic input schema:

| Tool | Purpose |
|---|---|
| `describe_dataset` | Shape, dtypes, missing values, sample rows, memory usage |
| `compute_statistics` | Mean, std, percentiles, skewness, kurtosis; value counts for categoricals |
| `filter_data` | Pandas `query()` expression filtering with result summary |
| `compute_correlation` | Pearson/Spearman/Kendall correlation matrix + top correlated pairs |
| `group_and_aggregate` | GroupBy with multi-column, multi-function aggregation |
| `create_visualization` | histogram / scatter / bar / box / line / heatmap → base64 PNG |
| `detect_anomalies` | IQR or Z-score outlier detection with per-column statistics |
| `execute_pandas_code` | Sandboxed custom Python/pandas code execution |

### 3. `app/vectorstore/qdrant_store.py` — Vector Store

Wraps `QdrantClient` with:
- Automatic collection creation with HNSW indexing
- In-memory fallback when Qdrant is unreachable
- `similarity_search()` with configurable score threshold
- `upsert_documents()` for storing analysis results
- `health_check()` for liveness monitoring

### 4. `app/agent/fallback.py` — Fallback System

Four-level fallback chain + Circuit Breaker (see [Fallback Mechanisms](#fallback-mechanisms)).

### 5. `app/api/routes.py` + `app/main.py` — FastAPI Layer

- Request ID tracking via middleware
- Prometheus metrics (request count, latency histograms)
- Structured JSON logging via `structlog`
- SSE streaming for real-time agent updates
- Global exception handler with debug/production modes

---

## Tool-Calling System

### How Tools Are Registered

Tools are defined with `@tool` decorator from LangChain, with explicit Pydantic schemas:

```python
class CorrelationInput(BaseModel):
    file_id: str = Field(description="ID of the uploaded dataset")
    columns: list[str] | None = Field(None, description="Numeric columns to correlate")
    method: str = Field("pearson", description="Correlation method: pearson, spearman, kendall")

@tool("compute_correlation", args_schema=CorrelationInput)
def compute_correlation(file_id: str, columns: list[str] | None = None, method: str = "pearson") -> str:
    """Compute pairwise correlation matrix..."""
    ...
```

The LLM receives tool definitions as a JSON schema in its context and responds with structured `tool_calls`. LangGraph then routes these to the `tools` node.

### Tool Execution Flow

```
LLM Response (tool_calls=[...])
        │
        ▼
tools_node iterates tool_calls
        │
        ├─ Lookup tool by name in tool_map
        ├─ Inject file_id if missing from args
        ├─ await tool_fn.ainvoke(tool_input)
        ├─ Capture execution time
        ├─ Extract base64 charts if visualization tool
        ├─ Log ToolCall(name, input, output, time_ms, error)
        ├─ Append ReasoningStep(action, observation)
        └─ Return ToolMessage to conversation
```

### Argument Injection

If the LLM omits `file_id` from a tool call (which it sometimes does), the tools node automatically injects it from the agent state:

```python
if "file_id" not in tool_input and state.get("file_id"):
    tool_input["file_id"] = state["file_id"]
```

### Security — Code Execution Sandbox

The `execute_pandas_code` tool blocks dangerous patterns:

```python
forbidden = ["import os", "import sys", "exec(", "eval(", "__import__", "open(", "subprocess"]
exec(code, {"__builtins__": {}}, local_vars)  # restricted builtins
```

---

## Reasoning Loop (ReAct)

The agent uses **ReAct** (Reasoning + Acting) — a prompting strategy where the model alternates between:

```
Thought  →  Action (tool call)  →  Observation (tool output)  →  Thought  →  ...  →  Answer
```

### Example Trace

**Query:** *"What are the top 3 departments by average salary, and are there any salary outliers?"*

```
[Step 1] Thought: I need to understand the dataset structure first.
         Action:  describe_dataset(file_id="abc-123")
         Observation: {shape: {rows: 1000, columns: 5}, numeric_columns: ["age", "salary"], ...}

[Step 2] Thought: Now I'll compute group averages by department.
         Action:  group_and_aggregate(file_id="abc-123", group_columns=["department"],
                                      agg_columns=["salary"], agg_functions=["mean", "count"])
         Observation: {Engineering: 85000, Marketing: 62000, Sales: 71000, HR: 58000}

[Step 3] Thought: Let me check for salary outliers using IQR method.
         Action:  detect_anomalies(file_id="abc-123", columns=["salary"], method="iqr")
         Observation: {salary: {anomaly_count: 12, lower_bound: 15000, upper_bound: 135000}}

[Step 4] Thought: I'll create a visualization to support the findings.
         Action:  create_visualization(file_id="abc-123", chart_type="bar",
                                       x_column="department", y_column="salary", title="Avg Salary by Dept")
         Observation: {image_base64: "iVBORw0KGgo..."}

[Final]  Answer: The top 3 departments by average salary are:
         1. Engineering: $85,000
         2. Sales: $71,000
         3. Marketing: $62,000

         12 salary outliers were detected (IQR method, 1.5x threshold)...
```

### Loop Termination

The `_should_continue` function ends the loop when:
1. The LLM response contains **no tool_calls** (final answer produced)
2. `iteration >= agent_max_iterations` (safety limit, default: 10)

---

## Fallback Mechanisms

The system implements **four levels** of fallback, applied in order:

```
┌─────────────────────────────────────────────────────────────┐
│                    FALLBACK CHAIN                           │
│                                                             │
│  Level 1: Retry with Exponential Backoff                   │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  Primary LLM call fails (timeout, rate limit, etc.) │   │
│  │  → Wait 1s → retry                                  │   │
│  │  → Wait 2s → retry                                  │   │
│  │  → Wait 4s → retry (max_retries=3 by default)       │   │
│  └─────────────────────────────────────────────────────┘   │
│                          │ all retries failed               │
│                          ▼                                  │
│  Level 2: Downgrade to Fallback LLM                        │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  Switch: GPT-4o → GPT-4o-mini                       │   │
│  │  Smaller context, lower cost, higher availability    │   │
│  │  LangChain: primary.with_fallbacks([fallback])       │   │
│  └─────────────────────────────────────────────────────┘   │
│                          │ fallback LLM also fails          │
│                          ▼                                  │
│  Level 3: Return Cached Result                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  SHA-256 keyed in-memory cache (TTL=1h)              │   │
│  │  Identical queries served from cache                 │   │
│  │  (Production: replace with Redis)                    │   │
│  └─────────────────────────────────────────────────────┘   │
│                          │ no cache entry                   │
│                          ▼                                  │
│  Level 4: Graceful Degraded Response                       │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  Return pre-defined error message with diagnostics   │   │
│  │  Includes: last_error, fallback_reason field         │   │
│  │  Response still has HTTP 200 (not 500)               │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### Circuit Breaker

Prevents cascading failures during sustained outages:

```python
class CircuitBreaker:
    # CLOSED → OPEN: after N consecutive failures
    # OPEN → HALF_OPEN: after recovery_timeout seconds
    # HALF_OPEN → CLOSED: on next successful call
    # HALF_OPEN → OPEN: on next failure
```

States:
- **CLOSED** — normal operation, all calls pass through
- **OPEN** — service unavailable, calls rejected immediately with error
- **HALF_OPEN** — testing recovery with single call; transitions to CLOSED or OPEN

### Tool-Level Error Handling

Each tool call in the agent is wrapped in try/except. On tool failure:
1. Error is logged with tool name and full traceback
2. `fallback_used=True` set in the `ToolCall` log entry
3. A descriptive error message is returned **as the tool output** so the LLM can reason about it and try a different approach
4. The agent continues (does not crash)

### LLM Fallback in Agent Node

```python
try:
    response = await primary_llm.ainvoke(messages)
except Exception as e:
    # Automatic switch to fallback model
    response = await fallback_llm.ainvoke(messages)
    model_name = settings.fallback_model
```

The `AnalysisResponse` always includes:
- `fallback_triggered: bool`
- `fallback_reason: str | None`
- `model_used: str` — which model actually produced the answer

---

## Qdrant Vector Store Integration

### Role in the System

Qdrant serves as a **long-term analytical memory**: completed analyses are stored as embeddings and retrieved as context for future queries on similar datasets.

### Data Flow

```
1. QUERY ARRIVES
   └─► retrieve_context node
       ├─ Embed query using text-embedding-ada-002
       ├─ Cosine similarity search in Qdrant
       ├─ Filter by score_threshold (default: 0.65)
       └─ Inject top-K results into system prompt

2. ANALYSIS COMPLETES (success path)
   └─► store_analysis_in_qdrant()
       ├─ Create Document: "Query: ... \n\nAnalysis: ..."
       ├─ Embed and upsert to Qdrant collection
       └─ Metadata: {file_id, query, analysis_type, source}
```

### Collection Configuration

```python
VectorParams(
    size=1536,                  # OpenAI text-embedding-ada-002
    distance=Distance.COSINE,
)
HnswConfigDiff(
    m=16,                       # graph connections per node
    ef_construct=100,           # index build quality
)
```

### Fallback: In-Memory Qdrant

When the Qdrant server is unreachable:
```python
self._client = QdrantClient(":memory:")  # in-process fallback
```
This allows the agent to continue without vector context (degraded mode). The `vector_context_used` flag in the response indicates whether RAG was active.

---

## API Reference

### Upload Dataset

```http
POST /data/upload
Content-Type: multipart/form-data

file: <binary>  # CSV, XLSX, XLS, JSON, Parquet (max 50MB)
```

**Response:**
```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "sales_data.csv",
  "rows": 10000,
  "columns": 8,
  "column_names": ["date", "product", "revenue", "region"],
  "dtypes": {"date": "object", "revenue": "float64"},
  "memory_usage_mb": 2.4,
  "uploaded_at": "2026-02-21T10:00:00Z"
}
```

### Run Analysis

```http
POST /analysis/query
Content-Type: application/json

{
  "query": "Which product categories have the highest revenue growth? Show a bar chart.",
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "analysis_type": "descriptive",
  "use_vector_search": true,
  "max_iterations": 10
}
```

**Response:**
```json
{
  "query": "Which product categories...",
  "answer": "## Revenue Growth Analysis\n\nBased on the data...",
  "reasoning_steps": [
    {"step": 1, "thought": "...", "action": "describe_dataset(...)", "observation": "..."},
    {"step": 2, "thought": "...", "action": "group_and_aggregate(...)", "observation": "..."}
  ],
  "tool_calls": [
    {
      "tool_name": "describe_dataset",
      "tool_input": {"file_id": "550e8400..."},
      "tool_output": "{\"shape\": {\"rows\": 10000}}",
      "execution_time_ms": 12.4,
      "error": null,
      "fallback_used": false
    }
  ],
  "charts": ["iVBORw0KGgoAAAANSUhEUgAAA..."],
  "vector_context_used": true,
  "fallback_triggered": false,
  "fallback_reason": null,
  "model_used": "gpt-4o",
  "execution_time_ms": 4820.3
}
```

### Stream Analysis (SSE)

```http
POST /analysis/query/stream
Content-Type: application/json
Accept: text/event-stream
```

Events emitted:
```
data: {"type": "start", "query": "..."}
data: {"type": "reasoning", "step": {"step": 1, "thought": "...", "action": "..."}}
data: {"type": "tool_call", "tool": {"tool_name": "describe_dataset", ...}}
data: {"type": "answer", "content": "## Analysis Results..."}
data: {"type": "done", "metadata": {"model": "gpt-4o", "time_ms": 4820}}
```

### Vector Search

```http
POST /vector/search
Content-Type: application/json

{
  "query": "correlation analysis on sales data",
  "top_k": 5,
  "score_threshold": 0.7
}
```

### Health Check

```http
GET /health
```
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "services": {"agent": true, "qdrant": true},
  "timestamp": "2026-02-21T10:00:00Z"
}
```

---

## Quick Start

### Option 1: Docker Compose (Recommended)

```bash
# 1. Clone and configure
git clone <repo-url>
cd data_analysis_agent
cp .env.example .env
# Edit .env: add OPENAI_API_KEY

# 2. Start all services
cd docker
docker compose up -d

# 3. Verify
curl http://localhost:8000/health
open http://localhost:8000/docs
```

### Option 2: Local Development

```bash
# Prerequisites: Python 3.12+, Qdrant running locally

# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Start Qdrant (Docker)
docker run -d -p 6333:6333 qdrant/qdrant:v1.12.4

# 3. Configure
cp .env.example .env
# Set OPENAI_API_KEY in .env

# 4. Run
uvicorn app.main:app --reload --port 8000

# 5. Interactive API docs
open http://localhost:8000/docs
```

### Example Workflow

```bash
# Upload a dataset
FILE_ID=$(curl -s -X POST http://localhost:8000/data/upload \
  -F "file=@data/samples/sales.csv" | jq -r '.file_id')

echo "Uploaded: $FILE_ID"

# Run analysis
curl -X POST http://localhost:8000/analysis/query \
  -H "Content-Type: application/json" \
  -d "{
    \"query\": \"Summarize this dataset and identify any anomalies\",
    \"file_id\": \"$FILE_ID\",
    \"use_vector_search\": true
  }" | jq '.answer'
```

---

## Configuration

All settings are in `app/config/settings.py` and can be overridden via environment variables or `.env` file.

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | _(required)_ | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o` | Primary LLM model |
| `FALLBACK_MODEL` | `gpt-4o-mini` | Fallback LLM model |
| `QDRANT_HOST` | `localhost` | Qdrant server host |
| `QDRANT_PORT` | `6333` | Qdrant REST port |
| `QDRANT_COLLECTION_NAME` | `data_analysis_docs` | Vector store collection |
| `AGENT_MAX_ITERATIONS` | `10` | Max ReAct loop iterations |
| `MAX_RETRIES` | `3` | Retry attempts before fallback |
| `RETRY_DELAY` | `1.0` | Base retry delay (seconds) |
| `MAX_FILE_SIZE_MB` | `50` | Max upload size |
| `DEBUG` | `false` | Enable debug mode |
| `LOG_LEVEL` | `INFO` | Logging level |

---

## Testing

```bash
# Run all tests
pytest

# With coverage
pytest --cov=app --cov-report=html

# Individual test files
pytest tests/test_tools.py -v       # Tool unit tests
pytest tests/test_api.py -v         # API integration tests
pytest tests/test_fallback.py -v    # Fallback mechanism tests

# Run specific test
pytest tests/test_tools.py::test_compute_correlation -v
```

### Test Coverage

| Test File | Tests | Coverage |
|---|---|---|
| `test_tools.py` | Tool functions (describe, stats, filter, correlation, groupby, anomaly) | Data tools layer |
| `test_api.py` | Upload, dataset info, health, metrics, OpenAPI schema | FastAPI routes |
| `test_fallback.py` | FallbackChain levels, CircuitBreaker state transitions | Fallback system |

---

## Monitoring

### Prometheus Metrics (`:8000/metrics`)

| Metric | Type | Labels |
|---|---|---|
| `http_requests_total` | Counter | method, endpoint, status_code |
| `http_request_duration_seconds` | Histogram | method, endpoint |
| `analysis_requests_total` | Counter | model, fallback |

### Prometheus + Grafana Setup

```bash
cd docker && docker compose up prometheus -d
# Prometheus: http://localhost:9090
```

Import the included `prometheus.yml` configuration. Suggested Grafana dashboards:
- Request rate by endpoint
- P50/P95/P99 latency
- Fallback rate (ratio of `fallback=true` to total analysis requests)
- Tool call success/error rate

---

## Project Structure

```
data_analysis_agent/
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI app, middleware, lifecycle
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py            # Pydantic Settings (env-driven)
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── data_agent.py          # LangGraph ReAct agent + state graph
│   │   ├── llm_factory.py         # LLM creation with fallback chain
│   │   └── fallback.py            # FallbackChain, CircuitBreaker, decorators
│   ├── tools/
│   │   ├── __init__.py
│   │   └── data_tools.py          # 8 analysis tools with Pydantic schemas
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── qdrant_store.py        # Qdrant client wrapper + in-memory fallback
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py              # FastAPI routers (data, analysis, vector, health)
│   └── models/
│       ├── __init__.py
│       └── schemas.py             # Pydantic request/response schemas
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_tools.py
│   ├── test_api.py
│   └── test_fallback.py
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── prometheus.yml
├── data/
│   └── samples/                   # Sample datasets for testing
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Design Patterns

### Singleton Pattern
Agent, Qdrant store, LLM factory, and settings are all singletons via module-level `_instance` variables + getter functions. This avoids redundant connection setups across requests.

### Dependency Injection
FastAPI routes use `Depends(get_settings)` for settings injection, making routes testable with custom settings.

### Strategy Pattern (Fallback)
`FallbackChain.execute_with_fallback()` accepts primary/fallback callables as arguments, enabling clean separation of the retry/fallback strategy from business logic.

### Observer Pattern (Metrics)
Prometheus counters/histograms are updated in the HTTP middleware, decoupled from route logic.
