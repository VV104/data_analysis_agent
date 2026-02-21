"""
Data Analysis Agent — FastAPI Application Entry Point.

Initializes the FastAPI app with all routers, middleware,
exception handlers, and startup/shutdown lifecycle events.
"""

from __future__ import annotations

import logging
import time
import uuid

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest

from app.api.routes import analysis_router, data_router, health_router, vector_router
from app.config import get_settings

settings = get_settings()

# ──────────────────────────────────────────────
#  Logging Setup
# ──────────────────────────────────────────────

structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer() if not settings.debug else structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = structlog.get_logger(__name__)

# ──────────────────────────────────────────────
#  Prometheus Metrics
# ──────────────────────────────────────────────

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status_code"],
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency",
    ["method", "endpoint"],
)
ANALYSIS_COUNT = Counter(
    "analysis_requests_total",
    "Total analysis requests",
    ["model", "fallback"],
)

# ──────────────────────────────────────────────
#  FastAPI App
# ──────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="""
## Data Analysis Agent API

An intelligent data analysis system powered by LangChain ReAct agents,
Qdrant vector store, and FastAPI.

### Features
- **Upload datasets** (CSV, Excel, JSON, Parquet)
- **Natural language queries** — ask questions about your data in plain English
- **Automated analysis** — descriptive stats, correlations, anomaly detection
- **Visualizations** — auto-generated charts returned as base64 images
- **Vector context** — past analyses inform future queries via Qdrant
- **Streaming** — SSE endpoint for real-time reasoning updates
- **Fallback mechanisms** — automatic degradation on LLM failures

### Architecture
- LangChain + LangGraph ReAct agent
- Qdrant vector store for contextual retrieval
- OpenAI GPT-4o (primary) + GPT-4o-mini (fallback)
- Multi-level fallback: retry → model downgrade → cache → degraded response
    """,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# ──────────────────────────────────────────────
#  Middleware
# ──────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def request_middleware(request: Request, call_next) -> Response:
    """Add request ID, timing, and metrics to every request."""
    request_id = str(uuid.uuid4())
    start_time = time.monotonic()

    request.state.request_id = request_id

    response = await call_next(request)

    elapsed = time.monotonic() - start_time
    endpoint = request.url.path
    method = request.method

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time"] = f"{elapsed:.4f}"

    REQUEST_COUNT.labels(
        method=method,
        endpoint=endpoint,
        status_code=response.status_code,
    ).inc()
    REQUEST_LATENCY.labels(method=method, endpoint=endpoint).observe(elapsed)

    logger.info(
        "request",
        method=method,
        path=endpoint,
        status=response.status_code,
        duration_ms=round(elapsed * 1000, 2),
        request_id=request_id,
    )

    return response


# ──────────────────────────────────────────────
#  Exception Handlers
# ──────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception", error=str(exc), path=request.url.path, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.debug else "An unexpected error occurred",
            "request_id": getattr(request.state, "request_id", None),
        },
    )


# ──────────────────────────────────────────────
#  Routers
# ──────────────────────────────────────────────

app.include_router(health_router)
app.include_router(data_router)
app.include_router(analysis_router)
app.include_router(vector_router)


@app.get("/metrics", include_in_schema=False)
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type="text/plain")


# ──────────────────────────────────────────────
#  Lifecycle
# ──────────────────────────────────────────────

@app.on_event("startup")
async def startup_event() -> None:
    logger.info(
        "Starting Data Analysis Agent",
        version=settings.app_version,
        model=settings.openai_model,
        qdrant_host=settings.qdrant_host,
    )
    # Pre-initialize Qdrant collection
    from app.vectorstore.qdrant_store import get_qdrant_store
    store = get_qdrant_store()
    store.ensure_collection()
    logger.info("Qdrant collection initialized: %s", settings.qdrant_collection_name)


@app.on_event("shutdown")
async def shutdown_event() -> None:
    logger.info("Shutting down Data Analysis Agent")
