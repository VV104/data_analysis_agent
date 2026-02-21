"""FastAPI route handlers for the Data Analysis Agent."""

from __future__ import annotations

import io
import logging
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse

from app.agent.data_agent import get_agent
from app.config import Settings, get_settings
from app.models.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    FileUploadResponse,
    HealthResponse,
    VectorSearchRequest,
    VectorSearchResponse,
    VectorSearchResult,
)
from app.tools.data_tools import register_dataframe
from app.vectorstore.qdrant_store import get_qdrant_store

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
#  Routers
# ──────────────────────────────────────────────

router = APIRouter()
health_router = APIRouter(tags=["Health"])
data_router = APIRouter(prefix="/data", tags=["Data Management"])
analysis_router = APIRouter(prefix="/analysis", tags=["Analysis"])
vector_router = APIRouter(prefix="/vector", tags=["Vector Store"])


# ──────────────────────────────────────────────
#  Health
# ──────────────────────────────────────────────

@health_router.get("/health", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Application health check with service status."""
    qdrant_store = get_qdrant_store()
    services = {
        "agent": True,
        "qdrant": qdrant_store.health_check(),
    }
    overall = "healthy" if all(services.values()) else "degraded"
    return HealthResponse(
        status=overall,
        version=settings.app_version,
        services=services,
    )


@health_router.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    return {"message": "Data Analysis Agent API", "docs": "/docs"}


# ──────────────────────────────────────────────
#  Data Management
# ──────────────────────────────────────────────

@data_router.post("/upload", response_model=FileUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> FileUploadResponse:
    """
    Upload a dataset file (CSV, Excel, JSON, Parquet) for analysis.

    The file is stored in memory and assigned a unique file_id.
    Use this file_id in subsequent analysis requests.
    """
    if file.filename is None:
        raise HTTPException(status_code=400, detail="No filename provided")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in settings.allowed_extensions:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Allowed: {settings.allowed_extensions}",
        )

    content = await file.read()
    size_mb = len(content) / 1024**2
    if size_mb > settings.max_file_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {size_mb:.1f}MB. Max: {settings.max_file_size_mb}MB",
        )

    try:
        buf = io.BytesIO(content)
        if suffix == ".csv":
            df = pd.read_csv(buf)
        elif suffix in (".xlsx", ".xls"):
            df = pd.read_excel(buf)
        elif suffix == ".json":
            df = pd.read_json(buf)
        elif suffix == ".parquet":
            df = pd.read_parquet(buf)
        else:
            raise ValueError(f"Unhandled extension: {suffix}")
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to parse file: {e}") from e

    file_id = str(uuid.uuid4())
    register_dataframe(file_id, df)

    logger.info("Uploaded dataset '%s' -> file_id=%s (%dx%d)", file.filename, file_id, *df.shape)

    return FileUploadResponse(
        file_id=file_id,
        filename=file.filename,
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        column_names=list(df.columns),
        dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
        memory_usage_mb=round(float(df.memory_usage(deep=True).sum() / 1024**2), 4),
    )


@data_router.get("/datasets/{file_id}/info")
async def get_dataset_info(file_id: str) -> dict[str, Any]:
    """Get basic info about an uploaded dataset."""
    from app.tools.data_tools import get_dataframe
    df = get_dataframe(file_id)
    if df is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{file_id}' not found")
    return {
        "file_id": file_id,
        "shape": list(df.shape),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(v) for col, v in df.isnull().sum().items() if v > 0},
    }


# ──────────────────────────────────────────────
#  Analysis
# ──────────────────────────────────────────────

@analysis_router.post("/query", response_model=AnalysisResponse)
async def analyze_data(request: AnalysisRequest) -> AnalysisResponse:
    """
    Run data analysis using the LangChain ReAct agent.

    The agent will:
    1. Retrieve relevant context from Qdrant vector store
    2. Plan analysis steps using ReAct reasoning
    3. Execute data analysis tools
    4. Synthesize findings into a comprehensive answer

    Fallback mechanisms activate automatically on LLM failures.
    """
    agent = get_agent()

    try:
        response = await agent.run(
            query=request.query,
            file_id=request.file_id,
            use_vector_search=request.use_vector_search,
            max_iterations=request.max_iterations,
        )

        # Store successful analysis in Qdrant for future retrieval
        if response.answer and request.file_id and not response.fallback_triggered:
            await agent.store_analysis_in_qdrant(
                query=request.query,
                answer=response.answer,
                file_id=request.file_id,
                metadata={"analysis_type": request.analysis_type.value},
            )

        return response

    except Exception as e:
        logger.error("Analysis request failed: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {e}",
        ) from e


@analysis_router.post("/query/stream")
async def analyze_data_stream(request: AnalysisRequest):
    """
    Stream analysis results using Server-Sent Events (SSE).

    Returns progressive updates as the agent reasons through the problem.
    """
    from fastapi.responses import StreamingResponse

    agent = get_agent()

    async def event_generator():
        try:
            import json as _json
            yield f"data: {_json.dumps({'type': 'start', 'query': request.query})}\n\n"

            response = await agent.run(
                query=request.query,
                file_id=request.file_id,
                use_vector_search=request.use_vector_search,
                max_iterations=request.max_iterations,
            )

            # Stream reasoning steps
            for step in response.reasoning_steps:
                yield f"data: {_json.dumps({'type': 'reasoning', 'step': step.model_dump()})}\n\n"

            # Stream tool calls
            for tc in response.tool_calls:
                yield f"data: {_json.dumps({'type': 'tool_call', 'tool': tc.model_dump()})}\n\n"

            # Final answer
            yield f"data: {_json.dumps({'type': 'answer', 'content': response.answer})}\n\n"
            yield f"data: {_json.dumps({'type': 'done', 'metadata': {'model': response.model_used, 'time_ms': response.execution_time_ms}})}\n\n"

        except Exception as e:
            import json as _json
            yield f"data: {_json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ──────────────────────────────────────────────
#  Vector Store
# ──────────────────────────────────────────────

@vector_router.post("/search", response_model=VectorSearchResponse)
async def vector_search(request: VectorSearchRequest) -> VectorSearchResponse:
    """Search the Qdrant vector store for relevant analysis context."""
    from app.agent.llm_factory import get_llm_factory

    qdrant_store = get_qdrant_store()
    embeddings = get_llm_factory().get_embeddings()

    try:
        results = qdrant_store.similarity_search(
            query=request.query,
            embeddings=embeddings,
            collection_name=request.collection,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
        )
        return VectorSearchResponse(
            query=request.query,
            results=[
                VectorSearchResult(
                    id=r.get("id", ""),
                    score=r["score"],
                    payload=r.get("metadata", {}),
                    content=r["content"],
                )
                for r in results
            ],
            total_found=len(results),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vector search failed: {e}") from e


@vector_router.get("/collections/{collection_name}/info")
async def get_collection_info(collection_name: str) -> dict[str, Any]:
    """Get Qdrant collection statistics."""
    qdrant_store = get_qdrant_store()
    info = qdrant_store.get_collection_info(collection_name)
    return info


@vector_router.delete("/collections/{collection_name}")
async def delete_collection(collection_name: str) -> dict[str, str]:
    """Delete a Qdrant collection."""
    qdrant_store = get_qdrant_store()
    success = qdrant_store.delete_collection(collection_name)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to delete collection")
    return {"message": f"Collection '{collection_name}' deleted successfully"}
