"""Pydantic schemas for API request/response models."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AnalysisType(str, Enum):
    DESCRIPTIVE = "descriptive"
    STATISTICAL = "statistical"
    CORRELATION = "correlation"
    CLUSTERING = "clustering"
    ANOMALY = "anomaly"
    FORECAST = "forecast"
    CUSTOM = "custom"


class FileUploadResponse(BaseModel):
    file_id: str
    filename: str
    rows: int
    columns: int
    column_names: list[str]
    dtypes: dict[str, str]
    memory_usage_mb: float
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)


class AnalysisRequest(BaseModel):
    query: str = Field(..., description="Natural language query for data analysis")
    file_id: str | None = Field(None, description="Previously uploaded file ID")
    analysis_type: AnalysisType = AnalysisType.CUSTOM
    context: dict[str, Any] = Field(default_factory=dict, description="Additional context")
    use_vector_search: bool = Field(True, description="Use Qdrant for relevant context retrieval")
    max_iterations: int = Field(10, ge=1, le=20)


class ToolCall(BaseModel):
    tool_name: str
    tool_input: dict[str, Any]
    tool_output: str | None = None
    execution_time_ms: float | None = None
    error: str | None = None
    fallback_used: bool = False


class ReasoningStep(BaseModel):
    step: int
    thought: str
    action: str | None = None
    observation: str | None = None


class AnalysisResponse(BaseModel):
    query: str
    answer: str
    reasoning_steps: list[ReasoningStep] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    charts: list[str] = Field(default_factory=list, description="Base64 encoded chart images")
    data_summary: dict[str, Any] = Field(default_factory=dict)
    vector_context_used: bool = False
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    model_used: str = ""
    execution_time_ms: float = 0.0
    created_at: datetime = Field(default_factory=datetime.utcnow)


class VectorSearchRequest(BaseModel):
    query: str
    collection: str = "data_analysis_docs"
    top_k: int = Field(5, ge=1, le=20)
    score_threshold: float = Field(0.7, ge=0.0, le=1.0)


class VectorSearchResult(BaseModel):
    id: str
    score: float
    payload: dict[str, Any]
    content: str


class VectorSearchResponse(BaseModel):
    query: str
    results: list[VectorSearchResult]
    total_found: int


class HealthResponse(BaseModel):
    status: str
    version: str
    services: dict[str, bool]
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None
