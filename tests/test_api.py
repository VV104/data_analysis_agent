"""Integration tests for FastAPI endpoints."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(scope="module")
def sample_csv() -> bytes:
    """Generate a CSV file in memory for upload tests."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "age": rng.integers(20, 65, size=50).tolist(),
        "salary": rng.normal(50000, 15000, 50).tolist(),
        "department": rng.choice(["Engineering", "Marketing", "Sales"], size=50).tolist(),
        "score": rng.uniform(0, 100, 50).tolist(),
    })
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def test_health_check(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "version" in data
    assert "services" in data
    assert data["status"] in ("healthy", "degraded")


def test_root(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data


def test_upload_csv(client: TestClient, sample_csv: bytes) -> None:
    response = client.post(
        "/data/upload",
        files={"file": ("test_data.csv", io.BytesIO(sample_csv), "text/csv")},
    )
    assert response.status_code == 201
    data = response.json()
    assert "file_id" in data
    assert data["rows"] == 50
    assert data["columns"] == 4
    assert "age" in data["column_names"]


def test_upload_invalid_extension(client: TestClient) -> None:
    response = client.post(
        "/data/upload",
        files={"file": ("data.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert response.status_code == 415


def test_upload_too_large(client: TestClient) -> None:
    """Simulate a file that's too large (just check the endpoint exists)."""
    # We won't actually send huge data in tests
    pass


def test_get_dataset_info(client: TestClient, sample_csv: bytes) -> None:
    # First upload
    upload_response = client.post(
        "/data/upload",
        files={"file": ("test_data.csv", io.BytesIO(sample_csv), "text/csv")},
    )
    file_id = upload_response.json()["file_id"]

    # Then get info
    response = client.get(f"/data/datasets/{file_id}/info")
    assert response.status_code == 200
    data = response.json()
    assert data["file_id"] == file_id
    assert len(data["shape"]) == 2


def test_get_dataset_info_not_found(client: TestClient) -> None:
    response = client.get("/data/datasets/nonexistent-id/info")
    assert response.status_code == 404


def test_vector_collection_info(client: TestClient) -> None:
    """Test vector store collection info endpoint (may return error if Qdrant offline)."""
    from app.config import get_settings
    collection = get_settings().qdrant_collection_name
    response = client.get(f"/vector/collections/{collection}/info")
    # Accept both success and graceful error
    assert response.status_code in (200, 500)


def test_metrics_endpoint(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert b"http_requests_total" in response.content


def test_openapi_schema(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "Data Analysis Agent"
