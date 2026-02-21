"""Tests for data analysis tools."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app.tools.data_tools import (
    compute_correlation,
    compute_statistics,
    describe_dataset,
    detect_anomalies,
    filter_data,
    group_and_aggregate,
    register_dataframe,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a sample DataFrame for testing."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "age": rng.integers(20, 65, size=100).tolist(),
        "salary": (rng.normal(50000, 15000, 100)).tolist(),
        "department": rng.choice(["Engineering", "Marketing", "Sales", "HR"], size=100).tolist(),
        "score": rng.uniform(0, 100, 100).tolist(),
        "city": rng.choice(["Moscow", "SPb", "Kazan"], size=100).tolist(),
    })


@pytest.fixture
def file_id(sample_df: pd.DataFrame) -> str:
    fid = "test-file-001"
    register_dataframe(fid, sample_df)
    return fid


def test_describe_dataset_basic(file_id: str) -> None:
    result = describe_dataset.invoke({"file_id": file_id})
    data = json.loads(result)

    assert data["shape"]["rows"] == 100
    assert data["shape"]["columns"] == 5
    assert "age" in data["columns"]
    assert "salary" in data["columns"]
    assert len(data["sample_rows"]) == 3
    assert "numeric_columns" in data
    assert "categorical_columns" in data


def test_describe_dataset_not_found() -> None:
    result = describe_dataset.invoke({"file_id": "nonexistent-id"})
    assert "Error" in result


def test_describe_dataset_specific_columns(file_id: str) -> None:
    result = describe_dataset.invoke({"file_id": file_id, "columns": ["age", "salary"]})
    data = json.loads(result)
    assert data["shape"]["columns"] == 2
    assert set(data["columns"]) == {"age", "salary"}


def test_compute_statistics_numeric(file_id: str) -> None:
    result = compute_statistics.invoke({"file_id": file_id})
    data = json.loads(result)

    assert "numeric" in data
    assert "age" in data["numeric"]
    assert "mean" in data["numeric"]["age"]
    assert "std" in data["numeric"]["age"]
    assert "skewness" in data
    assert "kurtosis" in data


def test_compute_statistics_categorical(file_id: str) -> None:
    result = compute_statistics.invoke({"file_id": file_id})
    data = json.loads(result)
    assert "categorical" in data
    assert "department" in data["categorical"]
    assert "unique_values" in data["categorical"]["department"]


def test_filter_data_valid_condition(file_id: str) -> None:
    result = filter_data.invoke({"file_id": file_id, "condition": "age > 40"})
    data = json.loads(result)

    assert data["filtered_rows"] < data["original_rows"]
    assert data["condition"] == "age > 40"
    assert data["original_rows"] == 100


def test_filter_data_invalid_condition(file_id: str) -> None:
    result = filter_data.invoke({"file_id": file_id, "condition": "invalid >>> column"})
    assert "Error" in result


def test_compute_correlation(file_id: str) -> None:
    result = compute_correlation.invoke({"file_id": file_id, "method": "pearson"})
    data = json.loads(result)

    assert "matrix" in data
    assert "method" in data
    assert data["method"] == "pearson"
    # Diagonal should be 1.0
    assert data["matrix"]["age"]["age"] == pytest.approx(1.0, abs=0.01)


def test_compute_correlation_spearman(file_id: str) -> None:
    result = compute_correlation.invoke({"file_id": file_id, "method": "spearman"})
    data = json.loads(result)
    assert data["method"] == "spearman"


def test_group_and_aggregate(file_id: str) -> None:
    result = group_and_aggregate.invoke({
        "file_id": file_id,
        "group_columns": ["department"],
        "agg_columns": ["salary", "score"],
        "agg_functions": ["mean", "count"],
    })
    data = json.loads(result)

    assert "total_groups" in data
    assert data["total_groups"] <= 4  # 4 departments max
    assert "data" in data


def test_detect_anomalies_iqr(file_id: str) -> None:
    result = detect_anomalies.invoke({
        "file_id": file_id,
        "columns": ["salary", "score"],
        "method": "iqr",
        "threshold": 1.5,
    })
    data = json.loads(result)

    assert "columns" in data
    assert "salary" in data["columns"]
    assert "total_anomalous_rows" in data
    assert data["columns"]["salary"]["method"] == "IQR"


def test_detect_anomalies_zscore(file_id: str) -> None:
    result = detect_anomalies.invoke({
        "file_id": file_id,
        "columns": ["age"],
        "method": "zscore",
        "threshold": 2.0,
    })
    data = json.loads(result)
    assert data["columns"]["age"]["method"] == "Z-Score"


def test_detect_anomalies_unknown_method(file_id: str) -> None:
    result = detect_anomalies.invoke({
        "file_id": file_id,
        "columns": ["age"],
        "method": "unknown_method",
        "threshold": 3.0,
    })
    assert "Error" in result


def test_register_and_retrieve_dataframe() -> None:
    from app.tools.data_tools import get_dataframe
    df = pd.DataFrame({"x": [1, 2, 3]})
    register_dataframe("my-test-id", df)
    retrieved = get_dataframe("my-test-id")
    assert retrieved is not None
    assert len(retrieved) == 3


def test_get_nonexistent_dataframe() -> None:
    from app.tools.data_tools import get_dataframe
    assert get_dataframe("definitely-not-here") is None
