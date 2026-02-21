"""Data analysis tools for the LangChain agent."""

from __future__ import annotations

import base64
import io
import json
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Global in-memory dataframe registry (production: use Redis or DB)
_dataframe_registry: dict[str, pd.DataFrame] = {}


def register_dataframe(file_id: str, df: pd.DataFrame) -> None:
    _dataframe_registry[file_id] = df


def get_dataframe(file_id: str) -> pd.DataFrame | None:
    return _dataframe_registry.get(file_id)


# ──────────────────────────────────────────────
#  Tool Input Schemas
# ──────────────────────────────────────────────

class DescribeDataInput(BaseModel):
    file_id: str = Field(description="ID of the uploaded dataset")
    columns: list[str] | None = Field(None, description="Specific columns to describe (optional)")


class StatisticsInput(BaseModel):
    file_id: str = Field(description="ID of the uploaded dataset")
    columns: list[str] | None = Field(None, description="Columns for statistics")
    include_percentiles: bool = Field(True, description="Include percentile statistics")


class FilterDataInput(BaseModel):
    file_id: str = Field(description="ID of the uploaded dataset")
    condition: str = Field(description="Pandas query string, e.g. 'age > 30 and salary < 50000'")
    output_columns: list[str] | None = Field(None, description="Columns to return")


class CorrelationInput(BaseModel):
    file_id: str = Field(description="ID of the uploaded dataset")
    columns: list[str] | None = Field(None, description="Numeric columns to correlate")
    method: str = Field("pearson", description="Correlation method: pearson, spearman, kendall")


class GroupByInput(BaseModel):
    file_id: str = Field(description="ID of the uploaded dataset")
    group_columns: list[str] = Field(description="Columns to group by")
    agg_columns: list[str] = Field(description="Columns to aggregate")
    agg_functions: list[str] = Field(description="Aggregation functions: mean, sum, count, min, max, std")


class PlotInput(BaseModel):
    file_id: str = Field(description="ID of the uploaded dataset")
    chart_type: str = Field(description="Chart type: histogram, scatter, bar, box, line, heatmap")
    x_column: str | None = Field(None, description="X-axis column")
    y_column: str | None = Field(None, description="Y-axis column")
    title: str = Field("", description="Chart title")
    color_column: str | None = Field(None, description="Column for color grouping")


class AnomalyInput(BaseModel):
    file_id: str = Field(description="ID of the uploaded dataset")
    columns: list[str] = Field(description="Numeric columns to check for anomalies")
    method: str = Field("iqr", description="Method: iqr (IQR) or zscore (Z-score)")
    threshold: float = Field(3.0, description="Z-score threshold or IQR multiplier")


class ExecuteCodeInput(BaseModel):
    file_id: str = Field(description="ID of the uploaded dataset")
    code: str = Field(description="Python code to execute with 'df' as the dataframe variable")


# ──────────────────────────────────────────────
#  Tool Implementations
# ──────────────────────────────────────────────

@tool("describe_dataset", args_schema=DescribeDataInput)
def describe_dataset(file_id: str, columns: list[str] | None = None) -> str:
    """Get a comprehensive overview of the dataset: shape, columns, dtypes, sample rows,
    missing values, and basic statistics. Use this as the first step in any analysis."""
    df = get_dataframe(file_id)
    if df is None:
        return f"Error: Dataset '{file_id}' not found. Please upload the file first."

    target = df[columns] if columns else df
    result = {
        "shape": {"rows": int(target.shape[0]), "columns": int(target.shape[1])},
        "columns": list(target.columns),
        "dtypes": {col: str(dtype) for col, dtype in target.dtypes.items()},
        "missing_values": {col: int(v) for col, v in target.isnull().sum().items() if v > 0},
        "missing_pct": {
            col: round(float(v / len(target) * 100), 2)
            for col, v in target.isnull().sum().items()
            if v > 0
        },
        "sample_rows": target.head(3).to_dict(orient="records"),
        "numeric_columns": list(target.select_dtypes(include="number").columns),
        "categorical_columns": list(target.select_dtypes(include=["object", "category"]).columns),
        "datetime_columns": list(target.select_dtypes(include="datetime").columns),
        "duplicate_rows": int(target.duplicated().sum()),
        "memory_mb": round(float(target.memory_usage(deep=True).sum() / 1024**2), 4),
    }
    return json.dumps(result, default=str)


@tool("compute_statistics", args_schema=StatisticsInput)
def compute_statistics(
    file_id: str,
    columns: list[str] | None = None,
    include_percentiles: bool = True,
) -> str:
    """Compute descriptive statistics for numeric columns: mean, median, std, min, max,
    quartiles. Also computes value counts for categorical columns."""
    df = get_dataframe(file_id)
    if df is None:
        return f"Error: Dataset '{file_id}' not found."

    target = df[columns] if columns else df
    result: dict[str, Any] = {}

    numeric = target.select_dtypes(include="number")
    if not numeric.empty:
        percentiles = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99] if include_percentiles else [0.25, 0.5, 0.75]
        desc = numeric.describe(percentiles=percentiles)
        result["numeric"] = {
            col: {k: round(float(v), 6) if not np.isnan(v) else None for k, v in desc[col].items()}
            for col in desc.columns
        }
        # Skewness and kurtosis
        result["skewness"] = {col: round(float(numeric[col].skew()), 4) for col in numeric.columns}
        result["kurtosis"] = {col: round(float(numeric[col].kurtosis()), 4) for col in numeric.columns}

    categorical = target.select_dtypes(include=["object", "category"])
    if not categorical.empty:
        result["categorical"] = {}
        for col in categorical.columns:
            vc = target[col].value_counts().head(10)
            result["categorical"][col] = {
                "unique_values": int(target[col].nunique()),
                "top_10": {str(k): int(v) for k, v in vc.items()},
            }

    return json.dumps(result, default=str)


@tool("filter_data", args_schema=FilterDataInput)
def filter_data(
    file_id: str,
    condition: str,
    output_columns: list[str] | None = None,
) -> str:
    """Filter dataset rows using a pandas query expression and return summary.
    Example conditions: 'age > 30', 'city == \"Moscow\" and salary > 50000'"""
    df = get_dataframe(file_id)
    if df is None:
        return f"Error: Dataset '{file_id}' not found."

    try:
        filtered = df.query(condition)
        if output_columns:
            filtered = filtered[output_columns]
        result = {
            "original_rows": len(df),
            "filtered_rows": len(filtered),
            "filter_ratio_pct": round(len(filtered) / len(df) * 100, 2),
            "condition": condition,
            "sample": filtered.head(5).to_dict(orient="records"),
            "columns": list(filtered.columns),
        }
        return json.dumps(result, default=str)
    except Exception as e:
        return f"Error applying filter '{condition}': {e}"


@tool("compute_correlation", args_schema=CorrelationInput)
def compute_correlation(
    file_id: str,
    columns: list[str] | None = None,
    method: str = "pearson",
) -> str:
    """Compute pairwise correlation matrix for numeric columns.
    Methods: pearson (linear), spearman (rank-based), kendall (concordance)."""
    df = get_dataframe(file_id)
    if df is None:
        return f"Error: Dataset '{file_id}' not found."

    target = df[columns] if columns else df
    numeric = target.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return "Error: Need at least 2 numeric columns for correlation analysis."

    try:
        corr = numeric.corr(method=method)  # type: ignore[arg-type]
        # Find top correlations
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        top_corr = (
            upper.stack()
            .reset_index()
            .rename(columns={"level_0": "col1", "level_1": "col2", 0: "correlation"})
            .sort_values("correlation", key=abs, ascending=False)
            .head(10)
        )
        result = {
            "method": method,
            "matrix": {
                col: {c: round(float(v), 4) for c, v in corr[col].items()}
                for col in corr.columns
            },
            "top_correlations": top_corr.to_dict(orient="records"),
            "highly_correlated_pairs": top_corr[top_corr["correlation"].abs() > 0.7].to_dict(
                orient="records"
            ),
        }
        return json.dumps(result, default=str)
    except Exception as e:
        return f"Error computing correlation: {e}"


@tool("group_and_aggregate", args_schema=GroupByInput)
def group_and_aggregate(
    file_id: str,
    group_columns: list[str],
    agg_columns: list[str],
    agg_functions: list[str],
) -> str:
    """Group dataset by columns and compute aggregations.
    Useful for segment analysis, pivot tables, and summarization."""
    df = get_dataframe(file_id)
    if df is None:
        return f"Error: Dataset '{file_id}' not found."

    try:
        agg_dict = {col: agg_functions for col in agg_columns}
        grouped = df.groupby(group_columns).agg(agg_dict)
        grouped.columns = ["_".join(col).strip() for col in grouped.columns]
        grouped = grouped.reset_index()

        result = {
            "group_columns": group_columns,
            "aggregations": {col: agg_functions for col in agg_columns},
            "total_groups": len(grouped),
            "result_columns": list(grouped.columns),
            "data": grouped.head(20).to_dict(orient="records"),
        }
        return json.dumps(result, default=str)
    except Exception as e:
        return f"Error during group aggregation: {e}"


@tool("create_visualization", args_schema=PlotInput)
def create_visualization(
    file_id: str,
    chart_type: str,
    x_column: str | None = None,
    y_column: str | None = None,
    title: str = "",
    color_column: str | None = None,
) -> str:
    """Create data visualizations and return them as base64-encoded PNG images.
    Supported types: histogram, scatter, bar, box, line, heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = get_dataframe(file_id)
    if df is None:
        return f"Error: Dataset '{file_id}' not found."

    try:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.set_theme(style="whitegrid")

        chart_type = chart_type.lower()

        if chart_type == "histogram":
            col = x_column or df.select_dtypes(include="number").columns[0]
            sns.histplot(data=df, x=col, hue=color_column, ax=ax, kde=True)
            ax.set_xlabel(col)

        elif chart_type == "scatter":
            if not x_column or not y_column:
                num_cols = df.select_dtypes(include="number").columns
                x_column = x_column or num_cols[0]
                y_column = y_column or (num_cols[1] if len(num_cols) > 1 else num_cols[0])
            sns.scatterplot(data=df, x=x_column, y=y_column, hue=color_column, ax=ax, alpha=0.7)

        elif chart_type == "bar":
            if x_column and y_column:
                agg_data = df.groupby(x_column)[y_column].mean().reset_index()
                sns.barplot(data=agg_data, x=x_column, y=y_column, ax=ax)
            else:
                col = x_column or df.select_dtypes(include=["object", "category"]).columns[0]
                df[col].value_counts().head(15).plot(kind="bar", ax=ax)
                ax.set_xlabel(col)
            plt.xticks(rotation=45, ha="right")

        elif chart_type == "box":
            col = y_column or df.select_dtypes(include="number").columns[0]
            sns.boxplot(data=df, x=color_column, y=col, ax=ax)

        elif chart_type == "line":
            if x_column and y_column:
                plot_data = df[[x_column, y_column]].dropna().sort_values(x_column)
                ax.plot(plot_data[x_column], plot_data[y_column])
                ax.set_xlabel(x_column)
                ax.set_ylabel(y_column)
            else:
                num_cols = df.select_dtypes(include="number").columns[:3]
                df[num_cols].plot(ax=ax)

        elif chart_type == "heatmap":
            numeric = df.select_dtypes(include="number")
            corr = numeric.corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, linewidths=0.5)

        else:
            return f"Error: Unknown chart type '{chart_type}'. Use: histogram, scatter, bar, box, line, heatmap"

        ax.set_title(title or f"{chart_type.capitalize()} Chart", fontsize=14, fontweight="bold")
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode("utf-8")

        return json.dumps({
            "chart_type": chart_type,
            "image_base64": encoded,
            "title": title,
            "description": f"Generated {chart_type} chart successfully",
        })
    except Exception as e:
        plt.close("all")
        return f"Error creating visualization: {e}"


@tool("detect_anomalies", args_schema=AnomalyInput)
def detect_anomalies(
    file_id: str,
    columns: list[str],
    method: str = "iqr",
    threshold: float = 3.0,
) -> str:
    """Detect outliers and anomalies in numeric columns using IQR or Z-score methods.
    Returns flagged rows with anomaly scores."""
    df = get_dataframe(file_id)
    if df is None:
        return f"Error: Dataset '{file_id}' not found."

    try:
        anomalies: dict[str, Any] = {"method": method, "threshold": threshold, "columns": {}}
        anomaly_mask = pd.Series([False] * len(df), index=df.index)

        for col in columns:
            if col not in df.columns:
                continue
            series = df[col].dropna()

            if method == "iqr":
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                lower, upper = q1 - threshold * iqr, q3 + threshold * iqr
                mask = (df[col] < lower) | (df[col] > upper)
                anomalies["columns"][col] = {
                    "method": "IQR",
                    "lower_bound": round(float(lower), 4),
                    "upper_bound": round(float(upper), 4),
                    "anomaly_count": int(mask.sum()),
                    "anomaly_pct": round(float(mask.sum() / len(df) * 100), 2),
                }
            elif method == "zscore":
                mean, std = float(series.mean()), float(series.std())
                if std == 0:
                    continue
                z_scores = ((df[col] - mean) / std).abs()
                mask = z_scores > threshold
                anomalies["columns"][col] = {
                    "method": "Z-Score",
                    "mean": round(mean, 4),
                    "std": round(std, 4),
                    "threshold": threshold,
                    "anomaly_count": int(mask.sum()),
                    "anomaly_pct": round(float(mask.sum() / len(df) * 100), 2),
                }
            else:
                return f"Error: Unknown method '{method}'. Use 'iqr' or 'zscore'."

            anomaly_mask = anomaly_mask | mask

        anomalies["total_anomalous_rows"] = int(anomaly_mask.sum())
        anomalies["anomalous_row_indices"] = anomaly_mask[anomaly_mask].index.tolist()[:20]
        anomalies["sample_anomalies"] = df[anomaly_mask].head(5).to_dict(orient="records")

        return json.dumps(anomalies, default=str)
    except Exception as e:
        return f"Error detecting anomalies: {e}"


@tool("execute_pandas_code", args_schema=ExecuteCodeInput)
def execute_pandas_code(file_id: str, code: str) -> str:
    """Execute custom Python/pandas code on the dataset. The dataframe is available as 'df'.
    Returns the result. Use for complex transformations not covered by other tools.
    SECURITY: Only safe operations are permitted."""
    df = get_dataframe(file_id)
    if df is None:
        return f"Error: Dataset '{file_id}' not found."

    # Basic security: block dangerous operations
    forbidden = ["import os", "import sys", "exec(", "eval(", "__import__", "open(", "subprocess"]
    for pattern in forbidden:
        if pattern in code:
            return f"Error: Forbidden operation detected: '{pattern}'"

    try:
        local_vars: dict[str, Any] = {"df": df.copy(), "pd": pd, "np": np}
        exec(code, {"__builtins__": {}}, local_vars)  # noqa: S102

        result_df = local_vars.get("result", local_vars.get("df"))
        if isinstance(result_df, pd.DataFrame):
            return json.dumps({
                "shape": list(result_df.shape),
                "columns": list(result_df.columns),
                "data": result_df.head(10).to_dict(orient="records"),
            }, default=str)
        elif result_df is not None:
            return str(result_df)
        return "Code executed successfully. No output variable found. Use 'result = ...' to return data."
    except Exception as e:
        return f"Error executing code: {e}"


# Tool registry
ALL_TOOLS: list[BaseTool] = [
    describe_dataset,
    compute_statistics,
    filter_data,
    compute_correlation,
    group_and_aggregate,
    create_visualization,
    detect_anomalies,
    execute_pandas_code,
]

TOOL_DESCRIPTIONS = {t.name: t.description for t in ALL_TOOLS}
