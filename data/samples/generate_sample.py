"""Generate sample CSV datasets for testing."""

import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
n = 500

df = pd.DataFrame({
    "date": pd.date_range("2023-01-01", periods=n, freq="D"),
    "product": rng.choice(["Laptop", "Phone", "Tablet", "Monitor", "Keyboard"], size=n),
    "category": rng.choice(["Electronics", "Accessories"], size=n),
    "region": rng.choice(["North", "South", "East", "West"], size=n),
    "sales_units": rng.integers(1, 100, size=n),
    "unit_price": rng.uniform(10, 2000, size=n).round(2),
    "discount_pct": rng.uniform(0, 0.4, size=n).round(3),
    "customer_rating": rng.choice([1, 2, 3, 4, 5], size=n, p=[0.05, 0.1, 0.2, 0.35, 0.3]),
    "return_rate": rng.uniform(0, 0.15, size=n).round(4),
})

# Add some anomalies
df.loc[10, "unit_price"] = 99999
df.loc[50, "sales_units"] = 5000
df.loc[200, "discount_pct"] = -0.5

# Add some missing values
df.loc[rng.choice(n, 20, replace=False), "customer_rating"] = np.nan
df.loc[rng.choice(n, 10, replace=False), "discount_pct"] = np.nan

df["revenue"] = (df["sales_units"] * df["unit_price"] * (1 - df["discount_pct"].fillna(0))).round(2)

out = Path(__file__).parent / "sales_data.csv"
df.to_csv(out, index=False)
print(f"Generated {len(df)} rows → {out}")
