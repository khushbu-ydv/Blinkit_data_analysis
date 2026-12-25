from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)
source = DATA_DIR / "blinkit_raw_data.csv"
target = DATA_DIR / "blinkit_clean_data.csv"

if not source.exists():
    raise FileNotFoundError("Raw data not found. First run: python 1_generate_data.py")

df = pd.read_csv(source)
rows_before = len(df)
missing_before = int(df.isna().sum().sum())
duplicates_before = int(df.duplicated().sum())

# Standardise column names and text categories.
df.columns = [c.strip() for c in df.columns]
df["Item_fat_content"] = (
    df["Item_fat_content"].astype("string").str.strip().str.lower()
    .replace({"lf": "low fat", "low fat": "low fat", "reg": "regular"})
    .str.title()
)
df["Item_type"] = df["Item_type"].astype("string").str.strip().str.title()
for col in ["Outlet_size", "Outlet_location_type", "Outlet_type"]:
    df[col] = df[col].astype("string").str.strip()

# Remove exact duplicate rows.
df = df.drop_duplicates().copy()

# Convert numeric columns safely.
numeric_cols = [
    "Item_weight", "Item_visibility", "Item_MRP", "Discount_rate",
    "Outlet_establishment_year", "Item_outlet_sales"
]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    
# Impute missing values with group median, then overall median.
df["Item_weight"] = df.groupby("Item_type")["Item_weight"].transform(
    lambda s: s.fillna(s.median())
)
df["Item_weight"] = df["Item_weight"].fillna(df["Item_weight"].median())
df["Item_visibility"] = df["Item_visibility"].fillna(df["Item_visibility"].median())
df["Outlet_size"] = df["Outlet_size"].fillna(df["Outlet_size"].mode().iloc[0])

# Add useful derived fields.
df["Outlet_age"] = (2026 - df["Outlet_establishment_year"]).clip(lower=0)
df["Sales_per_MRP"] = (df["Item_outlet_sales"] / df["Item_MRP"]).round(3)
df["Discount_percent"] = (df["Discount_rate"] * 100).round(1)

# Keep rows with essential business measures and valid ranges.
df = df.dropna(subset=["item_identifier", "Item_type", "Item_MRP", "Item_outlet_sales"])
df = df[df["Item_MRP"].between(0, 1000)]
df = df[df["Item_outlet_sales"].between(0, 2000)]
df = df.sort_values(["Outlet_type", "Item_type", "Item_outlet_sales"], ascending=[True, True, False])
df = df.reset_index(drop=True)

# Organise columns for easier analysis.
ordered = [
    "Item_identifier", "Item_type", "Item_fat_content", "Item_weight",
    "Item_visibility", "Item_MRP", "Discount_rate", "Discount_percent",
    "Outlet_identifier", "Outlet_establishment_year", "Outlet_age",
    "Outlet_size", "Outlet_location_type", "Outlet_type",
    "Item_outlet_sales", "Sales_per_MRP"
]
df = df[[c for c in ordered if c in df.columns]]

df.to_csv(target, index=False)
report = f"""BLINKIT-STYLE DATA CLEANING REPORT (SYNTHETIC DATA)
====================================================
Input file: {source}
Output file: {target}
Rows before cleaning: {rows_before:,}
Rows after cleaning:  {len(df):,}
Duplicate rows found before cleaning: {duplicates_before:,}
Missing cells before cleaning: {missing_before:,}
Missing cells after cleaning: {int(df.isna().sum().sum()):,}
Columns in cleaned dataset: {len(df.columns)}
Output missing values by column:
{df.isna().sum().to_string()}
"""
(REPORT_DIR / "cleaning_report.txt").write_text(report, encoding="utf-8")
print(report)
print(f"Saved cleaned data to {target.resolve()}")