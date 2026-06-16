"""
Used Cars Data — Cleaning, EDA & Feature Engineering
=====================================================
Prepares the CarDekho dataset for ML practice.

Run once: python scripts/prepare_data.py
Output:   data/cars_clean.csv (ready for modeling)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── Load ──────────────────────────────────────────────────
RAW_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "Car details v3.csv")
CLEAN_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "cars_clean.csv")

print("Loading data...")
df = pd.read_csv(RAW_FILE)
print(f"Raw shape: {df.shape}")
print(f"Columns: {list(df.columns)}\n")

# ── EDA Summary ──────────────────────────────────────────
print("=" * 50)
print("EDA SUMMARY")
print("=" * 50)

print(f"\nTarget (selling_price):")
print(df['selling_price'].describe())

print(f"\nMissing values:")
missing = df.isnull().sum()
print(missing[missing > 0])

print(f"\nData types:")
print(df.dtypes)

# ── Cleaning ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("CLEANING")
print("=" * 50)

# 1. Extract numeric from string columns
#    mileage: "19.67 kmpl" → 19.67
#    engine: "1197 CC" → 1197
#    max_power: "82.85 bhp" → 82.85
def extract_number(series):
    """Extract first number from string like '19.67 kmpl' → 19.67"""
    return pd.to_numeric(series.astype(str).str.extract(r'([\d.]+)')[0], errors='coerce')

df['mileage'] = extract_number(df['mileage'])
df['engine'] = extract_number(df['engine'])
df['max_power'] = extract_number(df['max_power'])
print("✓ Extracted numeric values from mileage, engine, max_power")

# 2. Parse torque (complex: "190Nm@ 2000rpm" → nm and rpm)
def parse_torque(val):
    """Extract Nm value from torque string."""
    if pd.isna(val):
        return np.nan
    val = str(val).lower()
    # Try to find Nm value
    import re
    nm_match = re.search(r'([\d.]+)\s*(?:nm|kgm)', val)
    if nm_match:
        nm = float(nm_match.group(1))
        # Convert kgm to Nm (1 kgm ≈ 9.8 Nm)
        if 'kgm' in val:
            nm *= 9.8
        return nm
    return np.nan

df['torque_nm'] = df['torque'].apply(parse_torque)
df = df.drop(columns=['torque'])  # drop original string column
print("✓ Parsed torque → torque_nm (Nm)")

# 3. Extract brand from name ("Maruti Swift Dzire VDI" → "Maruti")
df['brand'] = df['name'].str.split().str[0]
print(f"✓ Extracted brand ({df['brand'].nunique()} unique brands)")

# 4. Drop raw name column (too many unique values for ML)
df = df.drop(columns=['name'])
print("✓ Dropped name column")

# 5. Handle missing values
print(f"\nMissing before impute:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Impute numeric with median (safe for skewed distributions)
for col in ['mileage', 'engine', 'max_power', 'torque_nm', 'seats']:
    if df[col].isnull().sum() > 0:
        median = df[col].median()
        df[col] = df[col].fillna(median)
        print(f"  {col}: filled {df[col].isnull().sum()} NaNs with median={median}")

print(f"\nMissing after impute: {df.isnull().sum().sum()}")

# 6. Feature engineering
df['car_age'] = 2026 - df['year']  # how old is the car
df['km_per_year'] = df['km_driven'] / df['car_age'].replace(0, 1)  # avg usage
df['power_per_liter'] = df['max_power'] / df['engine'].replace(0, 1) * 1000  # power density
print("✓ Created features: car_age, km_per_year, power_per_liter")

# 7. Encode owner as ordinal
owner_map = {
    'First Owner': 1,
    'Second Owner': 2,
    'Third Owner': 3,
    'Fourth & Above Owner': 4,
    'Test Drive Car': 0
}
df['owner_rank'] = df['owner'].map(owner_map)
print("✓ Encoded owner as ordinal (1-4)")

# 8. Remove extreme outliers (price > 50 lakh or < 0.3 lakh)
before = len(df)
df = df[(df['selling_price'] >= 30000) & (df['selling_price'] <= 5000000)]
print(f"✓ Removed {before - len(df)} price outliers (kept ₹30K-₹50L)")

# ── Final Summary ────────────────────────────────────────
print("\n" + "=" * 50)
print("FINAL DATASET")
print("=" * 50)
print(f"Shape: {df.shape}")
print(f"\nNumeric features: {list(df.select_dtypes(include='number').columns)}")
print(f"Categorical features: {list(df.select_dtypes(include='object').columns)}")
print(f"\nTarget (selling_price):")
print(df['selling_price'].describe())

# ── Save ─────────────────────────────────────────────────
df.to_csv(CLEAN_FILE, index=False)
print(f"\n✓ Saved to {CLEAN_FILE}")

# ── Quick Plots ──────────────────────────────────────────
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "plots"), exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Price distribution
df['selling_price'].plot(kind='hist', bins=50, ax=axes[0, 0])
axes[0, 0].set_title('Selling Price Distribution')

# Price by fuel type
df.boxplot(column='selling_price', by='fuel', ax=axes[0, 1])
axes[0, 1].set_title('Price by Fuel Type')

# Top 10 brands
df['brand'].value_counts().head(10).plot(kind='barh', ax=axes[1, 0])
axes[1, 0].set_title('Top 10 Brands')

# Correlation heatmap
numeric_cols = ['selling_price', 'km_driven', 'mileage', 'engine', 'max_power', 'car_age']
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt='.2f', ax=axes[1, 1], cmap='coolwarm')
axes[1, 1].set_title('Correlations')

plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), "..", "plots", "eda_summary.png"), dpi=100)
plt.show()
print("✓ EDA plots saved to plots/eda_summary.png")
