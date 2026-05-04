"""
download_dataset.py

Downloads the CDC Diabetes Health Indicators dataset from the UCI ML Repository
into ../data/ . Run from the project root:

    python python/download_dataset.py

Requirements:
    pip install ucimlrepo pandas
"""
from pathlib import Path
import sys

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)
OUT = DATA_DIR / "diabetes_binary_health_indicators_BRFSS2015.csv"

if OUT.exists():
    print(f"[download] Already exists: {OUT}")
    sys.exit(0)

try:
    from ucimlrepo import fetch_ucirepo
except ImportError:
    print("Please install: pip install ucimlrepo pandas")
    sys.exit(1)

print("[download] Fetching UCI dataset 891 ...")
ds = fetch_ucirepo(id=891)
X = ds.data.features
y = ds.data.targets

# UCI distributes the binary version; just concat target on the left.
df = y.join(X)
# UCI's column for the target is 'Diabetes_binary' already; rename if needed
if "Diabetes_binary" not in df.columns:
    df = df.rename(columns={df.columns[0]: "Diabetes_binary"})

df.to_csv(OUT, index=False)
print(f"[download] Saved {len(df):,} rows -> {OUT}")
