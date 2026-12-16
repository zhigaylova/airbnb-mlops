
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "listing.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "new_listings.csv"

# Load original dataset
df = pd.read_csv(DATA_PATH)

# Create a copy to preserve original data
new_df = df.copy()

# Select 30% of listings randomly
random_state = 42
selected_idx = new_df.sample(
    frac=0.3,
    random_state=random_state
).index

# Features to modify and their increments
changes = {
    "bedrooms": 1,
    "bathrooms": 1,
    "beds": 1,
    "accommodates": 2
}

# Check that all required columns exist
missing_columns = set(changes) - set(new_df.columns)

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Increase selected feature values
for column, increment in changes.items():
    new_df.loc[selected_idx, column] += increment

# Remove actual prices: they no longer represent
# the modified listings
new_df = new_df.drop(columns=["price"], errors="ignore")

# Save synthetic dataset
new_df.to_csv(OUTPUT_PATH, index=False)

print(f"Original dataset: {len(df)} listings")
print(f"Modified listings: {len(selected_idx)}")
print(f"New dataset saved to: {OUTPUT_PATH}")
