 
import pandas as pd
from pathlib import Path

# Find the main project folder automatically
project_dir = Path(__file__).resolve().parent.parent

# Find cleaned data folder
cleaned_dir = project_dir / "data" / "cleaned"

# Check whether files exist
print("Project folder:", project_dir)
print("Cleaned data folder:", cleaned_dir)

print("Subscribers file exists:",
      (cleaned_dir / "subscribers_cleaned.csv").exists())

print("Recharges file exists:",
      (cleaned_dir / "recharges_cleaned.csv").exists())

# Load datasets
subscribers = pd.read_csv(cleaned_dir / "subscribers_cleaned.csv")
recharges = pd.read_csv(cleaned_dir / "recharges_cleaned.csv")

print("\nSubscribers:", subscribers.shape)
print("Recharges:", recharges.shape)

print("\nSubscriber columns:")
print(subscribers.columns.tolist())

print("\nRecharge columns:")
print(recharges.columns.tolist())

print("\nChurn distribution:")
print(subscribers["churned"].value_counts())
