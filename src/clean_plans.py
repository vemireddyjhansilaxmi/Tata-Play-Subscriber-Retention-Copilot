from pathlib import Path

import pandas as pd


plans = pd.read_csv(
    r"C:\Users\vemir\OneDrive\Desktop\tataplay\data\raw\plans.csv"
)
plans = plans.drop_duplicates()

plans["monthly_price_inr"] = pd.to_numeric(
    plans["monthly_price_inr"],
    errors="coerce"
)
plans["hd_included"] = pd.to_numeric(
    plans["hd_included"],
    errors="coerce"
)
plans["channel_count"] = pd.to_numeric(
    plans["channel_count"],
    errors="coerce"
)

output_path = Path(
    r"C:\Users\vemir\OneDrive\Desktop\tataplay\data\cleaned\plans_cleaned.csv"
)
output_path.parent.mkdir(parents=True, exist_ok=True)
plans.to_csv(output_path, index=False)

print("Data cleaning completed. Cleaned data saved to 'plans_cleaned.csv'.")
print("Rows:", len(plans))
