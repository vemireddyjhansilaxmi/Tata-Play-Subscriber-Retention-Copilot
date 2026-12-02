import pandas as pd
from pathlib import Path
recharges=pd.read_csv('C:\\Users\\vemir\\OneDrive\\Desktop\\tataplay\\data\\raw\\recharges.csv')
subscribers=pd.read_csv('C:\\Users\\vemir\\OneDrive\\Desktop\\tataplay\\data\\cleaned\\subscribers_cleaned.csv')
recharges=recharges.drop_duplicates( )
recharges = recharges[
    recharges["subscriber_id"].isin(
        subscribers["subscriber_id"]
    )
]
recharges["status"] = (
    recharges["status"].astype("string").str.strip().str.lower()
)
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)
output_path = Path(
    "C:\\Users\\vemir\\OneDrive\\Desktop\\tataplay\\data\\cleaned\\recharges_cleaned.csv"
)
output_path.parent.mkdir(parents=True, exist_ok=True)
recharges.to_csv(output_path, index=False)
print("Data cleaning completed. Cleaned data saved to 'recharges_cleaned.csv'.")
print("Rows:", len(recharges))