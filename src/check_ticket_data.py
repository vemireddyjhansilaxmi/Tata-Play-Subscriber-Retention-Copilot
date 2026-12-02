
import pandas as pd

tickets = pd.read_csv("data/raw/tickets.csv")

print("Total tickets:", len(tickets))
print("\nCategory counts:")
print(tickets["true_category"].value_counts(dropna=False))
print("\nExact category counts:")
print(tickets["true_category"].value_counts().to_dict())

print("\nAll unique categories:")
print(tickets["true_category"].unique().tolist())
print("\nMissing ticket text:")
print(tickets["text"].isna().sum())

print("\nEmpty ticket text:")
print((tickets["text"].fillna("").str.strip() == "").sum())

print("\nUnexpected categories:")
valid = ["billing", "signal", "plan_change", "cancellation"]
print(tickets[~tickets["true_category"].isin(valid)])
