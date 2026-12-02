
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: FIND PROJECT AND DATA FOLDER
# ==========================================

project_dir = Path(__file__).resolve().parent.parent

cleaned_dir = project_dir / "data" / "cleaned"

# ==========================================
# STEP 2: LOAD DATASETS
# ==========================================

subscribers = pd.read_csv(
    cleaned_dir / "subscribers_cleaned.csv"
)

recharges = pd.read_csv(
    cleaned_dir / "recharges_cleaned.csv"
)

print("Subscribers loaded:", len(subscribers))
print("Recharges loaded:", len(recharges))

# ==========================================
# STEP 3: DEFINE OBSERVATION PERIOD
# ==========================================

observation_date = pd.Timestamp("2026-03-31")

start_date = pd.Timestamp("2025-10-01")

print("\nObservation date:", observation_date.date())
print("Start date:", start_date.date())

# ==========================================
# STEP 4: CONVERT RECHARGE DATE
# ==========================================

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# Standardize recharge status
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# ==========================================
# STEP 5: FILTER SIX-MONTH RECHARGE DATA
# ==========================================

six_month_data = recharges[
    (recharges["recharge_date"] >= start_date) &
    (recharges["recharge_date"] < observation_date + pd.Timedelta(days=1))
].copy()

print("\nSix-month recharge records:", len(six_month_data))

# ==========================================
# STEP 6: COUNT SUCCESSFUL RECHARGES
# ==========================================

success_data = six_month_data[
    six_month_data["status"] == "success"
]

success_count = (
    success_data
    .groupby("subscriber_id")
    .size()
    .rename("n_success_6m")
)

# ==========================================
# STEP 7: COUNT FAILED RECHARGES
# ==========================================

failed_data = six_month_data[
    six_month_data["status"] == "failed"
]

failed_count = (
    failed_data
    .groupby("subscriber_id")
    .size()
    .rename("n_failed_6m")
)

# ==========================================
# STEP 8: FIND LAST SUCCESSFUL RECHARGE
# ==========================================

last_success = (
    success_data
    .groupby("subscriber_id")["recharge_date"]
    .max()
    .rename("last_success_date")
)

# ==========================================
# STEP 9: COMBINE THE THREE FEATURES
# ==========================================

features = pd.concat(
    [success_count, failed_count, last_success],
    axis=1
)

# ==========================================
# STEP 10: CALCULATE RECENCY
# ==========================================

features["recency_days"] = (
    observation_date - features["last_success_date"]
).dt.days

# Remove the intermediate date column
features = features.drop(
    columns=["last_success_date"]
)

# ==========================================
# STEP 11: ADD FEATURES TO SUBSCRIBERS
# ==========================================

modeling_data = subscribers.merge(
    features,
    on="subscriber_id",
    how="left"
)

# Subscribers without transactions get zero counts
modeling_data["n_success_6m"] = (
    modeling_data["n_success_6m"].fillna(0).astype(int)
)

modeling_data["n_failed_6m"] = (
    modeling_data["n_failed_6m"].fillna(0).astype(int)
)

# Keep recency_days missing if no successful recharge exists.
# We will handle missing values during preprocessing.

# ==========================================
# STEP 12: DISPLAY RESULTS
# ==========================================

print("\n========== FEATURE ENGINEERING RESULTS ==========")

print("\nFinal dataset shape:")
print(modeling_data.shape)

print("\nNew features:")
print(
    modeling_data[
        [
            "subscriber_id",
            "n_success_6m",
            "n_failed_6m",
            "recency_days"
        ]
    ].head(10).to_string(index=False)
)

print("\nMissing values in new features:")
print(
    modeling_data[
        ["n_success_6m", "n_failed_6m", "recency_days"]
    ].isnull().sum()
)

# ==========================================
# STEP 13: SAVE MODELING DATASET
# ==========================================

output_file = cleaned_dir / "modeling_table.csv"

modeling_data.to_csv(
    output_file,
    index=False
)

print("\nModeling dataset saved successfully!")
print("File location:", output_file)
