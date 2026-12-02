
import os
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. LOAD REQUIRED FILES
# --------------------------------------------------

project_dir = Path(__file__).resolve().parent.parent
cleaned_dir = project_dir / "data" / "cleaned"
output_dir = project_dir / "outputs"

subscribers = pd.read_csv(cleaned_dir / "subscribers_cleaned.csv")

test_scores = pd.read_csv(output_dir / "test_scores.csv")

ridge_model = joblib.load(
    output_dir / "revenue_ridge_model.joblib"
)

print("Subscriber dataset:", subscribers.shape)
print("Test scores:", test_scores.shape)

# --------------------------------------------------
# 2. CHECK REQUIRED COLUMNS
# --------------------------------------------------

required_test_columns = [
    "subscriber_id",
    "churn_probability"
]

required_subscriber_columns = [
    "subscriber_id",
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "next_cycle_recharge_inr",
    "churned"
]

for col in required_test_columns:
    if col not in test_scores.columns:
        raise ValueError(f"Missing column in test_scores.csv: {col}")

for col in required_subscriber_columns:
    if col not in subscribers.columns:
        raise ValueError(f"Missing column in subscribers.csv: {col}")

# --------------------------------------------------
# 3. JOIN TEST SUBSCRIBERS WITH THEIR FEATURES
# --------------------------------------------------

merged = test_scores.merge(
    subscribers,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

print("\nMerged dataset:", merged.shape)

# --------------------------------------------------
# 4. PREDICT NEXT-CYCLE RECHARGE
# --------------------------------------------------

features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# The same Ridge model and features from Task 3
merged["predicted_next_recharge"] = ridge_model.predict(
    merged[features]
)

# --------------------------------------------------
# 5. CALCULATE REVENUE AT RISK
# --------------------------------------------------

merged["revenue_at_risk"] = (
    merged["churn_probability"]
    * merged["predicted_next_recharge"]
)

# --------------------------------------------------
# 6. RANK SUBSCRIBERS
# --------------------------------------------------

priority = merged.sort_values(
    by="revenue_at_risk",
    ascending=False
).head(15).copy()

priority["priority_rank"] = range(1, 16)

# Select useful columns for final report
output_columns = [
    "priority_rank",
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge",
    "revenue_at_risk",
    "churned",
    "tenure_months",
    "monthly_recharge_inr"
]

priority = priority[output_columns]

# --------------------------------------------------
# 7. SAVE TOP 15
# --------------------------------------------------

output_dir.mkdir(exist_ok=True)

priority.to_csv(
    output_dir / "retention_priority.csv",
    index=False
)

# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\nTOP 15 SUBSCRIBERS BY REVENUE AT RISK")
print(priority.to_string(index=False))

print("\nNumber of subscribers:", len(priority))

# Retrospective check: how many had already churned?
churned_count = int(priority["churned"].sum())

print("Already churned among top 15:", churned_count)

print("\nSaved: outputs/retention_priority.csv")

print("\nPART C TASK 4 COMPLETED!")
