
import os
import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------

project_dir = Path(__file__).resolve().parent.parent
cleaned_dir = project_dir / "data" / "cleaned"
output_dir = project_dir / "outputs"

df = pd.read_csv(cleaned_dir / "subscribers_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ------------------------------------------------
# 2. SELECT FEATURES
# ------------------------------------------------

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# Handle missing values
X = X.fillna(X.median())

# ------------------------------------------------
# 3. SCALE DATA
# ------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------------
# 4. APPLY K-MEANS
# ------------------------------------------------

# Change this to your selected K from Task 1.
K = 3

kmeans = KMeans(
    n_clusters=K,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X_scaled)

print("\nK-Means clustering completed!")

# ------------------------------------------------
# 5. PROFILE EACH SEGMENT
# ------------------------------------------------

profile = df.groupby("cluster").agg(
    subscriber_count=("subscriber_id", "count"),
    average_tenure=("tenure_months", "mean"),
    average_watching_hours=("hours_watched_per_week", "mean"),
    average_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

# Convert churn rate into percentage
profile["churn_rate"] = profile["churn_rate"] * 100

# Round values
profile = profile.round(2)

print("\nCUSTOMER SEGMENT PROFILE")
print(profile.to_string(index=False))

# ------------------------------------------------
# 6. ASSIGN BUSINESS NAMES
# ------------------------------------------------

profile["segment_name"] = "Regular"

# Highest monthly recharge = Premium
premium_cluster = profile.loc[
    profile["average_monthly_recharge"].idxmax(),
    "cluster"
]

# Highest churn rate = At-Risk
risk_cluster = profile.loc[
    profile["churn_rate"].idxmax(),
    "cluster"
]

profile.loc[
    profile["cluster"] == premium_cluster,
    "segment_name"
] = "Premium"

profile.loc[
    profile["cluster"] == risk_cluster,
    "segment_name"
] = "At-Risk"

# If both rules identify the same cluster, it will be named At-Risk.
# This preserves the highest-churn requirement.

print("\nSEGMENT NAMES")
print(profile[["cluster", "segment_name"]].to_string(index=False))

# Add names to subscriber dataset
name_mapping = dict(
    zip(profile["cluster"], profile["segment_name"])
)

df["segment_name"] = df["cluster"].map(name_mapping)

# ------------------------------------------------
# 7. SAVE OUTPUT FILES
# ------------------------------------------------

output_dir.mkdir(exist_ok=True)

profile.to_csv(
    output_dir / "segment_profile.csv",
    index=False
)

df.to_csv(
    output_dir / "segments.csv",
    index=False
)

print("\nSaved:")
print("outputs/segment_profile.csv")
print("outputs/segments.csv")

# ------------------------------------------------
# 8. PREDICT A NEW SUBSCRIBER
# ------------------------------------------------

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber[features])

predicted_cluster = kmeans.predict(new_scaled)[0]

predicted_segment = name_mapping[predicted_cluster]

print("\nNEW SUBSCRIBER PREDICTION")
print("Tenure: 4 months")
print("Watching hours: 15 per week")
print("Monthly recharge: Rs. 520")
print("Predicted cluster:", predicted_cluster)
print("Predicted segment:", predicted_segment)

print("\nTASK 2 COMPLETED SUCCESSFULLY!")
