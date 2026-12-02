
import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load the cleaned subscriber dataset
project_dir = Path(__file__).resolve().parent.parent
cleaned_dir = project_dir / "data" / "cleaned"
output_dir = project_dir / "outputs"
df = pd.read_csv(cleaned_dir / "subscribers_cleaned.csv")

print("Dataset shape:", df.shape)

# 2. Select the three required columns
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# 3. Check for missing values
print("\nMissing values:")
print(X.isnull().sum())

if X.isnull().sum().any():
    X = X.fillna(X.median())

# 4. Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nData scaling completed.")

# 5. Test K values from 2 to 8
results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })

    print(
        f"K={k} | "
        f"Inertia={inertia:.2f} | "
        f"Silhouette={silhouette:.3f}"
    )

# 6. Save evaluation results
output_dir.mkdir(exist_ok=True)

results_df = pd.DataFrame(results)
results_df.to_csv(
    output_dir / "kmeans_evaluation.csv",
    index=False
)

# 7. Plot the Elbow Method graph
plt.figure(figsize=(8, 5))
plt.plot(
    results_df["K"],
    results_df["Inertia"],
    marker="o"
)
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("K-Means Elbow Method")
plt.xticks(range(2, 9))
plt.grid(True)

plt.savefig(output_dir / "kmeans_elbow.png")
plt.close()

# 8. Plot Silhouette Scores
plt.figure(figsize=(8, 5))
plt.plot(
    results_df["K"],
    results_df["Silhouette Score"],
    marker="o"
)
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("K-Means Silhouette Analysis")
plt.xticks(range(2, 9))
plt.grid(True)

plt.savefig(output_dir / "kmeans_silhouette.png")
plt.close()

print("\nTask 1 completed!")
print("Results saved in outputs/kmeans_evaluation.csv")
