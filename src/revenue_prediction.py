
import os
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create output folder
project_dir = Path(__file__).resolve().parent.parent
output_dir = project_dir / "outputs"
output_dir.mkdir(exist_ok=True)

# -------------------------------------------------
# TASK 3A: LOAD DATA
# -------------------------------------------------

df = pd.read_csv(
    project_dir / "data" / "cleaned" / "subscribers_cleaned.csv"
)

print("Original dataset:", df.shape)

# -------------------------------------------------
# TASK 3B: CORRELATION ANALYSIS
# -------------------------------------------------

correlation_columns = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation = df[correlation_columns].corr()

print("\nCORRELATION MATRIX")
print(correlation.round(3))

correlation.to_csv(output_dir / "correlation_matrix.csv")

print("\nHIGHLY CORRELATED PAIRS (above 0.90)")

for i in range(len(correlation_columns)):
    for j in range(i + 1, len(correlation_columns)):
        value = correlation.iloc[i, j]

        if abs(value) > 0.90:
            print(
                correlation_columns[i],
                "and",
                correlation_columns[j],
                "=",
                round(value, 3)
            )

# -------------------------------------------------
# TASK 3C: PREPARE REVENUE DATA
# -------------------------------------------------

target = "next_cycle_recharge_inr"

# Keep rows where the target recharge is available
model_df = df.dropna(subset=[target]).copy()

# Select numeric input features
# Exclude identifiers, target and churn outcome
excluded_columns = [
    "subscriber_id",
    "churned",
    "closure_request_logged",
    target
]

numeric_columns = model_df.select_dtypes(
    include=["number"]
).columns.tolist()

features = [
    col for col in numeric_columns
    if col not in excluded_columns
]

X = model_df[features].copy()
y = model_df[target].copy()

# Handle missing input values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

print("\nMODEL DATA")
print("Rows:", len(model_df))
print("Features:", features)

# -------------------------------------------------
# TASK 3D: TRAIN-TEST SPLIT
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTRAINING ROWS:", len(X_train))
print("TESTING ROWS:", len(X_test))

# -------------------------------------------------
# TASK 3E: TRAIN THREE MODELS
# -------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Lasso Regression": Lasso(
        alpha=0.1,
        max_iter=20000
    )
}

results = []
trained_models = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    r2 = r2_score(y_test, predictions)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    results.append({
        "Model": name,
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse
    })

    trained_models[name] = pipeline

    print("\n", name)
    print("R2 Score:", round(r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

# Save the Ridge pipeline for downstream retention analysis.
joblib.dump(
    trained_models["Ridge Regression"],
    output_dir / "revenue_ridge_model.joblib"
)

# Save model comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    output_dir / "regression_model_comparison.csv",
    index=False
)

# -------------------------------------------------
# TASK 3F: LASSO FEATURE SELECTION
# -------------------------------------------------

lasso_model = trained_models["Lasso Regression"]

lasso_coefficients = lasso_model.named_steps[
    "model"
].coef_

coefficient_df = pd.DataFrame({
    "Feature": features,
    "Coefficient": lasso_coefficients
})

coefficient_df["Status"] = np.where(
    np.isclose(coefficient_df["Coefficient"], 0),
    "Removed",
    "Selected"
)

print("\nLASSO COEFFICIENTS")
print(coefficient_df.to_string(index=False))

coefficient_df.to_csv(
    output_dir / "lasso_coefficients.csv",
    index=False
)

print("\nFEATURES REMOVED BY LASSO:")
print(
    coefficient_df.loc[
        coefficient_df["Status"] == "Removed",
        "Feature"
    ].tolist()
)

# -------------------------------------------------
# TASK 3G: STABILITY TEST
# Five different 80% samples of training data
# -------------------------------------------------

linear_coefficients = []
ridge_coefficients = []

for seed in range(5):

    sample_X, _, sample_y, _ = train_test_split(
        X_train,
        y_train,
        train_size=0.80,
        random_state=seed
    )

    linear_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    ridge_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ])

    linear_pipeline.fit(sample_X, sample_y)
    ridge_pipeline.fit(sample_X, sample_y)

    # Find the coefficient for weekly watching hours
    feature_index = features.index(
        "hours_watched_per_week"
    )

    linear_coef = linear_pipeline.named_steps[
        "model"
    ].coef_[feature_index]

    ridge_coef = ridge_pipeline.named_steps[
        "model"
    ].coef_[feature_index]

    linear_coefficients.append(linear_coef)
    ridge_coefficients.append(ridge_coef)

# Population standard deviation (ddof=0)
linear_std = np.std(
    linear_coefficients,
    ddof=0
)

ridge_std = np.std(
    ridge_coefficients,
    ddof=0
)

print("\nSTABILITY TEST RESULTS")

print(
    "Linear Regression coefficient values:",
    np.round(linear_coefficients, 3)
)

print(
    "Ridge Regression coefficient values:",
    np.round(ridge_coefficients, 3)
)

print("Linear coefficient standard deviation:", round(linear_std, 3))
print("Ridge coefficient standard deviation:", round(ridge_std, 3))

stability_df = pd.DataFrame({
    "Model": ["Linear Regression", "Ridge Regression"],
    "Hours_Coefficient_Std": [linear_std, ridge_std]
})

stability_df.to_csv(
    output_dir / "coefficient_stability.csv",
    index=False
)

# -------------------------------------------------
# FINAL OUTPUT
# -------------------------------------------------

print("\nTASK 3 COMPLETED!")

print("\nGenerated files:")
print("1. outputs/correlation_matrix.csv")
print("2. outputs/regression_model_comparison.csv")
print("3. outputs/lasso_coefficients.csv")
print("4. outputs/coefficient_stability.csv")
