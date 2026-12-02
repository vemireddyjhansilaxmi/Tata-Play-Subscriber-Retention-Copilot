
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "splits"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. Load tuning comparison and select best model
# --------------------------------------------------

comparison = pd.read_csv(
    OUTPUT_DIR / "tuning_comparison.csv"
)

best_row = comparison.iloc[
    int(comparison["Mean CV F1"].to_numpy().argmax())
]

best_model_name = best_row["Model"]

print("Selected model:", best_model_name)
print("Cross-validation F1:", round(best_row["Mean CV F1"], 3))

if best_model_name == "Logistic Regression":
    model_path = OUTPUT_DIR / "best_logistic_model.joblib"
else:
    model_path = OUTPUT_DIR / "best_random_forest_model.joblib"

model = joblib.load(model_path)

# --------------------------------------------------
# 3. Load validation data
# --------------------------------------------------

validation_df = pd.read_csv(
    DATA_DIR / "validation.csv"
)

TARGET = "churned"

EXCLUDED_COLUMNS = [
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

X_val = validation_df.drop(
    columns=EXCLUDED_COLUMNS,
    errors="ignore"
)

y_val = validation_df[TARGET]

# --------------------------------------------------
# 4. Predict churn probabilities
# --------------------------------------------------

val_probabilities = model.predict_proba(X_val)[:, 1]

print("\nValidation probabilities generated.")

# --------------------------------------------------
# 5. Calculate business cost for each threshold
# --------------------------------------------------

FN_COST = 1200
FP_COST = 300

thresholds = np.round(
    np.arange(0.10, 0.901, 0.05), 2
)

threshold_results = []

for threshold in thresholds:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        FN_COST * fn
        + FP_COST * fp
    )

    threshold_results.append({
        "Threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Business Cost": total_cost
    })

threshold_df = pd.DataFrame(threshold_results)

print("\nVALIDATION THRESHOLD RESULTS")
print("------------------------------")
print(threshold_df.to_string(index=False))

# Save validation results
threshold_df.to_csv(
    OUTPUT_DIR / "threshold_cost_results.csv",
    index=False
)

# --------------------------------------------------
# 6. Select the cheapest threshold
# --------------------------------------------------

best_result = threshold_df.iloc[
    int(threshold_df["Business Cost"].to_numpy().argmin())
]

best_threshold = float(
    best_result["Threshold"]
)

print("\nBEST THRESHOLD")
print("------------------------------")
print("Threshold:", best_threshold)
print("Validation business cost:", best_result["Business Cost"])

# Save selected threshold
with open(
    OUTPUT_DIR / "best_threshold.json",
    "w"
) as file:
    json.dump(
        {
            "model": best_model_name,
            "threshold": best_threshold,
            "validation_business_cost": int(
                best_result["Business Cost"]
            )
        },
        file,
        indent=4
    )

# --------------------------------------------------
# 7. Load test data and evaluate ONCE
# --------------------------------------------------

test_df = pd.read_csv(
    DATA_DIR / "test.csv"
)

X_test = test_df.drop(
    columns=EXCLUDED_COLUMNS,
    errors="ignore"
)

y_test = test_df[TARGET]

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

test_cost = FN_COST * fn + FP_COST * fp

print("\nFINAL TEST RESULTS")
print("==============================")
print("Selected model:", best_model_name)
print("Selected threshold:", best_threshold)

print("Accuracy:", round(
    float(accuracy_score(y_test, test_predictions)), 3
))

print("Precision:", round(
    float(precision_score(y_test, test_predictions, zero_division=0)), 3
))

print("Recall:", round(
    float(recall_score(y_test, test_predictions, zero_division=0)), 3
))

print("F1 Score:", round(
    float(f1_score(y_test, test_predictions, zero_division=0)), 3
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nTest Business Cost:", test_cost)

# Save final test scores
test_results = pd.DataFrame([{
    "Model": best_model_name,
    "Threshold": best_threshold,
    "Accuracy": accuracy_score(y_test, test_predictions),
    "Precision": precision_score(
        y_test, test_predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_test, test_predictions, zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, test_predictions, zero_division=0
    ),
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp,
    "Test Business Cost": test_cost
}])

test_results.to_csv(
    OUTPUT_DIR / "final_test_results.csv",
    index=False
)

print("\nAll threshold and test results saved successfully!")
