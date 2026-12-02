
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
# 2. Load datasets
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

TARGET = "churned"

EXCLUDED_COLUMNS = [
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

X_train = train_df.drop(
    columns=EXCLUDED_COLUMNS,
    errors="ignore"
)

y_train = train_df[TARGET]

X_val = val_df.drop(
    columns=EXCLUDED_COLUMNS,
    errors="ignore"
)

y_val = val_df[TARGET]

X_test = test_df.drop(
    columns=EXCLUDED_COLUMNS,
    errors="ignore"
)

y_test = test_df[TARGET]

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))

# --------------------------------------------------
# 3. Load tuned models
# --------------------------------------------------

logistic_model = joblib.load(
    OUTPUT_DIR / "best_logistic_model.joblib"
)

forest_model = joblib.load(
    OUTPUT_DIR / "best_random_forest_model.joblib"
)

# --------------------------------------------------
# 4. Define business cost
# --------------------------------------------------

FN_COST = 1200
FP_COST = 300

thresholds = np.round(
    np.arange(0.10, 0.901, 0.05), 2
)

def calculate_cost(actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    cost = FN_COST * fn + FP_COST * fp

    return cost, tn, fp, fn, tp

# --------------------------------------------------
# 5. Choose model and threshold using validation
# --------------------------------------------------

models = {
    "Logistic Regression": logistic_model,
    "Random Forest": forest_model
}

validation_results = []

for model_name, model in models.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        cost, tn, fp, fn, tp = calculate_cost(
            y_val, predictions
        )

        validation_results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Validation Cost": cost,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

validation_df_results = pd.DataFrame(
    validation_results
)

validation_df_results.to_csv(
    OUTPUT_DIR / "model_validation_costs.csv",
    index=False
)

best_row = validation_df_results.iloc[
    int(validation_df_results["Validation Cost"].to_numpy().argmin())
]

selected_model_name = best_row["Model"]
selected_threshold = float(best_row["Threshold"])

selected_model = models[selected_model_name]

print("\nSELECTED MODEL")
print("------------------------------")
print("Model:", selected_model_name)
print("Threshold:", selected_threshold)
print("Validation cost:", best_row["Validation Cost"])

# --------------------------------------------------
# 6. Explain top five Random Forest features
# --------------------------------------------------

print("\nTOP 5 RANDOM FOREST FEATURES")
print("------------------------------")

forest_preprocessor = forest_model.named_steps[
    "preprocessor"
]

forest_feature_names = (
    forest_preprocessor.get_feature_names_out()
)

forest_importances = (
    forest_model.named_steps["model"].feature_importances_
)

forest_importance_df = pd.DataFrame({
    "Feature": forest_feature_names,
    "Importance": forest_importances
})

forest_importance_df = forest_importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(forest_importance_df.head(5).to_string(index=False))

forest_importance_df.to_csv(
    OUTPUT_DIR / "random_forest_feature_importance.csv",
    index=False
)

# --------------------------------------------------
# 7. Explain Logistic Regression coefficients
# --------------------------------------------------

print("\nLOGISTIC REGRESSION COEFFICIENTS")
print("------------------------------")

log_preprocessor = logistic_model.named_steps[
    "preprocessor"
]

log_feature_names = log_preprocessor.get_feature_names_out()

log_coefficients = (
    logistic_model.named_steps["model"].coef_[0]
)

coefficient_df = pd.DataFrame({
    "Feature": log_feature_names,
    "Coefficient": log_coefficients
})

coefficient_df["Direction"] = np.where(
    coefficient_df["Coefficient"] > 0,
    "Increases churn odds",
    "Decreases churn odds"
)

coefficient_df["Absolute Coefficient"] = (
    coefficient_df["Coefficient"].abs()
)

coefficient_df = coefficient_df.sort_values(
    by="Absolute Coefficient",
    ascending=False
)

print(
    coefficient_df[
        ["Feature", "Coefficient", "Direction"]
    ].head(10).to_string(index=False)
)

coefficient_df.to_csv(
    OUTPUT_DIR / "logistic_coefficients.csv",
    index=False
)

# --------------------------------------------------
# 8. Save selected model
# --------------------------------------------------

MODEL_PATH = OUTPUT_DIR / "churn_model.joblib"

joblib.dump(selected_model, MODEL_PATH)

with open(
    OUTPUT_DIR / "selected_model_info.json",
    "w"
) as file:

    json.dump({
        "selected_model": selected_model_name,
        "threshold": selected_threshold,
        "validation_business_cost": int(
            best_row["Validation Cost"]
        )
    }, file, indent=4)

print("\nModel saved:", MODEL_PATH)

# --------------------------------------------------
# 9. Reload model and check predictions
# --------------------------------------------------

loaded_model = joblib.load(MODEL_PATH)

original_probabilities = selected_model.predict_proba(
    X_val
)[:, 1]

reloaded_probabilities = loaded_model.predict_proba(
    X_val
)[:, 1]

predictions_match = np.allclose(
    original_probabilities,
    reloaded_probabilities,
    atol=1e-12
)

print("\nMODEL RELOAD CHECK")
print("------------------------------")
print("Predictions match:", predictions_match)

if not predictions_match:
    raise RuntimeError(
        "Reloaded model predictions do not match!"
    )

print("Model reload verification successful.")

# --------------------------------------------------
# 10. Final test evaluation - only once
# --------------------------------------------------

test_probabilities = loaded_model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

test_cost, tn, fp, fn, tp = calculate_cost(
    y_test,
    test_predictions
)

accuracy = accuracy_score(
    y_test, test_predictions
)

precision = precision_score(
    y_test, test_predictions, zero_division=0
)

recall = recall_score(
    y_test, test_predictions, zero_division=0
)

f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

print("\nFINAL TEST PERFORMANCE")
print("==============================")
print("Selected model:", selected_model_name)
print("Threshold:", selected_threshold)
print("Accuracy:", round(float(accuracy), 3))
print("Precision:", round(float(precision), 3))
print("Recall:", round(float(recall), 3))
print("F1 Score:", round(float(f1), 3))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    test_predictions
))

print("\nTest Business Cost: Rs.", test_cost)

# --------------------------------------------------
# 11. Check project performance requirements
# --------------------------------------------------

print("\nPROJECT PERFORMANCE CHECK")
print("------------------------------")

print(
    "Cost <= 74160:",
    test_cost <= 74160
)

print(
    "Recall >= 0.55:",
    recall >= 0.55
)

print(
    "F1 >= 0.50:",
    f1 >= 0.50
)

# --------------------------------------------------
# 12. Save test scores for all 480 subscribers
# --------------------------------------------------

test_scores = pd.DataFrame({
    "subscriber_id": test_df["subscriber_id"],
    "actual_churn": y_test,
    "churn_probability": test_probabilities,
    "predicted_churn": test_predictions
})

test_scores.to_csv(
    OUTPUT_DIR / "test_scores.csv",
    index=False
)

print("\nTest score rows:", len(test_scores))
print("Saved: outputs/test_scores.csv")

# --------------------------------------------------
# 13. Save final metric summary
# --------------------------------------------------

summary = pd.DataFrame([{
    "Selected Model": selected_model_name,
    "Threshold": selected_threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp,
    "Test Business Cost": test_cost
}])

summary.to_csv(
    OUTPUT_DIR / "final_churn_summary.csv",
    index=False
)

print("\nPART B TASK 7 COMPLETED!")
