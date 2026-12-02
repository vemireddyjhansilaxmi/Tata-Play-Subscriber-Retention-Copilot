
from pathlib import Path
import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "splits" / "train.csv"
VAL_PATH = ROOT / "data" / "splits" / "validation.csv"
PREPROCESSOR_PATH = ROOT / "outputs" / "preprocessor.joblib"


# --------------------------------------------------
# 2. Load datasets and preprocessor
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

preprocessor = joblib.load(PREPROCESSOR_PATH)

# Columns that should not be used as model inputs
excluded_columns = [
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

X_train = train_df.drop(columns=excluded_columns, errors="ignore")
y_train = train_df["churned"]

X_val = val_df.drop(columns=excluded_columns, errors="ignore")
y_val = val_df["churned"]


# --------------------------------------------------
# 3. Transform data
# Preprocessor was already fitted on training data
# --------------------------------------------------

X_train_processed = preprocessor.transform(X_train)
X_val_processed = preprocessor.transform(X_val)

print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)


# --------------------------------------------------
# 4. Evaluation function
# --------------------------------------------------

def evaluate_model(name, model, X, y):
    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)

    print(f"\n{name}")
    print("-" * 40)
    print(f"Accuracy : {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print(f"F1 Score : {f1:.3f}")

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


# --------------------------------------------------
# 5. Majority baseline
# --------------------------------------------------

majority_model = DummyClassifier(strategy="most_frequent")
majority_model.fit(X_train_processed, y_train)

results = []

results.append(
    evaluate_model(
        "Majority Classifier",
        majority_model,
        X_val_processed,
        y_val
    )
)


# --------------------------------------------------
# 6. Logistic Regression
# --------------------------------------------------

logistic_model = LogisticRegression(max_iter=2000)
logistic_model.fit(X_train_processed, y_train)

results.append(
    evaluate_model(
        "Logistic Regression",
        logistic_model,
        X_val_processed,
        y_val
    )
)


# --------------------------------------------------
# 7. Unrestricted Decision Tree
# --------------------------------------------------

tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train_processed, y_train)

results.append(
    evaluate_model(
        "Unrestricted Decision Tree",
        tree_model,
        X_val_processed,
        y_val
    )
)


# --------------------------------------------------
# 8. Default Random Forest
# --------------------------------------------------

forest_model = RandomForestClassifier(random_state=42)
forest_model.fit(X_train_processed, y_train)

results.append(
    evaluate_model(
        "Default Random Forest",
        forest_model,
        X_val_processed,
        y_val
    )
)


# --------------------------------------------------
# 9. Compare all baseline models
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n\nBASELINE MODEL COMPARISON")
print(results_df.round(3).to_string(index=False))


# --------------------------------------------------
# 10. Decision Tree depth experiment
# --------------------------------------------------

depth_results = []

for depth in range(1, 11):

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train_processed, y_train)

    train_predictions = model.predict(X_train_processed)
    val_predictions = model.predict(X_val_processed)

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    val_accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    val_f1 = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    depth_results.append({
        "Depth": depth,
        "Train Accuracy": train_accuracy,
        "Validation Accuracy": val_accuracy,
        "Validation F1": val_f1
    })


depth_df = pd.DataFrame(depth_results)

print("\n\nDECISION TREE DEPTH COMPARISON")
print(depth_df.round(3).to_string(index=False))


# --------------------------------------------------
# 11. Find the best depth using validation F1
# --------------------------------------------------

best_row = depth_df.iloc[depth_df["Validation F1"].argmax()]

print("\nBEST TREE DEPTH")
print("Depth:", int(best_row["Depth"]))
print("Validation F1:", round(best_row["Validation F1"], 3))


# --------------------------------------------------
# 12. Save experiment results
# --------------------------------------------------

output_folder = ROOT / "outputs"
output_folder.mkdir(exist_ok=True)

results_df.to_csv(
    output_folder / "baseline_comparison.csv",
    index=False
)

depth_df.to_csv(
    output_folder / "tree_depth_comparison.csv",
    index=False
)

print("\nSaved:")
print("outputs/baseline_comparison.csv")
print("outputs/tree_depth_comparison.csv")
