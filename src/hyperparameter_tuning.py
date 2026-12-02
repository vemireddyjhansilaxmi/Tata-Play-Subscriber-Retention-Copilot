import pandas as pd
import joblib
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = BASE_DIR / "data" / "splits" / "train.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. Load training data only
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)

print("Training data shape:", train_df.shape)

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

print("Features:", X_train.shape)
print("Target:", y_train.shape)

# --------------------------------------------------
# 3. Build preprocessing pipeline
# --------------------------------------------------

numeric_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# --------------------------------------------------
# 4. Five-fold stratified cross-validation
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# --------------------------------------------------
# 5. Logistic Regression tuning
# --------------------------------------------------

logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=2000))
])

logistic_parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

print("\nStarting Logistic Regression tuning...")

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

logistic_search.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION RESULTS")
print("------------------------------")
print("Best parameters:", logistic_search.best_params_)
print("Best mean CV F1:", round(logistic_search.best_score_, 3))

logistic_std = logistic_search.cv_results_[
    "std_test_score"
][logistic_search.best_index_]

print("F1 standard deviation:", round(logistic_std, 3))

# Save logistic model
joblib.dump(
    logistic_search.best_estimator_,
    OUTPUT_DIR / "best_logistic_model.joblib"
)

# Save all logistic tuning results
pd.DataFrame(
    logistic_search.cv_results_
).to_csv(
    OUTPUT_DIR / "logistic_tuning_results.csv",
    index=False
)

# --------------------------------------------------
# 6. Random Forest tuning
# --------------------------------------------------

forest_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

forest_parameters = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [4, 6, 8, 10, None],
    "model__max_features": [3, 5, 7]
}

print("\nStarting Random Forest tuning...")
print("Total combinations:", 45)
print("Total model fits:", 45 * 5)

forest_search = GridSearchCV(
    estimator=forest_pipeline,
    param_grid=forest_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

forest_search.fit(X_train, y_train)

print("\nRANDOM FOREST RESULTS")
print("------------------------------")
print("Best parameters:", forest_search.best_params_)
print("Best mean CV F1:", round(forest_search.best_score_, 3))

forest_std = forest_search.cv_results_[
    "std_test_score"
][forest_search.best_index_]

print("F1 standard deviation:", round(forest_std, 3))

# Save random forest model
joblib.dump(
    forest_search.best_estimator_,
    OUTPUT_DIR / "best_random_forest_model.joblib"
)

# Save all forest tuning results
pd.DataFrame(
    forest_search.cv_results_
).to_csv(
    OUTPUT_DIR / "random_forest_tuning_results.csv",
    index=False
)

# --------------------------------------------------
# 7. Final comparison
# --------------------------------------------------

comparison = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Best Parameters": str(logistic_search.best_params_),
        "Mean CV F1": logistic_search.best_score_,
        "F1 Std": logistic_std
    },
    {
        "Model": "Random Forest",
        "Best Parameters": str(forest_search.best_params_),
        "Mean CV F1": forest_search.best_score_,
        "F1 Std": forest_std
    }
])

print("\nFINAL CROSS-VALIDATION COMPARISON")
print("--------------------------------")
print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "tuning_comparison.csv",
    index=False
)

print("\nTuning completed successfully!")
print("Check the outputs folder for saved models and CSV files.")
