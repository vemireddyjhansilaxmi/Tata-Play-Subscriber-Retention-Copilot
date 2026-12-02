
import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# Project folders
ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "splits" / "train.csv"
VALIDATION_PATH = ROOT / "data" / "splits" / "validation.csv"
TEST_PATH = ROOT / "data" / "splits" / "test.csv"

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# 1. Load the three datasets
train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)
test = pd.read_csv(TEST_PATH)

print("Train shape:", train.shape)
print("Validation shape:", validation.shape)
print("Test shape:", test.shape)


# 2. Separate target and remove columns that must not be used
TARGET = "churned"

# subscriber_id is an identifier, not a predictive feature.
# These two columns contain information unavailable at prediction time.
EXCLUDE_COLUMNS = [
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

feature_columns = [
    col for col in train.columns
    if col not in EXCLUDE_COLUMNS
]

X_train = train[feature_columns]
X_validation = validation[feature_columns]
X_test = test[feature_columns]

y_train = train[TARGET]
y_validation = validation[TARGET]
y_test = test[TARGET]


# 3. Identify numeric and categorical columns
numeric_columns = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumeric columns:")
print(numeric_columns)

print("\nCategorical columns:")
print(categorical_columns)


# 4. Numeric preprocessing
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 5. Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])


# 6. Combine both pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ]
)


# 7. FIT ONLY ON TRAINING DATA
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and test; do not fit again
X_validation_processed = preprocessor.transform(X_validation)
X_test_processed = preprocessor.transform(X_test)


# 8. Display results
print("\nPreprocessing completed!")

print("Processed training shape:", X_train_processed.shape)
print("Processed validation shape:", X_validation_processed.shape)
print("Processed test shape:", X_test_processed.shape)

print(
    "Number of output features:",
    X_train_processed.shape[1]
)


# 9. Check the median age learned from training data
if "age" in numeric_columns:
    age_index = numeric_columns.index("age")
    age_imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]

    print(
        "Median age learned from training data:",
        age_imputer.statistics_[age_index]
    )


# 10. Save the fitted preprocessor
joblib.dump(
    preprocessor,
    OUTPUT_DIR / "preprocessor.joblib"
)

print("\nSaved: outputs/preprocessor.joblib")
