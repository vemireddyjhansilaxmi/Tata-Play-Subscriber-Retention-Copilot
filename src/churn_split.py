
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# ==========================================
# STEP 1: FIND PROJECT FOLDER
# ==========================================

project_dir = Path(__file__).resolve().parent.parent

cleaned_dir = project_dir / "data" / "cleaned"

# Create a folder to store split datasets
split_dir = project_dir / "data" / "splits"
split_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# STEP 2: LOAD MODELING DATA
# ==========================================

data = pd.read_csv(
    cleaned_dir / "modeling_table.csv"
)

print("Dataset loaded successfully!")
print("Total records:", len(data))

# ==========================================
# STEP 3: CHECK TARGET COLUMN
# ==========================================

if "churned" not in data.columns:
    raise ValueError("Target column 'churned' not found!")

X = data.drop(columns=["churned"])
y = data["churned"]

print("\nOriginal churn distribution:")
print(y.value_counts())

# ==========================================
# STEP 4: SPLIT TRAINING DATA
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# ==========================================
# STEP 5: SPLIT VALIDATION AND TEST DATA
# ==========================================

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# ==========================================
# STEP 6: DISPLAY SPLIT SIZES
# ==========================================

print("\n========== DATA SPLIT RESULTS ==========")

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nTraining churn distribution:")
print(y_train.value_counts())

print("\nValidation churn distribution:")
print(y_val.value_counts())

print("\nTesting churn distribution:")
print(y_test.value_counts())

# ==========================================
# STEP 7: SAVE EACH DATASET
# ==========================================

train_data = X_train.copy()
train_data["churned"] = y_train

validation_data = X_val.copy()
validation_data["churned"] = y_val

test_data = X_test.copy()
test_data["churned"] = y_test

train_data.to_csv(
    split_dir / "train.csv",
    index=False
)

validation_data.to_csv(
    split_dir / "validation.csv",
    index=False
)

test_data.to_csv(
    split_dir / "test.csv",
    index=False
)

print("\nAll three datasets saved successfully!")

print("Saved location:", split_dir)
