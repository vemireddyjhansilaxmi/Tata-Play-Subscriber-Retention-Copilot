import pandas as pd


subscribers = pd.read_csv(
    r"C:\Users\vemir\OneDrive\Desktop\tataplay\data\raw\subscribers.csv"
)
recharges = pd.read_csv(
    r"C:\Users\vemir\OneDrive\Desktop\tataplay\data\raw\recharges.csv"
)


def audit_data(df, name):
    """Print a concise data-quality audit for a pandas DataFrame."""
    missing = df.isnull().sum()
    missing_percentage = (missing / len(df) * 100) if len(df) else missing * 0
    duplicates = df.duplicated().sum()

    print(f"Audit for {name}:\n")
    print("Missing values:\n", missing)
    print("Percentage of missing values:\n", missing_percentage)
    print("Duplicate entries:", duplicates)
    print("Duplicate rows:\n", df[df.duplicated()])
    print("Data types:\n", df.dtypes)


audit_data(subscribers, "Subscribers")
audit_data(recharges, "Recharges")