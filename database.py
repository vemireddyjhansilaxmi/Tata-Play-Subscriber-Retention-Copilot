import sqlite3
import pandas as pd
import os
from pathlib import Path

project_dir = Path(r"C:\Users\vemir\OneDrive\Desktop\tataplay")
cleaned_dir = project_dir / "data" / "cleaned"

# Step 1: Load cleaned CSV files
subscribers = pd.read_csv(cleaned_dir / "subscribers_cleaned.csv")
recharges = pd.read_csv(cleaned_dir / "recharges_cleaned.csv")
plans = pd.read_csv(cleaned_dir / "plans_cleaned.csv")

# Step 2: Connect to SQLite database
database_path = project_dir / "data" / "tataplay.db"
database_path.parent.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(database_path)

# Step 3: Create three database tables
subscribers.to_sql(
    "subscribers",
    conn,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    conn,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    conn,
    if_exists="replace",
    index=False
)

print("All three tables created successfully!")

# Step 4: Verify tables
tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table'",
    conn
)

print("\nTables in database:")
print(tables)

# Step 5: Show row counts
for table in ["subscribers", "recharges", "plans"]:
    count = pd.read_sql_query(
        f"SELECT COUNT(*) AS total FROM {table}",
        conn
    )
    print(f"{table}: {count.iloc[0, 0]} rows")

conn.close()
