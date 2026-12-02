
import sqlite3
import pandas as pd

# Connect to the database
conn = sqlite3.connect("data/tataplay.db")

# Read SQL queries
with open("sql/queries.sql", "r") as file:
    sql_text = file.read()

# Separate the four SQL queries
queries = [
    q.strip()
    for q in sql_text.split(";")
    if q.strip()
]

# Execute each query
for i, query in enumerate(queries, start=1):
    print("\n" + "=" * 50)
    print(f"QUERY {i} RESULT")
    print("=" * 50)

    result = pd.read_sql_query(query, conn)
    print(result.to_string(index=False))

conn.close()
