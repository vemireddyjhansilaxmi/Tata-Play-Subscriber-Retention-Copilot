
import pandas as pd

tickets = pd.read_csv("data/raw/tickets.csv")
examples = pd.read_csv("data/raw/few_shot_examples.csv")

print("\n========== TICKETS DATASET ==========")
print("Shape:", tickets.shape)
print("Columns:", tickets.columns.tolist())
print("\nFirst 5 tickets:")
print(tickets.head().to_string(index=False))

print("\n========== FEW-SHOT EXAMPLES ==========")
print("Shape:", examples.shape)
print("Columns:", examples.columns.tolist())
print("\nExamples:")
print(examples.head(15).to_string(index=False))
