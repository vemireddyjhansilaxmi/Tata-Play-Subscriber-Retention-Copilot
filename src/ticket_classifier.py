
import sys
from pathlib import Path

import pandas as pd

# Make the main project folder available for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm
from reliable_llm_client import call_llm


# --------------------------------------------------
# 1. LOAD DATASETS
# --------------------------------------------------

tickets_path = PROJECT_ROOT / "data" / "raw" / "tickets.csv"
examples_path = PROJECT_ROOT / "data" / "raw" / "few_shot_examples.csv"

tickets = pd.read_csv(tickets_path)
examples = pd.read_csv(examples_path)

# Remove only unreadable tickets marked with ...
tickets = tickets[
    tickets["text"].notna()
    & (tickets["text"].str.strip() != "")
    & (tickets["text"].str.strip() != "...")
].copy()

print("Readable tickets:", len(tickets))
print("Few-shot examples:", len(examples))


# --------------------------------------------------
# 2. DEFINE THREE SYSTEM PROMPTS
# --------------------------------------------------

weak_prompt = """
You are a helpful assistant.
Read the customer support ticket and classify it.
"""

strong_prompt = """
You are a TICKET CLASSIFIER.

Your task is to classify the customer's support ticket
into exactly one of these four categories:

billing
signal
plan_change
cancellation

Choose the category that best represents the customer's issue.

Reply with only the label.
Do not provide an explanation or additional text.
"""

# Add the 13 examples to the strong prompt
example_text = ""

for _, row in examples.iterrows():
    example_text += (
        f"Ticket: {row['text']}\n"
        f"Label: {row['label']}\n"
    )

few_shot_prompt = strong_prompt + """

Use the following labelled examples to guide your classification:

""" + example_text


# --------------------------------------------------
# 3. CLASSIFICATION FUNCTION
# --------------------------------------------------

def classify_ticket(system_prompt, ticket_text):

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    response = call_llm(messages)

    return response.strip().lower()


# --------------------------------------------------
# 4. RUN WEAK PROMPT
# --------------------------------------------------

print("\nRunning weak prompt...")

mock_llm.reset()

weak_predictions = []

for _, row in tickets.iterrows():

    prediction = classify_ticket(
        weak_prompt,
        row["text"]
    )

    weak_predictions.append(prediction)


# --------------------------------------------------
# 5. RUN STRONG ZERO-SHOT PROMPT
# --------------------------------------------------

print("\nRunning strong zero-shot prompt...")

mock_llm.reset()

zero_shot_predictions = []

for _, row in tickets.iterrows():

    prediction = classify_ticket(
        strong_prompt,
        row["text"]
    )

    zero_shot_predictions.append(prediction)


# --------------------------------------------------
# 6. RUN FEW-SHOT PROMPT
# --------------------------------------------------

print("\nRunning few-shot prompt...")

mock_llm.reset()

few_shot_predictions = []

for _, row in tickets.iterrows():

    prediction = classify_ticket(
        few_shot_prompt,
        row["text"]
    )

    few_shot_predictions.append(prediction)


# --------------------------------------------------
# 7. EVALUATE RESULTS
# --------------------------------------------------

valid_labels = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}


def evaluate(name, predictions):

    valid_count = sum(
        prediction in valid_labels
        for prediction in predictions
    )

    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions,
            tickets["true_category"]
        )
    )

    accuracy = correct_count / len(tickets) * 100

    print(f"\n{name} Results")
    print("-------------------------")
    print("Valid labels:", valid_count, "/", len(tickets))
    print("Correct predictions:", correct_count, "/", len(tickets))
    print("Accuracy:", round(accuracy, 2), "%")


evaluate("WEAK PROMPT", weak_predictions)

evaluate(
    "STRONG ZERO-SHOT PROMPT",
    zero_shot_predictions
)

evaluate(
    "FEW-SHOT PROMPT",
    few_shot_predictions
)


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

tickets["weak_prediction"] = weak_predictions
tickets["zero_shot_prediction"] = zero_shot_predictions
tickets["few_shot_prediction"] = few_shot_predictions

output_folder = PROJECT_ROOT / "outputs"
output_folder.mkdir(exist_ok=True)

output_path = output_folder / "ticket_classification.csv"

tickets.to_csv(output_path, index=False)

print("\nResults saved successfully:")
print(output_path)


# --------------------------------------------------
# 9. DISPLAY INCORRECT FEW-SHOT PREDICTIONS
# --------------------------------------------------

incorrect = tickets[
    tickets["few_shot_prediction"]
    != tickets["true_category"]
]

print("\nIncorrect few-shot predictions:")
print(
    incorrect[
        ["ticket_id", "text", "true_category", "few_shot_prediction"]
    ].to_string(index=False)
)

print("\nTASK 2 COMPLETED!")
