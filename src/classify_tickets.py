
import os
import pandas as pd
import mock_llm

from src.reliable_llm_client import call_llm

# --------------------------------------------------
# 1. LOAD DATASETS
# --------------------------------------------------

tickets = pd.read_csv("data/raw/tickets.csv")
examples = pd.read_csv("data/raw/few_shot_examples.csv")

LABELS = ["billing", "signal", "plan_change", "cancellation"]

# Keep rows that contain readable ticket text
tickets["text"] = tickets["text"].fillna("").astype(str).str.strip()
readable_tickets = tickets[tickets["text"] != ""].copy()

print("Total tickets:", len(tickets))
print("Readable tickets:", len(readable_tickets))

if len(readable_tickets) != 150:
    raise ValueError(
        f"Expected 150 tickets in your generated dataset, "
        f"but found {len(readable_tickets)}."
    )

print("All 150 valid tickets will be classified.")

if len(examples) != 13:
    raise ValueError(
        f"Expected 13 few-shot examples, found {len(examples)}."
    )

# Check actual labels
print("\nActual ticket labels:")
print(readable_tickets["true_category"].value_counts())

# --------------------------------------------------
# 2. PROMPT DEFINITIONS
# --------------------------------------------------

# Weak prompt: intentionally vague
weak_system = """
You are a helpful customer support assistant.
Read the customer's message and help them.
"""

# Strong zero-shot prompt
strong_system = """
You are a TICKET CLASSIFIER for Tata Play customer support.

Your task is to classify each customer ticket into exactly
one of these four labels:

billing
signal
plan_change
cancellation

Return only the label.
Do not provide explanations or additional words.
"""

# Few-shot prompt: strong prompt plus 13 examples
example_text = ""

for _, row in examples.iterrows():
    example_text += (
        f"Ticket: {row['text']}\n"
        f"Label: {row['label']}\n\n"
    )

few_shot_system = f"""
You are a TICKET CLASSIFIER for Tata Play customer support.

Your task is to classify each customer ticket into exactly
one of these four labels:

billing
signal
plan_change
cancellation

Study these labelled examples:

{example_text}

Return only the label.
Do not provide explanations or additional words.
"""

# --------------------------------------------------
# 3. TRACK RATE LIMIT RESPONSES
# --------------------------------------------------

original_post = mock_llm.post
rate_limit_count = 0


def tracking_post(*args, **kwargs):
    global rate_limit_count

    response = original_post(*args, **kwargs)

    if response.status_code == 429:
        rate_limit_count += 1

    return response


mock_llm.post = tracking_post


# --------------------------------------------------
# 4. FUNCTION TO CLASSIFY ONE TICKET
# --------------------------------------------------

def classify_ticket(system_prompt, ticket_text):

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": f"Classify this ticket:\n{ticket_text}"
        }
    ]

    response = call_llm(
        messages,
        max_tokens=50,
        max_retries=3
    )

    return response.strip().lower()


# --------------------------------------------------
# 5. RUN ONE COMPLETE PROMPT EXPERIMENT
# --------------------------------------------------

def run_experiment(prompt_name, system_prompt):

    global rate_limit_count

    print(f"\nRunning {prompt_name}...")

    # Reset mock call counter and rate-limit count
    mock_llm.reset()
    rate_limit_count = 0

    predictions = []

    for index, row in readable_tickets.iterrows():

        try:
            prediction = classify_ticket(
                system_prompt,
                row["text"]
            )

        except Exception as error:
            print(
                f"Error for ticket {row['ticket_id']}: {error}"
            )
            prediction = "error"

        predictions.append(prediction)

    recovered_rate_limits = rate_limit_count

    # Count valid predictions
    valid_predictions = [
        prediction
        for prediction in predictions
        if prediction in LABELS
    ]

    valid_count = len(valid_predictions)

    # Accuracy is calculated only for valid predictions
    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions,
            readable_tickets["true_category"]
        )
        if prediction in LABELS
    )

    accuracy = (
        correct_count / valid_count * 100
        if valid_count > 0
        else None
    )

    print("\nResults for", prompt_name)
    print("Valid predictions:", valid_count, "/", len(predictions))
    print("Correct predictions:", correct_count)
    print("Accuracy:", accuracy)
    print("Recovered rate limits:", recovered_rate_limits)

    return predictions, {
        "prompt": prompt_name,
        "valid_predictions": valid_count,
        "correct_predictions": correct_count,
        "accuracy_percent": accuracy,
        "recovered_rate_limits": recovered_rate_limits
    }


# --------------------------------------------------
# 6. RUN ALL THREE EXPERIMENTS
# --------------------------------------------------

if os.getenv("LLM_MODE", "mock").lower() == "live":
    raise RuntimeError(
        "This capstone experiment should use mock mode. "
        "Set LLM_MODE=mock before running."
    )

weak_predictions, weak_metrics = run_experiment(
    "Weak Prompt",
    weak_system
)

zero_predictions, zero_metrics = run_experiment(
    "Strong Zero-Shot Prompt",
    strong_system
)

few_predictions, few_metrics = run_experiment(
    "Few-Shot Prompt",
    few_shot_system
)


# --------------------------------------------------
# 7. SAVE CLASSIFICATION RESULTS
# --------------------------------------------------

results = readable_tickets[
    ["ticket_id", "subscriber_id", "text", "true_category"]
].copy()

results["weak_prediction"] = weak_predictions
results["zero_shot_prediction"] = zero_predictions
results["few_shot_prediction"] = few_predictions

os.makedirs("outputs", exist_ok=True)

results.to_csv(
    "outputs/ticket_classification.csv",
    index=False
)

print("\nClassification file saved:")
print("outputs/ticket_classification.csv")


# --------------------------------------------------
# 8. SAVE EXPERIMENT SUMMARY
# --------------------------------------------------

summary = pd.DataFrame([
    weak_metrics,
    zero_metrics,
    few_metrics
])

summary.to_csv(
    "outputs/ticket_classification_summary.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(summary.to_string(index=False))

print("\nSummary saved:")
print("outputs/ticket_classification_summary.csv")
