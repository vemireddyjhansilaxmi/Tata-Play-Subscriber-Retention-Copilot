
import os
import json
import pandas as pd
import mock_llm

from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from src.reliable_llm_client import call_llm


# 1. Define the structure of extracted ticket information

class TicketRecord(BaseModel):
    subscriber_id: str

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


# 2. Load the ticket dataset

tickets = pd.read_csv("data/raw/tickets.csv")

tickets["text"] = tickets["text"].fillna("").astype(str).str.strip()
tickets = tickets[tickets["text"] != ""].copy()

print("Total readable tickets:", len(tickets))


# 3. Create the system prompt

system_prompt = """
You are a Tata Play customer support ticket information extractor.

Extract the following fields from each ticket:

1. subscriber_id: Subscriber ID provided with the ticket.
2. category: Must be one of:
   billing, signal, plan_change, cancellation, other.
3. urgency: An integer from 1 to 5.
4. wants_refund: true or false.

Return ONLY a valid JSON object.

Do not include Markdown or explanations.

Example format:
{
    "subscriber_id": "SUB1001",
    "category": "billing",
    "urgency": 3,
    "wants_refund": false
}
"""


# 4. Convert model response into JSON

def extract_json(response):

    response = response.strip()

    # Remove Markdown code fences if present
    if response.startswith("```"):
        response = response.replace("```json", "")
        response = response.replace("```", "")
        response = response.strip()

    start = response.find("{")
    end = response.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No valid JSON object found.")

    return json.loads(response[start:end + 1])


# 5. Extract and validate one ticket

def process_ticket(ticket_id, subscriber_id, ticket_text):

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": (
                f"Subscriber ID: {subscriber_id}\n"
                f"Customer ticket: {ticket_text}"
            )
        }
    ]

    # Initial attempt + maximum 2 retries
    for attempt in range(1, 4):

        try:
            response = call_llm(
                messages,
                max_tokens=200,
                max_retries=3
            )

            extracted_data = extract_json(response)

            # Validate extracted fields using Pydantic
            record = TicketRecord(**extracted_data)

            return {
                "ticket_id": ticket_id,
                "status": "valid",
                "attempts": attempt,
                "extraction": record.dict(),
                "error": None
            }

        except (ValidationError, ValueError, json.JSONDecodeError) as error:

            error_message = str(error)

            print(
                f"Ticket {ticket_id}: "
                f"Validation failed on attempt {attempt}"
            )

            if attempt < 3:

                messages.append({
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: "
                        f"{error_message}\n"
                        "Correct the previous response and return "
                        "only a valid JSON object."
                    )
                })

            else:

                return {
                    "ticket_id": ticket_id,
                    "status": "manual_review",
                    "attempts": attempt,
                    "extraction": None,
                    "error": error_message
                }

        except Exception as error:

            return {
                "ticket_id": ticket_id,
                "status": "manual_review",
                "attempts": attempt,
                "extraction": None,
                "error": str(error)
            }


# 6. Count rate-limit responses from the mock client

original_post = mock_llm.post
rate_limit_count = 0


def tracking_post(*args, **kwargs):

    global rate_limit_count

    response = original_post(*args, **kwargs)

    if response.status_code == 429:
        rate_limit_count += 1

    return response


mock_llm.post = tracking_post


# 7. Run extraction for all tickets

if os.getenv("LLM_MODE", "mock").lower() == "live":
    raise RuntimeError(
        "Run this capstone task in mock mode, not live mode."
    )

mock_llm.reset()
rate_limit_count = 0

results = []

for _, row in tickets.iterrows():

    result = process_ticket(
        row["ticket_id"],
        row["subscriber_id"],
        row["text"]
    )

    results.append(result)


# 8. Calculate results

valid_count = sum(
    result["status"] == "valid"
    for result in results
)

manual_count = sum(
    result["status"] == "manual_review"
    for result in results
)

first_attempt_failures = sum(
    result["attempts"] > 1
    for result in results
)

recovered_after_retry = sum(
    result["status"] == "valid" and result["attempts"] > 1
    for result in results
)


# 9. Save results as JSON Lines

os.makedirs("outputs", exist_ok=True)

output_file = "outputs/ticket_extractions.jsonl"

with open(output_file, "w", encoding="utf-8") as file:

    for result in results:
        file.write(json.dumps(result) + "\n")


# 10. Display final summary

print("\n========== TASK 3 RESULTS ==========")

print("Total tickets:", len(results))
print("Valid extractions:", valid_count)
print("First-attempt validation failures:", first_attempt_failures)
print("Recovered after retry:", recovered_after_retry)
print("Manual review:", manual_count)
print("Recovered rate limits:", rate_limit_count)

print("\nOutput saved:", output_file)
