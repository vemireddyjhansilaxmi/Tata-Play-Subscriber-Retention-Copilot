
import json
import sqlite3
import sys
from pathlib import Path

# Add main project folder to Python import path
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

import joblib
import numpy as np
import pandas as pd
import mock_llm

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.metrics.pairwise import cosine_similarity

from pydantic import BaseModel, ValidationError
from typing import Literal

# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DB_PATH = BASE_DIR / "data" / "tataplay.db"
OUTPUT_DIR = BASE_DIR / "outputs"
POLICY_DIR = BASE_DIR / "data" / "policies"

PRIORITY_FILE = OUTPUT_DIR / "retention_priority.csv"
MODEL_FILE = OUTPUT_DIR / "churn_model.joblib"

OUTPUT_FILE = OUTPUT_DIR / "retention_briefs.jsonl"

OBSERVATION_DATE = pd.Timestamp("2026-03-31")
START_DATE = pd.Timestamp("2025-10-01")

EXCLUDED_COLUMNS = [
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. PYDANTIC VALIDATION MODEL
# --------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# --------------------------------------------------
# 3. LOAD SUBSCRIBERS AND RECHARGES FROM SQLITE
# --------------------------------------------------

def load_database_data():

    conn = sqlite3.connect(DB_PATH)

    subscribers = pd.read_sql_query(
        "SELECT * FROM subscribers",
        conn
    )

    recharges = pd.read_sql_query(
        "SELECT * FROM recharges",
        conn
    )

    plans = pd.read_sql_query(
        "SELECT * FROM plans",
        conn
    )

    conn.close()

    print("Subscribers loaded:", subscribers.shape)
    print("Recharges loaded:", recharges.shape)
    print("Plans loaded:", plans.shape)

    return subscribers, recharges, plans


# --------------------------------------------------
# 4. REBUILD PART B FEATURES
# --------------------------------------------------

def build_features(subscribers, recharges):

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    recharges["status"] = (
        recharges["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    six_month_data = recharges[
        (recharges["recharge_date"] >= START_DATE) &
        (recharges["recharge_date"] <
         OBSERVATION_DATE + pd.Timedelta(days=1))
    ].copy()

    success_data = six_month_data[
        six_month_data["status"] == "success"
    ]

    failed_data = six_month_data[
        six_month_data["status"] == "failed"
    ]

    success_count = (
        success_data.groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_count = (
        failed_data.groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    last_success = (
        success_data.groupby("subscriber_id")["recharge_date"]
        .max()
        .rename("last_success_date")
    )

    features = pd.concat(
        [success_count, failed_count, last_success],
        axis=1
    )

    features["recency_days"] = (
        OBSERVATION_DATE - features["last_success_date"]
    ).dt.days

    features = features.drop(
        columns=["last_success_date"]
    )

    modeling_data = subscribers.merge(
        features,
        on="subscriber_id",
        how="left"
    )

    modeling_data["n_success_6m"] = (
        modeling_data["n_success_6m"]
        .fillna(0)
        .astype(int)
    )

    modeling_data["n_failed_6m"] = (
        modeling_data["n_failed_6m"]
        .fillna(0)
        .astype(int)
    )

    return modeling_data, six_month_data


# --------------------------------------------------
# 5. LOAD SAVED MODEL AND PREDICT CHURN PROBABILITY
# --------------------------------------------------

def score_subscribers(modeling_data):

    model = joblib.load(MODEL_FILE)

    X = modeling_data.drop(
        columns=EXCLUDED_COLUMNS,
        errors="ignore"
    )

    # Preserve the feature order used when the model was trained.
    if hasattr(model, "feature_names_in_"):
        expected_columns = list(model.feature_names_in_)

        missing = [
            col for col in expected_columns
            if col not in X.columns
        ]

        if missing:
            raise ValueError(
                f"Missing model input columns: {missing}"
            )

        X = X[expected_columns]

    probabilities = model.predict_proba(X)[:, 1]

    scored = modeling_data[
        ["subscriber_id"]
    ].copy()

    scored["model_churn_probability"] = probabilities

    return scored


# --------------------------------------------------
# 6. LOAD THE TOP 15 PRIORITY SUBSCRIBERS
# --------------------------------------------------

def load_priority_subscribers():

    priority = pd.read_csv(PRIORITY_FILE)

    priority = priority.sort_values(
        "priority_rank"
    ).head(15)

    print("\nPriority subscriber count:", len(priority))

    return priority


# --------------------------------------------------
# 7. PREPARE POLICY DOCUMENTS AND RETRIEVAL
# --------------------------------------------------

def load_policy_chunks():

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=60
    )

    chunks = []

    for file_path in sorted(POLICY_DIR.glob("*.txt")):

        text = file_path.read_text(
            encoding="utf-8"
        )

        file_chunks = splitter.split_text(text)

        for chunk in file_chunks:
            chunks.append({
                "source": file_path.name,
                "text": chunk
            })

    if not chunks:
        raise ValueError("No policy documents were found.")

    print("Policy chunks loaded:", len(chunks))

    return chunks


def retrieve_top_policy_chunks(
    question,
    chunks,
    embedding_model,
    top_k=3
):

    documents = [
        item["text"] for item in chunks
    ]

    embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True
    )

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )

    similarities = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    best_indices = np.argsort(
        similarities
    )[::-1][:top_k]

    retrieved = []

    for index in best_indices:

        item = chunks[index]

        retrieved.append(
            f"[{item['source']}]\n{item['text']}"
        )

    return retrieved


# --------------------------------------------------
# 8. GENERATE AND VALIDATE A RETENTION BRIEF
# --------------------------------------------------

def generate_brief(
    subscriber,
    risk_band,
    failed_count,
    policy_context
):

    subscriber_id = str(
        subscriber["subscriber_id"]
    )

    tenure = int(
        subscriber["tenure_months"]
    )

    probability = float(
        subscriber["churn_probability"]
    )

    # The mock LLM expects these exact fact labels.
    user_prompt = f"""
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure}
failed_recharges_6m: {failed_count}
churn_probability: {probability:.4f}

POLICY CONTEXT:
{policy_context}
"""

    system_prompt = """
You are a RETENTION BRIEF assistant.

Use only the supplied policy context.
Return valid JSON only.

Your response must contain:
subscriber_id
risk_band
recommended_action
policy_source

Do not claim an offer is approved.
The recommended action is a proposal subject to
eligibility verification and retention-desk approval.
"""

    from reliable_llm_client import call_llm

    response_text = call_llm(
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        max_tokens=300
    )

    try:
        parsed = json.loads(response_text)

        validated = RetentionBrief(**parsed)

    except (json.JSONDecodeError, ValidationError) as error:

        raise ValueError(
            f"Invalid retention brief for {subscriber_id}: "
            f"{error}\nLLM response: {response_text}"
        )

    if validated.subscriber_id != subscriber_id:
        raise ValueError(
            f"Subscriber ID mismatch for {subscriber_id}"
        )

    if validated.risk_band != risk_band:
        raise ValueError(
            f"Risk band mismatch for {subscriber_id}"
        )

    return validated.model_dump() if hasattr(
        validated, "model_dump"
    ) else validated.dict()


# --------------------------------------------------
# 9. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\nPART D - TASK 5: RETENTION BRIEF GENERATION")
    print("=" * 60)

    # Load source data
    subscribers, recharges, plans = load_database_data()

    # Rebuild Part B features
    modeling_data, six_month_data = build_features(
        subscribers,
        recharges
    )

    # Load priority list
    priority = load_priority_subscribers()

    # Load model and score subscribers
    model_scores = score_subscribers(modeling_data)

    # Compare model predictions with saved priority scores
    comparison = priority.merge(
        model_scores,
        on="subscriber_id",
        how="left"
    )

    comparison["probability_difference"] = (
        comparison["churn_probability"] -
        comparison["model_churn_probability"]
    ).abs()

    print("\nMODEL PROBABILITY CHECK")
    print(
        comparison[
            [
                "subscriber_id",
                "churn_probability",
                "model_churn_probability",
                "probability_difference"
            ]
        ].to_string(index=False)
    )

    print(
        "\nMaximum probability difference:",
        comparison["probability_difference"].max()
    )

    # Prepare subscriber and plan information
    subscriber_details = modeling_data.merge(
        plans,
        on="plan_id",
        how="left"
    )

    # Attach failed recharge counts and model probabilities
    working = priority.merge(
        subscriber_details,
        on="subscriber_id",
        how="left",
        suffixes=("_priority", "")
    )

    working = working.merge(
        model_scores,
        on="subscriber_id",
        how="left"
    )

    if working["model_churn_probability"].isna().any():
        raise ValueError(
            "Some priority subscribers could not be scored."
        )

    # Use the saved priority probability for the requested
    # risk-band decision, and retain the model score for auditing.
    working["churn_probability"] = (
        working["churn_probability"]
    )

    # Risk bands
    def get_risk_band(probability):

        if probability >= 0.40:
            return "High"

        elif probability >= 0.20:
            return "Medium"

        return "Low"

    working["risk_band"] = (
        working["churn_probability"].apply(get_risk_band)
    )

    # Load policy documents and embedding model
    chunks = load_policy_chunks()

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    # Load the retention policy for eligibility rules.
    retention_policy_path = (
        POLICY_DIR / "retention_offers_policy.txt"
    )

    retention_policy = retention_policy_path.read_text(
        encoding="utf-8"
    )

    # Start reproducible mock LLM run
    mock_llm.reset()

    results = []

    print("\nGENERATING RETENTION BRIEFS")
    print("-" * 60)

    for _, row in working.iterrows():

        subscriber_id = str(row["subscriber_id"])

        probability = float(
            row["churn_probability"]
        )

        risk_band = row["risk_band"]

        tenure = int(row["tenure_months"])

        # Count failed recharges in the same six-month window.
        failed_count = int(
            (
                (six_month_data["subscriber_id"] == subscriber_id) &
                (six_month_data["status"] == "failed")
            ).sum()
        )

        # Create a query relevant to the subscriber's situation.
        question = (
            f"Retention offer eligibility for a {risk_band} risk "
            f"subscriber with {tenure} months tenure and "
            f"{failed_count} failed recharges in six months. "
            f"Auto-renew setup call, 7 day grace extension, "
            f"15 percent loyalty discount, free add-on pack."
        )

        top_chunks = retrieve_top_policy_chunks(
            question,
            chunks,
            embedding_model,
            top_k=3
        )

        # Include the complete offer policy so the exact offer
        # wording is available to the mock and the reviewer.
        policy_context = "\n\n".join(top_chunks)

        policy_context += (
            "\n\n[retention_offers_policy.txt]\n"
            + retention_policy
        )

        subscriber_info = row.to_dict()

        brief = generate_brief(
            subscriber_info,
            risk_band,
            failed_count,
            policy_context
        )

        # Check whether the offer is subject to further review.
        if risk_band == "High" and failed_count >= 3:
            offer_rule = (
                "Auto-renew setup call and 7-day grace extension"
            )
        elif risk_band == "High" and tenure >= 12:
            offer_rule = (
                "15% loyalty discount on next 3 recharges"
            )
        elif risk_band == "High":
            offer_rule = (
                "Free add-on pack for 2 months"
            )
        else:
            offer_rule = "No retention offer"

        # Add supporting business and audit information.
        result = {
            **brief,
            "priority_rank": int(row["priority_rank"]),
            "churn_probability": round(probability, 4),
            "model_churn_probability": round(
                float(row["model_churn_probability"]), 4
            ),
            "risk_band": risk_band,
            "tenure_months": tenure,
            "failed_recharges_6m": failed_count,
            "city": str(row["city"]),
            "plan_name": str(row.get("plan_name", "")),
            "monthly_recharge_inr": float(
                row["monthly_recharge_inr"]
            ),
            "offer_rule_check": offer_rule,
            "offer_eligibility": (
                "Pending verification: check whether an offer "
                "was accepted in the last 180 days."
            ),
            "approval_status": (
                "Pending retention desk approval."
            ),
            "logging_requirement": (
                "Log subscriber ID, offer type and reason "
                "after approval."
            )
        }

        results.append(result)

        print(
            f"{row['priority_rank']}. {subscriber_id} | "
            f"{risk_band} | {offer_rule}"
        )

    # Save JSONL output
    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    print("\n" + "=" * 60)
    print("RETENTION BRIEF GENERATION COMPLETED")
    print("Briefs generated:", len(results))
    print("Output file:", OUTPUT_FILE)
    print("Mock LLM calls:", mock_llm._state["calls"])
    print("=" * 60)


if __name__ == "__main__":
    main()
