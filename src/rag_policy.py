
import os
import glob
import pandas as pd
import chromadb

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. LOAD POLICY DOCUMENTS
# ==========================================

policy_folder = "data/policies"

policy_files = glob.glob(
    os.path.join(policy_folder, "*.txt")
)

if not policy_files:
    raise FileNotFoundError(
        "No policy text files found in data/policies"
    )

documents = []

for file_path in policy_files:

    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read()

    documents.append({
        "filename": os.path.basename(file_path),
        "content": content
    })

print("Policy documents loaded:", len(documents))


# ==========================================
# 2. SPLIT DOCUMENTS INTO CHUNKS
# ==========================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=60
)

chunks = []

for document in documents:

    pieces = splitter.split_text(document["content"])

    for index, piece in enumerate(pieces):

        chunks.append({
            "text": piece,
            "filename": document["filename"],
            "chunk_id": (
                f"{document['filename']}_{index}"
            )
        })

print("Total policy chunks:", len(chunks))


# ==========================================
# 3. LOAD EMBEDDING MODEL
# ==========================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# 4. CREATE IN-MEMORY CHROMADB
# ==========================================

client = chromadb.Client()

collection = client.create_collection(
    name="tataplay_policies",
    metadata={"hnsw:space": "cosine"}
)

texts = [chunk["text"] for chunk in chunks]

embeddings = embedding_model.encode(
    texts
).tolist()

collection.add(
    ids=[chunk["chunk_id"] for chunk in chunks],
    documents=texts,
    embeddings=embeddings,
    metadatas=[
        {"filename": chunk["filename"]}
        for chunk in chunks
    ]
)

print("ChromaDB collection created successfully.")


# ==========================================
# 5. RETRIEVE RELEVANT POLICY CHUNKS
# ==========================================

def retrieve_policy(question, top_k=3):

    query_embedding = embedding_model.encode(
        [question]
    ).tolist()

    result = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, len(chunks))
    )

    retrieved_texts = result["documents"][0]
    retrieved_metadata = result["metadatas"][0]
    distances = result["distances"][0]

    # Cosine distance to cosine similarity
    similarities = [
        1 - distance for distance in distances
    ]

    return (
        retrieved_texts,
        retrieved_metadata,
        similarities
    )


# ==========================================
# 6. LOAD EVALUATION QUESTIONS
# ==========================================

evaluation_file = "data/raw/policy_eval.csv"

evaluation = pd.read_csv(evaluation_file)

required_columns = [
    "question",
    "expected_file",
    "expected_fact"
]

for column in required_columns:
    if column not in evaluation.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

print("\nEvaluation questions:", len(evaluation))


# ==========================================
# 7. EVALUATE RETRIEVAL
# ==========================================

evaluation_results = []

for _, row in evaluation.iterrows():

    question = row["question"]

    expected_file = row["expected_file"]

    expected_fact = row["expected_fact"]

    retrieved_texts, metadata, similarities = (
        retrieve_policy(question, top_k=3)
    )

    top_file = metadata[0]["filename"]

    top_similarity = similarities[0]

    retrieved_files = [
        item["filename"]
        for item in metadata
    ]

    correct_file_in_top3 = (
        expected_file in retrieved_files
        if pd.notna(expected_file)
        else False
    )

    fact_found_in_top3 = (
        any(
            str(expected_fact).lower()
            in text.lower()
            for text in retrieved_texts
        )
        if pd.notna(expected_fact)
        else False
    )

    evaluation_results.append({
        "question": question,
        "expected_file": expected_file,
        "expected_fact": expected_fact,
        "top_file": top_file,
        "top_similarity": top_similarity,
        "retrieved_files": ", ".join(retrieved_files),
        "correct_file_in_top3": correct_file_in_top3,
        "fact_found_in_top3": fact_found_in_top3
    })


# ==========================================
# 8. DISPLAY RETRIEVAL METRICS
# ==========================================

results_df = pd.DataFrame(evaluation_results)

answerable = results_df[
    results_df["expected_file"].notna()
]

print("\n========== RETRIEVAL RESULTS ==========")

print(
    "Answerable questions:",
    len(answerable)
)

print(
    "Correct policy in top 3:",
    answerable["correct_file_in_top3"].sum(),
    "/",
    len(answerable)
)

print(
    "Expected fact found in top 3:",
    answerable["fact_found_in_top3"].sum(),
    "/",
    len(answerable)
)

print("\nTop similarity scores:")
print(
    results_df[
        ["question", "top_similarity", "expected_file"]
    ].to_string(index=False)
)


# ==========================================
# 9. SET SIMILARITY THRESHOLD
# ==========================================

answerable_scores = results_df.loc[
    results_df["expected_file"].notna(),
    "top_similarity"
]

unanswerable_scores = results_df.loc[
    results_df["expected_file"].isna(),
    "top_similarity"
]

print("\nAnswerable score range:")
print(
    answerable_scores.min(),
    "to",
    answerable_scores.max()
)

print("\nUnanswerable scores:")
print(unanswerable_scores.tolist())

# Initial threshold; adjust after inspecting scores
THRESHOLD = 0.32

print("\nSelected threshold:", THRESHOLD)


# ==========================================
# 10. ANSWER OR RETURN FALLBACK
# ==========================================

FALLBACK = (
    "I don't have enough information in the "
    "available Tata Play policies to answer that."
)

def answer_question(question):

    retrieved_texts, metadata, similarities = (
        retrieve_policy(question, top_k=3)
    )

    best_similarity = similarities[0]

    if best_similarity < THRESHOLD:

        return {
            "answer": FALLBACK,
            "status": "fallback",
            "similarity": best_similarity
        }

    context = "\n\n".join(retrieved_texts)

    # This task evaluates policy retrieval and grounding.
    # The retrieved context is returned for inspection.
    return {
        "answer": (
            "Retrieved policy context:\n" + context
        ),
        "status": "grounded",
        "similarity": best_similarity
    }


# ==========================================
# 11. TEST ALL QUESTIONS
# ==========================================

answer_results = []

for _, row in evaluation.iterrows():

    question = row["question"]

    result = answer_question(question)

    answer_results.append({
        "question": question,
        "expected_file": row["expected_file"],
        "expected_fact": row["expected_fact"],
        "answer": result["answer"],
        "status": result["status"],
        "similarity": result["similarity"]
    })


# ==========================================
# 12. SAVE FINAL RESULTS
# ==========================================

final_df = pd.DataFrame(answer_results)

os.makedirs("outputs", exist_ok=True)

final_df.to_csv(
    "outputs/rag_eval.csv",
    index=False
)

print("\n========== FINAL RAG RESULTS ==========")

print(
    final_df[
        ["question", "status", "similarity"]
    ].to_string(index=False)
)

print("\nSaved: outputs/rag_eval.csv")
