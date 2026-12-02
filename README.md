# Tata Play Subscriber Retention & Support Copilot

## 1. Project Overview

The Tata Play Subscriber Retention & Support Copilot is an AI-driven project designed to improve customer support and reduce subscriber churn.

The system uses machine learning, natural language processing, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs) to analyze subscriber data, classify customer support tickets, extract important ticket information, retrieve policy-related answers, and generate personalized retention recommendations.

## 2. Project Objectives

- Predict subscribers who are likely to discontinue their service.
- Identify high-risk subscribers using churn prediction.
- Classify customer support tickets automatically.
- Extract structured information from customer complaints.
- Retrieve relevant information from company policy documents.
- Generate personalized retention recommendations.
- Support customer service teams with data-driven insights.

## 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- SQLite
- Sentence Transformers
- ChromaDB
- LangChain Text Splitters
- Pydantic
- Joblib
- Large Language Models (LLMs)
- Git and GitHub

## 4. Project Structure

```text
tataplay/
│
├── data/
│   ├── raw/
│   ├── cleaned/
│   ├── splits/
│   └── policies/
│
├── outputs/
│   ├── churn_model.joblib
│   ├── retention_priority.csv
│   ├── rag_eval.csv
│   ├── ticket_classification.csv
│   └── retention_briefs.jsonl
│
├── src/
│   ├── data cleaning scripts
│   ├── feature engineering
│   ├── churn prediction
│   ├── ticket classification
│   ├── ticket extraction
│   ├── policy retrieval
│   └── retention brief generation
│
├── mock_llm.py
├── reliable_llm_client.py
├── requirements.txt
└── README.md
```

## 5. Implementation

### Part A – Data Understanding and Preparation

- Explored the subscriber, recharge, and plan datasets.
- Inspected data quality and identified missing or inconsistent values.
- Performed data cleaning and preparation.
- Stored the project data in SQLite.

### Part B – Churn Prediction and Revenue Analysis

- Performed feature engineering using subscriber and recharge information.
- Trained and compared machine learning models.
- Applied hyperparameter tuning and threshold optimization.
- Evaluated model performance using validation and test datasets.
- Generated subscriber churn probabilities and retention priorities.
- Analyzed revenue at risk.

### Part C – Customer Segmentation and Support Analytics

- Performed customer segmentation using clustering.
- Analyzed subscriber groups and their characteristics.
- Developed customer support analytics.
- Prepared outputs for retention and support decision-making.

### Part D – AI-Powered Support and Retention Copilot

**Task 1: Reliable LLM Client**
- Implemented retry handling and rate-limit management.
- Supported mock and live LLM configurations.

**Task 2: Ticket Classification**
- Classified 150 customer support tickets.
- Few-shot classification achieved 96.67% accuracy on the evaluated dataset.

**Task 3: Structured Ticket Extraction**
- Used Pydantic to validate extracted ticket information.
- Implemented retry handling and manual-review support.

**Task 4: Policy Assistant**
- Retrieved relevant information from policy documents.
- Evaluated 12 answerable policy questions and 4 unanswerable questions.
- Achieved 12/12 policy retrieval and 4/4 unanswerable fallback results in the current evaluation.

**Task 5: Retention Brief Generation**
- Selected the top 15 priority subscribers.
- Retrieved relevant retention policy information.
- Generated personalized retention recommendations.
- Validated 15 JSON retention briefs using Pydantic.

## 6. Current Results

| Component | Result |
|---|---|
| Subscribers analyzed | 2,400 |
| Recharge records analyzed | 12,985 |
| Support tickets classified | 150 |
| Few-shot classification accuracy | 96.67% |
| Policy retrieval | 12/12 |
| Unanswerable fallback | 4/4 |
| Retention briefs generated | 15 |

## 7. How to Run the Project

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd tataplay
```

### Step 2: Install dependencies

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### Step 3: Configure environment variables

Create a `.env` file when using the live LLM configuration.

Keep API keys private. Do not upload `.env` to GitHub.

### Step 4: Run the project

Execute the required scripts from the project root using Python.

For example:

```bash
python src/retention_briefs.py
```

## 8. Limitations and Next Steps

- Complete additional RAG evaluation for different chunk sizes.
- Compare grounded and ungrounded policy responses.
- Verify the 180-day retention-offer eligibility before approving offers.
- Integrate retention-desk approval and offer logging.
- Investigate minor differences between saved and recalculated churn probabilities.
- Improve multi-intent ticket classification.
- Develop a user-friendly dashboard for customer support teams.

## 9. Conclusion

The Tata Play Subscriber Retention & Support Copilot combines machine learning and AI-based automation to support subscriber churn prediction, customer service ticket processing, policy information retrieval, and personalized retention recommendations.

The project demonstrates how data-driven analytics and AI technologies can help improve customer support efficiency and support proactive subscriber retention.

## 10. Author

Developed as a capstone project.

