from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
VECTOR_STORE = PROJECT_ROOT / "vector_store"
REPORTS = PROJECT_ROOT / "reports"
ASSETS = REPORTS / "assets"

RAW_COMPLAINTS = DATA_RAW / "cfpb_complaints_sample.csv"
FILTERED_COMPLAINTS = DATA_PROCESSED / "filtered_complaints.csv"
EDA_SUMMARY = DATA_PROCESSED / "eda_summary.json"
CHUNKS_FILE = DATA_PROCESSED / "complaint_chunks.csv"
EVALUATION_FILE = DATA_PROCESSED / "evaluation_results.csv"
VECTOR_INDEX = VECTOR_STORE / "hashed_vector_index.npz"
VECTOR_METADATA = VECTOR_STORE / "metadata.csv"

TARGET_PRODUCTS = {
    "Credit card": "Credit Card",
    "Credit card or prepaid card": "Credit Card",
    "Payday loan, title loan, personal loan, or advance loan": "Personal Loan",
    "Checking or savings account": "Savings Account",
    "Money transfer, virtual currency, or money service": "Money Transfer",
}

CFPB_API_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
