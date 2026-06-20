import json
import re

import pandas as pd

from config import (
    DATA_PROCESSED,
    EDA_SUMMARY,
    FILTERED_COMPLAINTS,
    FILTERED_COMPLAINTS_COMPAT,
    RAW_COMPLAINTS,
)


BOILERPLATE_PATTERNS = [
    r"i am writing to file a complaint",
    r"i am filing this complaint",
    r"please investigate",
    r"to whom it may concern",
]

TARGET_CATEGORIES = {"Credit Card", "Personal Loan", "Savings Account", "Money Transfer"}
REQUIRED_COLUMNS = {
    "complaint_id",
    "product",
    "product_category",
    "issue",
    "company",
    "date_received",
    "complaint_what_happened",
}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"x{2,}", " ", text)
    for pattern in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[^a-z0-9\s.,;:!?$%-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", str(text)))


def summarize(df: pd.DataFrame) -> dict:
    narrative_present = df["complaint_what_happened"].fillna("").str.strip().ne("")
    raw_word_counts = df.loc[narrative_present, "complaint_what_happened"].map(word_count)
    product_counts = df["product_category"].value_counts().to_dict()
    issue_counts = df["issue"].value_counts().head(10).to_dict()

    summary = {
        "raw_records": int(len(df)),
        "records_with_narratives": int(narrative_present.sum()),
        "records_without_narratives": int((~narrative_present).sum()),
        "product_counts": {k: int(v) for k, v in product_counts.items()},
        "top_issues": {k: int(v) for k, v in issue_counts.items()},
        "narrative_word_count": {
            "min": int(raw_word_counts.min()),
            "median": float(raw_word_counts.median()),
            "mean": float(raw_word_counts.mean()),
            "p90": float(raw_word_counts.quantile(0.90)),
            "max": int(raw_word_counts.max()),
        },
    }
    return summary


def validate_input(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required raw complaint columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Raw complaint dataset is empty.")


def preprocess() -> pd.DataFrame:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    if not RAW_COMPLAINTS.exists():
        raise FileNotFoundError(f"Raw complaints file not found: {RAW_COMPLAINTS}")
    df = pd.read_csv(RAW_COMPLAINTS)
    validate_input(df)
    raw_summary = summarize(df)
    df = df[df["product_category"].isin(TARGET_CATEGORIES)].copy()
    df = df[df["complaint_what_happened"].fillna("").str.strip().ne("")].copy()
    df["cleaned_narrative"] = df["complaint_what_happened"].map(clean_text)
    df["word_count"] = df["cleaned_narrative"].map(word_count)
    df = df[df["word_count"] >= 8].copy()
    if df.empty:
        raise ValueError("No complaints remain after product, narrative, and word-count filtering.")
    df["date_received"] = pd.to_datetime(df["date_received"], errors="coerce").dt.date.astype(str)
    df = df.sort_values(["product_category", "date_received", "complaint_id"])
    df.to_csv(FILTERED_COMPLAINTS, index=False)
    df.to_csv(FILTERED_COMPLAINTS_COMPAT, index=False)

    summary = raw_summary
    summary["filtered_records"] = int(len(df))
    summary["cleaned_records_by_product"] = {
        k: int(v) for k, v in df["product_category"].value_counts().to_dict().items()
    }
    EDA_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved filtered complaints to {FILTERED_COMPLAINTS}")
    print(f"Saved rubric-compatible copy to {FILTERED_COMPLAINTS_COMPAT}")
    return df


if __name__ == "__main__":
    preprocess()
