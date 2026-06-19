import pandas as pd

from config import EVALUATION_FILE
from rag_pipeline import answer_question


QUESTIONS = [
    ("Credit Card", "Why are customers frustrated with credit cards?"),
    ("Personal Loan", "What problems do personal loan customers report?"),
    ("Savings Account", "What savings account issues appear in the complaints?"),
    ("Money Transfer", "Why do customers complain about money transfers?"),
    ("", "Which complaint themes appear across multiple products?"),
]


def evaluate() -> pd.DataFrame:
    rows = []
    for product, question in QUESTIONS:
        result = answer_question(question, top_k=5, product_category=product)
        retrieved = result["retrieved"]
        rows.append(
            {
                "question": question,
                "product_filter": product or "All",
                "top_product": retrieved[0]["product_category"] if retrieved else "",
                "top_issue": retrieved[0]["issue"] if retrieved else "",
                "top_score": round(retrieved[0]["score"], 4) if retrieved else 0,
                "answer": result["answer"],
                "quality_notes": "Relevant if the top chunks discuss the requested product/problem and include traceable complaint metadata.",
            }
        )
    df = pd.DataFrame(rows)
    EVALUATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(EVALUATION_FILE, index=False)
    print(df[["question", "product_filter", "top_issue", "top_score"]].to_string(index=False))
    return df


if __name__ == "__main__":
    evaluate()
