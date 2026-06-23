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
        result = answer_question(question, top_k=5, product_category=product, use_llm=False)
        retrieved = result["retrieved"]
        top_products = {item["product_category"] for item in retrieved}
        expected_product_found = bool(product and product in top_products) if product else True
        score_values = [item["score"] for item in retrieved]
        source_ids = [str(item["complaint_id"]) for item in retrieved[:3]]
        answer_has_evidence = "Representative evidence:" in result["answer"]
        rows.append(
            {
                "question": question,
                "product_filter": product or "All",
                "top_product": retrieved[0]["product_category"] if retrieved else "",
                "top_issue": retrieved[0]["issue"] if retrieved else "",
                "top_score": round(retrieved[0]["score"], 4) if retrieved else 0,
                "mean_top5_score": round(sum(score_values) / len(score_values), 4) if score_values else 0,
                "expected_product_found": expected_product_found,
                "answer_has_evidence": answer_has_evidence,
                "source_complaint_ids": "; ".join(source_ids),
                "answer": result["answer"],
                "quality_notes": (
                    "Pass: product-filtered retrieval returned traceable complaint evidence."
                    if expected_product_found and answer_has_evidence
                    else "Review: inspect retrieved chunks for product fit and evidence grounding."
                ),
            }
        )
    df = pd.DataFrame(rows)
    EVALUATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(EVALUATION_FILE, index=False)
    print(df[["question", "product_filter", "top_issue", "top_score"]].to_string(index=False))
    return df


if __name__ == "__main__":
    evaluate()
