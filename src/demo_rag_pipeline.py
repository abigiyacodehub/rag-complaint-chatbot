import json

from config import REPORTS
from evaluate import QUESTIONS
from rag_pipeline import answer_question


def run_demo() -> None:
    """Run the end-to-end RAG pipeline on example queries for final evaluation."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    results = []
    for product_category, question in QUESTIONS:
        output = answer_question(
            question=question,
            top_k=5,
            product_category=product_category,
            use_llm=False,
        )
        results.append(
            {
                "question": question,
                "product_filter": product_category or "All",
                "answer": output["answer"],
                "retrieved_sources": [
                    {
                        "complaint_id": item["complaint_id"],
                        "product_category": item["product_category"],
                        "issue": item["issue"],
                        "score": round(item["score"], 4),
                    }
                    for item in output["retrieved"]
                ],
            }
        )

    demo_path = REPORTS / "rag_demo_results.json"
    demo_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved end-to-end RAG demo results to {demo_path}")


if __name__ == "__main__":
    run_demo()
