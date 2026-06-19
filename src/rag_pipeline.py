from collections import Counter
from typing import Dict, List

import numpy as np
import pandas as pd

from chunking_indexing import hashed_embedding
from config import VECTOR_INDEX, VECTOR_METADATA


PROMPT_TEMPLATE = """You are a financial analyst assistant for CrediTrust.
Use only the retrieved complaint excerpts to answer the question.
If the context is not enough, say what is missing.

Context:
{context}

Question: {question}
Answer:"""


def load_store():
    embeddings = np.load(VECTOR_INDEX)["embeddings"]
    metadata = pd.read_csv(VECTOR_METADATA)
    return embeddings, metadata


def retrieve(question: str, top_k: int = 5, product_category: str = "") -> List[Dict]:
    embeddings, metadata = load_store()
    candidate_idx = metadata.index
    if product_category:
        candidate_idx = metadata.index[metadata["product_category"].eq(product_category)]
    candidate_embeddings = embeddings[candidate_idx]
    query = hashed_embedding(question)
    scores = candidate_embeddings @ query
    order = np.argsort(scores)[::-1][:top_k]
    results = []
    for local_idx in order:
        idx = int(candidate_idx[local_idx])
        row = metadata.iloc[idx].to_dict()
        row["score"] = float(scores[local_idx])
        results.append(row)
    return results


def synthesize_answer(question: str, retrieved: List[Dict]) -> str:
    if not retrieved:
        return "I do not have enough retrieved complaint evidence to answer this question."

    products = Counter(item["product_category"] for item in retrieved)
    issues = Counter(item["issue"] for item in retrieved)
    companies = Counter(item["company"] for item in retrieved)
    excerpts = []
    for item in retrieved[:3]:
        excerpts.append(
            f"- {item['product_category']} / {item['issue']}: {item['text'][:260].strip()}..."
        )

    answer = [
        f"Based on the retrieved complaints, the strongest signals relate to {', '.join([p for p, _ in products.most_common(2)])}.",
        f"The most repeated issue theme in the retrieved evidence is {issues.most_common(1)[0][0]}.",
        f"Companies appearing in the top evidence include {', '.join([c for c, _ in companies.most_common(3)])}.",
        "Representative evidence:",
        *excerpts,
        "This answer is grounded in the local vector store and should be treated as directional for the sample until the full production complaint corpus is indexed.",
    ]
    return "\n".join(answer)


def answer_question(question: str, top_k: int = 5, product_category: str = "") -> Dict:
    retrieved = retrieve(question, top_k=top_k, product_category=product_category)
    context = "\n\n".join(item["text"] for item in retrieved)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    return {
        "question": question,
        "answer": synthesize_answer(question, retrieved),
        "retrieved": retrieved,
        "prompt": prompt,
    }


if __name__ == "__main__":
    result = answer_question("Why are customers unhappy with credit cards?", product_category="Credit Card")
    print(result["answer"])
