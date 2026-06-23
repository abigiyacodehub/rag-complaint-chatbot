import json
from typing import Dict, List

import numpy as np
import pandas as pd

from chunking_indexing import EMBEDDING_MODEL_NAME, hashed_embedding, sentence_transformer_embeddings
from config import VECTOR_INDEX, VECTOR_MANIFEST, VECTOR_METADATA
from generator import generate_response


PROMPT_TEMPLATE = """You are a financial analyst assistant for CrediTrust.
Use only the retrieved complaint excerpts to answer the question.
If the context is not enough, say what is missing.

Context:
{context}

Question: {question}
Answer:"""


def load_store():
    if not VECTOR_INDEX.exists() or not VECTOR_METADATA.exists():
        raise FileNotFoundError(
            "Vector store artifacts are missing. Run `python src/chunking_indexing.py` first."
        )
    embeddings = np.load(VECTOR_INDEX)["embeddings"]
    metadata = pd.read_csv(VECTOR_METADATA)
    if len(metadata) != len(embeddings):
        raise ValueError("Vector metadata row count does not match embedding matrix row count.")
    return embeddings, metadata


def embedding_model_used() -> str:
    if VECTOR_MANIFEST.exists():
        manifest = json.loads(VECTOR_MANIFEST.read_text(encoding="utf-8"))
        return str(manifest.get("embedding_model", "local-hashed-384d-fallback"))
    return "local-hashed-384d-fallback"


def embed_question(question: str) -> np.ndarray:
    """Embed an incoming question with the same model family recorded for Task 2."""
    model_name = embedding_model_used()
    if model_name == EMBEDDING_MODEL_NAME:
        return sentence_transformer_embeddings([question], model_name=model_name)[0]
    return hashed_embedding(question)


def retrieve(question: str, top_k: int = 5, product_category: str = "") -> List[Dict]:
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    embeddings, metadata = load_store()
    candidate_idx = metadata.index
    if product_category:
        candidate_idx = metadata.index[metadata["product_category"].eq(product_category)]
    if len(candidate_idx) == 0:
        return []
    candidate_embeddings = embeddings[candidate_idx]
    query = embed_question(question)
    scores = candidate_embeddings @ query
    order = np.argsort(scores)[::-1][:top_k]
    results = []
    for local_idx in order:
        idx = int(candidate_idx[local_idx])
        row = metadata.iloc[idx].to_dict()
        row["score"] = float(scores[local_idx])
        results.append(row)
    return results


def answer_question(
    question: str,
    top_k: int = 5,
    product_category: str = "",
    use_llm: bool = True,
) -> Dict:
    retrieved = retrieve(question, top_k=top_k, product_category=product_category)
    context = "\n\n".join(item["text"] for item in retrieved)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    return {
        "question": question,
        "answer": generate_response(prompt, question, retrieved, use_llm=use_llm),
        "retrieved": retrieved,
        "prompt": prompt,
    }


if __name__ == "__main__":
    result = answer_question("Why are customers unhappy with credit cards?", product_category="Credit Card")
    print(result["answer"])
