from collections import Counter
from typing import Dict, List, Optional


DEFAULT_LLM_MODEL = "google/flan-t5-small"


def build_grounded_fallback(question: str, retrieved_chunks: List[Dict]) -> str:
    if not retrieved_chunks:
        return "I do not have enough retrieved complaint evidence to answer this question."

    products = Counter(item["product_category"] for item in retrieved_chunks)
    issues = Counter(item["issue"] for item in retrieved_chunks)
    companies = Counter(item["company"] for item in retrieved_chunks)
    excerpts = [
        f"- {item['product_category']} / {item['issue']}: {item['text'][:260].strip()}..."
        for item in retrieved_chunks[:3]
    ]

    return "\n".join(
        [
            f"Based on the retrieved complaints, the strongest signals relate to {', '.join([p for p, _ in products.most_common(2)])}.",
            f"The most repeated issue theme in the retrieved evidence is {issues.most_common(1)[0][0]}.",
            f"Companies appearing in the top evidence include {', '.join([c for c, _ in companies.most_common(3)])}.",
            "Representative evidence:",
            *excerpts,
            "This answer is grounded in the retrieved complaint chunks and should be treated as directional until the full production complaint corpus is indexed.",
        ]
    )


def call_llm(prompt: str, model_name: str = DEFAULT_LLM_MODEL, max_new_tokens: int = 220) -> Optional[str]:
    """Send the grounded prompt to a local Hugging Face LLM when available."""
    try:
        from transformers import pipeline
    except ImportError:
        return None

    try:
        generator = pipeline("text2text-generation", model=model_name)
        output = generator(prompt, max_new_tokens=max_new_tokens, do_sample=False)
        if output and output[0].get("generated_text"):
            return output[0]["generated_text"].strip()
    except Exception:
        return None
    return None


def generate_response(
    prompt: str,
    question: str,
    retrieved_chunks: List[Dict],
    use_llm: bool = True,
) -> str:
    """Generate an answer from the prompt, question, and retrieved chunks.

    The preferred path calls a local Hugging Face LLM. The deterministic fallback
    keeps the app usable when model dependencies or weights are unavailable.
    """
    if not retrieved_chunks:
        return "I do not have enough retrieved complaint evidence to answer this question."

    if use_llm:
        llm_answer = call_llm(prompt)
        if llm_answer:
            return llm_answer

    return build_grounded_fallback(question, retrieved_chunks)
