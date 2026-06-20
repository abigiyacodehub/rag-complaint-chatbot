import hashlib
import json
import re
from typing import List, Tuple

import numpy as np
import pandas as pd

from config import (
    CHUNKS_FILE,
    FAISS_INDEX,
    FILTERED_COMPLAINTS,
    STRATIFIED_SAMPLE_FILE,
    VECTOR_INDEX,
    VECTOR_MANIFEST,
    VECTOR_METADATA,
    VECTOR_STORE,
)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SAMPLE_SIZE = 15000
MIN_RUBRIC_SAMPLE_SIZE = 10000
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        split = text.rfind(" ", start, end)
        if split > start + int(chunk_size * 0.6):
            end = split
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return [chunk for chunk in chunks if chunk]


def stratified_sample(
    df: pd.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """Create a proportional stratified sample across product categories.

    The rubric asks for 10,000-15,000 complaints. When the available local sample is
    smaller, this function keeps all rows and records the limitation in the manifest.
    With the full CFPB dataset, it returns a proportional 15,000-row sample.
    """
    if df.empty:
        raise ValueError("Cannot sample an empty cleaned complaint dataset.")
    if "product_category" not in df.columns:
        raise ValueError("Cleaned dataset must include product_category for stratification.")

    target = min(sample_size, len(df))
    if len(df) < MIN_RUBRIC_SAMPLE_SIZE:
        note = (
            f"Available cleaned sample has {len(df):,} rows, below the rubric target "
            f"of {MIN_RUBRIC_SAMPLE_SIZE:,}-{DEFAULT_SAMPLE_SIZE:,}; using all rows."
        )
        return df.sample(frac=1, random_state=random_state).reset_index(drop=True), note

    proportions = df["product_category"].value_counts(normalize=True)
    allocations = (proportions * target).round().astype(int)
    allocations = allocations.clip(lower=1)
    while allocations.sum() > target:
        allocations[allocations.idxmax()] -= 1
    while allocations.sum() < target:
        allocations[allocations.idxmax()] += 1

    parts = []
    for category, count in allocations.items():
        group = df[df["product_category"] == category]
        parts.append(group.sample(min(count, len(group)), random_state=random_state))
    sampled = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=random_state)
    note = f"Created proportional stratified sample with {len(sampled):,} complaints."
    return sampled.reset_index(drop=True), note


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]{2,}", str(text).lower())


def hashed_embedding(text: str, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for token in tokenize(text):
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % dim
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def build_chunks(
    df: pd.DataFrame,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    sampled, sample_note = stratified_sample(df, sample_size=sample_size)
    sampled.to_csv(STRATIFIED_SAMPLE_FILE, index=False)
    rows = []
    for _, row in sampled.iterrows():
        chunks = chunk_text(row["cleaned_narrative"], chunk_size=chunk_size, overlap=chunk_overlap)
        for idx, chunk in enumerate(chunks):
            rows.append(
                {
                    "complaint_id": row["complaint_id"],
                    "product_category": row["product_category"],
                    "product": row["product"],
                    "issue": row["issue"],
                    "sub_issue": row.get("sub_issue", ""),
                    "company": row["company"],
                    "state": row["state"],
                    "date_received": row["date_received"],
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "text": chunk,
                }
            )
    return pd.DataFrame(rows), sampled, sample_note


def sentence_transformer_embeddings(
    texts: List[str],
    model_name: str = EMBEDDING_MODEL_NAME,
) -> np.ndarray:
    """Generate embeddings with the rubric-recommended SentenceTransformer model."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is not installed. Install requirements.txt to use "
            f"{model_name}, or allow the local hashed fallback."
        ) from exc

    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return np.asarray(embeddings, dtype=np.float32)


def generate_embeddings(texts: List[str], prefer_sentence_transformer: bool = True) -> Tuple[np.ndarray, str]:
    if prefer_sentence_transformer:
        try:
            return sentence_transformer_embeddings(texts), EMBEDDING_MODEL_NAME
        except ImportError:
            pass
    matrix = np.vstack([hashed_embedding(text) for text in texts]).astype(np.float32)
    return matrix, "local-hashed-384d-fallback"


def persist_faiss_index(embeddings: np.ndarray) -> str:
    """Persist a FAISS IndexFlatIP when faiss-cpu is installed."""
    try:
        import faiss
    except ImportError:
        return "faiss-cpu not installed; saved compressed NumPy fallback index instead."

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype(np.float32))
    faiss.write_index(index, str(FAISS_INDEX))
    return f"Saved FAISS vector store to {FAISS_INDEX}"


def build_vector_store() -> pd.DataFrame:
    VECTOR_STORE.mkdir(parents=True, exist_ok=True)
    if not FILTERED_COMPLAINTS.exists():
        raise FileNotFoundError(f"Cleaned complaints file not found: {FILTERED_COMPLAINTS}")
    df = pd.read_csv(FILTERED_COMPLAINTS)
    chunks, sampled, sample_note = build_chunks(df)
    if chunks.empty:
        raise ValueError("No chunks were created from the cleaned complaint dataset.")
    chunks.to_csv(CHUNKS_FILE, index=False)
    matrix, embedding_model = generate_embeddings(chunks["text"].tolist())
    np.savez_compressed(VECTOR_INDEX, embeddings=matrix)
    faiss_status = persist_faiss_index(matrix)
    chunks.to_csv(VECTOR_METADATA, index=False)
    manifest = {
        "sample_size": int(len(sampled)),
        "rubric_sample_target": f"{MIN_RUBRIC_SAMPLE_SIZE}-{DEFAULT_SAMPLE_SIZE}",
        "sample_note": sample_note,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "chunk_count": int(len(chunks)),
        "embedding_model": embedding_model,
        "recommended_embedding_model": EMBEDDING_MODEL_NAME,
        "vector_store_files": [str(VECTOR_INDEX.name), str(VECTOR_METADATA.name)],
        "faiss_status": faiss_status,
        "metadata_fields": ["complaint_id", "product_category", "chunk_index", "total_chunks"],
    }
    VECTOR_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(chunks):,} chunks to {CHUNKS_FILE}")
    print(f"Saved stratified sample to {STRATIFIED_SAMPLE_FILE}")
    print(f"Saved vector index to {VECTOR_INDEX}")
    print(faiss_status)
    return chunks


if __name__ == "__main__":
    build_vector_store()
