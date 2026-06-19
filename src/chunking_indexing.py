import hashlib
import re
from typing import Iterable, List

import numpy as np
import pandas as pd

from config import CHUNKS_FILE, FILTERED_COMPLAINTS, VECTOR_INDEX, VECTOR_METADATA, VECTOR_STORE


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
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


def build_chunks(df: pd.DataFrame, max_records: int = 15000) -> pd.DataFrame:
    sampled_parts = []
    for _, group in df.groupby("product_category"):
        sampled_parts.append(group.sample(min(len(group), max_records), random_state=42))
    sampled = pd.concat(sampled_parts, ignore_index=True)
    rows = []
    for _, row in sampled.iterrows():
        chunks = chunk_text(row["cleaned_narrative"])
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
    return pd.DataFrame(rows)


def build_vector_store() -> pd.DataFrame:
    VECTOR_STORE.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FILTERED_COMPLAINTS)
    chunks = build_chunks(df)
    chunks.to_csv(CHUNKS_FILE, index=False)
    matrix = np.vstack([hashed_embedding(text) for text in chunks["text"]]).astype(np.float32)
    np.savez_compressed(VECTOR_INDEX, embeddings=matrix)
    chunks.to_csv(VECTOR_METADATA, index=False)
    print(f"Saved {len(chunks):,} chunks to {CHUNKS_FILE}")
    print(f"Saved vector index to {VECTOR_INDEX}")
    return chunks


if __name__ == "__main__":
    build_vector_store()
