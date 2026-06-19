import csv
import json
import time
import urllib.parse
import urllib.request
from typing import Dict, Iterable, List

import pandas as pd

from config import CFPB_API_URL, DATA_RAW, RAW_COMPLAINTS, TARGET_PRODUCTS


FIELDS = [
    "complaint_id",
    "product",
    "product_category",
    "sub_product",
    "issue",
    "sub_issue",
    "company",
    "state",
    "date_received",
    "submitted_via",
    "complaint_what_happened",
]


def fetch_product(product: str, category: str, size: int = 120) -> List[Dict[str, str]]:
    params = {
        "size": size,
        "no_aggs": "true",
        "has_narrative": "true",
        "sort": "created_date_desc",
        "product": product,
    }
    url = CFPB_API_URL + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))

    records = []
    for hit in payload.get("hits", {}).get("hits", []):
        source = hit.get("_source", {})
        if not source.get("complaint_what_happened"):
            continue
        row = {field: source.get(field, "") for field in FIELDS}
        row["product_category"] = category
        records.append(row)
    return records


def fetch_cfpb_sample(records_per_product: int = 120) -> pd.DataFrame:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    all_records: List[Dict[str, str]] = []
    for product, category in TARGET_PRODUCTS.items():
        print(f"Fetching {records_per_product} records for {product}...")
        all_records.extend(fetch_product(product, category, records_per_product))
        time.sleep(0.5)

    df = pd.DataFrame(all_records).drop_duplicates(subset=["complaint_id"])
    df.to_csv(RAW_COMPLAINTS, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"Saved {len(df):,} raw complaints to {RAW_COMPLAINTS}")
    return df


if __name__ == "__main__":
    fetch_cfpb_sample()
