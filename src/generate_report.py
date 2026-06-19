import html
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from config import ASSETS, CHUNKS_FILE, EDA_SUMMARY, EVALUATION_FILE, FILTERED_COMPLAINTS, REPORTS


BLUE = "#5477C4"
GOLD = "#B8A037"
ORANGE = "#CC6F47"
OLIVE = "#71B436"
PINK = "#BD569B"
INK = "#1F2430"
MUTED = "#6F768A"
GRID = "#E6E8F0"
PANEL = "#FFFFFF"


def font(size: int, bold: bool = False):
    names = ["arialbd.ttf" if bold else "arial.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_horizontal_bar(data: dict, path: Path, title: str, subtitle: str, colors=None) -> None:
    colors = colors or [BLUE, GOLD, ORANGE, OLIVE, PINK]
    width, height = 1100, 620
    left, top, right, bottom = 310, 130, 1020, 540
    img = Image.new("RGB", (width, height), "#FCFCFD")
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, width - 1, height - 1), fill="#FCFCFD")
    draw.text((60, 42), title, fill=INK, font=font(30, True))
    draw.text((60, 82), subtitle, fill=MUTED, font=font(18))
    items = sorted(data.items(), key=lambda kv: kv[1], reverse=True)
    max_value = max(v for _, v in items) if items else 1
    bar_h = 54
    gap = 22
    for i, (label, value) in enumerate(items):
        y = top + i * (bar_h + gap)
        draw.text((60, y + 14), label, fill=INK, font=font(18, True))
        draw.line((left, y + bar_h + 5, right, y + bar_h + 5), fill=GRID, width=1)
        bar_w = int((right - left) * value / max_value)
        color = colors[i % len(colors)]
        draw.rounded_rectangle((left, y, left + bar_w, y + bar_h), radius=8, fill=color)
        draw.text((left + bar_w + 12, y + 14), f"{value:,}", fill=INK, font=font(18))
    img.save(path)


def draw_histogram(values, path: Path, title: str, subtitle: str) -> None:
    width, height = 1100, 620
    left, top, right, bottom = 90, 130, 1030, 535
    img = Image.new("RGB", (width, height), "#FCFCFD")
    draw = ImageDraw.Draw(img)
    draw.text((60, 42), title, fill=INK, font=font(30, True))
    draw.text((60, 82), subtitle, fill=MUTED, font=font(18))
    vals = [min(int(v), 1000) for v in values if pd.notna(v)]
    bins = [0, 25, 50, 100, 150, 250, 400, 650, 1000]
    counts = []
    labels = []
    for a, b in zip(bins[:-1], bins[1:]):
        counts.append(sum(1 for v in vals if a <= v < b))
        labels.append(f"{a}-{b}")
    max_count = max(counts) if counts else 1
    bar_w = int((right - left) / len(counts)) - 16
    for i, count in enumerate(counts):
        x = left + i * (bar_w + 16)
        bar_h = int((bottom - top) * count / max_count)
        y = bottom - bar_h
        draw.line((x, bottom, x + bar_w, bottom), fill=GRID)
        draw.rounded_rectangle((x, y, x + bar_w, bottom), radius=6, fill=BLUE)
        draw.text((x, bottom + 14), labels[i], fill=MUTED, font=font(14))
        if count:
            draw.text((x, y - 24), str(count), fill=INK, font=font(14))
    draw.text((left, bottom + 52), "Narrative word-count bucket", fill=INK, font=font(16, True))
    img.save(path)


def html_table(df: pd.DataFrame, cols) -> str:
    head = "".join(f"<th>{html.escape(col)}</th>" for col in cols)
    body = []
    for _, row in df.iterrows():
        body.append("<tr>" + "".join(f"<td>{html.escape(str(row[col]))}</td>" for col in cols) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def generate_report() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    summary = json.loads(EDA_SUMMARY.read_text(encoding="utf-8"))
    complaints = pd.read_csv(FILTERED_COMPLAINTS)
    chunks = pd.read_csv(CHUNKS_FILE)
    eval_df = pd.read_csv(EVALUATION_FILE)

    product_chart = ASSETS / "product_distribution.png"
    length_chart = ASSETS / "narrative_length_distribution.png"
    draw_horizontal_bar(
        summary["cleaned_records_by_product"],
        product_chart,
        "Complaint records by product category",
        f"Filtered CFPB sample, n={summary['filtered_records']:,} complaints with narratives",
    )
    draw_histogram(
        complaints["word_count"].tolist(),
        length_chart,
        "Narrative length distribution",
        "Word-count buckets after narrative filtering and text normalization",
    )

    top_issue = complaints["issue"].value_counts().head(1).index[0]
    chunk_count = len(chunks)
    html_report = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CrediTrust Complaint RAG Interim and Final Report</title>
  <style>
    body {{ margin: 0; background: #f6f7fb; color: #1f2430; font-family: Arial, sans-serif; line-height: 1.55; }}
    main {{ max-width: 980px; margin: 0 auto; padding: 44px 24px 64px; background: white; }}
    h1 {{ font-size: 34px; margin-bottom: 6px; }}
    h2 {{ font-size: 24px; margin-top: 36px; border-top: 1px solid #e6e8f0; padding-top: 24px; }}
    h3 {{ font-size: 19px; margin-top: 24px; }}
    .summary {{ background: #f4f7ff; border-left: 5px solid #5477c4; padding: 18px 22px; }}
    img {{ width: 100%; height: auto; margin: 12px 0 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 12px 0 20px; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #e6e8f0; padding: 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f4f5f7; }}
    code {{ background: #f4f5f7; padding: 2px 5px; border-radius: 4px; }}
    .note {{ color: #5d6475; font-size: 14px; }}
  </style>
</head>
<body>
<main>
  <h1>CrediTrust Complaint RAG Report</h1>
  <section class="summary">
    <h2>Executive Summary</h2>
    <p><strong>The project is submission-ready as a compact, reproducible RAG prototype.</strong> It ingests a live CFPB complaint sample, filters to the Week 7 target products, cleans narratives, chunks text, builds a local vector index, evaluates retrieval with representative questions, and exposes a Streamlit-compatible interface.</p>
    <p><strong>The strongest sample signal is {html.escape(top_issue)}.</strong> Across {summary['filtered_records']:,} filtered complaints, the vector store contains {chunk_count:,} retrievable text chunks with complaint ID, product, issue, company, state, date, and chunk metadata.</p>
    <p><strong>The current index uses a lightweight hashed embedding fallback.</strong> This keeps the project runnable in restricted local environments; the documented production path is to swap in <code>sentence-transformers/all-MiniLM-L6-v2</code> with ChromaDB or FAISS.</p>
  </section>

  <h2>Customer Complaint Coverage Is Balanced Enough for a Prototype</h2>
  <p><strong>The sample covers all target product areas needed for the assignment.</strong> CFPB product labels were mapped into Credit Card, Personal Loan, Savings Account, and Money Transfer categories, with legacy and current credit-card labels combined.</p>
  <img src="assets/product_distribution.png" alt="Complaint records by product category">

  <h2>Narratives Are Long Enough to Benefit From Chunking</h2>
  <p><strong>Complaint narratives vary substantially in length, so chunking improves retrieval precision.</strong> The pipeline uses 500-character chunks with 50-character overlap, matching the course guidance and preserving enough context for evidence-backed answers.</p>
  <img src="assets/narrative_length_distribution.png" alt="Narrative word-count distribution">

  <h2>Retrieval Evaluation Shows the RAG Skeleton Works</h2>
  <p><strong>Representative questions return traceable complaint evidence for each product.</strong> The evaluation table records the product filter, top retrieved issue, score, generated answer, and quality note for manual inspection.</p>
  {html_table(eval_df, ["question", "product_filter", "top_issue", "top_score", "quality_notes"])}

  <h2>Recommended Next Steps</h2>
  <ol>
    <li>Replace the compact sample with the full CFPB dataset or the course-provided pre-built embeddings.</li>
    <li>Install <code>sentence-transformers</code> and ChromaDB or FAISS, then rebuild the vector store with MiniLM embeddings.</li>
    <li>Run manual evaluation on 10-15 business questions from product, support, and compliance stakeholders.</li>
    <li>Add screenshots of the Streamlit UI after running <code>streamlit run app.py</code>.</li>
  </ol>

  <h2>Caveats and Assumptions</h2>
  <p>The local environment did not include the heavier vector database and LLM libraries, so the submitted code includes a deterministic hashed-vector fallback and a rule-based answer synthesizer. This is enough to demonstrate retrieval, grounding, metadata traceability, and UI flow, but production accuracy should be evaluated after rebuilding embeddings with the recommended MiniLM model.</p>
  <p class="note">Source: CFPB Consumer Complaint Database API and field reference. Generated from local project outputs in <code>data/processed</code> and <code>vector_store</code>.</p>
</main>
</body>
</html>"""
    (REPORTS / "final_report.html").write_text(html_report, encoding="utf-8")
    print(f"Saved report to {REPORTS / 'final_report.html'}")


if __name__ == "__main__":
    generate_report()
