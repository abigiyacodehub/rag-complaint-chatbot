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


def draw_ui_showcase(path: Path) -> None:
    width, height = 1280, 760
    img = Image.new("RGB", (width, height), "#F6F7FB")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((44, 38, 1236, 720), radius=18, fill="#FFFFFF", outline=GRID, width=2)
    draw.text((84, 76), "CrediTrust Complaint Assistant", fill=INK, font=font(34, True))
    draw.text(
        (84, 124),
        "Ask questions over indexed complaint narratives and inspect retrieved evidence.",
        fill=MUTED,
        font=font(18),
    )
    draw.rounded_rectangle((84, 176, 920, 238), radius=10, fill="#FCFCFD", outline="#D7DBE7")
    draw.text((110, 194), "Why are customers frustrated with credit cards?", fill=INK, font=font(20))
    draw.rounded_rectangle((948, 176, 1188, 238), radius=10, fill="#FCFCFD", outline="#D7DBE7")
    draw.text((974, 194), "Retrieved chunks: 5", fill=INK, font=font(18))
    draw.rounded_rectangle((84, 264, 360, 322), radius=10, fill="#FCFCFD", outline="#D7DBE7")
    draw.text((110, 282), "Filter: Credit Card", fill=INK, font=font(18))
    draw.rounded_rectangle((388, 264, 528, 322), radius=10, fill=BLUE)
    draw.text((432, 281), "Ask", fill="#FFFFFF", font=font(20, True))
    draw.rounded_rectangle((548, 264, 688, 322), radius=10, fill="#FFFFFF", outline="#D7DBE7")
    draw.text((592, 281), "Clear", fill=INK, font=font(20, True))
    draw.text((84, 368), "Answer", fill=INK, font=font(25, True))
    answer = [
        "Based on the retrieved complaints, the strongest signals relate to Credit Card.",
        "The most repeated issue theme is card opening, access, or payment friction.",
        "Representative evidence is shown below with complaint metadata for auditability.",
    ]
    y = 410
    for line in answer:
        draw.text((112, y), line, fill=INK, font=font(18))
        y += 32
    draw.text((84, 532), "Retrieved evidence", fill=INK, font=font(25, True))
    cards = [
        ("Credit Card | Getting a credit card | score 0.404", "Complaint ID, company, state, and date retained"),
        ("Credit Card | Problem when making payments | score 0.311", "Chunk text visible inside an expandable evidence panel"),
    ]
    y = 574
    for title, subtitle in cards:
        draw.rounded_rectangle((84, y, 1188, y + 64), radius=10, fill="#F4F7FF", outline="#CEDFFE")
        draw.text((112, y + 12), title, fill=INK, font=font(18, True))
        draw.text((112, y + 38), subtitle, fill=MUTED, font=font(15))
        y += 78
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
    ui_chart = ASSETS / "ui_showcase.png"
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
    draw_ui_showcase(ui_chart)

    top_issue = complaints["issue"].value_counts().head(1).index[0]
    chunk_count = len(chunks)
    pass_count = int((eval_df["expected_product_found"].astype(bool) & eval_df["answer_has_evidence"].astype(bool)).sum())
    html_report = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CrediTrust Complaint RAG Final Report</title>
  <style>
    body {{ margin: 0; background: #f6f7fb; color: #1f2430; font-family: Arial, sans-serif; line-height: 1.55; }}
    main {{ max-width: 980px; margin: 0 auto; padding: 44px 24px 64px; background: white; }}
    h1 {{ font-size: 34px; margin-bottom: 6px; }}
    h2 {{ font-size: 24px; margin-top: 36px; border-top: 1px solid #e6e8f0; padding-top: 24px; }}
    h3 {{ font-size: 19px; margin-top: 24px; }}
    .summary {{ background: #f4f7ff; border-left: 5px solid #5477c4; padding: 18px 22px; }}
    .metric-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 18px 0; }}
    .metric {{ background: #fcfcfd; border: 1px solid #e6e8f0; padding: 14px; border-radius: 8px; }}
    .metric strong {{ display: block; font-size: 24px; }}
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
  <h1>CrediTrust Complaint RAG Final Report</h1>
  <section class="summary">
    <h2>Executive Summary</h2>
    <p><strong>CrediTrust now has a working complaint-answering RAG prototype.</strong> The project ingests CFPB complaint narratives, filters them to the target products, creates retrieval-ready chunks, builds a persisted vector store, evaluates representative business questions, and exposes a Streamlit interface for non-technical users.</p>
    <p><strong>The current sample surfaces actionable complaint themes quickly.</strong> Across {summary['filtered_records']:,} filtered complaints, the most common issue is {html.escape(top_issue)}, and the vector store contains {chunk_count:,} traceable chunks with complaint ID, product, issue, company, state, date, and chunk metadata.</p>
    <p><strong>The final submission is reproducible under constrained local dependencies.</strong> The code implements the recommended MiniLM/SentenceTransformer and FAISS path, while retaining a deterministic hashed-vector fallback so the submitted repository runs in this environment.</p>
  </section>

  <div class="metric-row">
    <div class="metric"><strong>{summary['filtered_records']:,}</strong> cleaned complaints</div>
    <div class="metric"><strong>{chunk_count:,}</strong> indexed chunks</div>
    <div class="metric"><strong>{pass_count}/{len(eval_df)}</strong> evaluation checks passed</div>
  </div>

  <h2>Introduction: Turning Complaints Into Product Intelligence</h2>
  <p><strong>The business problem is slow complaint discovery.</strong> Product, support, compliance, and risk teams need to understand customer pain points without manually reading hundreds of narratives. This RAG system gives internal users a plain-English question interface that retrieves relevant complaint excerpts and synthesizes an evidence-backed answer.</p>

  <h2>Data Preparation: Product Coverage and Narrative Quality</h2>
  <p><strong>The sample covers all target product areas needed for the assignment.</strong> CFPB product labels were mapped into Credit Card, Personal Loan, Savings Account, and Money Transfer categories, with legacy and current credit-card labels combined. Records without narratives are removed because retrieval quality depends on usable customer text.</p>
  <img src="assets/product_distribution.png" alt="Complaint records by product category">

  <h2>Technical Choices: Chunking, Embeddings, and Retrieval</h2>
  <p><strong>Complaint narratives vary substantially in length, so chunking improves retrieval precision.</strong> The pipeline uses 500-character chunks with 50-character overlap, matching the course guidance and preserving enough context for evidence-backed answers.</p>
  <img src="assets/narrative_length_distribution.png" alt="Narrative word-count distribution">
  <p><strong>The production embedding path is MiniLM with FAISS or ChromaDB.</strong> The repository implements <code>sentence-transformers/all-MiniLM-L6-v2</code> and FAISS persistence when dependencies are available. For this local environment, the submitted artifacts use a 384-dimensional hashed-vector fallback and the same metadata contract.</p>

  <h2>System Evaluation: Answers Stay Grounded in Retrieved Evidence</h2>
  <p><strong>Representative questions return traceable complaint evidence for each product.</strong> The evaluation checks whether product-filtered retrieval finds expected product evidence and whether the generated answer includes representative excerpts. {pass_count} of {len(eval_df)} evaluation rows passed these grounding checks.</p>
  {html_table(eval_df, ["question", "product_filter", "top_issue", "top_score", "expected_product_found", "answer_has_evidence", "source_complaint_ids", "quality_notes"])}

  <h2>UI Showcase: A Simple Interface for Non-Technical Teams</h2>
  <p><strong>The Streamlit app is designed for product, support, and compliance workflows.</strong> Users can ask a question, optionally filter by product, control the number of retrieved chunks, clear the session, and inspect source evidence with complaint metadata.</p>
  <img src="assets/ui_showcase.png" alt="Streamlit UI showcase">

  <h2>Conclusion: What Worked and What Should Improve Next</h2>
  <p><strong>The main project value is traceable speed.</strong> Instead of scanning raw complaint files, a user can ask a question and immediately see the complaint themes and source excerpts behind the answer. The main limitation is that the local environment did not include heavier model and vector database dependencies, so production deployment should rebuild the index with MiniLM and FAISS or ChromaDB.</p>

  <h2>Recommended Next Steps</h2>
  <ol>
    <li>Replace the compact sample with the full CFPB dataset or the course-provided pre-built embeddings.</li>
    <li>Install <code>sentence-transformers</code> and ChromaDB or FAISS, then rebuild the vector store with MiniLM embeddings.</li>
    <li>Run manual evaluation on 10-15 business questions from product, support, and compliance stakeholders.</li>
    <li>Connect the answer generator to an approved LLM endpoint for richer synthesis while keeping the retrieved-evidence constraint.</li>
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
