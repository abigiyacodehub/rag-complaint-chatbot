# CrediTrust Complaint RAG Chatbot

This project implements the Week 7 challenge: an intelligent complaint-analysis chatbot for financial services. It ingests CFPB complaint narratives, performs EDA and preprocessing, chunks complaint text, builds a local vector index, evaluates retrieval, and exposes a simple chat interface.

## Project Structure

```text
rag-complaint-chatbot/
  data/raw/                 Raw CFPB sample
  data/processed/           Cleaned data, chunks, summaries, evaluation
  reports/                  HTML final report and chart assets
  src/                      Ingestion, preprocessing, vector store, RAG logic
  tests/                    Lightweight unit tests
  vector_store/             Persisted local vector index
  app.py                    Streamlit app with CLI fallback
```

## Reproduce

```bash
python src/data_ingestion.py
python src/preprocessing.py
python src/chunking_indexing.py
python src/evaluate.py
python src/generate_report.py
```

Run the app:

```bash
streamlit run app.py
```

If Streamlit is not installed, the app can still be used from the command line:

```bash
python app.py "Why are customers unhappy with credit cards?"
```

## Data

Source: CFPB Consumer Complaint Database API.

The sample maps CFPB products into the Week 7 target categories:

- `Credit card` and `Credit card or prepaid card` -> Credit Card
- `Payday loan, title loan, personal loan, or advance loan` -> Personal Loan
- `Checking or savings account` -> Savings Account
- `Money transfer, virtual currency, or money service` -> Money Transfer

## Technical Choices

- Chunking: 500 characters with 50-character overlap.
- Local embedding fallback: deterministic 384-dimensional hashed term vectors.
- Production embedding recommendation: `sentence-transformers/all-MiniLM-L6-v2`.
- Vector store: compressed NumPy matrix plus CSV metadata for local reproducibility.
- Production vector database recommendation: ChromaDB for metadata filtering or FAISS for speed.

## Reports

- Interim report: `reports/interim_report.md`
- Final report: `reports/final_report.html`
