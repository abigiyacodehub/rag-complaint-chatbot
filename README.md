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

Task 1 evidence:

- EDA/preprocessing script: `src/preprocessing.py`
- Product distribution and narrative-length figures: `reports/assets/`
- Narrative availability counts and EDA metrics: `data/processed/eda_summary.json`
- Cleaned dataset: `data/processed/filtered_complaints.csv`
- Rubric-compatible cleaned dataset copy: `data/filtered_complaints.csv`

Task 2 evidence:

- Stratified sampling, chunking, embedding, and indexing script: `src/chunking_indexing.py`
- Stratified sample output: `data/processed/stratified_sample.csv`
- Chunk output: `data/processed/complaint_chunks.csv`
- Vector store metadata: `vector_store/metadata.csv`
- Persisted local vector index: `vector_store/hashed_vector_index.npz`
- Vector-store manifest: `vector_store/manifest.json`

Task 3 evidence:

- RAG core logic: `src/rag_pipeline.py`
- Generator module with local LLM call and fallback handling: `src/generator.py`
- Prompt template: `PROMPT_TEMPLATE` in `src/rag_pipeline.py`
- Evaluation questions and results: `src/evaluate.py` and `data/processed/evaluation_results.csv`
- End-to-end RAG demo: `src/demo_rag_pipeline.py` and `reports/rag_demo_results.json`

Task 4 evidence:

- Interactive app: `app.py`
- UI showcase image: `reports/assets/ui_showcase.png`
- Final report: `reports/final_report.html`

Run the app:

```bash
streamlit run app.py
```

If Streamlit is not installed, the app can still be used from the command line:

```bash
python app.py "Why are customers unhappy with credit cards?"
```

Run the end-to-end RAG demo used for the final report:

```bash
python src/demo_rag_pipeline.py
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
- Stratified sampling: proportional sample targeting 15,000 complaints across product categories. The included live API sample contains 600 cleaned complaints, so the script keeps all rows and records the sample-size limitation in `vector_store/manifest.json`.
- Embedding code: `sentence-transformers/all-MiniLM-L6-v2` through `SentenceTransformer` when dependencies are installed.
- Local embedding fallback: deterministic 384-dimensional hashed term vectors for restricted environments.
- Vector store: FAISS `IndexFlatIP` when `faiss-cpu` is installed; compressed NumPy matrix plus CSV metadata fallback for local reproducibility.
- Metadata: every chunk keeps `complaint_id`, `product_category`, product, issue, company, state, date, `chunk_index`, and `total_chunks`.
- Generation: local Hugging Face `transformers` text2text pipeline when available, with deterministic grounded fallback when LLM dependencies or model weights are unavailable.

## Reports

- Interim report: `reports/interim_report.md`
- Final report: `reports/final_report.html`

## Final Submission Notes

The final report follows the required Medium-style sections:

- Introduction: business problem and RAG solution
- Technical choices: data, chunking, embeddings, and vector store
- System evaluation: test questions, generated answers, and quality checks
- UI showcase: screenshot-style image of the Streamlit interface
- Conclusion: learnings, limitations, and future improvements
