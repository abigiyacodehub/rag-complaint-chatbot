# Week 7 Interim Report: CrediTrust Complaint RAG Chatbot

## Scope

This interim submission covers Task 1 and Task 2 of the Week 7 challenge: exploratory data analysis, preprocessing, text chunking, embedding/index creation, and traceable vector-store persistence.

## Task 1: EDA and Preprocessing

The project uses a live CFPB Consumer Complaint Database API sample with 600 complaint narratives across the target financial-service categories. CFPB product labels were mapped into CrediTrust categories: Credit Card, Personal Loan, Savings Account, and Money Transfer. The sample contains 240 Credit Card complaints and 120 complaints for each of the other three categories.

All 600 records contained usable consumer complaint narratives. After text cleaning and a minimum narrative-length check, 600 records were retained in `data/processed/filtered_complaints.csv`. Narrative length ranged from 10 to 2,589 words, with a median of 180 words and a mean of 232 words. The top issues in the sample include purchase problems on card statements, account management, fraud or scams, unexpected fees or interest, and payment problems.

The preprocessing step lowercases narratives, removes masked personal placeholders and noisy special characters, trims whitespace, removes simple complaint boilerplate, calculates word counts, and writes a cleaned text field called `cleaned_narrative`. Each cleaned record keeps complaint ID, product category, original product label, issue, sub-issue, company, state, date received, submission channel, raw narrative, cleaned narrative, and word count.

## Task 2: Chunking, Embedding, and Vector Store Indexing

The chunking strategy uses 500-character chunks with 50-character overlap. This setting follows the course guidance and works well for complaint narratives because it keeps each chunk focused while preserving enough surrounding context for retrieval. The 600 cleaned complaints produced 2,156 chunks, saved to `data/processed/complaint_chunks.csv`.

The local runtime did not include `sentence-transformers`, ChromaDB, or FAISS, so this submission includes a deterministic 384-dimensional hashed term-vector fallback. The dimension matches the recommended `all-MiniLM-L6-v2` embedding size, which makes the code path easy to upgrade. The production recommendation remains `sentence-transformers/all-MiniLM-L6-v2` with ChromaDB for metadata filtering or FAISS for fast similarity search.

The persisted vector store is saved in `vector_store/hashed_vector_index.npz`, with retrievable metadata saved in `vector_store/metadata.csv`. Metadata includes complaint ID, product category, original product, issue, sub-issue, company, state, date received, chunk index, total chunks, and chunk text. This allows every retrieved answer to cite its source complaint context.

## Interim Deliverables

- EDA and preprocessing script: `src/preprocessing.py`
- Cleaned dataset: `data/processed/filtered_complaints.csv`
- Chunking and indexing script: `src/chunking_indexing.py`
- Persisted vector store: `vector_store/hashed_vector_index.npz`
- Chunk metadata: `vector_store/metadata.csv`
- Evaluation scaffold: `src/evaluate.py`
- UI scaffold: `app.py`
- Final report draft: `reports/final_report.html`
