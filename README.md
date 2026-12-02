# Semantic Document Querying System

A Retrieval-Augmented Generation (RAG) application for semantic search and question-answering across PDF documents with page-level source citations.

## How It Works
1. **Document Ingestion:** Extracts text per page using `pypdf` and splits content into overlapping chunks.
2. **Vector Indexing:** Generates dense embeddings locally using `all-MiniLM-L6-v2` and stores them in `ChromaDB`.
3. **Semantic Retrieval & Generation:** Finds the most relevant chunks via vector similarity and generates grounded answers with citations via Llama 3.1.

## Setup & Run
```bash
python -m venv venv
# Activate virtual environment:
# Windows: venv\Scripts\activate | Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Add your GROQ_API_KEY inside .env
streamlit run app.py
