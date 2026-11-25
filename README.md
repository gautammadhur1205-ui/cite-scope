# 🔍 CiteScope — Multi-Source RAG with Evaluation Dashboard

[![Live Demo](https://img.shields.io/badge/Live%20Demo-cite--scope.onrender.com-brightgreen?style=for-the-badge)](https://cite-scope.onrender.com)

> **Live App:** https://cite-scope.onrender.com

An end-to-end **Retrieval-Augmented Generation (RAG)** system that ingests multiple data sources (PDF, Web URLs, CSV, Text/Markdown), compares three chunking strategies, performs **Hybrid Search (BM25 + Dense Vector Similarity with Reciprocal Rank Fusion)** over **ChromaDB**, generates cited answers with **Google Gemini**, and tracks **RAG evaluation metrics** on a live dashboard.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["📄 PDF / 🌐 Web / 📊 CSV / 📝 TXT"] --> B["Ingestion Layer"]
    B --> C["Chunking (Fixed | Recursive | Semantic)"]
    C --> D["SentenceTransformer Embeddings"]
    D --> E["ChromaDB Vector Store"]
    F["❓ User Query"] --> G["Hybrid Retriever (BM25 + Vector + RRF)"]
    E --> G
    G --> H["Google Gemini LLM (Cited Answer)"]
    H --> I["📊 RAG Evaluator (Precision, Faithfulness, Relevance)"]
```

---

## ✨ Key Features

- **Multi-Source Ingestion:** Load PDFs (`pypdf`), Web Pages (`BeautifulSoup`), CSVs (`pandas`), and Text/Markdown files with source metadata.
- **3 Chunking Strategies + Comparison Lab:** Compare **Fixed**, **Recursive**, and **Semantic** chunking side-by-side (chunk count, length distribution).
- **Hybrid Search with RRF:** Combines dense vector similarity (`all-MiniLM-L6-v2` + ChromaDB) and sparse lexical search (`BM25Okapi`) using Reciprocal Rank Fusion, plus metadata filtering by `source_type`.
- **Cited LLM Generation:** Google Gemini generates grounded answers with inline `[1]`, `[2]` source citations.
- **Evaluation Dashboard:** Scores every query on **Context Precision**, **Faithfulness**, and **Answer Relevance** (via Gemini LLM-as-a-Judge or lexical heuristic fallback), plus retrieval/generation latency and CSV export.

---

## 🚀 Local Setup

1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Add your GEMINI_API_KEY in .env
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

5. **Run unit tests:**
   ```bash
   pytest tests/
   ```

---

## ☁️ Deploy on Render

This repository includes a `render.yaml` Blueprint for one-click deployment on [Render](https://render.com):

1. Push this project to a GitHub repository from VS Code.
2. In Render, click **New +** → **Blueprint** (or **Web Service**) and connect your GitHub repo.
3. Add `GEMINI_API_KEY` under **Environment Variables**.
4. Render will automatically run `pip install -r requirements.txt` and start the app with:
   ```bash
   streamlit run app.py --server.port $PORT --server.address 0.0.0.0
   ```
