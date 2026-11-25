"""Streamlit UI for Multi-Source RAG with Evaluation Dashboard."""

import os
import pandas as pd
import plotly.express as px
import streamlit as st

from src.chunking import chunk_documents, compare_chunking_strategies
from src.config import settings
from src.embeddings import EmbeddingModel
from src.evaluator import RAGEvaluator
from src.generator import RAGGenerator
from src.ingestion import Document, load_csv, load_pdf, load_text, load_web
from src.retriever import HybridRetriever
from src.vector_store import VectorStore

st.set_page_config(
    page_title="CiteScope — Multi-Source RAG & Eval",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def get_embedder() -> EmbeddingModel:
    return EmbeddingModel()


@st.cache_resource
def get_vector_store() -> VectorStore:
    return VectorStore(embedder=get_embedder())


def init_state() -> None:
    if "raw_docs" not in st.session_state:
        st.session_state.raw_docs: list[Document] = []
    if "eval_history" not in st.session_state:
        st.session_state.eval_history: list[dict] = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history: list[dict] = []


init_state()
vector_store = get_vector_store()
retriever = HybridRetriever(vector_store)

# --- Sidebar ---
with st.sidebar:
    st.title("⚙️ RAG Configuration")
    llm_provider = st.selectbox("LLM Provider", ["openrouter", "gemini"], index=0)
    if llm_provider == "openrouter":
        api_key_input = st.text_input(
            "OpenRouter API Key",
            value=settings.openrouter_api_key,
            type="password",
            help="Get a key at https://openrouter.ai/keys",
        )
        model_input = st.text_input(
            "OpenRouter Model",
            value=settings.openrouter_model,
            help="e.g., openrouter/auto, google/gemini-2.0-flash-001, meta-llama/llama-3.3-70b-instruct:free",
        )
    else:
        api_key_input = st.text_input(
            "Gemini API Key",
            value=settings.gemini_api_key,
            type="password",
            help="Get a key at https://aistudio.google.com/apikey",
        )
        model_input = st.text_input("Gemini Model", value=settings.gemini_model)

    retrieval_mode = st.selectbox("Retrieval Mode", ["hybrid", "vector", "bm25"], index=0)
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=4)
    source_filter = st.selectbox("Metadata Filter (Source Type)", ["All", "pdf", "web", "csv", "text"])

    st.divider()
    st.metric("Indexed Chunks in ChromaDB", vector_store.count())
    st.metric("Evaluated Queries", len(st.session_state.eval_history))

    if st.button("🗑️ Clear Vector Store", use_container_width=True):
        vector_store.clear()
        st.session_state.raw_docs = []
        st.success("Vector store cleared.")
        st.rerun()

generator = RAGGenerator(provider=llm_provider, api_key=api_key_input, model_name=model_input)
evaluator = RAGEvaluator(provider=llm_provider, api_key=api_key_input, model_name=model_input)

st.title("🔍 CiteScope — Multi-Source RAG & Evaluation Dashboard")
st.caption("Ingest PDFs, Web Pages, CSVs, and Text • Compare Chunking Strategies • Hybrid Search (BM25 + Vector) • Measure RAG Quality")

tab_ask, tab_ingest, tab_chunk_lab, tab_eval = st.tabs(
    ["💬 Ask & Cite", "📥 Ingest Sources", "🧪 Chunking Lab", "📊 Evaluation Dashboard"]
)

# --- Tab 1: Ask & Cite ---
with tab_ask:
    query = st.text_input(
        "Ask a question across your ingested knowledge base:",
        placeholder="e.g., How does hybrid search improve retrieval recall?",
    )
    col_ask, col_judge = st.columns([1, 2])
    with col_ask:
        run_query = st.button("🔍 Retrieve & Answer", type="primary", use_container_width=True)
    with col_judge:
        use_llm_judge = st.checkbox("Use LLM-as-a-Judge for evaluation", value=generator.is_configured)

    if run_query and query.strip():
        where_filter = None if source_filter == "All" else {"source_type": source_filter}
        with st.spinner("Retrieving context and generating answer..."):
            contexts, ret_ms = retriever.retrieve(
                query=query,
                top_k=top_k,
                mode=retrieval_mode,
                where=where_filter,
            )
            gen_result = generator.generate(query=query, contexts=contexts)
            eval_scores = evaluator.evaluate(
                query=query,
                answer=gen_result["answer"],
                contexts=contexts,
                use_llm_judge=use_llm_judge,
            )

        st.session_state.eval_history.append(
            {
                "query": query,
                "mode": retrieval_mode,
                "top_k": top_k,
                "retrieval_ms": ret_ms,
                "generation_ms": gen_result["generation_latency_ms"],
                **eval_scores,
            }
        )

        st.subheader("Answer")
        st.markdown(gen_result["answer"])

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Context Precision", f"{eval_scores['context_precision']:.2f}")
        m2.metric("Faithfulness", f"{eval_scores['faithfulness']:.2f}")
        m3.metric("Answer Relevance", f"{eval_scores['answer_relevance']:.2f}")
        m4.metric("Retrieval Latency", f"{ret_ms} ms")
        m5.metric("Gen Latency", f"{gen_result['generation_latency_ms']} ms")
        st.caption(f"Evaluation method: `{eval_scores['method']}` — {eval_scores['reasoning']}")

        if gen_result["citations"]:
            st.subheader("Sources & Retrieved Chunks")
            for cite in gen_result["citations"]:
                with st.expander(f"[{cite['index']}] {cite['source']} ({cite['source_type']}) — score: {cite['score']}"):
                    st.write(cite["snippet"])

# --- Tab 2: Ingest Sources ---
with tab_ingest:
    st.subheader("1. Choose Chunking Strategy for Indexing")
    c1, c2, c3 = st.columns(3)
    with c1:
        chunk_strategy = st.selectbox("Strategy", ["recursive", "fixed", "semantic"])
    with c2:
        chunk_size = st.number_input("Chunk Size (chars)", min_value=150, max_value=2000, value=500, step=50)
    with c3:
        chunk_overlap = st.number_input("Chunk Overlap (chars)", min_value=0, max_value=500, value=100, step=25)

    st.subheader("2. Add Sources")
    col_file, col_web = st.columns(2)

    with col_file:
        uploaded_files = st.file_uploader(
            "Upload PDF, CSV, TXT, or MD files",
            type=["pdf", "csv", "txt", "md"],
            accept_multiple_files=True,
        )
        if st.button("📄 Index Uploaded Files", use_container_width=True) and uploaded_files:
            loaded_docs: list[Document] = []
            for uf in uploaded_files:
                ext = uf.name.lower().rsplit(".", 1)[-1]
                if ext == "pdf":
                    loaded_docs.extend(load_pdf(uf, filename=uf.name))
                elif ext == "csv":
                    loaded_docs.extend(load_csv(uf, filename=uf.name))
                else:
                    loaded_docs.extend(load_text(uf.getvalue(), filename=uf.name))

            if loaded_docs:
                embed_fn = get_embedder().embed_texts if chunk_strategy == "semantic" else None
                chunks = chunk_documents(
                    loaded_docs,
                    strategy=chunk_strategy,
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                    embed_fn=embed_fn,
                )
                count = vector_store.add_chunks(chunks)
                st.session_state.raw_docs.extend(loaded_docs)
                st.success(f"Indexed {count} chunks from {len(uploaded_files)} file(s) using '{chunk_strategy}' chunking.")

    with col_web:
        web_url = st.text_input("Fetch a Web Page URL", placeholder="https://en.wikipedia.org/wiki/Retrieval-augmented_generation")
        if st.button("🌐 Fetch & Index URL", use_container_width=True) and web_url.strip():
            try:
                web_docs = load_web(web_url.strip())
                if web_docs:
                    embed_fn = get_embedder().embed_texts if chunk_strategy == "semantic" else None
                    chunks = chunk_documents(
                        web_docs,
                        strategy=chunk_strategy,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                        embed_fn=embed_fn,
                    )
                    count = vector_store.add_chunks(chunks)
                    st.session_state.raw_docs.extend(web_docs)
                    st.success(f"Indexed {count} chunks from {web_url}.")
                else:
                    st.warning("No readable text extracted from the URL.")
            except Exception as exc:
                st.error(f"Failed to fetch URL: {exc}")

    st.divider()
    sample_path = os.path.join("sample_docs", "sample_ai_notes.txt")
    if os.path.exists(sample_path):
        if st.button("⚡ Load & Index Sample AI Notes", use_container_width=True):
            sample_docs = load_text(sample_path, filename="sample_ai_notes.txt")
            chunks = chunk_documents(
                sample_docs,
                strategy=chunk_strategy,
                chunk_size=int(chunk_size),
                chunk_overlap=int(chunk_overlap),
            )
            count = vector_store.add_chunks(chunks)
            st.session_state.raw_docs.extend(sample_docs)
            st.success(f"Indexed {count} chunks from sample_ai_notes.txt.")

# --- Tab 3: Chunking Lab ---
with tab_chunk_lab:
    st.subheader("Compare Fixed vs. Recursive vs. Semantic Chunking")
    if not st.session_state.raw_docs:
        st.info("Ingest at least one document (or load Sample AI Notes in the Ingest tab) to compare chunking strategies.")
    else:
        if st.button("🧪 Run Chunking Comparison", type="primary"):
            with st.spinner("Running all 3 chunking strategies..."):
                comparison = compare_chunking_strategies(
                    st.session_state.raw_docs,
                    chunk_size=500,
                    chunk_overlap=100,
                    embed_fn=get_embedder().embed_texts,
                )

            rows = [
                {
                    "Strategy": strat,
                    "Total Chunks": stats["num_chunks"],
                    "Avg Length (chars)": stats["avg_length"],
                    "Min Length": stats["min_length"],
                    "Max Length": stats["max_length"],
                    "Std Dev": stats["std_length"],
                }
                for strat, stats in comparison.items()
            ]
            df_comp = pd.DataFrame(rows)
            st.dataframe(df_comp, use_container_width=True, hide_index=True)

            col_c1, col_c2 = st.columns(2)
            with col_c1:
                fig_count = px.bar(df_comp, x="Strategy", y="Total Chunks", color="Strategy", title="Chunk Count by Strategy")
                st.plotly_chart(fig_count, use_container_width=True)
            with col_c2:
                fig_len = px.bar(df_comp, x="Strategy", y="Avg Length (chars)", color="Strategy", title="Average Chunk Size by Strategy")
                st.plotly_chart(fig_len, use_container_width=True)

# --- Tab 4: Evaluation Dashboard ---
with tab_eval:
    st.subheader("RAG Pipeline Evaluation Metrics")
    if not st.session_state.eval_history:
        st.info("Run one or more queries in the 'Ask & Cite' tab to populate the evaluation dashboard.")
    else:
        df_eval = pd.DataFrame(st.session_state.eval_history)

        avg_cp = df_eval["context_precision"].mean()
        avg_faith = df_eval["faithfulness"].mean()
        avg_rel = df_eval["answer_relevance"].mean()
        avg_lat = df_eval["retrieval_ms"].mean()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Avg Context Precision", f"{avg_cp:.2f}")
        k2.metric("Avg Faithfulness", f"{avg_faith:.2f}")
        k3.metric("Avg Answer Relevance", f"{avg_rel:.2f}")
        k4.metric("Avg Retrieval Latency", f"{avg_lat:.1f} ms")

        melted = df_eval.melt(
            id_vars=["query", "mode"],
            value_vars=["context_precision", "faithfulness", "answer_relevance"],
            var_name="Metric",
            value_name="Score",
        )
        fig_scores = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="mode",
            barmode="group",
            title="RAG Quality Scores by Retrieval Mode",
            range_y=[0, 1.05],
        )
        st.plotly_chart(fig_scores, use_container_width=True)

        st.subheader("Query Evaluation Log")
        st.dataframe(
            df_eval[
                [
                    "query",
                    "mode",
                    "context_precision",
                    "faithfulness",
                    "answer_relevance",
                    "overall_score",
                    "retrieval_ms",
                    "generation_ms",
                    "method",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        csv_bytes = df_eval.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Evaluation Report (CSV)",
            data=csv_bytes,
            file_name="rag_evaluation_report.csv",
            mime="text/csv",
        )
