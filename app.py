"""CiteScope — Multi-Source RAG & Evaluation Workbench."""

import html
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
    page_title="CiteScope | RAG & Retrieval Evaluation",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

code, pre, .mono {
    font-family: 'JetBrains Mono', monospace !important;
}

/* Hide default Streamlit chrome clutter */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(11, 15, 23, 0.85);
    backdrop-filter: blur(8px);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}

/* Top Workbench Header */
.cs-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 1.1rem 1.4rem;
    margin-bottom: 1.25rem;
    background: linear-gradient(135deg, #111827 0%, #0F172A 100%);
    border: 1px solid #1F2937;
    border-radius: 12px;
}

.cs-brand {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
}

.cs-title {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F9FAFB;
    margin: 0;
}

.cs-subtitle {
    font-size: 0.85rem;
    color: #9CA3AF;
    margin: 0;
}

.cs-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.cs-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    padding: 0.3rem 0.65rem;
    border-radius: 999px;
    background: #1E293B;
    border: 1px solid #334155;
    color: #CBD5E1;
}

.cs-pill-accent {
    background: rgba(59, 130, 246, 0.14);
    border-color: rgba(59, 130, 246, 0.4);
    color: #93C5FD;
}

/* Cards */
.cs-card {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 0.85rem;
}

.cs-query-banner {
    background: #0F172A;
    border-left: 3px solid #3B82F6;
    padding: 0.75rem 1rem;
    border-radius: 0 8px 8px 0;
    margin-bottom: 0.75rem;
    font-weight: 500;
    color: #F3F4F6;
}

.cs-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    padding: 0.15rem 0.45rem;
    border-radius: 4px;
    background: #1E293B;
    color: #93C5FD;
    border: 1px solid #334155;
    margin-right: 0.4rem;
}

.cs-score-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin-top: 0.65rem;
    padding-top: 0.65rem;
    border-top: 1px solid #1F2937;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #9CA3AF;
}

.cs-score-val {
    color: #F3F4F6;
    font-weight: 600;
}

/* Tabs refinement */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1px solid #1F2937;
}

.stTabs [data-baseweb="tab"] {
    padding: 0.6rem 1.1rem;
    font-weight: 500;
    font-size: 0.9rem;
    color: #9CA3AF;
    border-radius: 6px 6px 0 0;
}

.stTabs [aria-selected="true"] {
    color: #F9FAFB !important;
    background: rgba(59, 130, 246, 0.08);
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 0.8rem 1rem;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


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
    if "pending_query" not in st.session_state:
        st.session_state.pending_query: str = ""


init_state()
vector_store = get_vector_store()
retriever = HybridRetriever(vector_store)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Pipeline Configuration")
    llm_provider = st.selectbox("LLM Provider", ["openrouter", "gemini"], index=0)
    if llm_provider == "openrouter":
        api_key_input = st.text_input(
            "OpenRouter API Key",
            value=settings.openrouter_api_key,
            type="password",
            help="Create a key at https://openrouter.ai/keys",
        )
        model_input = st.text_input(
            "Model Identifier",
            value=settings.openrouter_model,
            help="Examples: openrouter/auto, google/gemini-2.0-flash-001, meta-llama/llama-3.3-70b-instruct:free",
        )
    else:
        api_key_input = st.text_input(
            "Gemini API Key",
            value=settings.gemini_api_key,
            type="password",
            help="Create a key at https://aistudio.google.com/apikey",
        )
        model_input = st.text_input("Model Identifier", value=settings.gemini_model)

    st.divider()
    st.markdown("### Retrieval Parameters")
    retrieval_mode = st.selectbox(
        "Retriever",
        ["hybrid", "vector", "bm25"],
        index=0,
        format_func=lambda m: {
            "hybrid": "Hybrid (BM25 + Vector RRF)",
            "vector": "Dense Vector (Cosine)",
            "bm25": "Lexical (BM25Okapi)",
        }[m],
    )
    top_k = st.slider("Top-K Passages", min_value=1, max_value=10, value=4)
    source_filter = st.selectbox("Source Type Filter", ["All", "pdf", "web", "csv", "text"])

    st.divider()
    st.markdown("### Store Telemetry")
    c_m1, c_m2 = st.columns(2)
    c_m1.metric("Chunks", vector_store.count())
    c_m2.metric("Queries", len(st.session_state.eval_history))

    if st.button("Reset Vector Store", use_container_width=True):
        vector_store.clear()
        st.session_state.raw_docs = []
        st.session_state.chat_history = []
        st.rerun()

generator = RAGGenerator(provider=llm_provider, api_key=api_key_input, model_name=model_input)
evaluator = RAGEvaluator(provider=llm_provider, api_key=api_key_input, model_name=model_input)

# --- Header ---
chunk_count = vector_store.count()
status_label = f"Index: {chunk_count} chunks" if chunk_count > 0 else "Index: Empty"
st.markdown(
    f"""
    <div class="cs-header">
        <div class="cs-brand">
            <h1 class="cs-title">CiteScope</h1>
            <p class="cs-subtitle">Multi-Source Retrieval-Augmented Generation &amp; Evaluation Workbench</p>
        </div>
        <div class="cs-pills">
            <span class="cs-pill cs-pill-accent">{html.escape(status_label)}</span>
            <span class="cs-pill">Retriever: {html.escape(retrieval_mode)}</span>
            <span class="cs-pill">Top-K: {top_k}</span>
            <span class="cs-pill">Model: {html.escape(model_input)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _index_sample_corpus(strategy: str = "recursive", chunk_size: int = 500, chunk_overlap: int = 100) -> int:
    sample_path = os.path.join("sample_docs", "sample_ai_notes.txt")
    if not os.path.exists(sample_path):
        return 0
    sample_docs = load_text(sample_path, filename="sample_ai_notes.txt")
    chunks = chunk_documents(
        sample_docs,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    count = vector_store.add_chunks(chunks)
    st.session_state.raw_docs.extend(sample_docs)
    return count


def _execute_query(query_text: str, use_judge: bool) -> None:
    where_filter = None if source_filter == "All" else {"source_type": source_filter}
    with st.spinner("Running hybrid retrieval, generation, and evaluation..."):
        contexts, ret_ms = retriever.retrieve(
            query=query_text,
            top_k=top_k,
            mode=retrieval_mode,
            where=where_filter,
        )
        gen_result = generator.generate(query=query_text, contexts=contexts)
        eval_scores = evaluator.evaluate(
            query=query_text,
            answer=gen_result["answer"],
            contexts=contexts,
            use_llm_judge=use_judge,
        )

    record = {
        "query": query_text,
        "mode": retrieval_mode,
        "top_k": top_k,
        "retrieval_ms": ret_ms,
        "generation_ms": gen_result["generation_latency_ms"],
        "answer": gen_result["answer"],
        "citations": gen_result["citations"],
        **eval_scores,
    }
    st.session_state.eval_history.append(
        {k: v for k, v in record.items() if k not in ("answer", "citations")}
    )
    st.session_state.chat_history.insert(0, record)


# Quick-start bar when empty
if chunk_count == 0:
    q_col1, q_col2 = st.columns([3, 1])
    with q_col1:
        st.info("Knowledge base is empty. Load the built-in sample technical corpus or upload your own documents in Knowledge Ingestion.")
    with q_col2:
        if st.button("Load Sample Corpus", type="primary", use_container_width=True):
            added = _index_sample_corpus()
            if added:
                st.rerun()

tab_ask, tab_ingest, tab_chunk_lab, tab_eval = st.tabs(
    ["Query & Citations", "Knowledge Ingestion", "Chunking Benchmarks", "Evaluation Telemetry"]
)

# --- Tab 1: Query & Citations ---
with tab_ask:
    st.markdown("##### Sample Queries")
    sq1, sq2, sq3 = st.columns(3)
    if sq1.button("How does hybrid search improve recall?", use_container_width=True):
        st.session_state.pending_query = "How does hybrid search improve retrieval recall?"
    if sq2.button("Compare fixed, recursive, and semantic chunking", use_container_width=True):
        st.session_state.pending_query = "What is the difference between fixed, recursive, and semantic chunking?"
    if sq3.button("Which metrics evaluate RAG quality?", use_container_width=True):
        st.session_state.pending_query = "What metrics are used to evaluate a RAG pipeline?"

    with st.form("query_form", clear_on_submit=False):
        query_input = st.text_input(
            "Query",
            value=st.session_state.pending_query,
            placeholder="Ask a question grounded in your indexed documents...",
            label_visibility="collapsed",
        )
        col_run, col_cmp, col_judge = st.columns([1.2, 1.4, 2.4])
        with col_run:
            submit_query = st.form_submit_button("Run Query", type="primary", use_container_width=True)
        with col_cmp:
            compare_modes = st.form_submit_button("Compare Retrievers", use_container_width=True)
        with col_judge:
            use_llm_judge = st.checkbox(
                "Enable LLM-as-a-Judge scoring",
                value=generator.is_configured,
                help="Uses your configured LLM to score Context Precision, Faithfulness, and Answer Relevance.",
            )

    if submit_query and query_input.strip():
        st.session_state.pending_query = ""
        _execute_query(query_input.strip(), use_llm_judge)

    if compare_modes and query_input.strip():
        where_filter = None if source_filter == "All" else {"source_type": source_filter}
        cmp_rows = []
        for mode_name in ("hybrid", "vector", "bm25"):
            ctx_list, lat_ms = retriever.retrieve(
                query=query_input.strip(),
                top_k=top_k,
                mode=mode_name,
                where=where_filter,
            )
            top_score = ctx_list[0]["score"] if ctx_list else 0.0
            cmp_rows.append(
                {
                    "Retriever": mode_name.upper(),
                    "Hits": len(ctx_list),
                    "Top Score": top_score,
                    "Latency (ms)": lat_ms,
                    "Top Source": ctx_list[0]["metadata"].get("source", "-") if ctx_list else "-",
                }
            )
        st.markdown("##### Retriever Comparison")
        st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

    if st.session_state.chat_history:
        st.markdown("##### Query History")
        for idx, item in enumerate(st.session_state.chat_history):
            st.markdown(f'<div class="cs-query-banner">{html.escape(item["query"])}</div>', unsafe_allow_html=True)
            st.markdown(item["answer"])
            st.markdown(
                f"""
                <div class="cs-score-row">
                    <span>Mode: <span class="cs-score-val">{html.escape(item["mode"])}</span></span>
                    <span>Context Precision: <span class="cs-score-val">{item["context_precision"]:.2f}</span></span>
                    <span>Faithfulness: <span class="cs-score-val">{item["faithfulness"]:.2f}</span></span>
                    <span>Answer Relevance: <span class="cs-score-val">{item["answer_relevance"]:.2f}</span></span>
                    <span>Retrieval: <span class="cs-score-val">{item["retrieval_ms"]} ms</span></span>
                    <span>Generation: <span class="cs-score-val">{item["generation_ms"]} ms</span></span>
                    <span>Judge: <span class="cs-score-val">{html.escape(item["method"])}</span></span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if item["citations"]:
                with st.expander(f"Evidence Passages ({len(item['citations'])} retrieved)", expanded=(idx == 0)):
                    for cite in item["citations"]:
                        st.markdown(
                            f'<span class="cs-badge">[{cite["index"]}] {html.escape(str(cite["source_type"]))}</span> '
                            f'**{html.escape(str(cite["source"]))}** · score `{cite["score"]}`',
                            unsafe_allow_html=True,
                        )
                        st.caption(cite["snippet"])
            st.divider()

# --- Tab 2: Knowledge Ingestion ---
with tab_ingest:
    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        st.markdown("#### Ingestion Pipeline")
        c1, c2, c3 = st.columns(3)
        with c1:
            chunk_strategy = st.selectbox("Chunking Strategy", ["recursive", "fixed", "semantic"])
        with c2:
            chunk_size = st.number_input("Chunk Size (chars)", min_value=150, max_value=2000, value=500, step=50)
        with c3:
            chunk_overlap = st.number_input("Overlap (chars)", min_value=0, max_value=500, value=100, step=25)

        uploaded_files = st.file_uploader(
            "Upload Documents (PDF, CSV, TXT, Markdown)",
            type=["pdf", "csv", "txt", "md"],
            accept_multiple_files=True,
        )
        if st.button("Index Uploaded Files", type="primary", use_container_width=True) and uploaded_files:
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
                added = vector_store.add_chunks(chunks)
                st.session_state.raw_docs.extend(loaded_docs)
                st.success(f"Indexed {added} chunks from {len(uploaded_files)} file(s) using {chunk_strategy} chunking.")

        st.divider()
        web_url = st.text_input("Ingest Web URL", placeholder="https://en.wikipedia.org/wiki/Retrieval-augmented_generation")
        if st.button("Fetch & Index URL", use_container_width=True) and web_url.strip():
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
                    added = vector_store.add_chunks(chunks)
                    st.session_state.raw_docs.extend(web_docs)
                    st.success(f"Indexed {added} chunks from {web_url}.")
                else:
                    st.warning("No readable text extracted from that URL.")
            except Exception as exc:
                st.error(f"URL fetch failed: {exc}")

        if os.path.exists(os.path.join("sample_docs", "sample_ai_notes.txt")):
            if st.button("Load Sample Technical Corpus", use_container_width=True):
                added = _index_sample_corpus(
                    strategy=chunk_strategy,
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                )
                st.success(f"Indexed {added} chunks from sample_ai_notes.txt.")

    with col_right:
        st.markdown("#### Indexed Corpus Inspector")
        stored = vector_store.get_all_documents()
        if not stored:
            st.info("No chunks indexed yet.")
        else:
            corpus_rows = [
                {
                    "Chunk ID": d["chunk_id"],
                    "Source": d["metadata"].get("source", "unknown"),
                    "Type": d["metadata"].get("source_type", "unknown"),
                    "Strategy": d["metadata"].get("chunk_strategy", "-"),
                    "Chars": len(d["text"]),
                }
                for d in stored
            ]
            st.dataframe(pd.DataFrame(corpus_rows), use_container_width=True, hide_index=True, height=420)

# --- Tab 3: Chunking Benchmarks ---
with tab_chunk_lab:
    st.markdown("#### Chunking Strategy Comparison")
    if not st.session_state.raw_docs:
        st.info("Ingest at least one document (or click Load Sample Corpus) to benchmark chunking strategies.")
    else:
        b1, b2 = st.columns(2)
        lab_size = b1.slider("Target Chunk Size (chars)", 150, 1500, 500, step=50)
        lab_overlap = b2.slider("Target Overlap (chars)", 0, 300, 100, step=25)

        if st.button("Run Benchmark", type="primary"):
            with st.spinner("Benchmarking Fixed, Recursive, and Semantic chunking..."):
                comparison = compare_chunking_strategies(
                    st.session_state.raw_docs,
                    chunk_size=lab_size,
                    chunk_overlap=lab_overlap,
                    embed_fn=get_embedder().embed_texts,
                )
                st.session_state["last_chunk_comparison"] = comparison

        if "last_chunk_comparison" in st.session_state:
            comparison = st.session_state["last_chunk_comparison"]
            rows = [
                {
                    "Strategy": strat.capitalize(),
                    "Total Chunks": stats["num_chunks"],
                    "Avg Length": stats["avg_length"],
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
                fig_count = px.bar(
                    df_comp,
                    x="Strategy",
                    y="Total Chunks",
                    color="Strategy",
                    title="Total Chunks Produced",
                    template="plotly_dark",
                )
                fig_count.update_layout(paper_bgcolor="#0B0F17", plot_bgcolor="#111827", showlegend=False)
                st.plotly_chart(fig_count, use_container_width=True)
            with col_c2:
                fig_len = px.bar(
                    df_comp,
                    x="Strategy",
                    y="Avg Length",
                    color="Strategy",
                    title="Mean Chunk Size (chars)",
                    template="plotly_dark",
                )
                fig_len.update_layout(paper_bgcolor="#0B0F17", plot_bgcolor="#111827", showlegend=False)
                st.plotly_chart(fig_len, use_container_width=True)

            st.markdown("##### Inspect Generated Chunks")
            inspect_strat = st.selectbox("Select Strategy to Inspect", ["fixed", "recursive", "semantic"])
            sample_chunks = comparison[inspect_strat]["chunks"][:6]
            for i, ch in enumerate(sample_chunks, start=1):
                with st.expander(f"Chunk #{i} ({len(ch.text)} chars) — {ch.chunk_id}"):
                    st.write(ch.text)

# --- Tab 4: Evaluation Telemetry ---
with tab_eval:
    st.markdown("#### Evaluation Telemetry")

    bench_col1, bench_col2 = st.columns([3, 1])
    with bench_col1:
        st.caption("Track Context Precision, Faithfulness, Answer Relevance, and end-to-end latency across retrieval modes.")
    with bench_col2:
        if st.button("Run Benchmark Suite", use_container_width=True, disabled=(chunk_count == 0)):
            benchmark_queries = [
                "How does hybrid search improve retrieval recall?",
                "What is the difference between fixed and semantic chunking?",
                "What metrics evaluate a RAG pipeline?",
            ]
            for bq in benchmark_queries:
                _execute_query(bq, use_judge=generator.is_configured)
            st.rerun()

    if not st.session_state.eval_history:
        st.info("Run queries in Query & Citations (or click Run Benchmark Suite after indexing) to populate telemetry.")
    else:
        df_eval = pd.DataFrame(st.session_state.eval_history)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Avg Context Precision", f"{df_eval['context_precision'].mean():.2f}")
        k2.metric("Avg Faithfulness", f"{df_eval['faithfulness'].mean():.2f}")
        k3.metric("Avg Answer Relevance", f"{df_eval['answer_relevance'].mean():.2f}")
        k4.metric("Avg Retrieval Latency", f"{df_eval['retrieval_ms'].mean():.1f} ms")

        ch1, ch2 = st.columns(2)
        with ch1:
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
                title="Quality Scores by Retrieval Mode",
                range_y=[0, 1.05],
                template="plotly_dark",
            )
            fig_scores.update_layout(paper_bgcolor="#0B0F17", plot_bgcolor="#111827")
            st.plotly_chart(fig_scores, use_container_width=True)

        with ch2:
            df_eval["Run"] = range(1, len(df_eval) + 1)
            fig_lat = px.bar(
                df_eval,
                x="Run",
                y=["retrieval_ms", "generation_ms"],
                title="Latency Breakdown per Query (ms)",
                template="plotly_dark",
            )
            fig_lat.update_layout(paper_bgcolor="#0B0F17", plot_bgcolor="#111827")
            st.plotly_chart(fig_lat, use_container_width=True)

        st.markdown("##### Query Telemetry Log")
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
            "Export Telemetry CSV",
            data=csv_bytes,
            file_name="citescope_eval_telemetry.csv",
            mime="text/csv",
        )
