"""Unit tests for ingestion, chunking, and evaluation modules."""

import hashlib
from src.chunking import compare_chunking_strategies, fixed_chunking, recursive_chunking, semantic_chunking
from src.embeddings import EmbeddingModel
from src.evaluator import RAGEvaluator
from src.ingestion import Document, load_text
from src.retriever import HybridRetriever
from src.vector_store import VectorStore


def _mock_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic lightweight 8-dim embedding for offline unit testing."""
    vectors = []
    for t in texts:
        digest = hashlib.sha256(t.encode()).digest()
        vec = [b / 255.0 for b in digest[:8]]
        vectors.append(vec)
    return vectors


def test_load_text_and_chunking_strategies():
    docs = load_text("sample_docs/sample_ai_notes.txt", filename="sample_ai_notes.txt")
    assert len(docs) == 1
    assert docs[0].metadata["source_type"] == "text"

    fixed = fixed_chunking(docs, chunk_size=200, chunk_overlap=40)
    recursive = recursive_chunking(docs, chunk_size=200, chunk_overlap=40)
    semantic = semantic_chunking(docs, embed_fn=_mock_embed, similarity_threshold=0.5, max_chunk_size=400)

    assert len(fixed) > 1
    assert len(recursive) > 1
    assert len(semantic) >= 1
    assert all(c.metadata["chunk_strategy"] == "fixed" for c in fixed)
    assert all(c.metadata["chunk_strategy"] == "recursive" for c in recursive)
    assert all(c.metadata["chunk_strategy"] == "semantic" for c in semantic)


def test_compare_chunking_strategies():
    docs = [Document(content="Sentence one about RAG. Sentence two about vectors.\n\nParagraph two about BM25.", metadata={"source": "test.txt"})]
    stats = compare_chunking_strategies(docs, chunk_size=60, chunk_overlap=10, embed_fn=_mock_embed)
    assert set(stats.keys()) == {"fixed", "recursive", "semantic"}
    for key in stats:
        assert stats[key]["num_chunks"] >= 1
        assert stats[key]["avg_length"] > 0


def test_heuristic_evaluator():
    evaluator = RAGEvaluator(provider="openrouter", api_key="")
    contexts = [{"text": "Hybrid search combines BM25 lexical matching with dense vector similarity."}]
    scores = evaluator.evaluate(
        query="What does hybrid search combine?",
        answer="Hybrid search combines BM25 lexical matching with vector similarity.",
        contexts=contexts,
        use_llm_judge=False,
    )
    assert scores["method"] == "heuristic"
    assert 0.0 <= scores["context_precision"] <= 1.0
    assert 0.0 <= scores["faithfulness"] <= 1.0
    assert 0.0 <= scores["answer_relevance"] <= 1.0


def test_end_to_end_lightweight_retrieval():
    docs = load_text("sample_docs/sample_ai_notes.txt", filename="sample_ai_notes.txt")
    chunks = recursive_chunking(docs, chunk_size=250, chunk_overlap=50)
    store = VectorStore(in_memory=True, embedder=EmbeddingModel(backend="lightweight"))
    added = store.add_chunks(chunks, batch_size=50)
    assert added == len(chunks)

    retriever = HybridRetriever(store)
    results, latency_ms = retriever.retrieve("How does hybrid search work?", top_k=3, mode="hybrid")
    assert len(results) > 0
    assert latency_ms >= 0
