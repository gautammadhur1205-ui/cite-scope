"""Chunking strategies (Fixed, Recursive, Semantic) and comparative analysis."""

from dataclasses import dataclass, field
import hashlib
import re
from typing import Any, Callable, Optional

import numpy as np

from src.ingestion import Document


@dataclass
class Chunk:
    """A text chunk with source metadata and deterministic ID."""

    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def _make_chunk_id(source: str, strategy: str, idx: int, text: str) -> str:
    digest = hashlib.md5(f"{source}:{strategy}:{idx}:{text[:64]}".encode()).hexdigest()[:10]
    return f"{strategy}_{idx}_{digest}"


def fixed_chunking(
    docs: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Split documents into fixed-size character windows with overlap."""
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    chunks: list[Chunk] = []
    step = max(1, chunk_size - chunk_overlap)

    for doc in docs:
        text = doc.content
        source = str(doc.metadata.get("source", "unknown"))
        for idx, start in enumerate(range(0, len(text), step)):
            piece = text[start : start + chunk_size].strip()
            if not piece:
                continue
            meta = {**doc.metadata, "chunk_strategy": "fixed", "chunk_index": len(chunks)}
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(source, "fixed", len(chunks), piece),
                    text=piece,
                    metadata=meta,
                )
            )
            if start + chunk_size >= len(text):
                break
    return chunks


def _recursive_split(text: str, separators: list[str], chunk_size: int) -> list[str]:
    if len(text) <= chunk_size or not separators:
        return [text] if text.strip() else []

    sep = separators[0]
    parts = text.split(sep) if sep else list(text)
    merged: list[str] = []
    current = ""

    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                merged.append(current.strip())
            if len(part) > chunk_size and len(separators) > 1:
                merged.extend(_recursive_split(part, separators[1:], chunk_size))
                current = ""
            else:
                current = part

    if current.strip():
        merged.append(current.strip())
    return merged


def recursive_chunking(
    docs: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Split documents hierarchically on paragraphs, newlines, sentences, and spaces."""
    separators = ["\n\n", "\n", ". ", " "]
    chunks: list[Chunk] = []

    for doc in docs:
        source = str(doc.metadata.get("source", "unknown"))
        raw_pieces = _recursive_split(doc.content, separators, chunk_size)

        for i, piece in enumerate(raw_pieces):
            if chunk_overlap > 0 and i > 0:
                tail = raw_pieces[i - 1][-chunk_overlap:].strip()
                if tail and len(tail) + len(piece) + 1 <= int(chunk_size * 1.25):
                    piece = f"{tail} {piece}"

            meta = {**doc.metadata, "chunk_strategy": "recursive", "chunk_index": len(chunks)}
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(source, "recursive", len(chunks), piece),
                    text=piece,
                    metadata=meta,
                )
            )
    return chunks


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0


def _token_jaccard(a: str, b: str) -> float:
    set_a = set(re.findall(r"\w+", a.lower()))
    set_b = set(re.findall(r"\w+", b.lower()))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def semantic_chunking(
    docs: list[Document],
    embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
    similarity_threshold: float = 0.45,
    max_chunk_size: int = 800,
) -> list[Chunk]:
    """Group consecutive sentences based on semantic similarity."""
    chunks: list[Chunk] = []

    for doc in docs:
        source = str(doc.metadata.get("source", "unknown"))
        sentences = _split_sentences(doc.content)
        if not sentences:
            continue

        embeddings = None
        if embed_fn is not None and len(sentences) > 1:
            embeddings = np.array(embed_fn(sentences), dtype=float)

        current_group = [sentences[0]]
        for idx in range(1, len(sentences)):
            if embeddings is not None:
                sim = _cosine_sim(embeddings[idx - 1], embeddings[idx])
            else:
                sim = _token_jaccard(sentences[idx - 1], sentences[idx])

            projected_len = sum(len(s) for s in current_group) + len(sentences[idx]) + 1
            if sim >= similarity_threshold and projected_len <= max_chunk_size:
                current_group.append(sentences[idx])
            else:
                text = " ".join(current_group).strip()
                meta = {**doc.metadata, "chunk_strategy": "semantic", "chunk_index": len(chunks)}
                chunks.append(
                    Chunk(
                        chunk_id=_make_chunk_id(source, "semantic", len(chunks), text),
                        text=text,
                        metadata=meta,
                    )
                )
                current_group = [sentences[idx]]

        if current_group:
            text = " ".join(current_group).strip()
            meta = {**doc.metadata, "chunk_strategy": "semantic", "chunk_index": len(chunks)}
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(source, "semantic", len(chunks), text),
                    text=text,
                    metadata=meta,
                )
            )
    return chunks


def chunk_documents(
    docs: list[Document],
    strategy: str = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
) -> list[Chunk]:
    """Dispatch chunking by strategy name ('fixed', 'recursive', or 'semantic')."""
    strategy = strategy.lower().strip()
    if strategy == "fixed":
        return fixed_chunking(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if strategy == "recursive":
        return recursive_chunking(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if strategy == "semantic":
        return semantic_chunking(docs, embed_fn=embed_fn, max_chunk_size=max(chunk_size, 600))
    raise ValueError(f"Unknown chunking strategy: {strategy}")


def compare_chunking_strategies(
    docs: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
) -> dict[str, dict[str, Any]]:
    """Run all three chunking strategies and return comparative statistics."""
    results: dict[str, dict[str, Any]] = {}
    for strategy in ("fixed", "recursive", "semantic"):
        chunks = chunk_documents(
            docs,
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embed_fn=embed_fn,
        )
        lengths = [len(c.text) for c in chunks] or [0]
        results[strategy] = {
            "num_chunks": len(chunks),
            "avg_length": round(float(np.mean(lengths)), 1),
            "min_length": int(np.min(lengths)),
            "max_length": int(np.max(lengths)),
            "std_length": round(float(np.std(lengths)), 1),
            "chunks": chunks,
        }
    return results
