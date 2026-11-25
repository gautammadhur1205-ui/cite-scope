"""Multi-source document ingestion for PDF, Web URLs, CSV, and Text/Markdown."""

from dataclasses import dataclass, field
import io
import logging
from typing import BinaryIO, Union

import pandas as pd
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents a loaded document with content and source metadata."""

    content: str
    metadata: dict = field(default_factory=dict)


def load_pdf(file_obj: Union[str, BinaryIO], filename: str = "document.pdf") -> list[Document]:
    """Extract text page-by-page from a PDF file path or file-like object."""
    reader = PdfReader(file_obj)
    docs: list[Document] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(
                    content=text,
                    metadata={
                        "source": filename,
                        "source_type": "pdf",
                        "page": idx,
                    },
                )
            )
    logger.info("Loaded %d non-empty pages from PDF '%s'", len(docs), filename)
    return docs


def load_web(url: str, timeout: int = 15) -> list[Document]:
    """Fetch and extract main text content from a web URL."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MultiSourceRAG/1.0)"}
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else url
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
    cleaned_text = "\n".join(line for line in lines if line)

    if not cleaned_text:
        return []

    logger.info("Loaded web page '%s' (%d chars)", url, len(cleaned_text))
    return [
        Document(
            content=cleaned_text,
            metadata={
                "source": url,
                "source_type": "web",
                "title": title,
            },
        )
    ]


def load_csv(
    file_obj: Union[str, BinaryIO],
    filename: str = "data.csv",
    rows_per_doc: int = 10,
) -> list[Document]:
    """Load a CSV file and group rows into structured text documents."""
    if isinstance(file_obj, (bytes, bytearray)):
        file_obj = io.BytesIO(file_obj)

    df = pd.read_csv(file_obj)
    docs: list[Document] = []

    for start in range(0, len(df), rows_per_doc):
        batch = df.iloc[start : start + rows_per_doc]
        row_texts = []
        for row_idx, row in batch.iterrows():
            fields = [f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])]
            row_texts.append(f"Row {row_idx + 1} | " + " | ".join(fields))

        content = "\n".join(row_texts).strip()
        if content:
            docs.append(
                Document(
                    content=content,
                    metadata={
                        "source": filename,
                        "source_type": "csv",
                        "row_range": f"{start + 1}-{min(start + rows_per_doc, len(df))}",
                    },
                )
            )

    logger.info("Loaded %d row-batches from CSV '%s'", len(docs), filename)
    return docs


def load_text(file_obj: Union[str, BinaryIO, bytes], filename: str = "notes.txt") -> list[Document]:
    """Load plain text or Markdown content."""
    if isinstance(file_obj, str):
        with open(file_obj, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    elif isinstance(file_obj, (bytes, bytearray)):
        text = file_obj.decode("utf-8", errors="ignore")
    else:
        raw = file_obj.read()
        text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)

    text = text.strip()
    if not text:
        return []

    return [
        Document(
            content=text,
            metadata={
                "source": filename,
                "source_type": "text",
            },
        )
    ]
