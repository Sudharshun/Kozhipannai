"""
Ingest PDF and Word documents, extract text, and chunk for training.
"""
from pathlib import Path
import re
from typing import Iterator

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None


def extract_text_pdf(path: Path) -> str:
    if fitz is None:
        raise ImportError("Install PyMuPDF: pip install PyMuPDF")
    text_parts = []
    doc = fitz.open(path)
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    return "\n".join(text_parts)


def extract_text_docx(path: Path) -> str:
    if DocxDocument is None:
        raise ImportError("Install python-docx: pip install python-docx")
    doc = DocxDocument(path)
    return "\n".join(p.text for p in doc.paragraphs)


def extract_text(path: Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_pdf(path)
    if suffix in (".docx", ".doc"):
        return extract_text_docx(path)
    raise ValueError(f"Unsupported format: {suffix}. Use .pdf or .docx")


def chunk_text(
    text: str,
    chunk_size: int = 1024,
    overlap: int = 128,
    min_chunk_len: int = 50,
) -> Iterator[str]:
    """Split text into overlapping chunks by character count."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text or len(text) < min_chunk_len:
        return
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if len(chunk.strip()) >= min_chunk_len:
            yield chunk.strip()
        start = end - overlap
        if start >= len(text):
            break


def ingest_directory(
    raw_docs_dir: str | Path,
    chunk_size: int = 1024,
    chunk_overlap: int = 128,
) -> list[dict]:
    """
    Scan raw_docs_dir for .pdf and .docx, extract text, chunk, and return
    list of {"text": chunk, "source": filename}.
    """
    raw_docs_dir = Path(raw_docs_dir)
    if not raw_docs_dir.is_dir():
        return []

    chunks = []
    for path in raw_docs_dir.rglob("*"):
        if path.suffix.lower() not in (".pdf", ".docx", ".doc"):
            continue
        try:
            text = extract_text(path)
        except Exception as e:
            print(f"Skip {path}: {e}")
            continue
        for i, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)):
            chunks.append({
                "text": chunk,
                "source": path.name,
                "chunk_id": i,
            })
    return chunks
