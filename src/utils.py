# ================================
# Utility functions for loading and chunking documents
# ================================

import PyPDF2  # for reading PDF files
from pathlib import Path

# -------- List all supported documents in the data folder --------
def list_documents(data_dir: Path):
    """Return a list of all .txt, .md, and .pdf files in the given folder."""
    files = []
    for ext in ("*.txt", "*.md", "*.pdf"):
        files.extend(sorted(data_dir.glob(ext)))  # find all files matching the pattern
    return files


# -------- Read text from TXT or MD files --------
def load_text_from_txt(path: Path) -> str:
    """Read a .txt or .md file and return its content."""
    return path.read_text(encoding="utf-8")


# -------- Read text from PDF files --------
def load_text_from_pdf(path: Path) -> str:
    """Extract text from each page of a PDF file."""
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
    return "\n".join(text)


# -------- Generic function to load any supported document --------
def load_document(path: Path) -> str:
    """Decide how to read a document based on its file extension."""
    if path.suffix.lower() in [".txt", ".md"]:
        return load_text_from_txt(path)
    elif path.suffix.lower() == ".pdf":
        return load_text_from_pdf(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")


# -------- Split text into overlapping chunks --------
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100):
    """
    Split text into overlapping chunks.
    Example:
        chunk1 = chars 0-800
        chunk2 = chars 600-1400
    Overlap keeps some shared text between chunks.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end].strip()  # remove extra spaces/newlines
        if chunk:
            chunks.append(chunk)
        start = end - overlap  # move window forward with overlap

    return chunks
