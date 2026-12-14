"""Step 1: turn a PDF into small text chunks that remember their page number.

Why chunks? A 60-page report is too much text to search well as one block,
and sending all of it to the model for every question is slow and costly.
Small chunks let us find and send only the parts that matter.

Why keep the page number? So every answer can point back to a page the
reader can check.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from . import config


@dataclass
class Chunk:
    text: str
    report: str  # file name, e.g. "bcg-ai-at-work-2025.pdf"
    page: int  # 1-based page number, as printed in a PDF viewer
    chunk_id: str  # unique id, e.g. "bcg-ai-at-work-2025.pdf:p12:c0"


def clean_text(text: str) -> str:
    """Tidy text extracted from a PDF."""
    text = re.sub(r"-\n(\w)", r"\1", text)  # join words hyphenated across lines
    text = re.sub(r"\s+", " ", text)  # collapse newlines and repeated spaces
    return text.strip()


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of `size` words, each overlapping the last by `overlap` words."""
    words = text.split()
    if not words:
        return []
    step = size - overlap
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return pieces


def load_pdf(path: str | Path) -> list[Chunk]:
    """Read a PDF page by page and return its chunks.

    We chunk each page separately (never across a page break) so that
    every chunk belongs to exactly one page.
    """
    path = Path(path)
    reader = PdfReader(path)
    chunks = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if len(text.split()) < 20:  # skip near-empty pages (covers, image-only pages)
            continue
        for i, piece in enumerate(split_words(text, config.CHUNK_WORDS, config.CHUNK_OVERLAP)):
            chunks.append(Chunk(piece, path.name, page_number, f"{path.name}:p{page_number}:c{i}"))
    return chunks


def load_folder(folder: str | Path) -> list[Chunk]:
    """Load every PDF in a folder."""
    chunks = []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        chunks.extend(load_pdf(pdf))
    return chunks
