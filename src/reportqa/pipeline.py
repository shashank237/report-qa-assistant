"""Ties the three steps together: load PDFs once, then answer many questions."""

from pathlib import Path

from . import config
from .answer import Answer, ask_llm
from .ingest import Chunk, load_folder, load_pdf
from .retrieve import make_retriever


class ReportQA:
    def __init__(self, chunks: list[Chunk], retriever: str = config.RETRIEVER):
        if not chunks:
            raise ValueError("No text found. Is the PDF scanned images only?")
        self.chunks = chunks
        self.retriever = make_retriever(chunks, retriever)

    @classmethod
    def from_folder(cls, folder: str | Path, **kwargs) -> "ReportQA":
        return cls(load_folder(folder), **kwargs)

    @classmethod
    def from_pdfs(cls, paths: list[str | Path], **kwargs) -> "ReportQA":
        return cls([c for p in paths for c in load_pdf(p)], **kwargs)

    def ask(self, question: str, k: int = config.TOP_K, **kwargs) -> Answer:
        hits = self.retriever.search(question, k)
        return ask_llm(question, [chunk for chunk, _score in hits], **kwargs)
