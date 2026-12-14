"""A small HTTP API so other tools (a chatbot, an n8n workflow, a script)
can ask questions without the web page.

Run with:  uvicorn src.reportqa.api:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.

It indexes every PDF in data/reports/ when it starts.
"""

from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel

from .pipeline import ReportQA

app = FastAPI(title="Report Q&A assistant")
qa = ReportQA.from_folder("data/reports")


class Question(BaseModel):
    question: str
    top_k: int = 5


@app.post("/ask")
def ask(q: Question) -> dict:
    answer = qa.ask(q.question, k=q.top_k)
    return {
        "answer": answer.text,
        "citations": [asdict(c) for c in answer.citations],
        "invalid_citations": answer.invalid_citations,
        "unsupported_numbers": answer.unsupported_numbers,
        "retrieved_pages": [{"report": c.report, "page": c.page} for c in answer.chunks],
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_indexed": len(qa.chunks)}
