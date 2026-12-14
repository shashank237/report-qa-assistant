"""Score the assistant on a fixed set of test questions.

Each line of eval/questions.jsonl is one test case, for example:
  {"id": "q01", "question": "...", "report": "deloitte-state-of-ai-2026.pdf",
   "pages": [12], "answer_contains": ["34%"]}
Unanswerable questions (the reports don't say) have "unanswerable": true.

Metrics, all scored by code (no second LLM acting as a judge, so the
scores are cheap, repeatable and easy to explain):
- retrieval_hit:     did retrieval send the model at least one chunk from an expected page?
- citation_correct:  did the answer cite at least one expected page?
- answer_correct:    does the answer contain every expected key fact (usually a number)?
- refused_correctly: for unanswerable questions, did it say the reports don't answer it?
- false_refusal:     for answerable questions, did it wrongly say "not answered"?
- unsupported_numbers / invalid_citations: from the automatic checks in answer.py

Usage:
  python -m eval.run_eval --retrieval-only               # free, no LLM calls: compares retrievers
  python -m eval.run_eval --prompt v1
  python -m eval.run_eval --prompt v2 --retriever tfidf
"""

import argparse
import json
import time
from pathlib import Path

from src.reportqa import config
from src.reportqa.answer import numbers_in
from src.reportqa.ingest import load_folder
from src.reportqa.pipeline import ReportQA
from src.reportqa.retrieve import make_retriever

HERE = Path(__file__).parent


def load_questions() -> list[dict]:
    lines = (HERE / "questions.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def contains_fact(answer: str, fact: str) -> bool:
    """Loose match: case-insensitive text, or the same digits for numbers ("1,200" == "1200")."""
    if fact.lower() in answer.lower():
        return True
    fact_numbers = numbers_in(fact)
    return bool(fact_numbers) and fact_numbers <= numbers_in(answer)


def on_expected_page(report: str, page: int, case: dict) -> bool:
    return report == case["report"] and page in case["pages"]


def evaluate_retrieval(chunks, questions, k):
    print(f"Retrieval hit rate @ top {k} (answerable questions only):")
    answerable = [q for q in questions if not q.get("unanswerable")]
    for kind in ("tfidf", "embeddings"):
        retriever = make_retriever(chunks, kind)
        hits = sum(
            any(on_expected_page(c.report, c.page, q) for c, _ in retriever.search(q["question"], k))
            for q in answerable
        )
        print(f"  {kind:<11} {hits}/{len(answerable)} = {hits / len(answerable):.0%}")


def evaluate_answers(chunks, questions, prompt, k, pause, retriever):
    qa = ReportQA(chunks, retriever=retriever)
    rows = []
    for i, q in enumerate(questions, start=1):
        answer = qa.ask(q["question"], k=k, prompt_version=prompt)
        row = {"id": q["id"], "question": q["question"], "answer": answer.text,
               "unsupported_numbers": answer.unsupported_numbers,
               "invalid_citations": answer.invalid_citations}
        if q.get("unanswerable"):
            row["refused_correctly"] = answer.is_not_found
        else:
            row["retrieval_hit"] = any(on_expected_page(c.report, c.page, q) for c in answer.chunks)
            row["citation_correct"] = any(on_expected_page(c.report, c.page, q) for c in answer.citations)
            row["answer_correct"] = all(contains_fact(answer.text, f) for f in q.get("answer_contains", []))
            row["false_refusal"] = answer.is_not_found
        rows.append(row)
        print(f"[{i}/{len(questions)}] {q['id']}: {short(row)}")
        time.sleep(pause)  # stay under the free tier's requests-per-minute limit
    return rows


def short(row):
    keys = ["retrieval_hit", "citation_correct", "answer_correct", "refused_correctly"]
    return " ".join(f"{k}={'Y' if row[k] else 'n'}" for k in keys if k in row)


def summarise(rows) -> dict:
    def rate(key):
        values = [r[key] for r in rows if key in r]
        return round(sum(values) / len(values), 3) if values else None

    return {
        "questions": len(rows),
        "retrieval_hit": rate("retrieval_hit"),
        "citation_correct": rate("citation_correct"),
        "answer_correct": rate("answer_correct"),
        "refused_correctly": rate("refused_correctly"),
        "false_refusal": rate("false_refusal"),
        "answers_with_unsupported_numbers": round(sum(bool(r["unsupported_numbers"]) for r in rows) / len(rows), 3),
        "answers_with_invalid_citations": round(sum(bool(r["invalid_citations"]) for r in rows) / len(rows), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=config.PROMPT_VERSION)
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--retriever", default=config.RETRIEVER, choices=["tfidf", "embeddings"])
    parser.add_argument("--retrieval-only", action="store_true", help="compare retrievers, no LLM calls")
    parser.add_argument("--pause", type=float, default=2.5, help="seconds between LLM calls")
    args = parser.parse_args()

    chunks = load_folder("data/reports")
    questions = load_questions()
    print(f"{len(questions)} questions, {len(chunks)} chunks\n")

    if args.retrieval_only:
        evaluate_retrieval(chunks, questions, args.k)
        return

    rows = evaluate_answers(chunks, questions, args.prompt, args.k, args.pause, args.retriever)
    summary = summarise(rows)
    summary.update(prompt=args.prompt, backend=config.LLM_BACKEND, model=config.LLM_MODEL,
                   retriever=args.retriever, k=args.k)
    print("\n" + json.dumps(summary, indent=2))

    out = HERE / "results" / f"{config.LLM_BACKEND}_{args.retriever}_{args.prompt}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(f"Saved details to {out}")


if __name__ == "__main__":
    main()
