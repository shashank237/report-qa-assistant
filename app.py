"""Streamlit web page: upload PDF reports, ask questions, see cited answers.

Run with:  streamlit run app.py
"""

import tempfile
from pathlib import Path

import streamlit as st

from src.reportqa.pipeline import ReportQA

st.set_page_config(page_title="Report Q&A", page_icon="📄")
st.title("Report Q&A assistant")
st.caption("Upload long PDF reports and ask questions. Every answer cites the pages it used.")


@st.cache_resource(show_spinner="Reading and indexing the reports…")
def build_index(files: tuple[tuple[str, bytes], ...]) -> ReportQA:
    """Index the uploaded PDFs once. Streamlit re-runs this script on every click,
    so caching stops us re-reading the PDFs for every question."""
    folder = Path(tempfile.mkdtemp())
    for name, data in files:
        (folder / name).write_bytes(data)
    return ReportQA.from_folder(folder)


uploads = st.file_uploader("PDF reports", type="pdf", accept_multiple_files=True)
if not uploads:
    st.info("Upload one or more PDF reports to start.")
    st.stop()

qa = build_index(tuple((f.name, f.getvalue()) for f in uploads))
st.success(f"Indexed {len(uploads)} report(s), {len(qa.chunks)} text chunks.")

question = st.text_input("Your question", placeholder="What share of companies report value from AI?")
if question:
    with st.spinner("Searching the reports and asking the model…"):
        answer = qa.ask(question)

    st.markdown(answer.text)

    if answer.citations:
        st.subheader("Sources")
        for n, c in enumerate(answer.citations, start=1):
            st.markdown(f"[{n}] {c.report}, page {c.page}")

    # Show the automatic checks, so the reader knows when to double-check.
    if answer.invalid_citations:
        st.warning(f"The model cited sources that don't exist: {', '.join(answer.invalid_citations)}")
    if answer.unsupported_numbers:
        st.warning(
            "These numbers were not found in the cited pages, please check them: "
            + ", ".join(answer.unsupported_numbers)
        )

    with st.expander("What was sent to the model (retrieved chunks)"):
        for chunk in answer.chunks:
            st.markdown(f"**{chunk.report}, page {chunk.page}**")
            st.text(chunk.text[:600] + ("…" if len(chunk.text) > 600 else ""))
    st.caption(f"Tokens used: {answer.input_tokens:,} in, {answer.output_tokens:,} out")
