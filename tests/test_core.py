"""Tests that run without an API key or a PDF: chunking, retrieval, and
turning Claude's citations into numbered page references."""

from src.reportqa.answer import check_and_number_citations, format_sources
from src.reportqa.ingest import Chunk, clean_text, split_words
from src.reportqa.retrieve import TfidfRetriever


def test_clean_text_joins_hyphenated_words_and_spaces():
    assert clean_text("trans-\nformation  is\n\nhard") == "transformation is hard"


def test_split_words_overlaps():
    text = " ".join(str(i) for i in range(10))
    pieces = split_words(text, size=4, overlap=1)
    assert pieces[0] == "0 1 2 3"
    assert pieces[1] == "3 4 5 6"  # starts with the last word of the previous piece
    assert pieces[-1].endswith("9")


def test_split_words_short_text_is_one_piece():
    assert split_words("just a few words", size=250, overlap=50) == ["just a few words"]


def make_chunks():
    return [
        Chunk("Revenue grew 12 percent in 2024 driven by cloud services.", "a.pdf", 3, "a.pdf:p3:c0"),
        Chunk("Employee headcount stayed flat across all regions.", "a.pdf", 7, "a.pdf:p7:c0"),
        Chunk("Generative AI adoption doubled among large companies.", "b.pdf", 2, "b.pdf:p2:c0"),
    ]


def test_tfidf_finds_the_right_chunk():
    retriever = TfidfRetriever(make_chunks())
    best_chunk, _score = retriever.search("How fast did revenue grow?", k=1)[0]
    assert best_chunk.page == 3


def test_citations_become_page_footnotes():
    chunks = make_chunks()
    raw = "Revenue grew 12 percent in 2024 [S1]. AI adoption doubled [S3]. Cloud drove it [S1]."
    answer = check_and_number_citations(raw, chunks)
    assert answer.text == "Revenue grew 12 percent in 2024 [1]. AI adoption doubled [2]. Cloud drove it [1]."
    assert [(c.report, c.page) for c in answer.citations] == [("a.pdf", 3), ("b.pdf", 2)]
    assert answer.invalid_citations == []
    assert answer.unsupported_numbers == []


def test_invalid_citation_is_dropped_and_flagged():
    answer = check_and_number_citations("Something [S9].", make_chunks())
    assert answer.text == "Something ."
    assert answer.invalid_citations == ["S9"]


def test_number_not_in_cited_source_is_flagged():
    # 15 is not in source S1 (which says 12 percent)
    answer = check_and_number_citations("Revenue grew 15 percent [S1].", make_chunks())
    assert answer.unsupported_numbers == ["15"]


def test_sources_are_numbered_with_report_and_page():
    text = format_sources(make_chunks()[:2])
    assert text.startswith("[S1] (a.pdf, page 3)")
    assert "[S2] (a.pdf, page 7)" in text


def test_not_found_detection():
    assert check_and_number_citations("The reports provided don't answer this.", []).is_not_found


def test_cjk_bracket_citations_are_understood():
    answer = check_and_number_citations("Revenue grew 12 percent 【S1】.", make_chunks())
    assert answer.text == "Revenue grew 12 percent [1]."
    assert answer.citations[0].page == 3


def test_comma_separated_citations_are_split():
    answer = check_and_number_citations("Both grew [S1, S3].", make_chunks())
    assert answer.text == "Both grew [1][2]."


def test_year_from_report_name_is_not_flagged():
    chunk = Chunk("Adoption doubled.", "state-of-ai-2026.pdf", 4, "x:p4:c0")
    answer = check_and_number_citations("In the 2026 report, adoption doubled [S1].", [chunk])
    assert answer.unsupported_numbers == []


def test_spaces_and_zero_width_characters_in_citations():
    answer = check_and_number_citations("A [ S1 ]. B [\u200bS3\u200b].", make_chunks())
    assert answer.text == "A [1]. B [2]."
