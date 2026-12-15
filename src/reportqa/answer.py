"""Step 3: ask the LLM to answer from the retrieved chunks, with page citations,
then CHECK those citations in code instead of trusting them.

How citations work:
1. Each retrieved chunk is shown to the model as a numbered source:
   [S1] (report.pdf, page 12) ...text...
2. The prompt asks the model to cite like [S1] after each fact.
3. We parse the [S#] markers and map each back to its chunk, so to a real page.
   The model never types page numbers itself, so it can't invent one.
4. Two automatic checks catch mistakes:
   - invalid citations: [S9] when only 5 sources were given
   - unsupported numbers: a number in a cited sentence (e.g. "42%") that does
     not appear in any of the sources that sentence cites. This is a cheap
     but useful hallucination check, since numbers are what readers act on.
"""

import re
from dataclasses import dataclass, field

from . import config
from .ingest import Chunk
from .llm import complete
from .prompts import NOT_FOUND, PROMPTS

CITE = re.compile(r"\[S(\d+)\]")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class Citation:
    report: str
    page: int


@dataclass
class Answer:
    text: str  # answer with [1], [2] footnote markers
    citations: list[Citation] = field(default_factory=list)  # [1] is citations[0]
    chunks: list[Chunk] = field(default_factory=list)  # what retrieval sent to the LLM
    invalid_citations: list[str] = field(default_factory=list)  # e.g. ["S9"]
    unsupported_numbers: list[str] = field(default_factory=list)  # e.g. ["42%"]
    raw_text: str = ""  # the model's reply before we rewrote the markers
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def is_not_found(self) -> bool:
        return NOT_FOUND.lower().rstrip(".") in self.text.lower()


def format_sources(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[S{i}] ({c.report}, page {c.page})\n{c.text}" for i, c in enumerate(chunks, start=1))


def build_user_message(question: str, chunks: list[Chunk]) -> str:
    return f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question}"


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?\]])\s+", text) if s.strip()]


def numbers_in(text: str) -> set[str]:
    """Numbers in a string, normalised so "1,200" and "1200" match."""
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def normalise_markers(raw: str) -> str:
    """Some models (gpt-oss among them) write citations with CJK brackets,
    like 【S1】, instead of [S1]. Convert them so they are not lost.
    Found by the eval: 22 of 30 v1 answers used this style.
    Also removes stray spaces and invisible characters inside the brackets
    (seen in later eval runs) and splits lists like [S1, S3] into [S1][S3]."""
    raw = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", raw)  # invisible zero-width characters
    raw = re.sub(r"【\s*(S\d+)[^】]*】", r"[\1]", raw)
    raw = re.sub(r"\[\s*(S\d+)\s*\]", r"[\1]", raw)  # "[ S4 ]" -> "[S4]"
    return re.sub(r"\[(S\d+(?:\s*,\s*S\d+)+)\]", lambda m: "".join(f"[{s.strip()}]" for s in m.group(1).split(",")), raw)


def check_and_number_citations(raw: str, chunks: list[Chunk]) -> Answer:
    """Turn [S#] markers into page footnotes [1], [2] and run the checks."""
    raw = normalise_markers(raw)
    citations, number_of, invalid, unsupported = [], {}, [], []

    def footnote(match: re.Match) -> str:
        s = int(match.group(1))
        if not 1 <= s <= len(chunks):
            invalid.append(f"S{s}")
            return ""  # drop citations to sources that don't exist
        chunk = chunks[s - 1]
        key = (chunk.report, chunk.page)
        if key not in number_of:  # several chunks on one page share one footnote
            number_of[key] = len(citations) + 1
            citations.append(Citation(*key))
        return f"[{number_of[key]}]"

    # Check numbers sentence by sentence, against the sources that sentence cites.
    for sentence in split_sentences(raw):
        cited = [int(n) for n in CITE.findall(sentence) if 1 <= int(n) <= len(chunks)]
        if not cited:
            continue
        # The model also sees each source's report name and page (e.g. "...-2026.pdf, page 12"),
        # so numbers from those count as supported too.
        source_numbers = set().union(
            *(numbers_in(f"{chunks[n - 1].report} {chunks[n - 1].page} {chunks[n - 1].text}") for n in cited)
        )
        claim_numbers = numbers_in(CITE.sub("", sentence))
        unsupported += sorted(claim_numbers - source_numbers)

    text = CITE.sub(footnote, raw)
    text = re.sub(r"(\[\d+\])\1+", r"\1", text)  # "[1][1]" -> "[1]"
    return Answer(text.strip(), citations, chunks, invalid, unsupported, raw_text=raw)


def ask_llm(question: str, chunks: list[Chunk], prompt_version: str = config.PROMPT_VERSION, **llm_kwargs) -> Answer:
    completion = complete(PROMPTS[prompt_version], build_user_message(question, chunks), **llm_kwargs)
    answer = check_and_number_citations(completion.text, chunks)
    answer.input_tokens, answer.output_tokens = completion.input_tokens, completion.output_tokens
    return answer
