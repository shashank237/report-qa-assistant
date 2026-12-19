# Report Q&A assistant

Ask questions about long PDF reports in plain English and get short answers
that cite the exact pages they came from. Built for the kind of work
consultants do every day: "what does this 60-page report say about X, and
where exactly?"

It runs for free: the default language model is an open model on
[Groq's free API tier](https://console.groq.com), and everything else
(PDF reading, search, the web page) runs on your own computer.

**Results at a glance** (30-question test set, 5 public reports, free model):

| Answers correct | Right page cited | "Not in the report" handled | Cost |
|---|---|---|---|
| **88%** | **80%** | **5 / 5** declined (first prompt: 0 / 5) | **$0** |

**Built with:** Python, pypdf, scikit-learn (TF-IDF), sentence-transformers,
NumPy, Groq API (gpt-oss-120b) via the OpenAI-compatible client, optional
Anthropic and Ollama backends, Streamlit, FastAPI, pytest.

**What it shows:** retrieval-augmented generation (RAG) from scratch without a
framework, citations verified in code rather than trusted, a reproducible
evaluation that drove the design decisions, and a simple UI and API for
non-technical users and other tools.

<!-- Screenshot: run `streamlit run app.py`, ask a question, save as docs/screenshot.png, then replace this line with ![Screenshot](docs/screenshot.png) -->

## What it does

1. You upload one or more PDF reports.
2. You ask a question, for example *"What share of UK firms use AI?"*
3. You get a 2 to 4 sentence answer with page footnotes like `[1]`,
   a list of the pages cited, and a warning if any number in the answer
   can't be found on the page it cites.
4. If the reports don't contain the answer, it says so instead of guessing.

## How it works

```
PDFs ──► ingest.py ──► chunks (text + report + page)
                          │
question ──► retrieve.py ─┴─► top 5 chunks ──► answer.py ──► LLM (llm.py)
                                                   │
                                     check citations and numbers in code
                                                   │
                                           answer with page footnotes
```

| File | What it does | Why it's done this way |
|---|---|---|
| `src/reportqa/ingest.py` | Reads each PDF page with pypdf, cleans the text, cuts it into ~250-word chunks with a 50-word overlap. | Small chunks make search precise and keep the prompt short. Chunks never cross a page break, so each chunk has exactly one page number. The overlap keeps a sentence cut at a border whole in one chunk. |
| `src/reportqa/retrieve.py` | Finds the 5 chunks most similar to the question. Two methods: TF-IDF keyword matching, and sentence embeddings (all-MiniLM-L6-v2) with cosine similarity. | Embeddings match meaning ("revenue" ~ "sales"); TF-IDF is the classic baseline. Having both let the eval decide: TF-IDF won on these figure-heavy reports, so it is the default. Plain NumPy instead of a vector database: a few reports are only a few thousand vectors. |
| `src/reportqa/answer.py` | Shows the chunks to the model as numbered sources `[S1] (report.pdf, page 12)`, asks it to cite like `[S2]`, then maps each marker back to its real page. | The model never types a page number, so it can't invent one. Code then checks the answer: citations to sources that don't exist are dropped and flagged, and any number in a sentence that isn't in the sources that sentence cites is flagged. |
| `src/reportqa/llm.py` | One `complete(system, user)` function for three backends: **groq** (free, default), **ollama** (free, local) and **claude** (paid). | Groq and Ollama both speak the OpenAI-compatible API, so one client covers both. Swapping models is a `.env` change, not a code change. |
| `src/reportqa/prompts.py` | The system prompt versions, v1 and v2. | Old versions are kept so the eval can compare them. |
| `app.py` | Streamlit web page for non-technical users. | Upload, ask, read; no setup beyond `streamlit run`. |
| `src/reportqa/api.py` | FastAPI `POST /ask` endpoint. | Lets other tools (a chatbot, an automation workflow) use the same assistant. |
| `eval/run_eval.py` | Scores the assistant on 30 test questions. | See below. |

## Run it

```bash
git clone https://github.com/shashank237/report-qa-assistant
cd report-qa-assistant          # Python 3.10+
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then paste your free Groq key into .env
python scripts/download_reports.py   # the 5 public test reports

streamlit run app.py                        # web page at http://localhost:8501
uvicorn src.reportqa.api:app --reload       # or the API, docs at http://127.0.0.1:8000/docs
python -m pytest -q                         # unit tests, no key needed
```

To run fully offline instead, install [Ollama](https://ollama.com), run
`ollama pull llama3.1:8b` and set `LLM_BACKEND=ollama` in `.env`.

## Evaluation

`eval/questions.jsonl` holds 30 questions written from the 5 test reports.
Each has the page(s) that contain the answer and the key fact the answer
must include (usually a number). 5 are deliberately unanswerable.

All metrics are computed by code, not by a second LLM acting as judge, so
they are free, repeatable and easy to explain:

| Metric | Meaning |
|---|---|
| Retrieval hit | Search sent the model at least one chunk from the right page |
| Citation correct | The answer cites the right page |
| Answer correct | The answer contains the expected key fact |
| Refused correctly | For unanswerable questions, it said the reports don't answer it |
| False refusal | For answerable questions, it wrongly said "not answered" |
| Unsupported numbers | Answers containing a number not found on the cited pages |

```bash
python -m eval.run_eval --retrieval-only   # compare TF-IDF vs embeddings, no LLM calls
python -m eval.run_eval --prompt v1
python -m eval.run_eval --prompt v2
```

### Results

Model: `openai/gpt-oss-120b` on Groq's free tier, top 5 chunks, 30 questions
(25 answerable, 5 unanswerable). Raw results per question are in `eval/results/`.

| Prompt | Retriever | Retrieval hit | Citation correct | Answer correct | Unanswerable declined | False refusals |
|---|---|---|---|---|---|---|
| v1 | embeddings | 80% | 76% | 76% | 0 / 5 | 0% |
| v2 | embeddings | 80% | 64% | 76% | **5 / 5** | 12% |
| v1 | TF-IDF | **92%** | **84%** | **88%** | 0 / 5 | 0% |
| **v2** | **TF-IDF** | **92%** | 80% | **88%** | **5 / 5** | 8% |

**Chosen setup: prompt v2 with TF-IDF** (now the default). It answers 88% of
answerable questions correctly, cites the right page 80% of the time, and
declines all 5 questions the reports can't answer.

What the eval taught me:

1. **The first citation score was a parsing bug, not the model.** The first run
   scored 4% (v1) and 32% (v2) on citations. Reading the failures showed the
   model often writes `【S1】` instead of `[S1]`, so the parser dropped them.
   Accepting that format raised v1 from 4% to 76% with nothing else changed.
   A later run found two more variants (`[ S4 ]` and an invisible zero-width
   space inside the brackets) on 3 questions; the parser now accepts those too,
   so the citation scores above are slightly pessimistic.
2. **Prompt v2 fixed refusals.** v1 never used a recognisable "not answered"
   reply, so unanswered questions couldn't be told apart from answers. v2 asks
   for one fixed sentence, which also makes refusals machine-readable.
   The cost: when retrieval misses the right page, v2 now says "not answered"
   instead of attempting an answer (8 to 12% false refusals).
3. **Keyword search beat embeddings on these reports** (92% vs 80% retrieval hit).
   The questions ask for specific figures and named terms, which TF-IDF matches
   exactly; the small embedding model blurs them. Most remaining wrong answers
   start with a retrieval miss, so better retrieval (hybrid search or re-ranking)
   is the next lever, not the prompt.
4. **The number check produces some false alarms**: it flags numbers the model
   calculated (21% + 4% = 25%) or converted ("three-fourths" to 75%). It is a
   prompt for a human to double-check, not proof of an error.

Note: the v1 + embeddings run used an earlier version of the number check,
so its unsupported-number rate (23%) is not comparable; the other columns are.

## Limitations

- **Text only.** Numbers that appear only inside charts or images are invisible
  to pypdf, so questions about them fail. OCR or a vision model would fix this.
- **Tables lose their layout** when extracted as text, so the model can mix up rows.
- **30 questions is a small test set.** A difference of one or two questions
  is noise; treat the results as a sanity check, not a benchmark.
- **The number check is a heuristic.** It catches invented numbers but not
  a wrong claim that reuses a correct number.
- **Free tier limits.** Groq's free tier allows a limited number of requests
  per minute and per day; the eval pauses between calls to stay under them.

## Ideas for next steps

- Hybrid search (TF-IDF + embeddings) and re-ranking the top 20 chunks with a cross-encoder, since most remaining errors start with a retrieval miss.
- Use Claude's native citations API (`LLM_BACKEND=claude`) and compare citation accuracy.
- Add OCR for image-only pages.
