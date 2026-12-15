"""All settings in one place, read from environment variables (or a .env file).

Keeping settings out of the code means you can switch model or retriever
without editing Python, and API keys never end up in git.
"""

import os

from dotenv import load_dotenv

load_dotenv()  # reads .env in the current folder, if there is one

# Which LLM answers questions: "groq" (free API tier, default),
# "ollama" (free, runs on your own computer) or "claude" (paid Anthropic API).
LLM_BACKEND = os.getenv("LLM_BACKEND", "groq")

DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "ollama": "llama3.1:8b",
    "claude": "claude-opus-5-5",
}
LLM_MODEL = os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(LLM_BACKEND, "")

RETRIEVER = os.getenv("RETRIEVER", "tfidf")  # "tfidf" (won the eval) or "embeddings"
TOP_K = int(os.getenv("TOP_K", "5"))

# Which system prompt version to use (see prompts.py). The eval compares them.
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v2")

# Chunking: about 250 words per chunk with a 50-word overlap, so a sentence
# cut at a chunk border still appears whole in one of the two chunks.
CHUNK_WORDS = 250
CHUNK_OVERLAP = 50

# Small, fast, free embedding model that runs on a laptop CPU.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
