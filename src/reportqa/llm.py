"""One small function, `complete(system, user)`, that works with three LLM backends.

- groq:   free API tier (no credit card). Groq serves open models such as
          gpt-oss-120b and speaks the "OpenAI-compatible" API format.
- ollama: runs an open model on your own computer, free and offline.
          Also speaks the OpenAI-compatible format, on localhost.
- claude: Anthropic's paid API, via the official anthropic SDK.

Because Groq and Ollama use the same API format, one client class
(openai.OpenAI with a different base_url) covers both. The rest of the
code never needs to know which backend is in use.
"""

import os
from dataclasses import dataclass

from . import config


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


OPENAI_COMPATIBLE = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),  # local, needs no key
}


def complete(system: str, user: str, backend: str | None = None, model: str | None = None) -> Completion:
    """Send one system prompt and one user message; return the model's reply."""
    backend = backend or config.LLM_BACKEND
    if model is None:
        model = config.LLM_MODEL if backend == config.LLM_BACKEND else config.DEFAULT_MODELS[backend]

    if backend in OPENAI_COMPATIBLE:
        from openai import OpenAI

        base_url, key_name = OPENAI_COMPATIBLE[backend]
        api_key = os.getenv(key_name) if key_name else "ollama"
        if not api_key:
            raise RuntimeError(f"Set {key_name} in your .env file (see .env.example).")
        client = OpenAI(base_url=base_url, api_key=api_key, max_retries=5)  # retries with backoff on rate limits
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,  # same question, same answer: makes the eval repeatable
        )
        usage = response.usage
        return Completion(
            response.choices[0].message.content or "",
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
        )

    if backend == "claude":
        import anthropic

        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        response = client.messages.create(
            model=model,
            max_tokens=8000,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if response.stop_reason == "refusal":
            return Completion("The model declined to answer this question.", 0, 0)
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(text, response.usage.input_tokens, response.usage.output_tokens)

    raise ValueError(f"Unknown LLM_BACKEND {backend!r}; use groq, ollama or claude")
