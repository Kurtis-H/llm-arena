"""promptfoo provider that calls the same models as llm-arena (fake or Ollama)."""

from __future__ import annotations

from llm_arena.fakes import FakeProvider
from llm_arena.providers import OllamaProvider, ProviderError

_FAKE = FakeProvider()


def call_api(prompt: str, options: dict, context: dict) -> dict:
    config = options.get("config", {})
    provider = _FAKE if config.get("provider", "fake") == "fake" else OllamaProvider()
    messages = []
    if config.get("system_prompt"):
        messages.append({"role": "system", "content": config["system_prompt"]})
    messages.append({"role": "user", "content": prompt})
    try:
        return {"output": provider.chat(config["model"], messages, float(config.get("temperature", 0)))}
    except ProviderError as exc:
        return {"error": str(exc)}
