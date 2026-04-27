"""LLM provider abstraction — wraps OpenAI and Anthropic clients."""

from __future__ import annotations

import os
from enum import Enum

from anthropic import NOT_GIVEN, Anthropic
from openai import OpenAI


class ProviderType(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


def _detect_provider(model: str) -> ProviderType:
    """Detect provider from model name prefix."""
    model_lower = model.lower()
    if any(p in model_lower for p in ("gpt", "o1", "o3", "o4", "davinci")):
        return ProviderType.OPENAI
    if any(p in model_lower for p in ("claude",)):
        return ProviderType.ANTHROPIC
    msg = f"Cannot detect provider for model '{model}'. Use a known model name prefix (gpt-*, claude-*)."
    raise ValueError(msg)


class LLMProvider:
    """Unified interface for OpenAI and Anthropic chat completions."""

    def __init__(
        self,
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
    ):
        openai_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        anthropic_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")

        self._openai = OpenAI(api_key=openai_key) if openai_key else None
        self._anthropic = Anthropic(api_key=anthropic_key) if anthropic_key else None

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        *,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Generate a completion, routing to the correct provider based on the model name."""
        provider = _detect_provider(model)

        if provider == ProviderType.OPENAI:
            return self._generate_openai(prompt, system_prompt, model, temperature, max_tokens)
        return self._generate_anthropic(prompt, system_prompt, model, temperature, max_tokens)

    def _generate_openai(
        self, prompt: str, system: str, model: str, temperature: float, max_tokens: int
    ) -> str:
        if self._openai is None:
            raise RuntimeError("OpenAI client not available — set OPENAI_API_KEY")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._openai.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""

    def _generate_anthropic(
        self, prompt: str, system: str, model: str, temperature: float, max_tokens: int
    ) -> str:
        if self._anthropic is None:
            raise RuntimeError("Anthropic client not available — set ANTHROPIC_API_KEY")
        resp = self._anthropic.messages.create(
            model=model,
            system=system if system else NOT_GIVEN,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.content[0].text
