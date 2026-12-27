"""Model access.

Two providers:

    openai   the OpenAI Python SDK, any model name the account can reach
    offline  no model at all: the agents fall back to their rule-based paths

The rest of the app only calls ``complete()``. Every call is recorded in the
trace with its prompt, response, token usage and an estimated cost.
"""

from __future__ import annotations

import time

from .tracing import Tracer


class LLMError(RuntimeError):
    """A model call failed. Callers fall back to their rule-based path."""


class LLMClient:
    def __init__(self, config, tracer: Tracer):
        self.config = config
        self.tracer = tracer
        self._client = None
        self.provider = config.llm_provider
        if self.provider == "openai":
            if not config.openai_api_key:
                raise LLMError("LLM_PROVIDER=openai but OPENAI_API_KEY is empty")
            from openai import AsyncOpenAI  # imported here so offline mode needs no SDK

            kwargs = {"api_key": config.openai_api_key}
            if config.openai_base_url:
                kwargs["base_url"] = config.openai_base_url
            self._client = AsyncOpenAI(**kwargs)

    @property
    def available(self) -> bool:
        return self._client is not None

    async def complete(
        self,
        stage: str,
        actor: str,
        system: str,
        user: str,
        max_tokens: int = 900,
        temperature: float = 0.2,
        parent: int | None = None,
    ) -> str:
        """One chat completion. Raises LLMError on any failure."""
        if self._client is None:
            raise LLMError("offline provider: no model is configured")
        started = time.perf_counter()
        prompt = f"SYSTEM:\n{system}\n\nUSER:\n{user}"
        try:
            response = await self._client.chat.completions.create(
                model=self.config.llm_model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except Exception as exc:
            self.tracer.log(
                stage,
                "llm_call",
                actor=actor,
                status="error",
                data={"model": self.config.llm_model, "prompt": prompt, "error": f"{type(exc).__name__}: {exc}"},
                duration_ms=(time.perf_counter() - started) * 1000,
                parent=parent,
            )
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000
        text = (response.choices[0].message.content or "").strip()
        usage = {
            "prompt_tokens": getattr(response.usage, "prompt_tokens", 0) if response.usage else 0,
            "completion_tokens": getattr(response.usage, "completion_tokens", 0) if response.usage else 0,
        }
        self.tracer.llm(
            stage,
            actor,
            model=self.config.llm_model,
            prompt=prompt,
            response=text,
            usage=usage,
            latency_ms=latency_ms,
            parent=parent,
        )
        return text
