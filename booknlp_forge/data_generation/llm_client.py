"""Model-agnostic LLM client backed by litellm."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

try:
    import litellm
    from litellm import completion as litellm_completion
    _LITELLM_AVAILABLE = True
except ImportError:
    _LITELLM_AVAILABLE = False


@dataclass
class LLMConfig:
    """Configuration for the LLM client."""

    provider: str = "openai"
    model: str = "gpt-4o"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 4096
    max_retries: int = 3
    retry_delay: float = 2.0


class LLMClient:
    """Thin wrapper around litellm providing text and JSON completion."""

    def __init__(self, config: LLMConfig) -> None:
        if not _LITELLM_AVAILABLE:
            raise ImportError(
                "litellm is required for LLMClient. Install with: pip install litellm"
            )
        self.config = config
        if config.api_key:
            os.environ[f"{config.provider.upper()}_API_KEY"] = config.api_key

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def complete(self, prompt: str, system: str = None) -> str:
        """Return a plain-text completion for *prompt*."""
        messages = self._build_messages(prompt, system)
        response = self._call_with_retry(messages)
        return response.choices[0].message.content.strip()

    def complete_json(
        self,
        prompt: str,
        system: str = None,
        schema: Dict[str, Any] = None,
    ) -> dict:
        """Return a JSON-parsed completion. Raises ValueError on parse failure."""
        json_prompt = prompt
        if schema:
            json_prompt = (
                f"{prompt}\n\nRespond ONLY with valid JSON matching this schema:\n"
                f"{json.dumps(schema, indent=2)}"
            )
        else:
            json_prompt = f"{prompt}\n\nRespond ONLY with valid JSON."

        raw = self.complete(json_prompt, system)
        # Strip markdown code fences if present
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            raw = "\n".join(lines[1:-1]) if len(lines) > 2 else raw
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM returned invalid JSON: {exc}\nRaw response:\n{raw}") from exc

    # ------------------------------------------------------------------ #
    # Factory methods                                                      #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_env(cls) -> "LLMClient":
        """Create from environment variables.

        Reads: BOOKNLP_LLM_PROVIDER, BOOKNLP_LLM_MODEL, BOOKNLP_LLM_API_KEY,
               BOOKNLP_LLM_BASE_URL
        """
        config = LLMConfig(
            provider=os.getenv("BOOKNLP_LLM_PROVIDER", "openai"),
            model=os.getenv("BOOKNLP_LLM_MODEL", "gpt-4o"),
            api_key=os.getenv("BOOKNLP_LLM_API_KEY"),
            base_url=os.getenv("BOOKNLP_LLM_BASE_URL"),
        )
        return cls(config)

    @classmethod
    def from_config_file(cls, path: str) -> "LLMClient":
        """Load an LLMConfig from a JSON file and return an LLMClient."""
        import json as _json

        with open(path, "r", encoding="utf-8") as fh:
            data = _json.load(fh)
        config = LLMConfig(**data)
        return cls(config)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _build_messages(self, prompt: str, system: Optional[str]) -> list:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _call_with_retry(self, messages: list) -> Any:
        """Call litellm with exponential back-off on transient errors."""
        model_id = f"{self.config.provider}/{self.config.model}" \
            if "/" not in self.config.model else self.config.model

        kwargs: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url

        last_exc: Optional[Exception] = None
        for attempt in range(self.config.max_retries):
            try:
                return litellm_completion(**kwargs)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                wait = self.config.retry_delay * (2 ** attempt)
                time.sleep(wait)

        raise RuntimeError(
            f"LLM call failed after {self.config.max_retries} attempts"
        ) from last_exc
