"""Model-agnostic LLM client backed by litellm or llama-cpp-python.

Supported backends
------------------
* **API-based** (OpenAI, Anthropic, Ollama, any OpenAI-compatible endpoint):
  set ``provider`` and ``model`` as usual; uses litellm under the hood.
* **Local GGUF file via llama.cpp**:
  set ``gguf_path`` to the absolute path of a ``.gguf`` model file.
  Requires ``pip install llama-cpp-python``.  No network access needed.
"""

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

try:
    from llama_cpp import Llama as _LlamaCpp
    _LLAMACPP_AVAILABLE = True
except ImportError:
    _LlamaCpp = None  # type: ignore[assignment,misc]
    _LLAMACPP_AVAILABLE = False


@dataclass
class LLMConfig:
    """Configuration for the LLM client.

    To use a local GGUF file set *gguf_path* and leave *provider*/*model*
    at their defaults — they will be ignored when a GGUF path is supplied.
    """

    provider: str = "openai"
    model: str = "gpt-4o"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 4096
    max_retries: int = 3
    retry_delay: float = 2.0
    # llama.cpp local inference
    gguf_path: Optional[str] = None
    """Absolute path to a local ``.gguf`` model file.  When set the client
    uses ``llama-cpp-python`` for fully offline inference instead of litellm."""
    n_ctx: int = 4096
    """Context window size passed to llama.cpp (tokens)."""
    n_gpu_layers: int = 0
    """Number of layers to offload to GPU (0 = CPU only)."""


class LLMClient:
    """Thin wrapper providing text and JSON completion.

    * When *config.gguf_path* is set: uses ``llama-cpp-python`` for offline
      GGUF-file inference (no API key or network required).
    * Otherwise: uses ``litellm`` to reach any API-based provider
      (OpenAI, Anthropic, Ollama, LM Studio, vLLM, HuggingFace, …).
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        if config.gguf_path:
            self._backend = "llamacpp"
            self._llama = self._init_llamacpp(config)
        else:
            self._backend = "litellm"
            self._llama = None
            if not _LITELLM_AVAILABLE:
                raise ImportError(
                    "litellm is required for API-based inference. "
                    "Install with: pip install litellm"
                )
            if config.api_key:
                os.environ[f"{config.provider.upper()}_API_KEY"] = config.api_key

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def complete(self, prompt: str, system: str = None) -> str:
        """Return a plain-text completion for *prompt*."""
        if self._backend == "llamacpp":
            return self._llamacpp_complete(prompt, system)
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
               BOOKNLP_LLM_BASE_URL, BOOKNLP_LLM_GGUF_PATH,
               BOOKNLP_LLM_N_GPU_LAYERS
        """
        gguf_path = os.getenv("BOOKNLP_LLM_GGUF_PATH")
        config = LLMConfig(
            provider=os.getenv("BOOKNLP_LLM_PROVIDER", "openai"),
            model=os.getenv("BOOKNLP_LLM_MODEL", "gpt-4o"),
            api_key=os.getenv("BOOKNLP_LLM_API_KEY"),
            base_url=os.getenv("BOOKNLP_LLM_BASE_URL"),
            gguf_path=gguf_path,
            n_gpu_layers=int(os.getenv("BOOKNLP_LLM_N_GPU_LAYERS", "0")),
        )
        return cls(config)

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = 0,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> "LLMClient":
        """Convenience constructor for local llama.cpp GGUF inference.

        Parameters
        ----------
        gguf_path:
            Absolute (or relative) path to a ``.gguf`` model file.
        n_ctx:
            Context window size in tokens.
        n_gpu_layers:
            Layers to offload to GPU; 0 = CPU-only.
        """
        config = LLMConfig(
            gguf_path=gguf_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            temperature=temperature,
            max_tokens=max_tokens,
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
    # llama.cpp backend                                                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _init_llamacpp(config: LLMConfig) -> Any:
        if not _LLAMACPP_AVAILABLE:
            raise ImportError(
                "llama-cpp-python is required for local GGUF inference. "
                "Install with: pip install llama-cpp-python\n"
                "For GPU support: CMAKE_ARGS='-DGGML_CUDA=on' pip install llama-cpp-python"
            )
        gguf = config.gguf_path
        if not os.path.isfile(gguf):
            raise FileNotFoundError(f"GGUF model file not found: {gguf}")
        return _LlamaCpp(
            model_path=gguf,
            n_ctx=config.n_ctx,
            n_gpu_layers=config.n_gpu_layers,
            verbose=False,
        )

    def _llamacpp_complete(self, prompt: str, system: Optional[str]) -> str:
        """Run inference via llama-cpp-python using a chat-style prompt."""
        messages = self._build_messages(prompt, system)
        last_exc: Optional[Exception] = None
        for attempt in range(self.config.max_retries):
            try:
                response = self._llama.create_chat_completion(
                    messages=messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )
                return response["choices"][0]["message"]["content"].strip()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(self.config.retry_delay * (2 ** attempt))
        raise RuntimeError(
            f"llama.cpp call failed after {self.config.max_retries} attempts"
        ) from last_exc

    # ------------------------------------------------------------------ #
    # litellm backend helpers                                             #
    # ------------------------------------------------------------------ #

    def _build_messages(self, prompt: str, system: Optional[str]) -> list:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _call_with_retry(self, messages: list) -> Any:
        """Call litellm with exponential back-off on transient errors."""
        model_id = (
            f"{self.config.provider}/{self.config.model}"
            if "/" not in self.config.model
            else self.config.model
        )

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
