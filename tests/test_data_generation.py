"""Tests for data generation components (no LLM required)."""

import pytest
from unittest.mock import MagicMock, patch

from booknlp_forge.data_generation.annotation_reconciler import AnnotationReconciler
from booknlp_forge.data_generation.quality_estimator import QualityEstimator
from booknlp_forge.data_generation.llm_client import LLMConfig, LLMClient


# ------------------------------------------------------------------ #
# LLMConfig / LLMClient unit tests                                   #
# ------------------------------------------------------------------ #

def test_llmconfig_defaults():
    cfg = LLMConfig()
    assert cfg.provider == "openai"
    assert cfg.gguf_path is None
    assert cfg.n_gpu_layers == 0
    assert cfg.n_ctx == 4096


def test_llmconfig_gguf_fields():
    cfg = LLMConfig(gguf_path="/models/llama.gguf", n_gpu_layers=32, n_ctx=8192)
    assert cfg.gguf_path == "/models/llama.gguf"
    assert cfg.n_gpu_layers == 32
    assert cfg.n_ctx == 8192


def test_llmclient_requires_litellm_when_no_gguf(monkeypatch):
    """Without a gguf_path and without litellm, should raise ImportError."""
    import booknlp_forge.data_generation.llm_client as mod
    monkeypatch.setattr(mod, "_LITELLM_AVAILABLE", False)
    with pytest.raises(ImportError, match="litellm"):
        LLMClient(LLMConfig())


def test_llmclient_requires_llamacpp_when_gguf_set(monkeypatch, tmp_path):
    """With gguf_path set but llama-cpp-python missing, should raise ImportError."""
    import booknlp_forge.data_generation.llm_client as mod
    monkeypatch.setattr(mod, "_LLAMACPP_AVAILABLE", False)
    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"fake")
    with pytest.raises(ImportError, match="llama-cpp-python"):
        LLMClient(LLMConfig(gguf_path=str(fake_gguf)))


def test_llmclient_gguf_missing_file(monkeypatch):
    """Non-existent GGUF path should raise FileNotFoundError."""
    import booknlp_forge.data_generation.llm_client as mod
    monkeypatch.setattr(mod, "_LLAMACPP_AVAILABLE", True)
    monkeypatch.setattr(mod, "_LlamaCpp", MagicMock())
    with pytest.raises(FileNotFoundError):
        LLMClient(LLMConfig(gguf_path="/nonexistent/model.gguf"))


def test_llmclient_llamacpp_complete(monkeypatch, tmp_path):
    """LLMClient with gguf_path should call create_chat_completion."""
    import booknlp_forge.data_generation.llm_client as mod

    # Write a fake GGUF file so the file-existence check passes
    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"fake")

    fake_llama = MagicMock()
    fake_llama.create_chat_completion.return_value = {
        "choices": [{"message": {"content": "  Hello world  "}}]
    }
    MockLlamaCpp = MagicMock(return_value=fake_llama)

    monkeypatch.setattr(mod, "_LLAMACPP_AVAILABLE", True)
    monkeypatch.setattr(mod, "_LlamaCpp", MockLlamaCpp)

    client = LLMClient(LLMConfig(gguf_path=str(fake_gguf)))
    assert client._backend == "llamacpp"
    result = client.complete("Say hello")
    assert result == "Hello world"
    fake_llama.create_chat_completion.assert_called_once()


def test_llmclient_llamacpp_complete_json(monkeypatch, tmp_path):
    """complete_json should parse JSON returned by llama.cpp."""
    import booknlp_forge.data_generation.llm_client as mod

    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"fake")

    fake_llama = MagicMock()
    fake_llama.create_chat_completion.return_value = {
        "choices": [{"message": {"content": '{"key": "value"}'}}]
    }
    monkeypatch.setattr(mod, "_LLAMACPP_AVAILABLE", True)
    monkeypatch.setattr(mod, "_LlamaCpp", MagicMock(return_value=fake_llama))

    client = LLMClient(LLMConfig(gguf_path=str(fake_gguf)))
    result = client.complete_json("Return JSON")
    assert result == {"key": "value"}


def test_from_gguf_factory(monkeypatch, tmp_path):
    """LLMClient.from_gguf() should create a client with the correct config."""
    import booknlp_forge.data_generation.llm_client as mod

    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"fake")

    monkeypatch.setattr(mod, "_LLAMACPP_AVAILABLE", True)
    monkeypatch.setattr(mod, "_LlamaCpp", MagicMock(return_value=MagicMock()))

    client = LLMClient.from_gguf(str(fake_gguf), n_ctx=2048, n_gpu_layers=16)
    assert client._backend == "llamacpp"
    assert client.config.gguf_path == str(fake_gguf)
    assert client.config.n_ctx == 2048
    assert client.config.n_gpu_layers == 16


def test_from_env_reads_gguf_path(monkeypatch, tmp_path):
    """from_env() should pick up BOOKNLP_LLM_GGUF_PATH."""
    import booknlp_forge.data_generation.llm_client as mod

    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"fake")

    monkeypatch.setenv("BOOKNLP_LLM_GGUF_PATH", str(fake_gguf))
    monkeypatch.setenv("BOOKNLP_LLM_N_GPU_LAYERS", "8")
    monkeypatch.setattr(mod, "_LLAMACPP_AVAILABLE", True)
    monkeypatch.setattr(mod, "_LlamaCpp", MagicMock(return_value=MagicMock()))

    client = LLMClient.from_env()
    assert client._backend == "llamacpp"
    assert client.config.n_gpu_layers == 8


def test_reconciler_basic():
    reconciler = AnnotationReconciler()
    chunk1 = [{"byte_onset": 0, "byte_offset": 10, "cat": "PER", "coref_chain": 1}]
    chunk2 = [{"byte_onset": 100, "byte_offset": 110, "cat": "PER", "coref_chain": 1}]
    result = reconciler.reconcile_entities([chunk1, chunk2], [0, 90])
    assert len(result) == 2


def test_reconciler_deduplication():
    reconciler = AnnotationReconciler()
    chunk1 = [{"byte_onset": 0, "byte_offset": 10, "cat": "PER", "coref_chain": 1}]
    chunk2 = [{"byte_onset": 0, "byte_offset": 10, "cat": "PER", "coref_chain": 1}]
    result = reconciler.reconcile_entities([chunk1, chunk2], [0, 0])
    assert len(result) == 1


def test_reconciler_coref_normalisation():
    reconciler = AnnotationReconciler()
    annotations = [
        {"byte_onset": 0, "byte_offset": 5, "cat": "PER", "coref_chain": 5},
        {"byte_onset": 10, "byte_offset": 15, "cat": "PER", "coref_chain": 5},
        {"byte_onset": 20, "byte_offset": 25, "cat": "PER", "coref_chain": 12},
    ]
    normalised = reconciler.reconcile_coref(annotations)
    # Chain 5 should become 1, chain 12 should become 2
    chains = [a["coref_chain"] for a in normalised]
    assert chains[0] == chains[1]
    assert chains[2] != chains[0]
    assert min(chains) == 1


def test_quality_estimator():
    estimator = QualityEstimator()
    text = "Hello World test"
    annotations = [
        {"byte_onset": 0, "byte_offset": 5, "cat": "PER", "prop": "PROP", "coref_chain": 1},
        {"byte_onset": 6, "byte_offset": 11, "cat": "LOC", "prop": "PROP", "coref_chain": -1},
    ]
    scored = estimator.score_entities(text, annotations)
    assert all("confidence" in a for a in scored)
    assert all(0.0 <= a["confidence"] <= 1.0 for a in scored)


def test_quality_estimator_summary():
    estimator = QualityEstimator()
    annotations = [
        {"byte_onset": 0, "byte_offset": 5, "cat": "PER", "prop": "PROP", "coref_chain": 1,
         "confidence": 0.9},
        {"byte_onset": 10, "byte_offset": 15, "cat": "LOC", "prop": "PROP", "coref_chain": -1,
         "confidence": 0.4},
    ]
    summary = estimator.get_summary(annotations)
    assert "total" in summary
    assert summary["total"] == 2
    assert "low_confidence_count" in summary
    assert summary["low_confidence_count"] == 1


def test_quality_estimator_flag_for_review():
    estimator = QualityEstimator()
    annotations = [
        {"confidence": 0.9},
        {"confidence": 0.5},
        {"confidence": 0.3},
    ]
    flagged = estimator.flag_for_review(annotations, threshold=0.7)
    assert len(flagged) == 2


def test_quality_estimator_empty():
    estimator = QualityEstimator()
    summary = estimator.get_summary([])
    assert summary["total"] == 0
    assert summary["mean_confidence"] == 0.0


def test_reconciler_remove_overlapping():
    reconciler = AnnotationReconciler()
    annotations = [
        {"byte_onset": 0, "byte_offset": 10, "cat": "PER"},
        {"byte_onset": 5, "byte_offset": 15, "cat": "PER"},
        {"byte_onset": 20, "byte_offset": 30, "cat": "PER"},
    ]
    result = reconciler.remove_overlapping(annotations)
    # First annotation should win over the overlapping second
    assert len(result) == 2
    assert result[0]["byte_offset"] == 10
    assert result[1]["byte_onset"] == 20
