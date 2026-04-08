"""Tests for data generation components (no LLM required)."""

import pytest
from unittest.mock import MagicMock, patch

from booknlp_forge.data_generation.annotation_reconciler import AnnotationReconciler
from booknlp_forge.data_generation.quality_estimator import QualityEstimator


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
