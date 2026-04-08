"""Data generation package for BookNLP Forge."""

from booknlp_forge.data_generation.llm_client import LLMClient, LLMConfig
from booknlp_forge.data_generation.entity_generator import EntityGenerator
from booknlp_forge.data_generation.coref_generator import CorefGenerator
from booknlp_forge.data_generation.quote_generator import QuoteGenerator
from booknlp_forge.data_generation.annotation_reconciler import AnnotationReconciler
from booknlp_forge.data_generation.quality_estimator import QualityEstimator

__all__ = [
    "LLMClient",
    "LLMConfig",
    "EntityGenerator",
    "CorefGenerator",
    "QuoteGenerator",
    "AnnotationReconciler",
    "QualityEstimator",
]
