"""Training package for BookNLP Forge."""

from booknlp_forge.training.quote_detection import QuoteDetector
from booknlp_forge.training.gender_inference import GenderInferenceModel

__all__ = ["QuoteDetector", "GenderInferenceModel"]
