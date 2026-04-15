"""Quote boundary tagger for inference."""

from __future__ import annotations

from typing import List

from booknlp_forge.config.language_config import LanguageConfig
from booknlp_forge.training.quote_detection import QuoteDetector


class QuoteTagger:
    """Wraps QuoteDetector for use in the inference pipeline."""

    def __init__(self, language_config: LanguageConfig) -> None:
        self.config = language_config
        self._detector = QuoteDetector(language_config)

    def tag(self, text: str, tokens: List[dict]) -> List[dict]:
        """Detect quote boundaries in *text*.

        Returns
        -------
        list[dict]
            Quote dicts: {start, end, text, style, speaker_entity_id}
        """
        raw_quotes = self._detector.detect_quotes(text)
        # Ensure all quotes have speaker_entity_id field
        for q in raw_quotes:
            q.setdefault("speaker_entity_id", -1)
        return raw_quotes
