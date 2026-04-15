"""Speaker attribution for inference."""

from __future__ import annotations

import os
from typing import List, Optional

from booknlp_forge.config.language_config import LanguageConfig


class SpeakerAttributor:
    """Assigns speaker entities to detected quotes.

    Uses a trained BERTSpeakerID model when available; otherwise uses a
    proximity-based heuristic (nearest preceding PER entity).
    """

    def __init__(
        self,
        model_path: Optional[str],
        language_config: LanguageConfig,
    ) -> None:
        self.model_path = model_path
        self.config = language_config
        self._trainer = None

        if model_path and os.path.exists(model_path):
            self._load_model(model_path)

    def attribute(
        self,
        quotes: List[dict],
        entities: List[dict],
        tokens: List[dict],
    ) -> List[dict]:
        """Assign speaker entities to quotes.

        Returns
        -------
        list[dict]
            Quote dicts with *speaker_entity_id* (coref chain) populated.
        """
        if not quotes:
            return quotes

        if self._trainer is not None:
            return self._attribute_with_model(quotes, entities, tokens)
        return self._attribute_heuristic(quotes, entities)

    # ------------------------------------------------------------------ #
    # Model-based attribution                                              #
    # ------------------------------------------------------------------ #

    def _load_model(self, model_path: str) -> None:
        try:
            from booknlp_forge.training.speaker_attribution import SpeakerAttributionTrainer
            trainer = SpeakerAttributionTrainer(
                model_name=model_path,
                language_config=self.config,
                output_dir=model_path,
            )
            # Load saved weights
            import torch
            pt_path = os.path.join(model_path, "speaker_id.pt")
            if os.path.exists(pt_path):
                from booknlp_forge.training.speaker_attribution import BERTSpeakerID
                model = BERTSpeakerID(model_path)
                checkpoint = torch.load(pt_path, map_location="cpu")
                model.load_state_dict(checkpoint["model_state_dict"])
                trainer.model = model
                self._trainer = trainer
        except Exception:
            self._trainer = None

    def _attribute_with_model(
        self,
        quotes: List[dict],
        entities: List[dict],
        tokens: List[dict],
    ) -> List[dict]:
        context = " ".join(t.get("text", "") for t in tokens[:200])
        updated = []
        for quote in quotes:
            result = self._trainer.predict(quote, entities, context)
            new_q = dict(quote)
            new_q["speaker_entity_id"] = result.get("coref_chain", -1)
            updated.append(new_q)
        return updated

    # ------------------------------------------------------------------ #
    # Heuristic fallback                                                   #
    # ------------------------------------------------------------------ #

    def _attribute_heuristic(
        self,
        quotes: List[dict],
        entities: List[dict],
    ) -> List[dict]:
        """Assign the nearest preceding PER entity as speaker."""
        per_entities = [e for e in entities if e.get("cat") == "PER"]
        updated = []
        for quote in quotes:
            q_start = quote.get("start", 0)
            # Find the closest PER entity that ends before the quote starts
            candidates = [e for e in per_entities if e.get("byte_offset", 0) <= q_start]
            new_q = dict(quote)
            if candidates:
                nearest = max(candidates, key=lambda e: e.get("byte_offset", 0))
                new_q["speaker_entity_id"] = nearest.get("coref_chain", -1)
            updated.append(new_q)
        return updated
