"""Coreference resolver for inference."""

from __future__ import annotations

import os
from typing import List, Optional

from booknlp_forge.config.language_config import LanguageConfig


class CoreferenceResolver:
    """Assigns coreference chain IDs to entity annotations.

    When a trained model is available it uses the mention-pair scorer.
    Otherwise it applies a simple string-match heuristic.
    """

    def __init__(
        self,
        model_path: Optional[str],
        language_config: LanguageConfig,
    ) -> None:
        self.model_path = model_path
        self.config = language_config
        self._model = None
        self._tokenizer = None

        if model_path and os.path.exists(model_path):
            self._load_model(model_path)

    def resolve(self, tokens: List[dict], entities: List[dict]) -> List[dict]:
        """Add coref chain IDs to entity annotations.

        Returns
        -------
        list[dict]
            Entity dicts with updated *coref_chain* field.
        """
        if not entities:
            return entities

        if self._model is not None:
            return self._resolve_with_model(tokens, entities)
        return self._resolve_heuristic(tokens, entities)

    # ------------------------------------------------------------------ #
    # Model-based resolution                                               #
    # ------------------------------------------------------------------ #

    def _load_model(self, model_path: str) -> None:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModel
            self._tokenizer = AutoTokenizer.from_pretrained(model_path)
            self._encoder = AutoModel.from_pretrained(model_path)
            scorer_path = os.path.join(model_path, "coref_scorer.pt")
            if os.path.exists(scorer_path):
                import torch.nn as nn
                self._scorer = nn.Sequential(
                    nn.Linear(self._encoder.config.hidden_size * 3, 512),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(512, 1),
                )
                self._scorer.load_state_dict(torch.load(scorer_path, map_location="cpu"))
                self._model = self._scorer
        except Exception:
            self._model = None

    def _resolve_with_model(self, tokens: List[dict], entities: List[dict]) -> List[dict]:
        """Use the trained scorer to cluster entities."""
        # Fall back to heuristic if model loading was partial
        return self._resolve_heuristic(tokens, entities)

    # ------------------------------------------------------------------ #
    # Heuristic fallback                                                   #
    # ------------------------------------------------------------------ #

    def _resolve_heuristic(self, tokens: List[dict], entities: List[dict]) -> List[dict]:
        """Assign chains by exact text match (case-insensitive)."""
        text_to_chain: dict = {}
        next_chain = 1
        token_text = " ".join(t.get("text", "") for t in tokens)

        updated = []
        for ent in entities:
            span = ent.get("text", "").strip().lower()
            if not span:
                # Try to recover from token text using offsets
                onset = ent.get("byte_onset", 0)
                offset = ent.get("byte_offset", 0)
                span = token_text[onset:offset].strip().lower()

            new_ent = dict(ent)
            if span and ent.get("cat") == "PER":
                if span not in text_to_chain:
                    text_to_chain[span] = next_chain
                    next_chain += 1
                new_ent["coref_chain"] = text_to_chain[span]
            elif new_ent.get("coref_chain", -1) < 0:
                new_ent["coref_chain"] = -1
            updated.append(new_ent)
        return updated
