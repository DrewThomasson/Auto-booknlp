"""Gender inferrer for inference."""

from __future__ import annotations

import os
from typing import List, Optional

from booknlp_forge.config.language_config import LanguageConfig


class GenderInferrer:
    """Adds gender predictions to entity annotations.

    Loads a saved GenderInferenceModel when available; otherwise uses a
    pronoun-counting heuristic directly.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        language_config: Optional[LanguageConfig] = None,
    ) -> None:
        self.model_path = model_path
        self.config = language_config
        self._model = None

        if model_path and os.path.exists(model_path) and language_config is not None:
            self._load_model(model_path, language_config)

    def infer(self, entities: List[dict], tokens: List[dict]) -> List[dict]:
        """Add a *gender* field to entity annotations.

        Returns
        -------
        list[dict]
            Entity dicts with *gender* ('masculine', 'feminine', 'neutral', 'unknown').
        """
        if not entities:
            return entities

        per_entities = {
            e.get("coref_chain", -1): e
            for e in entities
            if e.get("cat") == "PER" and e.get("coref_chain", -1) >= 1
        }

        updated = []
        for ent in entities:
            new_ent = dict(ent)
            chain = ent.get("coref_chain", -1)
            if ent.get("cat") == "PER":
                if self._model is not None:
                    gender = self._model.predict(chain, [], tokens)
                else:
                    gender = self._heuristic_gender(chain, tokens)
                new_ent["gender"] = gender
            updated.append(new_ent)
        return updated

    # ------------------------------------------------------------------ #
    # Model loading                                                        #
    # ------------------------------------------------------------------ #

    def _load_model(self, model_path: str, language_config: LanguageConfig) -> None:
        try:
            from booknlp_forge.training.gender_inference import GenderInferenceModel
            gender_json = os.path.join(model_path, "gender_model.json")
            if os.path.exists(gender_json):
                self._model = GenderInferenceModel.load(gender_json, language_config)
        except Exception:
            self._model = None

    # ------------------------------------------------------------------ #
    # Heuristic fallback                                                   #
    # ------------------------------------------------------------------ #

    def _heuristic_gender(self, chain_id: int, tokens: List[dict]) -> str:
        """Count gendered pronouns in the token list."""
        if self.config is None:
            return "unknown"

        counts = {g: 0 for g in ["masculine", "feminine", "neutral"]}
        pronoun_sets = {
            g: {p.lower() for p in self.config.pronouns.get(g, [])}
            for g in counts
        }

        for tok in tokens:
            word = tok.get("text", "").lower()
            for gender, pronouns in pronoun_sets.items():
                if word in pronouns:
                    counts[gender] += 1

        total = sum(counts.values())
        if total == 0:
            return "unknown"
        return max(counts, key=lambda g: counts[g])
