"""EM-based gender inference model."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

from booknlp_forge.config.language_config import LanguageConfig


class GenderInferenceModel:
    """EM-based gender inference using pronoun co-occurrence.

    The model iterates:
    1. E-step: given current gender probabilities, compute expected pronoun
       counts per entity.
    2. M-step: update gender probabilities from expected counts.

    Pronoun sets are read from the LanguageConfig.
    """

    GENDERS = ["masculine", "feminine", "neutral"]

    def __init__(
        self,
        language_config: LanguageConfig,
        priors_file: Optional[str] = None,
        em_iterations: int = 10,
    ) -> None:
        self.config = language_config
        self.priors_file = priors_file
        self.em_iterations = em_iterations

        # Gender → set of lowercase pronouns
        self._pronoun_sets: Dict[str, set] = {
            gender: {p.lower() for p in self.config.pronouns.get(gender, [])}
            for gender in self.GENDERS
        }

        # entity_id → {gender: probability}
        self._entity_gender: Dict[int, Dict[str, float]] = {}

        # Optional name-priors: entity_text → gender
        self._name_priors: Dict[str, str] = {}
        if priors_file and os.path.exists(priors_file):
            self._load_name_priors(priors_file)

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #

    def fit(self, coref_chains: List, token_data: List) -> None:
        """Run EM algorithm on training data.

        Parameters
        ----------
        coref_chains:
            List of entity/chain dicts with 'entity_id' and 'token_ids'.
        token_data:
            List of token dicts with 'token_id', 'text', 'pos'.
        """
        # Build token lookup
        token_lookup: Dict[int, dict] = {t.get("token_id", i): t for i, t in enumerate(token_data)}

        # Initialise uniform priors
        uniform = {g: 1.0 / len(self.GENDERS) for g in self.GENDERS}
        entity_ids = [c["entity_id"] for c in coref_chains if "entity_id" in c]
        for eid in entity_ids:
            self._entity_gender[eid] = dict(uniform)

        # Apply name-based priors
        for chain in coref_chains:
            eid = chain.get("entity_id")
            name = chain.get("name", "").lower()
            if name in self._name_priors:
                prior_gender = self._name_priors[name]
                probs = {g: 0.05 for g in self.GENDERS}
                probs[prior_gender] = 0.85
                self._entity_gender[eid] = probs

        # EM iterations
        for _ in range(self.em_iterations):
            # E-step: count weighted pronoun occurrences per entity
            counts: Dict[int, Dict[str, float]] = {
                eid: {g: 0.0 for g in self.GENDERS} for eid in entity_ids
            }
            for chain in coref_chains:
                eid = chain.get("entity_id")
                if eid not in self._entity_gender:
                    continue
                for tid in chain.get("token_ids", []):
                    token = token_lookup.get(tid)
                    if token is None:
                        continue
                    word = token.get("text", "").lower()
                    for gender in self.GENDERS:
                        if word in self._pronoun_sets[gender]:
                            counts[eid][gender] += self._entity_gender[eid][gender]

            # M-step: normalise
            for eid, gender_counts in counts.items():
                total = sum(gender_counts.values())
                if total > 0:
                    self._entity_gender[eid] = {g: c / total for g, c in gender_counts.items()}
                # else keep previous probabilities

    # ------------------------------------------------------------------ #
    # Prediction                                                           #
    # ------------------------------------------------------------------ #

    def predict(self, entity_id: int, coref_chain: list, token_data: list) -> str:
        """Predict gender for *entity_id*.

        Returns
        -------
        str
            One of: 'masculine', 'feminine', 'neutral', 'unknown'.
        """
        if entity_id in self._entity_gender:
            probs = self._entity_gender[entity_id]
            return max(probs, key=lambda g: probs[g])

        # Count pronouns directly in the provided chain tokens
        token_lookup: Dict[int, dict] = {
            t.get("token_id", i): t for i, t in enumerate(token_data)
        }
        counts = {g: 0 for g in self.GENDERS}
        for item in coref_chain:
            tid = item if isinstance(item, int) else item.get("token_id")
            token = token_lookup.get(tid)
            if token is None:
                continue
            word = token.get("text", "").lower()
            for gender in self.GENDERS:
                if word in self._pronoun_sets[gender]:
                    counts[gender] += 1

        total = sum(counts.values())
        if total == 0:
            return "unknown"
        return max(counts, key=lambda g: counts[g])

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self, path: str) -> None:
        """Serialise model to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        data = {
            "language_code": self.config.language_code,
            "entity_gender": {str(k): v for k, v in self._entity_gender.items()},
            "name_priors": self._name_priors,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    @classmethod
    def load(cls, path: str, language_config: LanguageConfig) -> "GenderInferenceModel":
        """Load a previously saved model from *path*."""
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        model = cls(language_config)
        model._entity_gender = {int(k): v for k, v in data.get("entity_gender", {}).items()}
        model._name_priors = data.get("name_priors", {})
        return model

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _load_name_priors(self, path: str) -> None:
        """Load name → gender priors from a CSV file (name, gender columns)."""
        import csv

        with open(path, "r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                name = row.get("name", "").lower().strip()
                gender = row.get("gender", "").lower().strip()
                if name and gender in self.GENDERS:
                    self._name_priors[name] = gender
