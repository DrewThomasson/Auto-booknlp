"""LLM-based coreference chain annotation generator."""

from __future__ import annotations

from typing import List

from booknlp_forge.config.language_config import LanguageConfig


SYSTEM_PROMPT = """You are an expert coreference annotator for literary texts.
Given a list of named entities (with their text spans and positions), assign each entity
to a coreference chain. Entities referring to the same real-world entity share a chain ID.
Return a JSON array where each object has:
- "byte_onset": integer (same as input)
- "byte_offset": integer (same as input)
- "coref_chain": integer >= 1 (shared across coreferring entities)

Use -1 for singletons (no other mention).
"""


class CorefGenerator:
    """Generates coreference chain annotations using an LLM."""

    def __init__(self, llm_client, language_config: LanguageConfig) -> None:
        self.llm = llm_client
        self.config = language_config

    def add_coref_chains(self, text: str, entities: List[dict]) -> List[dict]:
        """Add/update *coref_chain* field in entity annotations.

        Parameters
        ----------
        text:
            The source document text.
        entities:
            Entity annotation dicts (each with byte_onset, byte_offset, cat, prop).

        Returns
        -------
        list[dict]
            Updated entity annotations with coref_chain populated.
        """
        if not entities:
            return entities

        # Build a concise entity list for the LLM prompt
        entity_summary = [
            {
                "byte_onset": e["byte_onset"],
                "byte_offset": e["byte_offset"],
                "text": e.get("text", text[e["byte_onset"]:e["byte_offset"]]),
                "cat": e.get("cat", "PER"),
            }
            for e in entities
        ]

        # Only send PER entities to the LLM to keep prompts manageable
        per_entities = [e for e in entity_summary if e["cat"] == "PER"]
        non_per = [e for e in entities if e.get("cat", "PER") != "PER"]

        if not per_entities:
            return entities

        prompt = (
            f"Language: {self.config.language_name}\n\n"
            f"Text excerpt (first 1000 chars):\n{text[:1000]}\n\n"
            f"Entities:\n{per_entities}\n\n"
            "Assign coreference chain IDs and return the updated JSON array."
        )
        try:
            result = self.llm.complete_json(prompt, system=SYSTEM_PROMPT)
        except Exception:  # noqa: BLE001
            # Fall back to naive chain assignment by entity text
            return self._fallback_coref(entities, text)

        chain_map: dict = {}
        if isinstance(result, list):
            for item in result:
                key = (item.get("byte_onset"), item.get("byte_offset"))
                chain_map[key] = item.get("coref_chain", -1)

        updated = []
        for ent in entities:
            key = (ent["byte_onset"], ent["byte_offset"])
            new_ent = dict(ent)
            new_ent["coref_chain"] = chain_map.get(key, ent.get("coref_chain", -1))
            updated.append(new_ent)
        return updated

    # ------------------------------------------------------------------ #
    # Fallback                                                             #
    # ------------------------------------------------------------------ #

    def _fallback_coref(self, entities: List[dict], text: str) -> List[dict]:
        """Assign coref chains by exact text match (simple heuristic)."""
        text_to_chain: dict = {}
        next_chain = 1
        updated = []
        for ent in entities:
            span_text = ent.get("text") or text[ent["byte_onset"]:ent["byte_offset"]]
            span_text = span_text.strip().lower()
            if span_text not in text_to_chain:
                text_to_chain[span_text] = next_chain
                next_chain += 1
            new_ent = dict(ent)
            new_ent["coref_chain"] = text_to_chain[span_text]
            updated.append(new_ent)
        return updated
