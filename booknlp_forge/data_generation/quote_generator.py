"""LLM-based quote boundary and speaker attribution generator."""

from __future__ import annotations

import re
from typing import List, Optional

from booknlp_forge.config.language_config import LanguageConfig


SYSTEM_PROMPT = """You are an expert literary annotation specialist.
Given a text and a list of named entities, identify all direct speech quotes.
Return a JSON array where each object has:
- "start": integer character start offset of the quoted content (not including quotation marks)
- "end": integer character end offset of the quoted content (exclusive)
- "text": the quoted text
- "speaker_entity_id": integer coref_chain ID of the speaker entity, or -1 if unknown
- "style": one of "double", "single", "guillemets", "dash", "kagikakko"
"""


class QuoteGenerator:
    """Generates quote boundary and speaker attribution annotations using an LLM."""

    def __init__(self, llm_client, language_config: LanguageConfig) -> None:
        self.llm = llm_client
        self.config = language_config

    def generate_for_text(self, text: str, entities: List[dict]) -> List[dict]:
        """Detect quotes and attribute speakers.

        Parameters
        ----------
        text:
            The source document text.
        entities:
            Entity annotation dicts (with coref_chain populated).

        Returns
        -------
        list[dict]
            Quote dicts: {start, end, text, speaker_entity_id, style}
        """
        if not text.strip():
            return []

        # First use rule-based detection as a baseline
        rule_quotes = self._rule_based_detect(text)

        if not self.llm:
            return rule_quotes

        # Then ask the LLM to verify/extend and add speaker attribution
        entity_summary = [
            {
                "coref_chain": e.get("coref_chain", -1),
                "text": e.get("text", ""),
                "cat": e.get("cat", "PER"),
            }
            for e in entities
            if e.get("cat") == "PER"
        ]

        prompt = (
            f"Language: {self.config.language_name}\n\n"
            f"Text:\n{text[:3000]}\n\n"
            f"Named entities (with coref IDs):\n{entity_summary}\n\n"
            "Identify all direct-speech quotes with their speakers."
        )
        try:
            result = self.llm.complete_json(prompt, system=SYSTEM_PROMPT)
        except Exception:  # noqa: BLE001
            return rule_quotes

        if isinstance(result, list):
            return result
        if isinstance(result, dict) and "quotes" in result:
            return result["quotes"]
        return rule_quotes

    # ------------------------------------------------------------------ #
    # Rule-based detection                                                 #
    # ------------------------------------------------------------------ #

    def _rule_based_detect(self, text: str) -> List[dict]:
        """Simple rule-based quote detection as a fallback."""
        quotes: List[dict] = []
        patterns: List[tuple] = []

        qc = self.config.quote_characters
        # English-style double quotes
        if "double" in qc:
            patterns.append((r'"([^"]*)"', "double"))
            patterns.append(("\u201c([^\u201d]*)\u201d", "double"))
        # French/Spanish guillemets
        if "guillemets" in qc:
            patterns.append(("\u00ab\\s*(.*?)\\s*\u00bb", "guillemets"))
        # Japanese kagi-kakko
        if "kagikakko" in qc:
            patterns.append(("\u300c(.*?)\u300d", "kagikakko"))
        # Single quotes
        if "single" in qc:
            patterns.append((r"'([^']+)'", "single"))

        for pattern, style in patterns:
            for match in re.finditer(pattern, text, re.DOTALL):
                quotes.append(
                    {
                        "start": match.start(1),
                        "end": match.end(1),
                        "text": match.group(1),
                        "speaker_entity_id": -1,
                        "style": style,
                    }
                )

        # Sort by start offset and remove overlaps
        quotes.sort(key=lambda q: q["start"])
        merged: List[dict] = []
        last_end = -1
        for q in quotes:
            if q["start"] >= last_end:
                merged.append(q)
                last_end = q["end"]
        return merged
