"""LLM-based NER annotation generator."""

from __future__ import annotations

import os
import csv
from typing import List, Optional

from booknlp_forge.data_generation.llm_client import LLMClient
from booknlp_forge.config.language_config import LanguageConfig
from booknlp_forge.utils.byte_offset_aligner import ByteOffsetAligner


SYSTEM_PROMPT = """You are an expert literary named-entity annotator.
Your task is to identify all named entities in a passage of text.
Return ONLY a JSON array of entity objects with these fields:
- "start": character start offset (integer)
- "end": character end offset (integer, exclusive)
- "text": the entity span text
- "cat": entity category, one of: PER, LOC, ORG, FAC, GPE, VEH
- "prop": entity property, one of: PROP (proper name), NOM (nominal), PRON (pronoun)

Do not include generic nouns unless they are clear nominal references to named entities.
"""


class EntityGenerator:
    """Generates NER annotations using an LLM.

    Attributes
    ----------
    ENTITY_CATEGORIES:
        Supported BookNLP entity category codes.
    ENTITY_PROPERTIES:
        Supported property codes (proper / nominal / pronoun).
    """

    ENTITY_CATEGORIES = ["PER", "LOC", "ORG", "FAC", "GPE", "VEH"]
    ENTITY_PROPERTIES = ["PROP", "NOM", "PRON"]

    def __init__(self, llm_client: LLMClient, language_config: LanguageConfig) -> None:
        self.llm = llm_client
        self.config = language_config

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def generate_for_text(self, text: str, chunk_size: int = 2000) -> List[dict]:
        """Generate entity annotations for *text*, using overlapping chunks.

        Returns a list of annotation dicts with byte_onset / byte_offset fields.
        """
        if not text.strip():
            return []

        chunks, offsets = self._chunk_text(text, chunk_size)
        all_annotations: List[dict] = []

        for chunk_text, char_offset in zip(chunks, offsets):
            raw = self._annotate_chunk(chunk_text)
            aligner = ByteOffsetAligner(text)
            for ann in raw:
                # Convert chunk-local char offsets → global char → byte offsets
                global_start = ann["start"] + char_offset
                global_end = ann["end"] + char_offset
                byte_onset = aligner.char_to_byte(global_start)
                byte_offset = aligner.char_to_byte(global_end)
                all_annotations.append(
                    {
                        "byte_onset": byte_onset,
                        "byte_offset": byte_offset,
                        "cat": ann.get("cat", "PER"),
                        "prop": ann.get("prop", "PROP"),
                        "coref_chain": -1,
                        "text": ann.get("text", text[global_start:global_end]),
                    }
                )

        # Remove duplicates by (byte_onset, byte_offset)
        seen: set = set()
        deduped: List[dict] = []
        for ann in sorted(all_annotations, key=lambda a: a["byte_onset"]):
            key = (ann["byte_onset"], ann["byte_offset"])
            if key not in seen:
                seen.add(key)
                deduped.append(ann)

        return deduped

    def generate_for_file(self, txt_path: str, output_path: str) -> None:
        """Generate a .entities TSV file from a plain-text .txt file."""
        with open(txt_path, "r", encoding="utf-8") as fh:
            text = fh.read()

        annotations = self.generate_for_text(text)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(["byte_onset", "byte_offset", "cat", "prop", "coref_chain"])
            for ann in annotations:
                writer.writerow(
                    [ann["byte_onset"], ann["byte_offset"], ann["cat"], ann["prop"], ann["coref_chain"]]
                )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _annotate_chunk(self, chunk_text: str) -> List[dict]:
        """Call the LLM to annotate a single text chunk."""
        prompt = (
            f"Language: {self.config.language_name}\n\n"
            f"Text:\n{chunk_text}\n\n"
            "Identify all named entities and return the JSON array."
        )
        try:
            result = self.llm.complete_json(prompt, system=SYSTEM_PROMPT)
        except Exception:  # noqa: BLE001
            return []

        if isinstance(result, list):
            return result
        if isinstance(result, dict) and "entities" in result:
            return result["entities"]
        return []

    def _chunk_text(self, text: str, chunk_size: int) -> tuple[List[str], List[int]]:
        """Split *text* into overlapping chunks of approximately *chunk_size* chars."""
        overlap = chunk_size // 4
        chunks: List[str] = []
        offsets: List[int] = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            # Snap to word boundary
            if end < len(text):
                snap = text.rfind(" ", start, end)
                if snap > start:
                    end = snap
            chunks.append(text[start:end])
            offsets.append(start)
            start = end - overlap if end - overlap > start else end
        return chunks, offsets
