"""Format converters for BookNLP Forge annotation files."""

from __future__ import annotations

import csv
import os
from typing import List


class FormatConverter:
    """Static helpers for converting between annotation formats."""

    # ------------------------------------------------------------------ #
    # .entities TSV                                                        #
    # ------------------------------------------------------------------ #

    @staticmethod
    def entities_to_tsv(entities: List[dict], output_path: str) -> None:
        """Save entity annotations to a TSV file (BookNLP/Propp format).

        Columns: byte_onset, byte_offset, cat, prop, coref_chain
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(["byte_onset", "byte_offset", "cat", "prop", "coref_chain"])
            for ent in entities:
                writer.writerow(
                    [
                        ent.get("byte_onset", 0),
                        ent.get("byte_offset", 0),
                        ent.get("cat", "PER"),
                        ent.get("prop", "PROP"),
                        ent.get("coref_chain", -1),
                    ]
                )

    @staticmethod
    def tsv_to_entities(tsv_path: str) -> List[dict]:
        """Load entity annotations from a TSV file.

        Handles files with or without a header row.
        """
        entities: List[dict] = []
        with open(tsv_path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh, delimiter="\t")
            rows = list(reader)

        if not rows:
            return entities

        # Detect header
        first = rows[0]
        has_header = first and first[0].strip().lower() in ("byte_onset", "onset", "start")
        data_rows = rows[1:] if has_header else rows

        for row in data_rows:
            if not row or row[0].startswith("#"):
                continue
            try:
                entities.append(
                    {
                        "byte_onset": int(row[0]),
                        "byte_offset": int(row[1]),
                        "cat": row[2] if len(row) > 2 else "PER",
                        "prop": row[3] if len(row) > 3 else "PROP",
                        "coref_chain": int(row[4]) if len(row) > 4 else -1,
                    }
                )
            except (ValueError, IndexError):
                continue

        return entities

    # ------------------------------------------------------------------ #
    # CoNLL format                                                         #
    # ------------------------------------------------------------------ #

    @staticmethod
    def entities_to_conll(entities: List[dict], tokens: List[dict]) -> str:
        """Convert entity annotations and tokens to CoNLL-2003 BIO format.

        Returns
        -------
        str
            Multi-line string: one token per line with BIO label.
        """
        # Build a mapping from token character range → entity
        entity_by_start: dict = {}
        for ent in sorted(entities, key=lambda e: e.get("byte_onset", 0)):
            onset = ent.get("byte_onset", 0)
            entity_by_start[onset] = ent

        lines: List[str] = []
        active_ent: dict = {}
        active_end = -1

        for tok in tokens:
            tok_start = tok.get("start", 0)
            tok_end = tok.get("end", 0)
            word = tok.get("text", "")

            if tok_start in entity_by_start:
                active_ent = entity_by_start[tok_start]
                active_end = active_ent.get("byte_offset", 0)
                cat = active_ent.get("cat", "PER")
                label = f"B-{cat}"
            elif active_ent and tok_start < active_end:
                cat = active_ent.get("cat", "PER")
                label = f"I-{cat}"
            else:
                active_ent = {}
                label = "O"

            lines.append(f"{word}\t{label}")

        return "\n".join(lines)
