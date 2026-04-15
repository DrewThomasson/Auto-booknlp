"""Utilities for converting between character and byte offsets."""

from __future__ import annotations

from typing import List


class ByteOffsetAligner:
    """Maps between character offsets and UTF-8 byte offsets.

    Many BookNLP file formats use byte offsets.  This class pre-computes a
    mapping so that conversions are O(1) after construction.
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._text_bytes = text.encode("utf-8")
        # _char_to_byte[i] = byte offset of character i
        self._char_to_byte_arr: List[int] = []
        # _byte_to_char[j] = character index whose UTF-8 encoding starts at byte j
        self._byte_to_char_arr: List[int] = []
        self._build_maps()

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def char_to_byte(self, char_offset: int) -> int:
        """Return the byte offset corresponding to *char_offset*.

        Clamps to [0, len(text_bytes)] for out-of-range inputs.
        """
        if char_offset <= 0:
            return 0
        if char_offset >= len(self._char_to_byte_arr):
            return len(self._text_bytes)
        return self._char_to_byte_arr[char_offset]

    def byte_to_char(self, byte_offset: int) -> int:
        """Return the character offset corresponding to *byte_offset*.

        If *byte_offset* points into the middle of a multi-byte character,
        the index of that character is returned.
        """
        if byte_offset <= 0:
            return 0
        if byte_offset >= len(self._byte_to_char_arr):
            return len(self._text)
        return self._byte_to_char_arr[byte_offset]

    def align_to_tokens(
        self,
        annotations: List[dict],
        tokens: List[dict],
    ) -> List[dict]:
        """Snap byte-offset annotations to the nearest token boundaries.

        Parameters
        ----------
        annotations:
            Annotation dicts with *byte_onset* and *byte_offset* fields.
        tokens:
            Token dicts with *start* and *end* (character offset) fields.

        Returns
        -------
        list[dict]
            Annotations with byte_onset/byte_offset snapped to token spans.
        """
        if not tokens:
            return annotations

        updated = []
        for ann in annotations:
            onset_char = self.byte_to_char(ann.get("byte_onset", 0))
            offset_char = self.byte_to_char(ann.get("byte_offset", 0))

            best_start = self._snap_start(onset_char, tokens)
            best_end = self._snap_end(offset_char, tokens)

            new_ann = dict(ann)
            new_ann["byte_onset"] = self.char_to_byte(best_start)
            new_ann["byte_offset"] = self.char_to_byte(best_end)
            updated.append(new_ann)
        return updated

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _build_maps(self) -> None:
        """Pre-compute char→byte and byte→char mappings."""
        char_to_byte = [0] * (len(self._text) + 1)
        byte_to_char = [0] * (len(self._text_bytes) + 1)

        byte_pos = 0
        for char_idx, char in enumerate(self._text):
            char_to_byte[char_idx] = byte_pos
            char_bytes = char.encode("utf-8")
            for b_off in range(len(char_bytes)):
                if byte_pos + b_off < len(byte_to_char):
                    byte_to_char[byte_pos + b_off] = char_idx
            byte_pos += len(char_bytes)

        char_to_byte[len(self._text)] = byte_pos
        if byte_pos < len(byte_to_char):
            byte_to_char[byte_pos] = len(self._text)

        self._char_to_byte_arr = char_to_byte
        self._byte_to_char_arr = byte_to_char

    @staticmethod
    def _snap_start(char_offset: int, tokens: List[dict]) -> int:
        """Return the start of the first token at or after *char_offset*."""
        for tok in tokens:
            if tok.get("start", 0) >= char_offset:
                return tok["start"]
        return char_offset

    @staticmethod
    def _snap_end(char_offset: int, tokens: List[dict]) -> int:
        """Return the end of the last token ending at or before *char_offset*."""
        best = char_offset
        for tok in tokens:
            if tok.get("end", 0) <= char_offset:
                best = tok["end"]
        return best
