"""spaCy-based tokenizer with .tokens TSV output."""

from __future__ import annotations

import csv
import os
from typing import List, Optional

from booknlp_forge.config.language_config import LanguageConfig


class Tokenizer:
    """Tokenises text using spaCy and writes BookNLP-style .tokens files.

    Token dict schema
    -----------------
    text, start, end, pos, dep, is_sent_start (bool)
    """

    def __init__(self, language_config: LanguageConfig) -> None:
        self.config = language_config
        self._nlp = None

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def tokenize(self, text: str) -> List[dict]:
        """Tokenise *text* using spaCy.

        Returns
        -------
        list[dict]
            One dict per token: text, start, end, pos, dep, is_sent_start
        """
        nlp = self._get_nlp()
        doc = nlp(text)
        tokens = []
        for i, token in enumerate(doc):
            tokens.append(
                {
                    "token_id": i,
                    "text": token.text,
                    "start": token.idx,
                    "end": token.idx + len(token.text),
                    "pos": token.pos_,
                    "dep": token.dep_,
                    "lemma": token.lemma_,
                    "is_sent_start": token.is_sent_start if token.is_sent_start is not None else False,
                }
            )
        return tokens

    def save_tokens(self, tokens: List[dict], output_path: str) -> None:
        """Save *tokens* to a BookNLP-style .tokens TSV file.

        Columns: token_id, text, start, end, pos, dep, lemma, is_sent_start
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(
                ["token_id", "text", "start", "end", "pos", "dep", "lemma", "is_sent_start"]
            )
            for tok in tokens:
                writer.writerow(
                    [
                        tok.get("token_id", ""),
                        tok.get("text", ""),
                        tok.get("start", ""),
                        tok.get("end", ""),
                        tok.get("pos", ""),
                        tok.get("dep", ""),
                        tok.get("lemma", ""),
                        int(bool(tok.get("is_sent_start", False))),
                    ]
                )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _get_nlp(self):
        """Load the spaCy model (cached after first load)."""
        if self._nlp is not None:
            return self._nlp
        try:
            import spacy
            self._nlp = spacy.load(self.config.spacy_model)
        except OSError:
            # Fall back to a blank model if the named model is not installed
            import spacy
            lang_code = self.config.language_code
            try:
                self._nlp = spacy.blank(lang_code)
            except Exception:
                self._nlp = spacy.blank("en")
        return self._nlp
