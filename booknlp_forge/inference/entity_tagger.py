"""Named entity tagger for inference."""

from __future__ import annotations

import os
from typing import List, Optional

from booknlp_forge.config.language_config import LanguageConfig


class EntityTagger:
    """Tags entity mentions in a token list.

    When a trained model is available it uses a BERT+CRF sequence classifier.
    Otherwise it falls back to spaCy NER.
    """

    _CAT_MAP = {
        "PERSON": "PER",
        "PER": "PER",
        "LOC": "LOC",
        "GPE": "GPE",
        "ORG": "ORG",
        "FAC": "FAC",
        "FACILITY": "FAC",
        "PRODUCT": "VEH",
    }

    def __init__(
        self,
        model_path: Optional[str],
        language_config: LanguageConfig,
    ) -> None:
        self.model_path = model_path
        self.config = language_config
        self._model = None
        self._tokenizer = None
        self._spacy_nlp = None

        if model_path and os.path.exists(model_path):
            self._load_model(model_path)

    def tag(self, tokens: List[dict]) -> List[dict]:
        """Add entity tags to *tokens*.

        Returns
        -------
        list[dict]
            Entity annotation dicts (byte_onset, byte_offset, cat, prop, coref_chain).
        """
        if not tokens:
            return []

        if self._model is not None:
            return self._tag_with_model(tokens)
        return self._tag_with_spacy(tokens)

    # ------------------------------------------------------------------ #
    # Model-based tagging                                                  #
    # ------------------------------------------------------------------ #

    def _load_model(self, model_path: str) -> None:
        try:
            from transformers import AutoTokenizer, AutoModelForTokenClassification
            self._tokenizer = AutoTokenizer.from_pretrained(model_path)
            self._model = AutoModelForTokenClassification.from_pretrained(model_path)
        except Exception:
            self._model = None

    def _tag_with_model(self, tokens: List[dict]) -> List[dict]:
        """Run the BERT model and decode BIO tags."""
        import torch

        words = [t["text"] for t in tokens]
        encoding = self._tokenizer(
            words,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            is_split_into_words=True,
        )
        with torch.no_grad():
            output = self._model(**encoding)

        predictions = output.logits.argmax(dim=-1).squeeze().tolist()
        id2label = self._model.config.id2label

        entities: List[dict] = []
        cur_cat: Optional[str] = None
        cur_start: Optional[int] = None
        cur_end: Optional[int] = None

        word_ids = encoding.word_ids()
        for token_idx, word_idx in enumerate(word_ids):
            if word_idx is None:
                continue
            label = id2label.get(predictions[token_idx], "O")
            if label.startswith("B-"):
                if cur_cat:
                    entities.append(self._make_entity(tokens, cur_start, cur_end, cur_cat))
                cur_cat = label[2:]
                cur_start = word_idx
                cur_end = word_idx + 1
            elif label.startswith("I-") and cur_cat:
                cur_end = word_idx + 1
            else:
                if cur_cat:
                    entities.append(self._make_entity(tokens, cur_start, cur_end, cur_cat))
                cur_cat = None

        if cur_cat:
            entities.append(self._make_entity(tokens, cur_start, cur_end, cur_cat))

        return entities

    def _make_entity(self, tokens: List[dict], start_idx: int, end_idx: int, bio_cat: str) -> dict:
        start_tok = tokens[start_idx]
        end_tok = tokens[min(end_idx - 1, len(tokens) - 1)]
        cat = self._CAT_MAP.get(bio_cat, bio_cat)
        return {
            "byte_onset": start_tok.get("start", 0),
            "byte_offset": end_tok.get("end", 0),
            "cat": cat,
            "prop": "PROP",
            "coref_chain": -1,
        }

    # ------------------------------------------------------------------ #
    # spaCy fallback                                                       #
    # ------------------------------------------------------------------ #

    def _tag_with_spacy(self, tokens: List[dict]) -> List[dict]:
        """Use spaCy NER as a fallback when no trained model is available."""
        if self._spacy_nlp is None:
            try:
                import spacy
                self._spacy_nlp = spacy.load(self.config.spacy_model)
            except Exception:
                return []

        text = " ".join(t["text"] for t in tokens)
        doc = self._spacy_nlp(text)

        entities: List[dict] = []
        for ent in doc.ents:
            cat = self._CAT_MAP.get(ent.label_, "PER")
            entities.append(
                {
                    "byte_onset": ent.start_char,
                    "byte_offset": ent.end_char,
                    "cat": cat,
                    "prop": "PROP",
                    "coref_chain": -1,
                    "text": ent.text,
                }
            )
        return entities
