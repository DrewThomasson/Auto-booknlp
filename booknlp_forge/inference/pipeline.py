"""Full BookNLP-style inference pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from booknlp_forge.config.language_config import LanguageConfig
from booknlp_forge.inference.entity_tagger import EntityTagger
from booknlp_forge.inference.coreference_resolver import CoreferenceResolver
from booknlp_forge.inference.quote_tagger import QuoteTagger
from booknlp_forge.inference.speaker_attributor import SpeakerAttributor
from booknlp_forge.inference.gender_inferrer import GenderInferrer
from booknlp_forge.inference.character_summarizer import CharacterSummarizer
from booknlp_forge.inference.html_renderer import HTMLRenderer
from booknlp_forge.utils.tokenization import Tokenizer
from booknlp_forge.utils.format_converter import FormatConverter


class BookNLPForgePipeline:
    """End-to-end literary NLP inference pipeline.

    Runs the following stages (skipping any whose model is unavailable):
    1. Tokenisation
    2. Entity tagging (NER)
    3. Coreference resolution
    4. Quote detection
    5. Speaker attribution
    6. Gender inference
    7. Character summary
    8. HTML rendering
    """

    def __init__(
        self,
        language: str,
        models_dir: Optional[str] = None,
    ) -> None:
        self.language = language
        self.models_dir = models_dir or ""
        self.lang_config = LanguageConfig.from_language_code(language)

        # Resolve per-component model paths
        def model_path(component: str) -> Optional[str]:
            if not self.models_dir:
                return None
            p = os.path.join(self.models_dir, component)
            return p if os.path.exists(p) else None

        self._tokenizer = Tokenizer(self.lang_config)
        self._entity_tagger = EntityTagger(model_path("entities"), self.lang_config)
        self._coref_resolver = CoreferenceResolver(model_path("coref"), self.lang_config)
        self._quote_tagger = QuoteTagger(self.lang_config)
        self._speaker_attributor = SpeakerAttributor(model_path("speaker"), self.lang_config)
        self._gender_inferrer = GenderInferrer(model_path("gender"), self.lang_config)
        self._summarizer = CharacterSummarizer()
        self._renderer = HTMLRenderer()

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def process(self, input_file: str, output_dir: str) -> Dict[str, str]:
        """Process a single text file through the full pipeline.

        Parameters
        ----------
        input_file:
            Path to the input .txt file.
        output_dir:
            Directory where output files will be written.

        Returns
        -------
        dict
            Mapping of output type → file path:
            {tokens, entities, quotes, book, book_html}
        """
        os.makedirs(output_dir, exist_ok=True)
        base = Path(input_file).stem

        with open(input_file, "r", encoding="utf-8") as fh:
            text = fh.read()

        if not text.strip():
            raise ValueError(f"Input file is empty: {input_file}")

        # 1. Tokenisation
        tokens = self._tokenizer.tokenize(text)
        tokens_path = os.path.join(output_dir, f"{base}.tokens")
        self._tokenizer.save_tokens(tokens, tokens_path)

        # 2. Entity tagging
        entities = self._entity_tagger.tag(tokens)

        # 3. Coreference resolution
        entities = self._coref_resolver.resolve(tokens, entities)

        # 4. Quote detection
        quotes = self._quote_tagger.tag(text, tokens)

        # 5. Speaker attribution
        quotes = self._speaker_attributor.attribute(quotes, entities, tokens)

        # 6. Gender inference
        entities = self._gender_inferrer.infer(entities, tokens)

        # 7. Persist entities & quotes
        entities_path = os.path.join(output_dir, f"{base}.entities")
        FormatConverter.entities_to_tsv(entities, entities_path)

        quotes_path = os.path.join(output_dir, f"{base}.quotes")
        self._save_quotes(quotes, quotes_path)

        # 8. Character summary
        book_data = self._summarizer.summarize(entities, quotes, tokens)
        book_path = os.path.join(output_dir, f"{base}.book")
        with open(book_path, "w", encoding="utf-8") as fh:
            json.dump(book_data, fh, indent=2, ensure_ascii=False)

        # 9. HTML rendering
        html = self._renderer.render(text, tokens, entities, quotes, book_data)
        html_path = os.path.join(output_dir, f"{base}.book.html")
        with open(html_path, "w", encoding="utf-8") as fh:
            fh.write(html)

        return {
            "tokens": tokens_path,
            "entities": entities_path,
            "quotes": quotes_path,
            "book": book_path,
            "book_html": html_path,
        }

    def process_batch(self, input_dir: str, output_dir: str) -> List[Dict[str, str]]:
        """Process all .txt files in *input_dir*.

        Returns
        -------
        list[dict]
            One result dict per successfully processed file.
        """
        import glob as _glob

        results = []
        for txt_path in sorted(_glob.glob(os.path.join(input_dir, "*.txt"))):
            try:
                result = self.process(txt_path, output_dir)
                results.append(result)
            except Exception as exc:  # noqa: BLE001
                results.append({"error": str(exc), "file": txt_path})
        return results

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _save_quotes(quotes: List[dict], path: str) -> None:
        """Save quote annotations as TSV."""
        import csv

        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(["start", "end", "speaker_entity_id", "style", "text"])
            for q in quotes:
                writer.writerow(
                    [q.get("start", ""), q.get("end", ""),
                     q.get("speaker_entity_id", -1),
                     q.get("style", ""), q.get("text", "")]
                )
