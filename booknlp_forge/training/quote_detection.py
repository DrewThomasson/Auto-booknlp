"""Rule-based multi-style quote detection."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from booknlp_forge.config.language_config import LanguageConfig


# Maps style name → (open_pattern, close_pattern, style_key)
_STYLE_PATTERNS: List[Tuple[str, str, str]] = [
    ("\u00ab", "\u00bb", "guillemets"),          # « »
    ("\u2039", "\u203a", "single_guillemets"),    # ‹ ›
    ("\u300c", "\u300d", "kagikakko"),            # 「 」
    ("\u300e", "\u300f", "double_kagikakko"),     # 『 』
    ("\u201c", "\u201d", "double_curly"),         # " "
    ("\u201e", "\u201c", "german_double"),        # „ "
    ("\u2018", "\u2019", "single_curly"),         # ' '
    ('"', '"', "double"),                         # " "
    ("'", "'", "single"),                         # ' '
]

# Dash-introduced speech patterns (French/Russian/Italian/Spanish style)
_DASH_RE = re.compile(
    r"(?:^|(?<=\n))[\u2014\u2013][ \t]*(.*?)(?=(?:\n[\u2014\u2013]|\n\n|$))",
    re.MULTILINE | re.DOTALL,
)


class QuoteDetector:
    """Rule-based quote detector supporting multiple quote styles.

    Detects quotes using character-level pattern matching.  No LLM required.
    """

    def __init__(self, language_config: LanguageConfig) -> None:
        self.config = language_config
        self._enabled_styles: List[str] = list(language_config.quote_characters.keys())

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def detect_quotes(self, text: str) -> List[dict]:
        """Detect all direct-speech quotes in *text*.

        Returns
        -------
        list[dict]
            Each dict has keys: start, end, text, style
        """
        if not text:
            return []

        dominant = self._detect_dominant_style(text)
        quotes: List[dict] = []

        # Paired-delimiter styles
        for open_ch, close_ch, style in _STYLE_PATTERNS:
            if not self._style_active(style):
                continue
            escaped_open = re.escape(open_ch)
            escaped_close = re.escape(close_ch)
            pattern = f"{escaped_open}(.*?){escaped_close}"
            for m in re.finditer(pattern, text, re.DOTALL):
                quotes.append(
                    {
                        "start": m.start(1),
                        "end": m.end(1),
                        "text": m.group(1),
                        "style": style,
                    }
                )

        # Dash-introduced speech
        if "dash" in self._enabled_styles:
            for m in _DASH_RE.finditer(text):
                content = m.group(1).strip()
                if content:
                    start = text.find(content, m.start())
                    if start >= 0:
                        quotes.append(
                            {
                                "start": start,
                                "end": start + len(content),
                                "text": content,
                                "style": "dash",
                            }
                        )

        # Sort and remove overlaps
        quotes.sort(key=lambda q: q["start"])
        return self._remove_overlaps(quotes)

    def _detect_dominant_style(self, text: str) -> str:
        """Return the name of the most frequent quote style in *text*."""
        counts: Dict[str, int] = {}
        for open_ch, _close, style in _STYLE_PATTERNS:
            if not self._style_active(style):
                continue
            counts[style] = text.count(open_ch)
        if not counts:
            return "double"
        return max(counts, key=lambda s: counts[s])

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _style_active(self, style: str) -> bool:
        """Return True if *style* is listed in the language config or is a variant of an active style."""
        if style in self._enabled_styles:
            return True
        # Map style variants to their parent style name
        _parent_map = {
            "double_curly": "double",
            "german_double": "double",
            "single_curly": "single",
            "single_guillemets": "guillemets",
            "double_kagikakko": "kagikakko",
        }
        parent = _parent_map.get(style)
        if parent and parent in self._enabled_styles:
            return True
        # double / single are universally tried unless explicitly excluded
        if style in ("double", "single"):
            return True
        return False

    @staticmethod
    def _remove_overlaps(quotes: List[dict]) -> List[dict]:
        result: List[dict] = []
        last_end = -1
        for q in quotes:
            if q["start"] >= last_end:
                result.append(q)
                last_end = q["end"]
        return result
