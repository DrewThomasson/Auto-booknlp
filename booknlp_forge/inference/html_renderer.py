"""HTML renderer for BookNLP Forge output."""

from __future__ import annotations

import html as _html
from typing import Dict, List

# Colours per entity category
_ENTITY_COLOURS: Dict[str, str] = {
    "PER": "#AED6F1",
    "LOC": "#A9DFBF",
    "ORG": "#FAD7A0",
    "FAC": "#F9E79F",
    "GPE": "#D7BDE2",
    "VEH": "#FADBD8",
}

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="{lang}">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>BookNLP Forge — {title}</title>
  <style>
    body {{ font-family: Georgia, serif; max-width: 900px; margin: 40px auto;
            line-height: 1.8; padding: 0 20px; background: #fafafa; color: #222; }}
    h1 {{ color: #333; border-bottom: 2px solid #ccc; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0; }}
    .legend-item {{ padding: 3px 8px; border-radius: 4px; font-size: 0.85em; font-weight: bold; }}
    .text-body {{ white-space: pre-wrap; }}
    mark {{ border-radius: 3px; padding: 1px 2px; cursor: help; }}
    mark sup {{ font-size: 0.6em; vertical-align: super; }}
    .stats {{ background: #fff; border: 1px solid #ddd; border-radius: 6px;
              padding: 16px; margin: 20px 0; }}
    .stats table {{ border-collapse: collapse; width: 100%; }}
    .stats th, .stats td {{ text-align: left; padding: 4px 12px;
                             border-bottom: 1px solid #eee; }}
    .stats th {{ background: #f5f5f5; }}
    .character-card {{ background: #fff; border: 1px solid #ddd; border-radius: 6px;
                       padding: 12px 16px; margin: 8px 0; }}
    .character-card h3 {{ margin: 0 0 6px 0; font-size: 1em; }}
    .badge {{ display: inline-block; background: #eee; border-radius: 10px;
              padding: 1px 8px; font-size: 0.8em; margin: 2px; }}
  </style>
</head>
<body>
<h1>BookNLP Forge Analysis</h1>

<div class="legend">
{legend}
</div>

<h2>Text</h2>
<div class="text-body">
{annotated_text}
</div>

<h2>Statistics</h2>
<div class="stats">
{stats_table}
</div>

<h2>Characters</h2>
{character_cards}

</body>
</html>
"""


class HTMLRenderer:
    """Generates an annotated HTML visualisation of BookNLP Forge output."""

    def render(
        self,
        text: str,
        tokens: List[dict],
        entities: List[dict],
        quotes: List[dict],
        book_data: dict,
    ) -> str:
        """Produce the full .book.html document.

        Parameters
        ----------
        text:
            Original plain text.
        tokens, entities, quotes:
            Pipeline output.
        book_data:
            Character summary from CharacterSummarizer.

        Returns
        -------
        str
            Complete HTML document.
        """
        lang = "en"
        title = "Book Analysis"

        legend = self._legend_html()
        annotated = self._annotate_text(text, entities, quotes)
        stats = self._stats_table(book_data.get("stats", {}))
        cards = self._character_cards(book_data.get("characters", []))

        return _HTML_TEMPLATE.format(
            lang=lang,
            title=_html.escape(title),
            legend=legend,
            annotated_text=annotated,
            stats_table=stats,
            character_cards=cards,
        )

    # ------------------------------------------------------------------ #
    # Legend                                                               #
    # ------------------------------------------------------------------ #

    def _legend_html(self) -> str:
        items = []
        for cat, colour in _ENTITY_COLOURS.items():
            items.append(
                f'<span class="legend-item" style="background:{colour}">{_html.escape(cat)}</span>'
            )
        return "\n".join(items)

    # ------------------------------------------------------------------ #
    # Text annotation                                                      #
    # ------------------------------------------------------------------ #

    def _annotate_text(
        self,
        text: str,
        entities: List[dict],
        quotes: List[dict],
    ) -> str:
        """Return HTML-escaped text with entity and quote mark-up."""
        if not text:
            return ""

        text_bytes = text.encode("utf-8")

        # Build a list of (byte_pos, html_fragment) insertion points
        events: List[tuple] = []  # (byte_pos, is_start, html)

        for ent in entities:
            onset = ent.get("byte_onset", 0)
            offset = ent.get("byte_offset", 0)
            if offset <= onset:
                continue
            cat = ent.get("cat", "PER")
            colour = _ENTITY_COLOURS.get(cat, "#EEE")
            label = cat
            chain = ent.get("coref_chain", -1)
            if chain >= 1:
                label += f":{chain}"
            events.append((onset, True, f'<mark style="background:{colour}" title="{label}">'))
            events.append((offset, False, f"<sup>{_html.escape(label)}</sup></mark>"))

        # Quote highlighting
        for q in quotes:
            start = q.get("start", 0)
            end = q.get("end", 0)
            if end <= start:
                continue
            spk = q.get("speaker_entity_id", -1)
            title = f"speaker:{spk}" if spk >= 0 else "quote"
            events.append((start, True, f'<span class="quote" title="{title}" style="border-bottom:2px solid #85C1E9">'))
            events.append((end, False, "</span>"))

        # Sort events: lower byte first; closes before opens at same position
        events.sort(key=lambda e: (e[0], 0 if not e[1] else 1))

        parts: List[str] = []
        cursor = 0
        for byte_pos, _is_start, fragment in events:
            if byte_pos > cursor:
                raw = text_bytes[cursor:byte_pos].decode("utf-8", errors="replace")
                parts.append(_html.escape(raw))
            parts.append(fragment)
            cursor = byte_pos

        # Append remaining text
        if cursor < len(text_bytes):
            raw = text_bytes[cursor:].decode("utf-8", errors="replace")
            parts.append(_html.escape(raw))

        return "".join(parts)

    # ------------------------------------------------------------------ #
    # Stats                                                                #
    # ------------------------------------------------------------------ #

    def _stats_table(self, stats: dict) -> str:
        if not stats:
            return "<p>No statistics available.</p>"
        rows = []
        for k, v in stats.items():
            rows.append(
                f"<tr><th>{_html.escape(str(k))}</th>"
                f"<td>{_html.escape(str(v))}</td></tr>"
            )
        return f"<table><tr><th>Metric</th><th>Value</th></tr>{''.join(rows)}</table>"

    # ------------------------------------------------------------------ #
    # Character cards                                                      #
    # ------------------------------------------------------------------ #

    def _character_cards(self, characters: List[dict]) -> str:
        if not characters:
            return "<p>No characters detected.</p>"

        cards = []
        for char in characters[:20]:  # Limit to top 20
            names = ", ".join(_html.escape(n) for n in char.get("names", [])[:5])
            gender = _html.escape(char.get("gender", "unknown"))
            mentions = char.get("mention_count", 0)
            quotes_count = char.get("quote_count", 0)
            sample_quotes = "".join(
                f'<li><em>"{_html.escape(q[:120])}"</em></li>'
                for q in char.get("quotes", [])[:3]
            )
            cards.append(
                f'<div class="character-card">'
                f"<h3>{names}</h3>"
                f'<span class="badge">gender: {gender}</span>'
                f'<span class="badge">mentions: {mentions}</span>'
                f'<span class="badge">quotes: {quotes_count}</span>'
                f"{'<ul>' + sample_quotes + '</ul>' if sample_quotes else ''}"
                f"</div>"
            )
        return "\n".join(cards)
