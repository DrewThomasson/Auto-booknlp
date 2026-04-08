"""Gradio-based annotation GUI for BookNLP Forge."""

from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple

try:
    import gradio as gr
    _GRADIO_AVAILABLE = True
except ImportError:
    _GRADIO_AVAILABLE = False

from booknlp_forge.annotation_gui.entity_editor import EntityEditor
from booknlp_forge.annotation_gui.coref_editor import CorefEditor
from booknlp_forge.annotation_gui.quote_editor import QuoteEditor
from booknlp_forge.annotation_gui.data_viewer import DataViewer
from booknlp_forge.utils.format_converter import FormatConverter


# Entity category colours for HTML visualisation
ENTITY_COLOURS = {
    "PER": "#AED6F1",
    "LOC": "#A9DFBF",
    "ORG": "#FAD7A0",
    "FAC": "#F9E79F",
    "GPE": "#D7BDE2",
    "VEH": "#FADBD8",
}


def _highlight_entities(text: str, entities: List[dict]) -> str:
    """Return HTML with colour-coded entity spans."""
    if not text or not entities:
        return f"<pre>{text}</pre>"

    # Sort by byte_onset
    sorted_ents = sorted(entities, key=lambda e: e.get("byte_onset", 0))
    text_bytes = text.encode("utf-8")

    parts: List[str] = []
    cursor = 0
    for ent in sorted_ents:
        onset = ent.get("byte_onset", 0)
        offset = ent.get("byte_offset", 0)
        if onset < cursor:
            continue
        # Text before this entity
        parts.append(text_bytes[cursor:onset].decode("utf-8", errors="replace"))
        span_text = text_bytes[onset:offset].decode("utf-8", errors="replace")
        cat = ent.get("cat", "PER")
        colour = ENTITY_COLOURS.get(cat, "#E8DAEF")
        label = f"{cat}"
        if ent.get("coref_chain", -1) >= 1:
            label += f":{ent['coref_chain']}"
        parts.append(
            f'<mark style="background:{colour};border-radius:3px;padding:1px 3px;" '
            f'title="{label}">{span_text}<sup style="font-size:0.65em">{label}</sup></mark>'
        )
        cursor = offset

    parts.append(text_bytes[cursor:].decode("utf-8", errors="replace"))
    body = "".join(parts)
    return f'<div style="font-family:serif;line-height:1.8;white-space:pre-wrap;">{body}</div>'


def create_app() -> "gr.Blocks":
    """Build and return the Gradio annotation GUI."""
    if not _GRADIO_AVAILABLE:
        raise ImportError("gradio is required. Install with: pip install gradio")

    entity_editor = EntityEditor()
    coref_editor = CorefEditor()
    quote_editor = QuoteEditor()
    viewer = DataViewer()

    with gr.Blocks(title="BookNLP Forge Annotation GUI", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 📚 BookNLP Forge — Annotation GUI")

        # ---------------------------------------------------------------- #
        # Shared state                                                       #
        # ---------------------------------------------------------------- #
        state_text = gr.State("")
        state_entities = gr.State([])
        state_quotes = gr.State([])

        # ---------------------------------------------------------------- #
        # Tab 1 — File Upload & Text View                                   #
        # ---------------------------------------------------------------- #
        with gr.Tab("📄 Text & Upload"):
            with gr.Row():
                with gr.Column(scale=1):
                    file_input = gr.File(
                        label="Upload .txt file", file_types=[".txt"]
                    )
                    entities_file = gr.File(
                        label="Import .entities TSV (optional)", file_types=[".entities", ".tsv"]
                    )
                    load_btn = gr.Button("Load", variant="primary")

                with gr.Column(scale=3):
                    text_display = gr.HTML(label="Annotated Text")

            def load_files(txt_file, ent_file):
                text = ""
                entities = []
                if txt_file is not None:
                    with open(txt_file.name, "r", encoding="utf-8") as fh:
                        text = fh.read()
                if ent_file is not None:
                    try:
                        entities = FormatConverter.tsv_to_entities(ent_file.name)
                    except Exception:
                        entities = []
                html = _highlight_entities(text, entities)
                return text, entities, [], html

            load_btn.click(
                fn=load_files,
                inputs=[file_input, entities_file],
                outputs=[state_text, state_entities, state_quotes, text_display],
            )

        # ---------------------------------------------------------------- #
        # Tab 2 — Entity Editor                                             #
        # ---------------------------------------------------------------- #
        with gr.Tab("🏷️ Entities"):
            entity_editor.build_ui(state_text, state_entities)

        # ---------------------------------------------------------------- #
        # Tab 3 — Coreference Editor                                        #
        # ---------------------------------------------------------------- #
        with gr.Tab("🔗 Coreference"):
            coref_editor.build_ui(state_entities)

        # ---------------------------------------------------------------- #
        # Tab 4 — Quote Editor                                              #
        # ---------------------------------------------------------------- #
        with gr.Tab("💬 Quotes"):
            quote_editor.build_ui(state_text, state_entities, state_quotes)

        # ---------------------------------------------------------------- #
        # Tab 5 — Export                                                    #
        # ---------------------------------------------------------------- #
        with gr.Tab("💾 Export"):
            gr.Markdown("### Export annotations")
            export_btn = gr.Button("Export .entities TSV", variant="primary")
            export_file = gr.File(label="Download")
            export_status = gr.Textbox(label="Status", interactive=False)

            def export_entities(entities):
                if not entities:
                    return None, "No entities to export."
                import tempfile
                tmp = tempfile.NamedTemporaryFile(
                    mode="w", suffix=".tsv", prefix="entities_", delete=False
                )
                tmp.close()
                FormatConverter.entities_to_tsv(entities, tmp.name)
                return tmp.name, f"Exported {len(entities)} entities."

            export_btn.click(
                fn=export_entities,
                inputs=[state_entities],
                outputs=[export_file, export_status],
            )

        # ---------------------------------------------------------------- #
        # Tab 6 — Statistics                                                #
        # ---------------------------------------------------------------- #
        with gr.Tab("📊 Statistics"):
            stats_btn = gr.Button("Compute Statistics")
            stats_output = gr.JSON(label="Annotation Statistics")

            def compute_stats(entities, quotes):
                from booknlp_forge.data_generation.quality_estimator import QualityEstimator
                estimator = QualityEstimator()
                summary = estimator.get_summary(entities)
                summary["quote_count"] = len(quotes)
                return summary

            stats_btn.click(
                fn=compute_stats,
                inputs=[state_entities, state_quotes],
                outputs=[stats_output],
            )

    return demo


def launch(host: str = "127.0.0.1", port: int = 7860) -> None:
    """Launch the annotation GUI server."""
    app = create_app()
    app.launch(server_name=host, server_port=port)
