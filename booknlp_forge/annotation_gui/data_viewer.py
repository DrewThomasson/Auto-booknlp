"""Read-only data viewer component for the annotation GUI."""

from __future__ import annotations

from typing import List

try:
    import gradio as gr
    _GRADIO_AVAILABLE = True
except ImportError:
    _GRADIO_AVAILABLE = False


class DataViewer:
    """Shows summary statistics and raw annotation data."""

    def build_ui(self, state_entities, state_quotes):
        """Build data viewer UI within the current Gradio Blocks context."""
        if not _GRADIO_AVAILABLE:
            return

        gr.Markdown("### Data Viewer")

        with gr.Row():
            entity_json = gr.JSON(label="Entities (raw)")
            quote_json = gr.JSON(label="Quotes (raw)")

        refresh_btn = gr.Button("↻ Refresh View")

        def refresh(entities, quotes):
            return entities, quotes

        refresh_btn.click(
            fn=refresh,
            inputs=[state_entities, state_quotes],
            outputs=[entity_json, quote_json],
        )
