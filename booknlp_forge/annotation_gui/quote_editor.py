"""Quote editor component for the annotation GUI."""

from __future__ import annotations

from typing import List

try:
    import gradio as gr
    _GRADIO_AVAILABLE = True
except ImportError:
    _GRADIO_AVAILABLE = False


class QuoteEditor:
    """Provides Gradio UI components for editing quote annotations."""

    def build_ui(self, state_text, state_entities, state_quotes):
        """Build quote editor UI within the current Gradio Blocks context."""
        if not _GRADIO_AVAILABLE:
            return

        gr.Markdown("### Quote Annotations")
        gr.Markdown("Detect quotes automatically or add them manually.")

        with gr.Row():
            detect_btn = gr.Button("🔍 Auto-detect quotes", variant="primary")

        quote_table = gr.Dataframe(
            headers=["start", "end", "speaker_entity_id", "style", "text"],
            label="Quotes",
            interactive=True,
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Add Quote")
                q_start = gr.Number(label="Start (char offset)", value=0, precision=0)
                q_end = gr.Number(label="End (char offset)", value=0, precision=0)
                q_speaker = gr.Number(label="Speaker coref chain (-1 = unknown)", value=-1, precision=0)
                q_style = gr.Dropdown(
                    choices=["double", "single", "guillemets", "dash", "kagikakko"],
                    value="double",
                    label="Style",
                )
                add_quote_btn = gr.Button("Add Quote")

            with gr.Column():
                gr.Markdown("#### Assign Speaker")
                quote_row_idx = gr.Number(label="Quote row index", value=0, precision=0)
                speaker_chain = gr.Number(label="Speaker chain ID", value=-1, precision=0)
                assign_btn = gr.Button("Assign Speaker")

        status = gr.Textbox(label="Status", interactive=False)

        def detect_quotes(text, entities):
            if not text:
                return [], [], "No text loaded."
            from booknlp_forge.data_generation.quote_generator import QuoteGenerator
            gen = QuoteGenerator(llm_client=None, language_config=_dummy_config())
            quotes = gen._rule_based_detect(text)
            rows = [[q["start"], q["end"], q["speaker_entity_id"], q["style"], q["text"]] for q in quotes]
            return quotes, rows, f"Detected {len(quotes)} quotes."

        def _dummy_config():
            from booknlp_forge.config.language_config import LanguageConfig
            try:
                return LanguageConfig.from_language_code("en")
            except Exception:
                from booknlp_forge.config.language_config import LanguageConfig
                return LanguageConfig(
                    language_code="en", language_name="English",
                    huggingface_model="bert-base-cased", spacy_model="en_core_web_sm",
                    pronouns={}, honorifics={}, narrator_pronouns=[],
                    quote_characters={"double": ['"']},
                )

        detect_btn.click(
            fn=detect_quotes,
            inputs=[state_text, state_entities],
            outputs=[state_quotes, quote_table, status],
        )

        def add_quote(quotes, text, start, end, speaker, style):
            start, end, speaker = int(start), int(end), int(speaker)
            span = text[start:end] if text else ""
            new_q = {"start": start, "end": end, "speaker_entity_id": speaker,
                     "style": style, "text": span}
            updated = list(quotes) + [new_q]
            rows = [[q["start"], q["end"], q["speaker_entity_id"], q["style"], q["text"]] for q in updated]
            return updated, rows, "Quote added."

        add_quote_btn.click(
            fn=add_quote,
            inputs=[state_quotes, state_text, q_start, q_end, q_speaker, q_style],
            outputs=[state_quotes, quote_table, status],
        )

        def assign_speaker(quotes, idx, chain):
            idx, chain = int(idx), int(chain)
            updated = list(quotes)
            if 0 <= idx < len(updated):
                updated[idx] = dict(updated[idx])
                updated[idx]["speaker_entity_id"] = chain
            rows = [[q["start"], q["end"], q["speaker_entity_id"], q["style"], q["text"]] for q in updated]
            return updated, rows, f"Quote {idx} speaker → chain {chain}"

        assign_btn.click(
            fn=assign_speaker,
            inputs=[state_quotes, quote_row_idx, speaker_chain],
            outputs=[state_quotes, quote_table, status],
        )
