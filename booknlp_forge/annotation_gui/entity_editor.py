"""Entity editor component for the annotation GUI."""

from __future__ import annotations

from typing import List

try:
    import gradio as gr
    _GRADIO_AVAILABLE = True
except ImportError:
    _GRADIO_AVAILABLE = False


class EntityEditor:
    """Provides Gradio UI components for viewing and editing entity annotations."""

    VALID_CATS = ["PER", "LOC", "ORG", "FAC", "GPE", "VEH"]
    VALID_PROPS = ["PROP", "NOM", "PRON"]

    def build_ui(self, state_text, state_entities):
        """Build the entity editor UI within the current Gradio Blocks context."""
        if not _GRADIO_AVAILABLE:
            return

        gr.Markdown("### Entity Annotations")
        gr.Markdown(
            "Add new entities by specifying byte offsets, or remove selected entities."
        )

        with gr.Row():
            entity_table = gr.Dataframe(
                headers=["byte_onset", "byte_offset", "cat", "prop", "coref_chain", "text"],
                label="Entities",
                interactive=True,
                wrap=True,
            )

        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Add Entity")
                new_onset = gr.Number(label="Byte onset", value=0, precision=0)
                new_offset = gr.Number(label="Byte offset", value=0, precision=0)
                new_cat = gr.Dropdown(choices=self.VALID_CATS, label="Category", value="PER")
                new_prop = gr.Dropdown(choices=self.VALID_PROPS, label="Property", value="PROP")
                new_chain = gr.Number(label="Coref chain (-1 = singleton)", value=-1, precision=0)
                add_btn = gr.Button("Add Entity", variant="primary")

            with gr.Column():
                gr.Markdown("#### Remove Entity")
                remove_idx = gr.Number(label="Row index to remove", value=0, precision=0)
                remove_btn = gr.Button("Remove Entity", variant="stop")

        refresh_btn = gr.Button("↻ Refresh Table")

        def refresh_table(entities, text):
            rows = []
            for e in entities:
                onset = e.get("byte_onset", 0)
                offset = e.get("byte_offset", 0)
                span = ""
                try:
                    span = text.encode("utf-8")[onset:offset].decode("utf-8", errors="replace")
                except Exception:
                    pass
                rows.append([onset, offset, e.get("cat", "PER"), e.get("prop", "PROP"),
                              e.get("coref_chain", -1), span])
            return rows

        refresh_btn.click(
            fn=refresh_table,
            inputs=[state_entities, state_text],
            outputs=[entity_table],
        )

        def add_entity(entities, text, onset, offset, cat, prop, chain):
            onset, offset, chain = int(onset), int(offset), int(chain)
            span = ""
            try:
                span = text.encode("utf-8")[onset:offset].decode("utf-8", errors="replace")
            except Exception:
                pass
            new_ent = {
                "byte_onset": onset,
                "byte_offset": offset,
                "cat": cat,
                "prop": prop,
                "coref_chain": chain,
                "text": span,
            }
            updated = list(entities) + [new_ent]
            updated.sort(key=lambda e: e["byte_onset"])
            return updated, refresh_table(updated, text)

        add_btn.click(
            fn=add_entity,
            inputs=[state_entities, state_text, new_onset, new_offset, new_cat, new_prop, new_chain],
            outputs=[state_entities, entity_table],
        )

        def remove_entity(entities, text, idx):
            idx = int(idx)
            updated = [e for i, e in enumerate(entities) if i != idx]
            return updated, refresh_table(updated, text)

        remove_btn.click(
            fn=remove_entity,
            inputs=[state_entities, state_text, remove_idx],
            outputs=[state_entities, entity_table],
        )
