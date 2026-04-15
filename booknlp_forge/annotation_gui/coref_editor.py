"""Coreference editor component for the annotation GUI."""

from __future__ import annotations

from typing import List

try:
    import gradio as gr
    _GRADIO_AVAILABLE = True
except ImportError:
    _GRADIO_AVAILABLE = False


class CorefEditor:
    """Provides Gradio UI components for viewing and editing coreference chains."""

    def build_ui(self, state_entities):
        """Build coreference editor UI within the current Gradio Blocks context."""
        if not _GRADIO_AVAILABLE:
            return

        gr.Markdown("### Coreference Chains")
        gr.Markdown(
            "Merge entities into the same chain or split them. "
            "Singletons have chain ID = -1."
        )

        chain_display = gr.Dataframe(
            headers=["chain_id", "entity_texts", "count"],
            label="Coreference Chains",
            interactive=False,
        )

        with gr.Row():
            refresh_chains_btn = gr.Button("↻ Refresh Chains")

        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Re-assign Entity to Chain")
                entity_idx = gr.Number(label="Entity index", value=0, precision=0)
                new_chain_id = gr.Number(label="New chain ID (-1 = singleton)", value=-1, precision=0)
                reassign_btn = gr.Button("Re-assign", variant="primary")

            with gr.Column():
                gr.Markdown("#### Merge Two Chains")
                chain_a = gr.Number(label="Chain A", value=1, precision=0)
                chain_b = gr.Number(label="Chain B", value=2, precision=0)
                merge_btn = gr.Button("Merge", variant="primary")

        status = gr.Textbox(label="Status", interactive=False)

        def build_chain_table(entities):
            chains: dict = {}
            for ent in entities:
                cid = ent.get("coref_chain", -1)
                if cid == -1:
                    continue
                chains.setdefault(cid, []).append(ent.get("text", ""))
            rows = []
            for cid, texts in sorted(chains.items()):
                rows.append([cid, ", ".join(set(texts)), len(texts)])
            return rows

        refresh_chains_btn.click(
            fn=build_chain_table,
            inputs=[state_entities],
            outputs=[chain_display],
        )

        def reassign_entity(entities, idx, new_cid):
            idx, new_cid = int(idx), int(new_cid)
            updated = list(entities)
            if 0 <= idx < len(updated):
                updated[idx] = dict(updated[idx])
                updated[idx]["coref_chain"] = new_cid
            return updated, build_chain_table(updated), f"Entity {idx} → chain {new_cid}"

        reassign_btn.click(
            fn=reassign_entity,
            inputs=[state_entities, entity_idx, new_chain_id],
            outputs=[state_entities, chain_display, status],
        )

        def merge_chains(entities, ca, cb):
            ca, cb = int(ca), int(cb)
            updated = []
            for ent in entities:
                new_ent = dict(ent)
                if new_ent.get("coref_chain") == cb:
                    new_ent["coref_chain"] = ca
                updated.append(new_ent)
            return updated, build_chain_table(updated), f"Merged chain {cb} → {ca}"

        merge_btn.click(
            fn=merge_chains,
            inputs=[state_entities, chain_a, chain_b],
            outputs=[state_entities, chain_display, status],
        )
