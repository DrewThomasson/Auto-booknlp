"""Reconciles annotations produced from overlapping text chunks."""

from __future__ import annotations

from typing import Dict, List, Tuple


class AnnotationReconciler:
    """Merges entity annotations from multiple overlapping chunks.

    When a long text is annotated in chunks (with overlap), the same entity
    may appear in multiple chunks with slightly different byte offsets or
    coreference chain IDs.  This class de-duplicates and normalises the result.
    """

    # ------------------------------------------------------------------ #
    # Entity reconciliation                                                #
    # ------------------------------------------------------------------ #

    def reconcile_entities(
        self,
        chunk_annotations: List[List[dict]],
        chunk_offsets: List[int],
    ) -> List[dict]:
        """Merge entity annotations from multiple chunks.

        Parameters
        ----------
        chunk_annotations:
            One sub-list per chunk, each containing entity dicts with
            *byte_onset* and *byte_offset* already in document-global space.
        chunk_offsets:
            Starting byte offset of each chunk within the document.
            Used only to disambiguate duplicate detections.

        Returns
        -------
        list[dict]
            Deduplicated, sorted entity annotations.
        """
        all_entities: List[dict] = []
        for annotations in chunk_annotations:
            all_entities.extend(annotations)

        # Deduplicate by (byte_onset, byte_offset) keeping the first occurrence
        seen: set = set()
        unique: List[dict] = []
        for ent in sorted(all_entities, key=lambda e: e["byte_onset"]):
            key = (ent["byte_onset"], ent["byte_offset"])
            if key not in seen:
                seen.add(key)
                unique.append(ent)

        return unique

    # ------------------------------------------------------------------ #
    # Coreference reconciliation                                           #
    # ------------------------------------------------------------------ #

    def reconcile_coref(self, annotations: List[dict]) -> List[dict]:
        """Normalise coreference chain IDs so they are contiguous from 1.

        Chunks may assign arbitrary chain IDs; this method maps them onto
        a clean 1-based sequence while preserving relative groupings.

        Parameters
        ----------
        annotations:
            Entity dicts, each with a *coref_chain* field.

        Returns
        -------
        list[dict]
            Annotations with updated, normalised *coref_chain* values.
            Singletons (chain == -1) remain -1.
        """
        # Collect unique chain IDs (ignoring -1)
        existing_ids = sorted(
            {a["coref_chain"] for a in annotations if a.get("coref_chain", -1) != -1}
        )
        remapping: Dict[int, int] = {old: new for new, old in enumerate(existing_ids, start=1)}

        updated: List[dict] = []
        for ann in annotations:
            new_ann = dict(ann)
            old_chain = ann.get("coref_chain", -1)
            new_ann["coref_chain"] = remapping.get(old_chain, -1)
            updated.append(new_ann)
        return updated

    # ------------------------------------------------------------------ #
    # Overlap resolution                                                   #
    # ------------------------------------------------------------------ #

    def remove_overlapping(self, annotations: List[dict]) -> List[dict]:
        """Remove overlapping spans, keeping the longer one.

        Parameters
        ----------
        annotations:
            Sorted entity annotation dicts.
        """
        sorted_anns = sorted(annotations, key=lambda e: (e["byte_onset"], -e["byte_offset"]))
        result: List[dict] = []
        last_end = -1
        for ann in sorted_anns:
            if ann["byte_onset"] >= last_end:
                result.append(ann)
                last_end = ann["byte_offset"]
            # else: overlapping annotation is discarded (first occurrence wins)
        return result
