"""Estimates annotation quality and flags low-confidence annotations."""

from __future__ import annotations

from typing import Dict, List


class QualityEstimator:
    """Heuristic annotation quality scorer.

    Assigns a confidence score in [0, 1] to each annotation and provides
    utilities for summarising quality and flagging items for human review.
    """

    # Weight definitions for the heuristic scorer
    _VALID_CATS = {"PER", "LOC", "ORG", "FAC", "GPE", "VEH"}
    _VALID_PROPS = {"PROP", "NOM", "PRON"}

    # ------------------------------------------------------------------ #
    # Scoring                                                              #
    # ------------------------------------------------------------------ #

    def score_entities(self, text: str, entities: List[dict]) -> List[dict]:
        """Add a *confidence* field (float in [0, 1]) to each entity.

        Scoring heuristics
        ------------------
        * Valid category  → +0.3
        * Valid property  → +0.2
        * Span present in text → +0.3
        * Has coref chain ≥ 1  → +0.1
        * Non-zero-length span → +0.1
        """
        scored = []
        for ann in entities:
            score = 0.0

            if ann.get("cat") in self._VALID_CATS:
                score += 0.3
            if ann.get("prop") in self._VALID_PROPS:
                score += 0.2

            onset = ann.get("byte_onset", 0)
            offset = ann.get("byte_offset", 0)
            if offset > onset:
                score += 0.1
                # Check the text span exists in the document
                span = text.encode("utf-8")[onset:offset]
                if span:
                    score += 0.3

            if ann.get("coref_chain", -1) >= 1:
                score += 0.1

            new_ann = dict(ann)
            new_ann["confidence"] = round(min(score, 1.0), 4)
            scored.append(new_ann)
        return scored

    # ------------------------------------------------------------------ #
    # Summary & flagging                                                   #
    # ------------------------------------------------------------------ #

    def get_summary(self, annotations: List[dict]) -> Dict:
        """Return summary statistics for a list of (scored) annotations.

        Returns
        -------
        dict with keys: total, low_confidence_count, mean_confidence,
                        by_category
        """
        total = len(annotations)
        if total == 0:
            return {
                "total": 0,
                "low_confidence_count": 0,
                "mean_confidence": 0.0,
                "by_category": {},
            }

        confidences = [a.get("confidence", 1.0) for a in annotations]
        low_confidence = sum(1 for c in confidences if c < 0.7)
        mean_conf = sum(confidences) / total

        by_cat: Dict[str, int] = {}
        for ann in annotations:
            cat = ann.get("cat", "UNKNOWN")
            by_cat[cat] = by_cat.get(cat, 0) + 1

        return {
            "total": total,
            "low_confidence_count": low_confidence,
            "mean_confidence": round(mean_conf, 4),
            "by_category": by_cat,
        }

    def flag_for_review(
        self, annotations: List[dict], threshold: float = 0.7
    ) -> List[dict]:
        """Return annotations whose confidence is below *threshold*.

        If an annotation has no *confidence* field it is first scored with a
        simple heuristic (score_entities is not called here to avoid needing
        the source text, so missing-confidence annotations get 0.5).
        """
        flagged = []
        for ann in annotations:
            conf = ann.get("confidence", 0.5)
            if conf < threshold:
                flagged.append(ann)
        return flagged
