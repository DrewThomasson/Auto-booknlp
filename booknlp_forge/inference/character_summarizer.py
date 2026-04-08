"""Character summarizer — generates the .book JSON summary."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


class CharacterSummarizer:
    """Aggregates entity, quote and token data into a character-centric summary."""

    def summarize(
        self,
        entities: List[dict],
        quotes: List[dict],
        tokens: List[dict],
    ) -> dict:
        """Generate the .book JSON character summary.

        Parameters
        ----------
        entities:
            Entity annotation dicts (with coref_chain and gender).
        quotes:
            Quote annotation dicts (with speaker_entity_id).
        tokens:
            Token dicts (with text, pos, dep).

        Returns
        -------
        dict
            BookNLP-style summary with keys: characters, quotes, stats.
        """
        # Group entities by coref chain
        chains: Dict[int, List[dict]] = defaultdict(list)
        for ent in entities:
            chain = ent.get("coref_chain", -1)
            if chain >= 1:
                chains[chain].append(ent)

        characters = []
        for chain_id, chain_entities in chains.items():
            # Collect all surface forms
            names = list({e.get("text", "") for e in chain_entities if e.get("text")})
            gender = next(
                (e.get("gender", "unknown") for e in chain_entities if "gender" in e),
                "unknown",
            )
            prop_count = sum(1 for e in chain_entities if e.get("prop") == "PROP")
            nom_count = sum(1 for e in chain_entities if e.get("prop") == "NOM")
            pron_count = sum(1 for e in chain_entities if e.get("prop") == "PRON")

            # Count quotes attributed to this chain
            chain_quotes = [q for q in quotes if q.get("speaker_entity_id") == chain_id]

            characters.append(
                {
                    "id": chain_id,
                    "names": names,
                    "gender": gender,
                    "mention_count": len(chain_entities),
                    "prop_count": prop_count,
                    "nom_count": nom_count,
                    "pron_count": pron_count,
                    "quote_count": len(chain_quotes),
                    "quotes": [q.get("text", "")[:200] for q in chain_quotes[:5]],
                }
            )

        # Sort by mention frequency
        characters.sort(key=lambda c: c["mention_count"], reverse=True)

        # Build summary stats
        stats = {
            "token_count": len(tokens),
            "entity_count": len(entities),
            "character_count": len(characters),
            "quote_count": len(quotes),
        }

        return {
            "characters": characters,
            "quotes": [
                {
                    "start": q.get("start"),
                    "end": q.get("end"),
                    "text": q.get("text", ""),
                    "speaker_id": q.get("speaker_entity_id", -1),
                }
                for q in quotes
            ],
            "stats": stats,
        }
