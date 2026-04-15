"""BERT-based speaker attribution model and trainer."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

try:
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, AutoModel
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from booknlp_forge.config.language_config import LanguageConfig


# Special tokens injected into BERT input
SPECIAL_TOKENS = ["[QUOTE]", "[ALTQUOTE]", "[PAR]", "[CAP]"]


class BERTSpeakerID(nn.Module if _TORCH_AVAILABLE else object):
    """BERT-based speaker attribution model.

    Architecture
    ------------
    * Shared BERT encoder
    * Attention pooling over quote tokens and candidate entity tokens
    * Bilinear scorer → softmax over candidates
    """

    def __init__(self, bert_model_name: str, num_labels: int = 2) -> None:
        if not _TORCH_AVAILABLE:
            raise ImportError("torch and transformers are required.")
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_model_name)
        hidden = self.bert.config.hidden_size
        self.num_labels = num_labels

        # Attention pooling weights for quote and entity spans
        self.quote_attn = nn.Linear(hidden, 1)
        self.entity_attn = nn.Linear(hidden, 1)

        # Bilinear scorer
        self.bilinear = nn.Bilinear(hidden, hidden, 1)
        self.dropout = nn.Dropout(0.1)

    def forward(
        self,
        input_ids,
        attention_mask,
        entity_positions: List[List[int]],
        quote_positions: List[int],
    ):
        """Forward pass.

        Parameters
        ----------
        input_ids, attention_mask:
            Standard BERT inputs (batch_size × seq_len).
        entity_positions:
            List of token index ranges [start, end] for each candidate entity.
        quote_positions:
            List of token indices belonging to the quote span.

        Returns
        -------
        Tensor of shape (batch_size, num_candidates) with un-normalised scores.
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # (B, T, H)
        hidden = self.dropout(hidden)

        # Pool quote representation
        quote_vecs = hidden[:, quote_positions, :]  # (B, Q, H)
        quote_weights = torch.softmax(self.quote_attn(quote_vecs), dim=1)  # (B, Q, 1)
        quote_rep = (quote_weights * quote_vecs).sum(dim=1)  # (B, H)

        scores = []
        for start, end in entity_positions:
            ent_vecs = hidden[:, start:end, :]  # (B, E, H)
            ent_weights = torch.softmax(self.entity_attn(ent_vecs), dim=1)
            ent_rep = (ent_weights * ent_vecs).sum(dim=1)  # (B, H)
            score = self.bilinear(quote_rep, ent_rep)  # (B, 1)
            scores.append(score)

        if not scores:
            return torch.zeros(hidden.shape[0], 0)
        return torch.cat(scores, dim=1)  # (B, num_candidates)


class SpeakerAttributionTrainer:
    """Manages training and inference for the BERTSpeakerID model."""

    def __init__(
        self,
        model_name: str,
        language_config: LanguageConfig,
        output_dir: str,
    ) -> None:
        if not _TORCH_AVAILABLE:
            raise ImportError("torch and transformers are required.")
        self.model_name = model_name
        self.config = language_config
        self.output_dir = output_dir
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
        self.model: Optional[BERTSpeakerID] = None

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #

    def train(
        self,
        training_data: List[dict],
        dev_data: Optional[List[dict]] = None,
        epochs: int = 3,
        batch_size: int = 16,
        lr: float = 2e-5,
    ) -> str:
        """Train the model on *training_data*.

        Parameters
        ----------
        training_data:
            List of dicts with keys: quote_text, context, candidates, label_idx
        dev_data:
            Optional validation data.
        epochs, batch_size, lr:
            Standard training hyper-parameters.

        Returns
        -------
        str
            Path to the saved model directory.
        """
        from torch.optim import AdamW
        from torch.utils.data import DataLoader, TensorDataset

        self.model = BERTSpeakerID(self.model_name)
        self.model.resize_token_embeddings(len(self.tokenizer))

        optimizer = AdamW(self.model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for sample in training_data:
                encoded = self._encode_sample(sample)
                if encoded is None:
                    continue
                input_ids, attention_mask, entity_positions, quote_positions, label = encoded
                optimizer.zero_grad()
                scores = self.model(
                    input_ids.unsqueeze(0),
                    attention_mask.unsqueeze(0),
                    entity_positions,
                    quote_positions,
                )
                loss = loss_fn(scores, torch.tensor([label]))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        os.makedirs(self.output_dir, exist_ok=True)
        self.model.bert.save_pretrained(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "config": {"model_name": self.model_name},
            },
            os.path.join(self.output_dir, "speaker_id.pt"),
        )
        return self.output_dir

    # ------------------------------------------------------------------ #
    # Inference                                                            #
    # ------------------------------------------------------------------ #

    def predict(self, quote: dict, entities: List[dict], context: str) -> dict:
        """Predict the speaker of *quote* from the given *entities*.

        Returns
        -------
        dict
            The entity dict of the predicted speaker (or a fallback dict).
        """
        if self.model is None:
            return {"coref_chain": -1, "text": "UNKNOWN"}

        self.model.eval()
        per_entities = [e for e in entities if e.get("cat") == "PER"]
        if not per_entities:
            return {"coref_chain": -1, "text": "UNKNOWN"}

        sample = {
            "quote_text": quote.get("text", ""),
            "context": context,
            "candidates": [e.get("text", "") for e in per_entities],
            "label_idx": 0,  # dummy
        }
        encoded = self._encode_sample(sample)
        if encoded is None:
            return per_entities[0]

        input_ids, attention_mask, entity_positions, quote_positions, _ = encoded
        with torch.no_grad():
            scores = self.model(
                input_ids.unsqueeze(0),
                attention_mask.unsqueeze(0),
                entity_positions,
                quote_positions,
            )
        best_idx = scores.argmax(dim=1).item()
        return per_entities[best_idx] if best_idx < len(per_entities) else per_entities[0]

    # ------------------------------------------------------------------ #
    # Encoding helper                                                      #
    # ------------------------------------------------------------------ #

    def _encode_sample(self, sample: dict):
        """Tokenise a training sample.

        Returns (input_ids, attention_mask, entity_positions, quote_positions, label)
        or None if encoding fails.
        """
        try:
            quote_text = f"[QUOTE] {sample['quote_text']} [ALTQUOTE]"
            context = sample.get("context", "")
            candidates_str = " [CAP] ".join(sample.get("candidates", []))
            full_text = f"{context} {quote_text} [PAR] {candidates_str}"

            enc = self.tokenizer(
                full_text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding="max_length",
            )
            input_ids = enc["input_ids"].squeeze(0)
            attention_mask = enc["attention_mask"].squeeze(0)

            tokens = self.tokenizer.convert_ids_to_tokens(input_ids.tolist())
            # Identify quote token positions
            try:
                q_start = tokens.index("[QUOTE]") + 1
                q_end = tokens.index("[ALTQUOTE]")
                quote_positions = list(range(q_start, q_end))
            except ValueError:
                quote_positions = [0]

            # Find entity positions using [CAP] boundaries
            entity_positions = []
            cap_indices = [i for i, t in enumerate(tokens) if t == "[CAP]"]
            par_idx = next((i for i, t in enumerate(tokens) if t == "[PAR]"), -1)
            if par_idx >= 0:
                starts = [par_idx + 1] + [c + 1 for c in cap_indices]
                ends = cap_indices + [len(tokens)]
                for s, e in zip(starts, ends):
                    entity_positions.append([s, min(e, s + 10)])

            if not entity_positions:
                entity_positions = [[0, 1]]

            label = sample.get("label_idx", 0)
            return input_ids, attention_mask, entity_positions, quote_positions, label
        except Exception:
            return None
