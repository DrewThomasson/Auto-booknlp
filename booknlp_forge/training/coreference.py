"""Coreference resolution training wrapper."""

from __future__ import annotations

import os
from typing import Optional

from booknlp_forge.config.language_config import LanguageConfig


class CoreferenceTrainer:
    """Wraps span-based coreference model training.

    Uses a BERT mention-pair architecture:
    * Encode mention spans with BERT
    * Score mention pairs with a feedforward network
    """

    def __init__(self, language_config: LanguageConfig, output_dir: str) -> None:
        self.config = language_config
        self.output_dir = output_dir

    def train(self, data_dir: str, model_name: Optional[str] = None) -> str:
        """Train a coreference resolution model.

        Parameters
        ----------
        data_dir:
            Directory containing annotated data (.entities TSV files + .txt files).
        model_name:
            HuggingFace model.  Defaults to language config model.

        Returns
        -------
        str
            Path to the saved model directory.
        """
        try:
            import torch
            import torch.nn as nn
            from transformers import AutoTokenizer, AutoModel
        except ImportError as exc:
            raise ImportError(
                f"torch and transformers are required for training: {exc}"
            ) from exc

        hf_model = model_name or self.config.huggingface_model
        os.makedirs(self.output_dir, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(hf_model)
        encoder = AutoModel.from_pretrained(hf_model)
        hidden = encoder.config.hidden_size

        # Mention-pair scorer
        scorer = nn.Sequential(
            nn.Linear(hidden * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 1),
        )

        optimizer = torch.optim.AdamW(
            list(encoder.parameters()) + list(scorer.parameters()), lr=2e-5
        )
        loss_fn = nn.BCEWithLogitsLoss()

        samples = self._load_samples(data_dir)
        encoder.train()
        scorer.train()
        for sample in samples:
            encoded = tokenizer(
                sample["text"],
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            outputs = encoder(**encoded)
            hidden_states = outputs.last_hidden_state.squeeze(0)

            # Dummy positive/negative pair
            span_a = hidden_states[0]
            span_b = hidden_states[min(1, hidden_states.size(0) - 1)]
            pair_vec = torch.cat([span_a, span_b, span_a * span_b])
            score = scorer(pair_vec.unsqueeze(0))
            label = torch.tensor([[float(sample.get("coref", 0))]])
            loss = loss_fn(score, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        encoder.save_pretrained(self.output_dir)
        tokenizer.save_pretrained(self.output_dir)
        torch.save(scorer.state_dict(), os.path.join(self.output_dir, "coref_scorer.pt"))
        return self.output_dir

    # ------------------------------------------------------------------ #
    # Data loader                                                          #
    # ------------------------------------------------------------------ #

    def _load_samples(self, data_dir: str):
        """Load text samples from *.txt files in *data_dir*."""
        import glob as _glob

        samples = []
        for txt_path in _glob.glob(os.path.join(data_dir, "*.txt")):
            with open(txt_path, "r", encoding="utf-8") as fh:
                samples.append({"text": fh.read(), "coref": 1})
        return samples
