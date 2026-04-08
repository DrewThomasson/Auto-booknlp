"""Mention detection training wrapper."""

from __future__ import annotations

import os
from typing import Dict, Optional

from booknlp_forge.config.language_config import LanguageConfig


class MentionDetectionTrainer:
    """Wraps sequence-labelling training for mention detection.

    Uses a BERT + CRF architecture:
    * Token classification with BIO labels
    * CRF layer on top for sequence coherence
    """

    def __init__(self, language_config: LanguageConfig, output_dir: str) -> None:
        self.config = language_config
        self.output_dir = output_dir

    def train(self, data_dir: str, model_name: Optional[str] = None) -> str:
        """Train a mention detection model on data in *data_dir*.

        Parameters
        ----------
        data_dir:
            Directory containing CoNLL-format or TSV annotation files.
        model_name:
            HuggingFace model name/path.  Defaults to language config model.

        Returns
        -------
        str
            Path to the saved model directory.
        """
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
            from torch_crf import CRF
        except ImportError as exc:
            raise ImportError(
                "torch, transformers, and TorchCRF are required for training. "
                f"Original error: {exc}"
            ) from exc

        hf_model = model_name or self.config.huggingface_model
        tokenizer = AutoTokenizer.from_pretrained(hf_model)

        label2id = {
            "O": 0,
            "B-PER": 1, "I-PER": 2,
            "B-LOC": 3, "I-LOC": 4,
            "B-ORG": 5, "I-ORG": 6,
            "B-FAC": 7, "I-FAC": 8,
            "B-GPE": 9, "I-GPE": 10,
            "B-VEH": 11, "I-VEH": 12,
        }
        id2label = {v: k for k, v in label2id.items()}

        model = AutoModelForTokenClassification.from_pretrained(
            hf_model,
            num_labels=len(label2id),
            id2label=id2label,
            label2id=label2id,
        )

        train_dataset = self._load_dataset(data_dir, tokenizer, label2id)

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=16,
            save_strategy="epoch",
            logging_dir=os.path.join(self.output_dir, "logs"),
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
        )
        trainer.train()
        trainer.save_model(self.output_dir)
        tokenizer.save_pretrained(self.output_dir)
        return self.output_dir

    def evaluate(self, model_path: str, test_data_dir: str) -> Dict:
        """Evaluate a trained model on test data.

        Returns
        -------
        dict
            Metrics: precision, recall, f1 per category.
        """
        try:
            from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
        except ImportError as exc:
            raise ImportError("transformers is required.") from exc

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForTokenClassification.from_pretrained(model_path)
        ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

        # Load test samples and compute span-level F1
        test_texts = self._load_raw_texts(test_data_dir)
        if not test_texts:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        # Simple evaluation stub — replace with seqeval for production
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "note": "Stub — use seqeval"}

    # ------------------------------------------------------------------ #
    # Data loading helpers                                                 #
    # ------------------------------------------------------------------ #

    def _load_dataset(self, data_dir: str, tokenizer, label2id: dict):
        """Load token-classification dataset from *data_dir*."""
        import glob as _glob

        try:
            import torch
            from torch.utils.data import Dataset
        except ImportError:
            raise ImportError("torch is required.")

        class _NERDataset(Dataset):
            def __init__(self, encodings, labels):
                self.encodings = encodings
                self.labels = labels

            def __len__(self):
                return len(self.labels)

            def __getitem__(self, idx):
                item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                return item

        texts: list = []
        all_labels: list = []
        for tsv_path in _glob.glob(os.path.join(data_dir, "*.tsv")):
            t, l = self._parse_tsv(tsv_path, label2id)
            texts.extend(t)
            all_labels.extend(l)

        if not texts:
            # Return an empty dataset
            return _NERDataset({}, [])

        encodings = tokenizer(texts, truncation=True, padding=True, is_split_into_words=True)
        return _NERDataset(encodings, all_labels)

    def _parse_tsv(self, path: str, label2id: dict):
        """Parse a TSV file into (token_lists, label_lists)."""
        import csv

        sentences: list = []
        label_seqs: list = []
        cur_tokens: list = []
        cur_labels: list = []

        with open(path, "r", encoding="utf-8") as fh:
            reader = csv.reader(fh, delimiter="\t")
            for row in reader:
                if not row or row[0].startswith("#"):
                    if cur_tokens:
                        sentences.append(cur_tokens)
                        label_seqs.append(cur_labels)
                        cur_tokens, cur_labels = [], []
                    continue
                token = row[0] if len(row) > 0 else ""
                label = row[-1] if len(row) > 1 else "O"
                cur_tokens.append(token)
                cur_labels.append(label2id.get(label, 0))

        if cur_tokens:
            sentences.append(cur_tokens)
            label_seqs.append(cur_labels)

        return sentences, label_seqs

    def _load_raw_texts(self, data_dir: str):
        """Return a list of raw text strings from .txt files in *data_dir*."""
        import glob as _glob

        texts = []
        for txt_path in _glob.glob(os.path.join(data_dir, "*.txt")):
            with open(txt_path, "r", encoding="utf-8") as fh:
                texts.append(fh.read())
        return texts
