"""Generates Markdown model cards for trained BookNLP Forge models."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Dict

from booknlp_forge.config.language_config import LanguageConfig


class ModelCardGenerator:
    """Generates a HuggingFace-style model card in Markdown format."""

    def generate(
        self,
        model_type: str,
        language_config: LanguageConfig,
        metrics: Dict,
        model_path: str,
    ) -> str:
        """Render a model card.

        Parameters
        ----------
        model_type:
            One of: entities, coref, quotes, speaker, gender.
        language_config:
            Language configuration.
        metrics:
            Evaluation metrics dict (precision, recall, f1, …).
        model_path:
            Path to the saved model (used for display).

        Returns
        -------
        str
            Markdown model card content.
        """
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        lang = language_config.language_name
        code = language_config.language_code
        hf_model = language_config.huggingface_model

        metrics_table = self._metrics_table(metrics)

        card = f"""---
language: {code}
tags:
  - booknlp-forge
  - {model_type}
  - literary-nlp
  - {code}
license: mit
---

# BookNLP Forge — {model_type.title()} Model ({lang})

**Model type:** {model_type}  
**Language:** {lang} (`{code}`)  
**Base model:** [{hf_model}](https://huggingface.co/{hf_model})  
**Created:** {now}  
**Model path:** `{model_path}`

## Description

This model was trained using **BookNLP Forge**, a multilingual literary NLP toolkit.
It performs `{model_type}` on {lang} literary texts.

## Evaluation Metrics

{metrics_table}

## Usage

```python
from booknlp_forge import BookNLPForgePipeline

pipeline = BookNLPForgePipeline(language="{code}", models_dir="{model_path}")
results = pipeline.process("path/to/book.txt", output_dir="output/")
```

## Training Details

- **Framework:** PyTorch + HuggingFace Transformers
- **Base encoder:** {hf_model}
- **Tool:** BookNLP Forge v0.1.0

## Citation

If you use this model, please cite:

```bibtex
@software{{booknlp_forge,
  title = {{BookNLP Forge: A Multilingual Literary NLP Toolkit}},
  year = {datetime.now(timezone.utc).year},
  url = {{https://github.com/your-org/booknlp-forge}},
}}
```
"""
        return card

    def save(self, content: str, output_path: str) -> None:
        """Write *content* to *output_path*."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(content)

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _metrics_table(metrics: Dict) -> str:
        if not metrics:
            return "_No evaluation metrics provided._"
        rows = ["| Metric | Value |", "|--------|-------|"]
        for k, v in metrics.items():
            if isinstance(v, float):
                rows.append(f"| {k} | {v:.4f} |")
            else:
                rows.append(f"| {k} | {v} |")
        return "\n".join(rows)
