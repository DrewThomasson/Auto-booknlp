# BookNLP Forge 📚

**A multilingual BookNLP training & inference toolkit.**

BookNLP Forge lets you annotate literary texts, train custom BookNLP-style models for any language, and run end-to-end inference—all from a single toolkit.

---

## Features

| Feature | Description |
|---|---|
| 🌍 **Multilingual** | Built-in configs for EN, FR, DE, ES, IT, PT, NL, RU, JA |
| 🤖 **LLM-powered annotation** | Generate training data via any LLM (OpenAI, Anthropic, Ollama, …) |
| 🏷️ **Annotation GUI** | Gradio-based GUI for entity, coreference, and quote annotation |
| 🔧 **Model training** | Train mention detection, coreference, speaker attribution & gender inference |
| 🚀 **Inference pipeline** | Full BookNLP-style pipeline: tokens → entities → coref → quotes → HTML |
| 📊 **Quality estimation** | Heuristic confidence scores to flag low-quality annotations |

---

## Installation

```bash
pip install booknlp-forge
# or from source:
git clone https://github.com/your-org/booknlp-forge
cd booknlp-forge
pip install -e ".[dev]"
```

---

## Quick Start

### One-line API

```python
import booknlp_forge

results = booknlp_forge.process("my_novel.txt", language="en")
# → tokens, entities, quotes, book JSON, book.html
```

### CLI

```bash
# Show language config
booknlp-forge init-language --lang en

# Generate training data with an LLM
booknlp-forge generate-data --input-dir ./texts --language fr --llm-provider openai --model gpt-4o

# Validate annotations
booknlp-forge validate --data-dir ./texts/annotations

# Train models
booknlp-forge train --data-dir ./data --language en --output-dir ./models

# Process a book
booknlp-forge process --input book.txt --language en --models-dir ./models --output-dir ./output

# Launch annotation GUI
booknlp-forge gui --port 7860
```

---

## Supported Languages

| Code | Language | HuggingFace Model |
|---|---|---|
| `en` | English | `bert-base-cased` |
| `fr` | French | `camembert-base` |
| `de` | German | `deepset/gbert-base` |
| `es` | Spanish | `dccuchile/bert-base-spanish-wwm-cased` |
| `it` | Italian | `dbmdz/bert-base-italian-cased` |
| `pt` | Portuguese | `neuralmind/bert-base-portuguese-cased` |
| `nl` | Dutch | `GroNLP/bert-base-dutch-cased` |
| `ru` | Russian | `DeepPavlov/rubert-base-cased` |
| `ja` | Japanese | `cl-tohoku/bert-base-japanese-whole-word-masking` |

---

## Project Structure

```
booknlp_forge/
├── config/          # Language configs (YAML)
├── data_generation/ # LLM-based annotation generation
├── annotation_gui/  # Gradio annotation interface
├── training/        # Model training (NER, coref, speaker, gender)
├── inference/       # Full inference pipeline
└── utils/           # Tokenization, format conversion, byte offsets
```

---

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

---

## License

MIT
