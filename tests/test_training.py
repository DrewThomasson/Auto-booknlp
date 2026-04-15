"""Tests for training components."""

import pytest
from booknlp_forge.training.quote_detection import QuoteDetector
from booknlp_forge.config.language_config import LanguageConfig


def test_english_quote_detection():
    config = LanguageConfig.from_language_code("en")
    detector = QuoteDetector(config)
    text = 'She said "Hello World" and left.'
    quotes = detector.detect_quotes(text)
    assert len(quotes) == 1
    assert quotes[0]["text"] == "Hello World"


def test_english_curly_quote_detection():
    config = LanguageConfig.from_language_code("en")
    detector = QuoteDetector(config)
    text = "She said \u201cHello World\u201d and left."
    quotes = detector.detect_quotes(text)
    assert len(quotes) == 1
    assert quotes[0]["text"] == "Hello World"


def test_french_guillemet_detection():
    config = LanguageConfig.from_language_code("fr")
    detector = QuoteDetector(config)
    text = "Il a dit \u00ab Bonjour le monde \u00bb et est parti."
    quotes = detector.detect_quotes(text)
    assert len(quotes) == 1
    assert "Bonjour" in quotes[0]["text"]


def test_japanese_kagi_kakko_detection():
    config = LanguageConfig.from_language_code("ja")
    detector = QuoteDetector(config)
    text = "\u5f7c\u5973\u306f\u300c\u3053\u3093\u306b\u3061\u306f\u300d\u3068\u8a00\u3063\u305f\u3002"
    quotes = detector.detect_quotes(text)
    assert len(quotes) == 1
    assert quotes[0]["style"] == "kagikakko"


def test_empty_text():
    config = LanguageConfig.from_language_code("en")
    detector = QuoteDetector(config)
    assert detector.detect_quotes("") == []


def test_no_quotes():
    config = LanguageConfig.from_language_code("en")
    detector = QuoteDetector(config)
    text = "The man walked down the street."
    assert detector.detect_quotes(text) == []


def test_multiple_quotes():
    config = LanguageConfig.from_language_code("en")
    detector = QuoteDetector(config)
    text = '"Hello," she said. "How are you?" he replied.'
    quotes = detector.detect_quotes(text)
    assert len(quotes) == 2


def test_dominant_style_detection():
    config = LanguageConfig.from_language_code("fr")
    detector = QuoteDetector(config)
    text = "\u00ab Bonjour \u00bb dit-il. \u00ab Au revoir \u00bb dit-elle."
    dominant = detector._detect_dominant_style(text)
    assert dominant == "guillemets"


def test_gender_inference():
    from booknlp_forge.training.gender_inference import GenderInferenceModel
    config = LanguageConfig.from_language_code("en")
    model = GenderInferenceModel(config)
    assert model is not None


def test_gender_inference_predict_from_tokens():
    from booknlp_forge.training.gender_inference import GenderInferenceModel
    config = LanguageConfig.from_language_code("en")
    model = GenderInferenceModel(config)

    token_data = [
        {"token_id": 0, "text": "He", "pos": "PRON"},
        {"token_id": 1, "text": "walked", "pos": "VERB"},
        {"token_id": 2, "text": "his", "pos": "PRON"},
        {"token_id": 3, "text": "dog", "pos": "NOUN"},
    ]
    # Entity not in model, so it uses pronoun counting
    gender = model.predict(999, [0, 2], token_data)
    assert gender == "masculine"


def test_model_card_generator():
    from booknlp_forge.training.model_card_generator import ModelCardGenerator
    config = LanguageConfig.from_language_code("en")
    gen = ModelCardGenerator()
    card = gen.generate(
        model_type="entities",
        language_config=config,
        metrics={"f1": 0.85, "precision": 0.87, "recall": 0.83},
        model_path="/tmp/test_model",
    )
    assert "BookNLP Forge" in card
    assert "English" in card
    assert "0.8500" in card
