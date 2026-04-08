"""Tests for language configuration loading and validation."""

import pytest
from booknlp_forge.config.language_config import LanguageConfig


def test_load_english_config():
    config = LanguageConfig.from_language_code("en")
    assert config.language_code == "en"
    assert "he" in config.pronouns["masculine"]


def test_load_french_config():
    config = LanguageConfig.from_language_code("fr")
    assert config.language_code == "fr"
    assert "\u00ab" in str(config.quote_characters)


def test_load_all_builtin_configs():
    for lang in ["en", "fr", "de", "es", "it", "pt", "nl", "ru", "ja"]:
        config = LanguageConfig.from_language_code(lang)
        assert config.language_code == lang
        config.validate()


def test_save_and_load_config(tmp_path):
    config = LanguageConfig.from_language_code("en")
    path = str(tmp_path / "test.yaml")
    config.to_yaml(path)
    loaded = LanguageConfig.from_yaml(path)
    assert loaded.language_code == config.language_code


def test_validate_raises_on_missing_field():
    config = LanguageConfig.from_language_code("en")
    config.language_code = ""
    with pytest.raises(ValueError):
        config.validate()


def test_all_pronouns():
    config = LanguageConfig.from_language_code("en")
    all_p = config.all_pronouns()
    assert "he" in all_p
    assert "she" in all_p
    assert "they" in all_p


def test_unknown_language_raises():
    with pytest.raises(ValueError, match="No built-in config"):
        LanguageConfig.from_language_code("xx")
