"""Tests for inference utilities."""

import pytest
from booknlp_forge.utils.tokenization import Tokenizer
from booknlp_forge.utils.byte_offset_aligner import ByteOffsetAligner
from booknlp_forge.utils.format_converter import FormatConverter
from booknlp_forge.config.language_config import LanguageConfig


def test_byte_offset_aligner_ascii():
    aligner = ByteOffsetAligner("Hello World")
    assert aligner.char_to_byte(0) == 0
    assert aligner.char_to_byte(5) == 5
    assert aligner.char_to_byte(11) == 11


def test_byte_offset_unicode():
    text = "H\u00e9llo"
    aligner = ByteOffsetAligner(text)
    # 'é' is 2 bytes in UTF-8, so char offset 2 (after 'é') → byte offset 3
    assert aligner.char_to_byte(2) > 2


def test_byte_to_char_roundtrip():
    text = "Caf\u00e9 au lait"
    aligner = ByteOffsetAligner(text)
    for char_idx in range(len(text)):
        byte_off = aligner.char_to_byte(char_idx)
        char_back = aligner.byte_to_char(byte_off)
        assert char_back == char_idx


def test_byte_offset_japanese():
    text = "\u3053\u3093\u306b\u3061\u306f"  # "konnichiwa" in hiragana
    aligner = ByteOffsetAligner(text)
    # Each hiragana char is 3 bytes in UTF-8
    assert aligner.char_to_byte(1) == 3
    assert aligner.char_to_byte(2) == 6


def test_byte_offset_bounds():
    aligner = ByteOffsetAligner("abc")
    assert aligner.char_to_byte(0) == 0
    assert aligner.char_to_byte(100) == 3  # clamps to end
    assert aligner.byte_to_char(-5) == 0   # clamps to start


def test_format_converter_roundtrip(tmp_path):
    entities = [
        {"byte_onset": 0, "byte_offset": 5, "cat": "PER", "prop": "PROP", "coref_chain": 1}
    ]
    path = str(tmp_path / "test.entities")
    FormatConverter.entities_to_tsv(entities, path)
    loaded = FormatConverter.tsv_to_entities(path)
    assert len(loaded) == 1
    assert loaded[0]["cat"] == "PER"
    assert loaded[0]["coref_chain"] == 1


def test_format_converter_multiple_entities(tmp_path):
    entities = [
        {"byte_onset": 0, "byte_offset": 5, "cat": "PER", "prop": "PROP", "coref_chain": 1},
        {"byte_onset": 10, "byte_offset": 16, "cat": "LOC", "prop": "PROP", "coref_chain": -1},
        {"byte_onset": 20, "byte_offset": 25, "cat": "ORG", "prop": "NOM", "coref_chain": 2},
    ]
    path = str(tmp_path / "test.entities")
    FormatConverter.entities_to_tsv(entities, path)
    loaded = FormatConverter.tsv_to_entities(path)
    assert len(loaded) == 3
    assert loaded[1]["cat"] == "LOC"
    assert loaded[2]["coref_chain"] == 2


def test_format_converter_conll():
    entities = [
        {"byte_onset": 0, "byte_offset": 5, "cat": "PER", "prop": "PROP", "coref_chain": 1},
    ]
    tokens = [
        {"text": "Alice", "start": 0, "end": 5},
        {"text": "walked", "start": 6, "end": 12},
    ]
    conll = FormatConverter.entities_to_conll(entities, tokens)
    assert "B-PER" in conll
    assert "O" in conll


def test_character_summarizer():
    from booknlp_forge.inference.character_summarizer import CharacterSummarizer
    summarizer = CharacterSummarizer()
    entities = [
        {"byte_onset": 0, "byte_offset": 5, "cat": "PER", "prop": "PROP",
         "coref_chain": 1, "text": "Alice", "gender": "feminine"},
        {"byte_onset": 10, "byte_offset": 13, "cat": "PER", "prop": "PRON",
         "coref_chain": 1, "text": "she", "gender": "feminine"},
    ]
    quotes = [
        {"start": 20, "end": 30, "text": "Hello there", "speaker_entity_id": 1},
    ]
    tokens = [{"text": "Alice", "start": 0, "end": 5}]
    result = summarizer.summarize(entities, quotes, tokens)
    assert "characters" in result
    assert len(result["characters"]) == 1
    assert result["characters"][0]["gender"] == "feminine"
    assert result["characters"][0]["quote_count"] == 1


def test_html_renderer():
    from booknlp_forge.inference.html_renderer import HTMLRenderer
    renderer = HTMLRenderer()
    text = "Alice walked into the room."
    tokens = [{"text": "Alice", "start": 0, "end": 5}]
    entities = [
        {"byte_onset": 0, "byte_offset": 5, "cat": "PER", "prop": "PROP",
         "coref_chain": 1, "text": "Alice"}
    ]
    quotes = []
    book_data = {
        "characters": [{"id": 1, "names": ["Alice"], "gender": "feminine",
                        "mention_count": 2, "quote_count": 0, "quotes": []}],
        "quotes": [],
        "stats": {"token_count": 6, "entity_count": 1, "character_count": 1, "quote_count": 0},
    }
    html = renderer.render(text, tokens, entities, quotes, book_data)
    assert "<!DOCTYPE html>" in html
    assert "Alice" in html
    assert "AED6F1" in html  # PER colour
