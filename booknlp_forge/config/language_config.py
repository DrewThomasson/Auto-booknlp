"""Language configuration management for BookNLP Forge."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any

import yaml


LANGUAGES_DIR = Path(__file__).parent / "languages"


@dataclass
class LanguageConfig:
    """Configuration for a specific language, loaded from a YAML file."""

    language_code: str
    language_name: str
    huggingface_model: str
    spacy_model: str
    pronouns: Dict[str, List[str]]
    honorifics: Dict[str, str]
    narrator_pronouns: List[str]
    quote_characters: Dict[str, List[str]]
    gender_name_priors_file: Optional[str] = None

    # ------------------------------------------------------------------ #
    # Construction helpers                                                 #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_yaml(cls, path: str) -> "LanguageConfig":
        """Load a LanguageConfig from a YAML file at *path*."""
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls._from_dict(data)

    @classmethod
    def from_language_code(cls, lang_code: str) -> "LanguageConfig":
        """Load a built-in language config by ISO 639-1 code (e.g. 'en', 'fr')."""
        yaml_path = LANGUAGES_DIR / f"{lang_code}.yaml"
        if not yaml_path.exists():
            available = [p.stem for p in LANGUAGES_DIR.glob("*.yaml")]
            raise ValueError(
                f"No built-in config for language '{lang_code}'. "
                f"Available: {available}"
            )
        return cls.from_yaml(str(yaml_path))

    @classmethod
    def _from_dict(cls, data: dict) -> "LanguageConfig":
        return cls(
            language_code=data["language_code"],
            language_name=data["language_name"],
            huggingface_model=data["huggingface_model"],
            spacy_model=data["spacy_model"],
            pronouns=data.get("pronouns", {}),
            honorifics=data.get("honorifics", {}),
            narrator_pronouns=data.get("narrator_pronouns", []),
            quote_characters=data.get("quote_characters", {}),
            gender_name_priors_file=data.get("gender_name_priors_file"),
        )

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        return {
            "language_code": self.language_code,
            "language_name": self.language_name,
            "huggingface_model": self.huggingface_model,
            "spacy_model": self.spacy_model,
            "pronouns": self.pronouns,
            "honorifics": self.honorifics,
            "narrator_pronouns": self.narrator_pronouns,
            "quote_characters": self.quote_characters,
            "gender_name_priors_file": self.gender_name_priors_file,
        }

    def to_yaml(self, path: str) -> None:
        """Serialise the config to a YAML file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.dump(self.to_dict(), fh, allow_unicode=True, sort_keys=False)

    # ------------------------------------------------------------------ #
    # Validation                                                           #
    # ------------------------------------------------------------------ #

    def validate(self) -> None:
        """Raise ValueError if required fields are missing or malformed."""
        required_str = ["language_code", "language_name", "huggingface_model", "spacy_model"]
        for attr in required_str:
            val = getattr(self, attr, None)
            if not val:
                raise ValueError(f"LanguageConfig.{attr} must not be empty")

        if not isinstance(self.pronouns, dict):
            raise ValueError("pronouns must be a dict with keys masculine/feminine/neutral")

        if not isinstance(self.quote_characters, dict):
            raise ValueError("quote_characters must be a dict")

    # ------------------------------------------------------------------ #
    # Convenience                                                          #
    # ------------------------------------------------------------------ #

    def all_pronouns(self) -> List[str]:
        """Return all pronouns across genders as a flat list."""
        result: List[str] = []
        for group in self.pronouns.values():
            result.extend(group)
        return result

    def __repr__(self) -> str:
        return f"LanguageConfig(language_code={self.language_code!r}, model={self.huggingface_model!r})"
