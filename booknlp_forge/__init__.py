"""Top-level package for BookNLP Forge."""

from booknlp_forge.inference.pipeline import BookNLPForgePipeline
from booknlp_forge.config.language_config import LanguageConfig

__version__ = "0.1.0"


def process(
    input_file: str,
    language: str,
    models_dir: str = None,
    output_dir: str = None,
) -> dict:
    """One-line API to process a text file through the full BookNLP Forge pipeline.

    Parameters
    ----------
    input_file:
        Path to the input .txt file.
    language:
        ISO 639-1 language code (e.g. 'en', 'fr', 'de').
    models_dir:
        Optional path to directory containing trained model components.
    output_dir:
        Optional output directory.  Defaults to ``./output``.

    Returns
    -------
    dict
        Mapping of output type → file path (tokens, entities, quotes, book, book_html).
    """
    import os

    out_dir = output_dir or os.path.join(os.getcwd(), "output")
    pipeline = BookNLPForgePipeline(language=language, models_dir=models_dir)
    return pipeline.process(input_file, out_dir)


__all__ = ["BookNLPForgePipeline", "LanguageConfig", "process", "__version__"]
