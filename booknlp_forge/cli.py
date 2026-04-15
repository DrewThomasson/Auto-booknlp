"""Typer CLI for BookNLP Forge."""

from __future__ import annotations

import sys
from typing import List, Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

app = typer.Typer(
    name="booknlp-forge",
    help="BookNLP Forge — Multilingual BookNLP Training & Inference Toolkit",
    add_completion=False,
)
console = Console()


@app.command("init-language")
def init_language(
    lang: str = typer.Option(..., "--lang", help="Language name or ISO 639-1 code"),
    llm_provider: str = typer.Option("openai", "--llm-provider", help="LLM provider"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output YAML path"),
) -> None:
    """Initialise or display a language configuration."""
    from booknlp_forge.config.language_config import LanguageConfig

    try:
        config = LanguageConfig.from_language_code(lang)
        console.print(f"[bold green]Loaded built-in config for '{lang}'[/bold green]")
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    if output:
        config.to_yaml(output)
        console.print(f"[green]Config written to {output}[/green]")
    else:
        import yaml
        console.print(yaml.dump(config.to_dict(), allow_unicode=True))


@app.command("generate-data")
def generate_data(
    input_dir: str = typer.Option(..., "--input-dir", help="Input directory with .txt files"),
    language: str = typer.Option(..., "--language", help="Language code (e.g. en, fr)"),
    llm_provider: str = typer.Option("openai", "--llm-provider", help="LLM provider"),
    model: str = typer.Option("gpt-4o", "--model", help="LLM model name"),
    gguf_path: Optional[str] = typer.Option(
        None,
        "--gguf-path",
        help="Path to a local .gguf model file for offline llama.cpp inference. "
             "When set, --llm-provider and --model are ignored.",
    ),
    n_gpu_layers: int = typer.Option(
        0,
        "--n-gpu-layers",
        help="Number of model layers to offload to GPU (llama.cpp only; 0 = CPU-only).",
    ),
    output_dir: Optional[str] = typer.Option(None, "--output-dir", "-o", help="Output directory"),
) -> None:
    """Generate annotated training data from .txt files using an LLM.

    Supports any API-based provider (OpenAI, Anthropic, Ollama, …) as well as
    fully offline inference from a local GGUF file via llama.cpp
    (``--gguf-path /path/to/model.gguf``).
    """
    import os
    import glob as _glob

    from booknlp_forge.config.language_config import LanguageConfig
    from booknlp_forge.data_generation.llm_client import LLMClient, LLMConfig
    from booknlp_forge.data_generation.entity_generator import EntityGenerator
    from booknlp_forge.data_generation.coref_generator import CorefGenerator

    out_dir = output_dir or os.path.join(input_dir, "annotations")
    os.makedirs(out_dir, exist_ok=True)

    try:
        lang_config = LanguageConfig.from_language_code(language)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    if gguf_path:
        console.print(f"[cyan]Using local llama.cpp model: {gguf_path}[/cyan]")
        llm_config = LLMConfig(gguf_path=gguf_path, n_gpu_layers=n_gpu_layers)
    else:
        llm_config = LLMConfig(provider=llm_provider, model=model)

    try:
        llm = LLMClient(llm_config)
    except Exception as exc:
        console.print(f"[red]Failed to initialise LLM client: {exc}[/red]")
        raise typer.Exit(1) from exc

    entity_gen = EntityGenerator(llm, lang_config)
    coref_gen = CorefGenerator(llm, lang_config)

    txt_files = sorted(_glob.glob(os.path.join(input_dir, "*.txt")))
    if not txt_files:
        console.print(f"[yellow]No .txt files found in {input_dir}[/yellow]")
        raise typer.Exit(0)

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as progress:
        task = progress.add_task("Generating annotations...", total=len(txt_files))
        for txt_path in txt_files:
            base = os.path.splitext(os.path.basename(txt_path))[0]
            out_path = os.path.join(out_dir, f"{base}.entities")
            progress.update(task, description=f"Processing {base}...")
            try:
                entity_gen.generate_for_file(txt_path, out_path)
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]Error processing {txt_path}: {exc}[/red]")
            progress.advance(task)

    console.print(f"[bold green]Done! Annotations written to {out_dir}[/bold green]")


@app.command("validate")
def validate(
    data_dir: str = typer.Option(..., "--data-dir", help="Directory containing annotation files"),
) -> None:
    """Validate annotation files in a data directory."""
    import os
    import glob as _glob

    from booknlp_forge.utils.format_converter import FormatConverter
    from booknlp_forge.data_generation.quality_estimator import QualityEstimator

    estimator = QualityEstimator()
    tsv_files = sorted(
        _glob.glob(os.path.join(data_dir, "*.entities"))
        + _glob.glob(os.path.join(data_dir, "*.tsv"))
    )

    if not tsv_files:
        console.print(f"[yellow]No .entities files found in {data_dir}[/yellow]")
        raise typer.Exit(0)

    total_entities = 0
    total_low_conf = 0

    for tsv_path in tsv_files:
        entities = FormatConverter.tsv_to_entities(tsv_path)
        scored = estimator.score_entities("", entities)
        summary = estimator.get_summary(scored)
        total_entities += summary["total"]
        total_low_conf += summary["low_confidence_count"]
        console.print(
            f"[cyan]{os.path.basename(tsv_path)}[/cyan]: "
            f"{summary['total']} entities, "
            f"{summary['low_confidence_count']} low-confidence"
        )

    console.print(
        f"\n[bold]Total:[/bold] {total_entities} entities, "
        f"{total_low_conf} low-confidence "
        f"({total_low_conf / max(total_entities, 1) * 100:.1f}%)"
    )


@app.command("train")
def train(
    data_dir: str = typer.Option(..., "--data-dir", help="Directory with training data"),
    language: str = typer.Option(..., "--language", help="Language code"),
    output_dir: str = typer.Option(..., "--output-dir", "-o", help="Output directory for models"),
    components: Optional[List[str]] = typer.Option(
        None,
        "--component",
        help="Components to train: entities, coref, quotes, speaker, gender",
    ),
) -> None:
    """Train BookNLP Forge model components."""
    import os

    from booknlp_forge.config.language_config import LanguageConfig

    try:
        lang_config = LanguageConfig.from_language_code(language)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    all_components = ["entities", "coref", "speaker", "gender"]
    to_train = components if components else all_components

    for component in to_train:
        comp_out = os.path.join(output_dir, component)
        console.print(f"[cyan]Training {component}...[/cyan]")
        try:
            if component == "entities":
                from booknlp_forge.training.mention_detection import MentionDetectionTrainer
                trainer = MentionDetectionTrainer(lang_config, comp_out)
                path = trainer.train(data_dir)
                console.print(f"[green]entities model saved to {path}[/green]")
            elif component == "coref":
                from booknlp_forge.training.coreference import CoreferenceTrainer
                trainer = CoreferenceTrainer(lang_config, comp_out)
                path = trainer.train(data_dir)
                console.print(f"[green]coref model saved to {path}[/green]")
            elif component == "speaker":
                console.print("[yellow]Speaker attribution training requires pre-prepared data.[/yellow]")
            elif component == "gender":
                console.print("[yellow]Gender inference is EM-based; run after coref resolution.[/yellow]")
            else:
                console.print(f"[yellow]Unknown component: {component}[/yellow]")
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Error training {component}: {exc}[/red]")


@app.command("process")
def process(
    input: str = typer.Option(..., "--input", "-i", help="Input text file"),
    language: str = typer.Option(..., "--language", help="Language code"),
    models_dir: Optional[str] = typer.Option(None, "--models-dir", help="Models directory"),
    output_dir: str = typer.Option("./output", "--output-dir", "-o", help="Output directory"),
) -> None:
    """Process a single text file through the BookNLP Forge pipeline."""
    from booknlp_forge.inference.pipeline import BookNLPForgePipeline

    console.print(f"[cyan]Processing {input} (language={language})...[/cyan]")
    try:
        pipeline = BookNLPForgePipeline(language=language, models_dir=models_dir)
        results = pipeline.process(input, output_dir)
    except Exception as exc:
        console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(1) from exc

    console.print("[bold green]Processing complete![/bold green]")
    for key, path in results.items():
        console.print(f"  {key}: {path}")


@app.command("process-batch")
def process_batch(
    input_dir: str = typer.Option(..., "--input-dir", help="Input directory with .txt files"),
    language: str = typer.Option(..., "--language", help="Language code"),
    models_dir: Optional[str] = typer.Option(None, "--models-dir", help="Models directory"),
    output_dir: str = typer.Option("./output", "--output-dir", "-o", help="Output directory"),
) -> None:
    """Process all .txt files in a directory through the pipeline."""
    from booknlp_forge.inference.pipeline import BookNLPForgePipeline

    console.print(f"[cyan]Batch processing {input_dir} (language={language})...[/cyan]")
    try:
        pipeline = BookNLPForgePipeline(language=language, models_dir=models_dir)
        results = pipeline.process_batch(input_dir, output_dir)
    except Exception as exc:
        console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(1) from exc

    success = sum(1 for r in results if "error" not in r)
    console.print(f"[bold green]Done! {success}/{len(results)} files processed.[/bold green]")


@app.command("gui")
def gui(
    port: int = typer.Option(7860, "--port", help="Port to run GUI on"),
    host: str = typer.Option("127.0.0.1", "--host", help="Host to bind to"),
) -> None:
    """Launch the annotation GUI."""
    try:
        from booknlp_forge.annotation_gui.app import launch
    except ImportError as exc:
        console.print(f"[red]gradio is required for the GUI: {exc}[/red]")
        raise typer.Exit(1) from exc

    console.print(f"[cyan]Starting annotation GUI on http://{host}:{port}[/cyan]")
    launch(host=host, port=port)


if __name__ == "__main__":
    app()
