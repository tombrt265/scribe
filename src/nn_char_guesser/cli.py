from pathlib import Path
from typing import Annotated

import typer

from nn_char_guesser.data import DATA_DIR, SPLITS, split_file
from nn_char_guesser.data import download as download_iam
from nn_char_guesser.evaluate import (
    DEFAULT_ALPHA,
    DEFAULT_BEAM,
    DEFAULT_BETA,
    evaluate,
    show_guess,
    tune,
)
from nn_char_guesser.lm import build as build_lm
from nn_char_guesser.train import train as train_model

app = typer.Typer(
    help="Train a CRNN (CNN + BiLSTM + CTC) to read handwritten text lines (IAM).",
    no_args_is_help=True,
)

ModelPath = Annotated[Path, typer.Option("--model", "-m", help="Model file.")]
DEFAULT_MODEL = Path("model.pt")
DEFAULT_LM = Path("lm.pt")

LMPath = Annotated[
    Path, typer.Option("--lm", help="Character LM file for beam search decoding.")
]
Greedy = Annotated[
    bool, typer.Option("--greedy", help="Skip the LM, use greedy decoding.")
]


def _lm_or_none(lm: Path, greedy: bool) -> Path | None:
    """The LM file to decode with, or None for greedy decoding (--greedy, or no
    LM file built yet)."""
    if greedy:
        return None
    if not lm.exists():
        typer.echo(
            f"{lm} not found, decoding greedily (build it: `scribe lm`)", err=True
        )
        return None
    return lm


Alpha = Annotated[float, typer.Option(help="LM weight.")]
Beta = Annotated[float, typer.Option(help="Bonus per output character.")]
Beam = Annotated[int, typer.Option(min=1, help="Beam width.")]


def _need(path: Path) -> Path:
    if not path.exists():
        typer.echo(f"{path} not found, run `scribe train` first", err=True)
        raise typer.Exit(1)
    return path


@app.command()
def download() -> None:
    """Download the IAM line dataset from Hugging Face into data/."""
    counts = download_iam()
    for split, (kept, skipped) in counts.items():
        typer.echo(
            f"{split}: {kept:,} lines in {split_file(split, DATA_DIR)}"
            f" ({skipped:,} skipped, unsupported characters)"
        )


@app.command()
def train(
    model: ModelPath = DEFAULT_MODEL,
    epochs: Annotated[int, typer.Option(min=1)] = 10,
    batch_size: Annotated[int, typer.Option(min=1)] = 128,
    learning_rate: Annotated[
        float, typer.Option("--lr", help="Peak learning rate.")
    ] = 1e-3,
    seed: int = 1337,
) -> None:
    """Train a new model with CTC loss and save it after the last epoch."""
    try:
        train_model(model, epochs, batch_size, learning_rate, seed)
    except FileNotFoundError as e:
        typer.echo(e, err=True)
        raise typer.Exit(1)


@app.command()
def lm(
    out: Annotated[Path, typer.Option("--out", help="LM file to write.")] = DEFAULT_LM,
    order: Annotated[int, typer.Option(min=1, help="n-gram order.")] = 5,
) -> None:
    """Build a character n-gram LM from Wikitext-2 and the IAM training lines."""
    try:
        lines, grams = build_lm(out, order)
    except FileNotFoundError as e:
        typer.echo(e, err=True)
        raise typer.Exit(1)
    typer.echo(f"{grams:,} {order}-gram entries from {lines:,} lines in {out}")


@app.command("tune")
def tune_(
    model: ModelPath = DEFAULT_MODEL,
    lm: Annotated[Path, typer.Option("--lm", help="Character LM file.")] = DEFAULT_LM,
    lines: Annotated[int, typer.Option(min=1, help="Validation lines.")] = 400,
    beam: Beam = DEFAULT_BEAM,
) -> None:
    """Grid-search LM weight and character bonus on the validation split."""
    try:
        tune(
            _need(model), _need(lm), lines, beam, [0.3, 0.5, 0.8, 1.2], [0.0, 0.5, 1.0]
        )
    except FileNotFoundError as e:
        typer.echo(e, err=True)
        raise typer.Exit(1)


@app.command("eval")
def eval_(
    model: ModelPath = DEFAULT_MODEL,
    worst: Annotated[
        int, typer.Option(min=0, help="How many worst-read lines to list.")
    ] = 5,
    split: Annotated[
        str, typer.Option(help=f"Split to evaluate ({', '.join(SPLITS)}).")
    ] = "test",
    lm: LMPath = DEFAULT_LM,
    greedy: Greedy = False,
    alpha: Alpha = DEFAULT_ALPHA,
    beta: Beta = DEFAULT_BETA,
    beam: Beam = DEFAULT_BEAM,
) -> None:
    """Report character and word error rate and show the worst-read lines."""
    if split not in SPLITS:
        typer.echo(f"split must be one of: {', '.join(SPLITS)}", err=True)
        raise typer.Exit(1)
    try:
        evaluate(_need(model), worst, split, _lm_or_none(lm, greedy), alpha, beta, beam)
    except FileNotFoundError as e:
        typer.echo(e, err=True)
        raise typer.Exit(1)


@app.command()
def guess(
    model: ModelPath = DEFAULT_MODEL,
    index: Annotated[
        int | None, typer.Option("--index", "-i", help="Test line (default: random).")
    ] = None,
    image: Annotated[
        Path | None,
        typer.Option(
            "--image", exists=True, dir_okay=False, help="Read your own line image."
        ),
    ] = None,
    seed: Annotated[int | None, typer.Option(help="Seed for the random pick.")] = None,
    lm: LMPath = DEFAULT_LM,
    greedy: Greedy = False,
    alpha: Alpha = DEFAULT_ALPHA,
    beta: Beta = DEFAULT_BETA,
    beam: Beam = DEFAULT_BEAM,
) -> None:
    """Read one test line, or a line image from a file, and print the text."""
    try:
        show_guess(
            _need(model), index, image, seed, _lm_or_none(lm, greedy), alpha, beta, beam
        )
    except FileNotFoundError as e:
        typer.echo(e, err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
