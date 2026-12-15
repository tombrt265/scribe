from pathlib import Path

import torch
import typer
from PIL import Image

from nn_char_guesser.data import ascii_lines, load_split, preprocess_line
from nn_char_guesser.decode import beam_decode, greedy_text
from nn_char_guesser.lm import CharLM
from nn_char_guesser.metrics import edit_distance, error_rates
from nn_char_guesser.model import line_log_probs, load_model, transcribe

DEFAULT_ALPHA = 0.5  # LM weight
DEFAULT_BETA = 0.5  # bonus per character
DEFAULT_BEAM = 16


def evaluate(
    model_path: Path,
    worst: int,
    split: str,
    lm_path: Path | None = None,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    beam: int = DEFAULT_BEAM,
) -> None:
    """Print character and word error rate and the lines read worst. With an
    LM, lines are decoded by beam search and greedy decoding is shown too."""
    model = load_model(model_path)
    images, texts = load_split(split)
    log_probs = line_log_probs(model, images)
    preds = [greedy_text(lp) for lp in log_probs]

    typer.echo(f"{split} set, {len(texts):,} lines")
    cer, wer = error_rates(texts, preds)
    label = "greedy " if lm_path else ""
    typer.echo(f"{label}character error rate: {cer:.1%}")
    typer.echo(f"{label}word error rate:      {wer:.1%}")
    if lm_path is not None:
        lm = CharLM.load(lm_path)
        preds = beam_decode(log_probs, lm, alpha, beta, beam)
        cer, wer = error_rates(texts, preds)
        typer.echo(f"beam+LM character error rate: {cer:.1%}")
        typer.echo(f"beam+LM word error rate:      {wer:.1%}")

    errors = sorted(
        range(len(texts)),
        key=lambda i: edit_distance(texts[i], preds[i]) / len(texts[i]),
        reverse=True,
    )
    typer.echo(f"\nworst {worst} lines:")
    for i in errors[:worst]:
        typer.echo(f"  truth: {texts[i]}\n  guess: {preds[i]}\n")


def tune(
    model_path: Path,
    lm_path: Path,
    lines: int,
    beam: int,
    alphas: list[float],
    betas: list[float],
) -> None:
    """Grid-search the LM weight and character bonus on the validation split
    (never the test split) and print the best pair."""
    model = load_model(model_path)
    images, texts = load_split("val")
    images, texts = images[:lines], texts[:lines]
    log_probs = line_log_probs(model, images)
    lm = CharLM.load(lm_path)
    cer, wer = error_rates(texts, [greedy_text(lp) for lp in log_probs])
    typer.echo(f"greedy                CER {cer:.2%}  WER {wer:.2%}")
    best: tuple[float, float, float] | None = None
    for alpha in alphas:
        for beta in betas:
            preds = beam_decode(log_probs, lm, alpha, beta, beam)
            cer, wer = error_rates(texts, preds)
            typer.echo(f"alpha {alpha:<4} beta {beta:<4}  CER {cer:.2%}  WER {wer:.2%}")
            if best is None or cer < best[0]:
                best = (cer, alpha, beta)
    assert best is not None
    typer.echo(f"\nbest CER {best[0]:.2%} at --alpha {best[1]} --beta {best[2]}")


def show_guess(
    model_path: Path,
    index: int | None,
    image_path: Path | None,
    seed: int | None,
    lm_path: Path | None = None,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    beam: int = DEFAULT_BEAM,
) -> None:
    """Read one test line, or a line image from a file, and print the text."""
    model = load_model(model_path)
    truth: str | None = None
    if image_path is not None:
        line = preprocess_line(Image.open(image_path))
    else:
        images, texts = load_split("test")
        if index is None:
            gen = torch.Generator().manual_seed(seed) if seed is not None else None
            index = int(torch.randint(len(images), (1,), generator=gen))
        elif not 0 <= index < len(images):
            typer.echo(f"index must be between 0 and {len(images) - 1}", err=True)
            raise typer.Exit(1)
        line, truth = images[index], texts[index]
        typer.echo(f"test line {index}:")

    for row in ascii_lines(line):
        typer.echo("  " + row)
    if lm_path is None:
        guess = transcribe(model, [line])[0]
    else:
        lm = CharLM.load(lm_path)
        guess = beam_decode(line_log_probs(model, [line]), lm, alpha, beta, beam)[0]
    typer.echo(f"\nguess: {guess}")
    if truth is not None:
        typer.echo(f"truth: {truth}")
        typer.echo(f"edit distance: {edit_distance(truth, guess)}")
