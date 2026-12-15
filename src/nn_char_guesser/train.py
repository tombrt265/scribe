import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import typer
from torch import Tensor, nn

from nn_char_guesser.data import BLANK, IMAGE_HEIGHT, Batch, load_split, width_batches
from nn_char_guesser.metrics import error_rates
from nn_char_guesser.model import CRNN, pick_device, save_model, transcribe


def augment(x: Tensor) -> Tensor:
    """Random slant, small rotation, height scaling and stroke thickness for a
    batch of lines x (n, 1, H, W). Background stays 0."""
    n, _, h, w = x.shape
    rot = (torch.rand(n) * 2 - 1) * math.radians(2)
    shear = (torch.rand(n) * 2 - 1) * 0.3
    sy = 0.9 + torch.rand(n) * 0.2
    cos, sin = rot.cos(), rot.sin()
    # Pixel-space 2x2 matrix: rotation @ shear(x += shear * y) @ scale(y).
    a = cos
    b = cos * shear * sy - sin * sy
    c = sin
    d = sin * shear * sy + cos * sy
    # affine_grid works in normalised coordinates, so correct for the aspect.
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = a
    theta[:, 0, 1] = b * h / w
    theta[:, 1, 0] = c * w / h
    theta[:, 1, 1] = d
    grid = F.affine_grid(theta.to(x.device), list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)

    thick = F.max_pool2d(x, 3, 1, 1)
    thin = -F.max_pool2d(-x, 3, 1, 1)
    r = torch.rand(n, 1, 1, 1, device=x.device)
    x = torch.where(r < 0.15, thick, torch.where(r > 0.85, thin, x))
    return x * (0.7 + 0.3 * torch.rand(n, 1, 1, 1, device=x.device))  # contrast


def train(
    model_path: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> None:
    """Train with CTC loss, AdamW and a one-cycle learning-rate schedule. Print
    validation CER/WER after every epoch and save the final model (not the best
    one) so the test set is never used for any choice."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = pick_device()
    images, texts = load_split("train")
    val_images, val_texts = load_split("val")

    model = CRNN().to(device)
    params = sum(p.numel() for p in model.parameters())
    typer.echo(
        f"device {device}, {params:,} parameters, {len(images):,} training lines"
    )

    steps_per_epoch = math.ceil(len(images) / batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=learning_rate, total_steps=epochs * steps_per_epoch, pct_start=0.1
    )
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for idx in width_batches(images, batch_size, rng):
            batch = Batch([images[i] for i in idx], [texts[i] for i in idx])
            x = augment(batch.x.to(device))
            log_probs = model(x, batch.widths).log_softmax(2).transpose(0, 1)
            loss = ctc(
                log_probs,
                batch.targets,
                CRNN.output_lengths(batch.widths),
                batch.target_lengths,
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item()
        cer, wer = error_rates(val_texts, transcribe(model, val_images))
        typer.echo(
            f"epoch {epoch}/{epochs}  loss {total / steps_per_epoch:.4f}  "
            f"val CER {cer:.1%}  WER {wer:.1%}"
        )

    save_model(model, model_path)
    typer.echo(f"saved model to {model_path} (input height {IMAGE_HEIGHT})")
