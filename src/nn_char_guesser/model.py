from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from nn_char_guesser.data import (
    BLANK,
    CHARSET,
    IMAGE_HEIGHT,
    NUM_CLASSES,
    Batch,
    width_batches,
)

WIDTH_STRIDE = 4  # the CNN shrinks the width by this factor


def conv_block(c_in: int, c_out: int, pool: tuple[int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(pool),
    )


class CRNN(nn.Module):
    """CNN -> BiLSTM -> per-timestep character scores, trained with CTC.

    Input (n, 1, IMAGE_HEIGHT, width); output (n, width // 4, NUM_CLASSES) raw
    scores (logits), one time step per 4 pixel columns. Class 0 is the CTC blank.
    """

    def __init__(self) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            conv_block(1, 32, (2, 2)),  # H/2, W/2
            conv_block(32, 64, (2, 2)),  # H/4, W/4
            conv_block(64, 128, (2, 1)),  # H/8
            conv_block(128, 128, (2, 1)),  # H/16
        )
        features = 128 * (IMAGE_HEIGHT // 16)
        self.proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(features, 256), nn.ReLU())
        self.rnn = nn.LSTM(
            256, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.25
        )
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(512, NUM_CLASSES))

    @staticmethod
    def output_lengths(widths: Tensor) -> Tensor:
        return widths // WIDTH_STRIDE

    def forward(self, x: Tensor, widths: Tensor | None = None) -> Tensor:
        f = self.cnn(x)  # (n, C, H', W')
        n, c, h, w = f.shape
        seq = self.proj(f.permute(0, 3, 1, 2).reshape(n, w, c * h))
        if widths is None:
            out, _ = self.rnn(seq)
        else:
            lengths = self.output_lengths(widths).clamp(1, w).cpu()
            packed = pack_padded_sequence(
                seq, lengths, batch_first=True, enforce_sorted=False
            )
            out, _ = pad_packed_sequence(
                self.rnn(packed)[0], batch_first=True, total_length=w
            )
        return self.head(out)


class Checkpoint(TypedDict):
    charset: str
    height: int
    state_dict: dict[str, Tensor]


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_model(model: CRNN, path: Path) -> None:
    ckpt: Checkpoint = {
        "charset": CHARSET,
        "height": IMAGE_HEIGHT,
        "state_dict": model.state_dict(),
    }
    torch.save(ckpt, path)


def load_model(path: Path, device: torch.device | None = None) -> CRNN:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("charset") != CHARSET or ckpt.get("height") != IMAGE_HEIGHT:
        raise ValueError(
            f"{path} is not a CRNN checkpoint for this charset "
            "(an old EMNIST model?), run `scribe train`"
        )
    model = CRNN()
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device or pick_device()).eval()


def greedy_decode(logits: Tensor, lengths: Tensor) -> list[str]:
    """CTC best-path decoding: take the top class per step, merge repeats,
    drop blanks. logits (n, T, NUM_CLASSES), lengths (n,)."""
    best = logits.argmax(2).cpu()
    texts: list[str] = []
    for row, length in zip(best, lengths.tolist()):
        chars: list[str] = []
        prev = BLANK
        for k in row[:length].tolist():
            if k != prev and k != BLANK:
                chars.append(CHARSET[k - 1])
            prev = k
        texts.append("".join(chars))
    return texts


@torch.no_grad()
def line_log_probs(
    model: CRNN, images: list[Tensor], batch_size: int = 32
) -> list[NDArray[np.float32]]:
    """Per-line CTC log-probabilities, each (width // 4, NUM_CLASSES) on the CPU,
    in the order of `images`."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    out: list[NDArray[np.float32]] = [np.empty(0, dtype=np.float32)] * len(images)
    for idx in width_batches(images, batch_size):
        batch = Batch([images[i] for i in idx])
        logp = model(batch.x.to(device), batch.widths).log_softmax(2).cpu().numpy()
        for row, i in enumerate(idx):
            out[i] = logp[row, : int(CRNN.output_lengths(batch.widths)[row])]
    model.train(was_training)
    return out


@torch.no_grad()
def transcribe(model: CRNN, images: list[Tensor], batch_size: int = 32) -> list[str]:
    """Read each line image (uint8, IMAGE_HEIGHT x width) into text."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    texts = [""] * len(images)
    for idx in width_batches(images, batch_size):
        batch = Batch([images[i] for i in idx])
        logits = model(batch.x.to(device), batch.widths)
        decoded = greedy_decode(logits, CRNN.output_lengths(batch.widths))
        for i, text in zip(idx, decoded):
            texts[i] = text
    model.train(was_training)
    return texts
