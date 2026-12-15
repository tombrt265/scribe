import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor

DATA_DIR = Path("data")
SPLITS = ("train", "val", "test")

HF_DATASET = "Teklia/IAM-line"
HF_SPLIT = {"train": "train", "val": "validation", "test": "test"}

# Printable ASCII. CTC class 0 is the blank, so character i has class i + 1.
CHARSET = "".join(chr(c) for c in range(32, 127))
BLANK = 0
NUM_CLASSES = len(CHARSET) + 1
IMAGE_HEIGHT = 64


def split_file(split: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"iam_{split}.pt"


def preprocess_line(image: Image.Image) -> Tensor:
    """A line image -> uint8 (IMAGE_HEIGHT, width), 0 (background) .. 255 (ink).

    This is the single entry point for model input: dataset lines and photos of
    handwriting both go through it. The height is fixed, the width follows the
    aspect ratio.
    """
    gray = ImageOps.autocontrast(image.convert("L"))
    width = max(round(gray.width * IMAGE_HEIGHT / gray.height), 8)
    gray = gray.resize((width, IMAGE_HEIGHT), Image.Resampling.LANCZOS)
    # Dark ink on light paper -> bright ink on dark background.
    return torch.from_numpy(255 - np.asarray(gray, dtype=np.uint8))


def encode(text: str) -> Tensor:
    return torch.tensor([CHARSET.index(c) + 1 for c in text], dtype=torch.long)


def is_encodable(text: str) -> bool:
    return bool(text) and all(c in CHARSET for c in text)


def hf_token(env_file: Path = Path(".env")) -> str | None:
    """HF_TOKEN from the environment, else from a KEY=VALUE line in .env."""
    token = os.environ.get("HF_TOKEN")
    if token or not env_file.exists():
        return token or None
    for line in env_file.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key.strip() == "HF_TOKEN":
            return value.strip().strip("\"'") or None
    return None


def download(data_dir: Path = DATA_DIR) -> dict[str, tuple[int, int]]:
    """Fetch IAM lines from the Hugging Face hub, resize them to a fixed height
    and store each split as one .pt file. Returns (kept, skipped) lines per
    split; lines with characters outside CHARSET are skipped."""
    from datasets import load_dataset  # slow import, only needed here

    data_dir.mkdir(parents=True, exist_ok=True)
    token = hf_token()
    counts: dict[str, tuple[int, int]] = {}
    for split in SPLITS:
        ds = load_dataset(HF_DATASET, split=HF_SPLIT[split], token=token)
        images: list[Tensor] = []
        texts: list[str] = []
        for row in ds:
            text: str = row["text"]
            if is_encodable(text):
                images.append(preprocess_line(row["image"]))
                texts.append(text)
        torch.save({"images": images, "texts": texts}, split_file(split, data_dir))
        counts[split] = (len(texts), len(ds) - len(texts))
    return counts


def load_split(split: str, data_dir: Path = DATA_DIR) -> tuple[list[Tensor], list[str]]:
    """(line images, each uint8 (IMAGE_HEIGHT, width); transcriptions)."""
    path = split_file(split, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run `scribe download` first")
    data = torch.load(path, weights_only=True)
    return data["images"], data["texts"]


class Batch:
    """A padded batch: x (n, 1, H, W) float, widths (n,), and the CTC targets
    (concatenated labels plus their lengths)."""

    def __init__(self, images: list[Tensor], texts: list[str] | None = None) -> None:
        widths = [int(im.shape[1]) for im in images]
        x = torch.zeros(len(images), 1, IMAGE_HEIGHT, max(widths))
        for i, im in enumerate(images):
            x[i, 0, :, : widths[i]] = im.float().div(255)
        self.x = x
        self.widths = torch.tensor(widths)
        if texts is None:
            self.targets = torch.empty(0, dtype=torch.long)
            self.target_lengths = torch.empty(0, dtype=torch.long)
        else:
            labels = [encode(t) for t in texts]
            self.targets = torch.cat(labels)
            self.target_lengths = torch.tensor([len(label) for label in labels])


def width_batches(
    images: list[Tensor], batch_size: int, rng: random.Random | None = None
) -> list[list[int]]:
    """Index batches of similar-width lines, so little padding is needed.
    Shuffled when rng is given, otherwise ordered by width."""
    order = list(range(len(images)))
    if rng is None:
        order.sort(key=lambda i: images[i].shape[1])
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(order)
    chunk = batch_size * 50
    batches: list[list[int]] = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start : start + chunk], key=lambda i: images[i].shape[1])
        batches += [part[i : i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


def ascii_lines(image: Tensor, columns: int = 100) -> list[str]:
    """A line image as text, downscaled to at most `columns` characters wide."""
    ramp = " .:-=+*#%@"
    h, w = image.shape
    cols = min(columns, w)
    rows = max(round(h * cols / w / 2), 1)  # characters are about twice as tall
    small = torch.nn.functional.adaptive_avg_pool2d(
        image.float()[None, None], (rows, cols)
    )[0, 0]
    small = small / small.max().clamp(min=1) * 255
    return [
        "".join(ramp[int(v) * (len(ramp) - 1) // 255] for v in row) for row in small
    ]
