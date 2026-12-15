import math
from collections import Counter
from pathlib import Path

import torch

from nn_char_guesser.data import CHARSET, hf_token, is_encodable, load_split

BOS = "\x02"  # pads the start of a line; not part of CHARSET
IAM_WEIGHT = 4  # IAM training lines are in-domain, so count them extra
WIKITEXT = ("Salesforce/wikitext", "wikitext-2-raw-v1")


class CharLM:
    """Character n-gram language model with Witten-Bell interpolation.

    Stores counts of all n-grams up to `order`; the probability of a character
    given its history backs off recursively to shorter histories.
    """

    def __init__(
        self,
        order: int,
        counts: dict[str, int],
        totals: dict[str, int],
        types: dict[str, int],
    ) -> None:
        self.order = order
        self.counts = counts
        self.totals = totals  # context -> times seen
        self.types = types  # context -> distinct characters that followed it
        self._cache: dict[tuple[str, str], float] = {}

    @classmethod
    def from_lines(cls, lines: list[str], order: int) -> "CharLM":
        pad = BOS * (order - 1)
        text = "".join(pad + line for line in lines)
        counts: Counter[str] = Counter()
        for n in range(1, order + 1):
            grams = map("".join, zip(*(text[k:] for k in range(n))))
            # Keep n-grams that predict a real character and do not span lines.
            counts.update(g for g in grams if g[-1] != BOS and BOS not in g.lstrip(BOS))
        totals: Counter[str] = Counter()
        types: Counter[str] = Counter()
        for gram, count in counts.items():
            totals[gram[:-1]] += count
            types[gram[:-1]] += 1
        return cls(order, dict(counts), dict(totals), dict(types))

    def log_prob(self, history: str, char: str) -> float:
        """ln P(char | history); only the last order - 1 characters matter."""
        h = history[-(self.order - 1) :] if self.order > 1 else ""
        h = h.rjust(self.order - 1, BOS)
        key = (h, char)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        p = 1 / len(CHARSET)
        for n in range(self.order):
            ctx = h[len(h) - n :] if n else ""
            total = self.totals.get(ctx)
            if total:
                kinds = self.types[ctx]
                p = (self.counts.get(ctx + char, 0) + kinds * p) / (total + kinds)
        value = math.log(p)
        self._cache[key] = value
        return value

    def save(self, path: Path) -> None:
        torch.save(
            {
                "order": self.order,
                "counts": self.counts,
                "totals": self.totals,
                "types": self.types,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "CharLM":
        d = torch.load(path, weights_only=True)
        return cls(d["order"], d["counts"], d["totals"], d["types"])


def _clean_wikitext(paragraph: str) -> list[str]:
    """Wikitext paragraph -> sentences in the IAM transcription style (space
    separated punctuation), without sentences that leave the charset."""
    text = paragraph.strip()
    if not text or text.startswith("="):
        return []
    for old, new in ((" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", ".")):
        text = text.replace(old, new)
    # IAM writes "don't" but "it 's" / "they 'll", as Wikitext does, so only
    # the negation is joined.
    text = text.replace(" n't", "n't")
    parts = text.split(" . ")
    sentences = [p + " ." for p in parts[:-1]] + [parts[-1]]
    return [s for s in sentences if is_encodable(s)]


def corpus_lines() -> list[str]:
    """Training text for the LM: Wikitext-2 plus the IAM *training* lines. The
    val and test transcriptions are never used."""
    from datasets import load_dataset  # slow import, only needed here

    wiki = load_dataset(*WIKITEXT, split="train", token=hf_token())
    lines: list[str] = []
    for row in wiki:
        lines += _clean_wikitext(row["text"])
    _, iam_texts = load_split("train")
    return lines + iam_texts * IAM_WEIGHT


def build(path: Path, order: int) -> tuple[int, int]:
    """Build the LM and save it. Returns (lines used, n-grams stored)."""
    lines = corpus_lines()
    lm = CharLM.from_lines(lines, order)
    lm.save(path)
    return len(lines), len(lm.counts)
