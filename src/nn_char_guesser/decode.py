import math
import multiprocessing
import os

import numpy as np
from numpy.typing import NDArray

from nn_char_guesser.data import BLANK, CHARSET
from nn_char_guesser.lm import CharLM

LogProbs = NDArray[np.float32]  # (time steps, NUM_CLASSES) log-probabilities

NEG_INF = float("-inf")
MIN_PROB = 1e-3  # characters less likely than this at a step are not extended


def greedy_text(log_probs: LogProbs) -> str:
    """Best-path CTC decoding: top class per step, merge repeats, drop blanks."""
    chars: list[str] = []
    prev = BLANK
    for k in log_probs.argmax(1).tolist():
        if k != prev and k != BLANK:
            chars.append(CHARSET[k - 1])
        prev = k
    return "".join(chars)


def _add(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if b == NEG_INF:
        return a
    return a + math.log1p(math.exp(b - a))


def _bump(
    table: dict[str, list[float]], prefix: str, blank: float, char: float
) -> None:
    cur = table.setdefault(prefix, [NEG_INF, NEG_INF])
    cur[0] = _add(cur[0], blank)
    cur[1] = _add(cur[1], char)


def beam_search(
    log_probs: LogProbs, lm: CharLM, alpha: float, beta: float, beam: int
) -> str:
    """CTC prefix beam search. A prefix is ranked by its CTC probability plus
    alpha * ln P_lm(prefix) + beta * len(prefix); beta rewards each character
    so the LM does not favour short outputs."""
    # prefix -> (ln P ending in blank, ln P ending in a character)
    beams: dict[str, tuple[float, float]] = {"": (0.0, NEG_INF)}
    lm_score: dict[str, float] = {"": 0.0}
    cutoff = math.log(MIN_PROB)

    for step in log_probs:
        candidates = [int(k) for k in np.nonzero(step[1:] > cutoff)[0] + 1]
        nxt: dict[str, list[float]] = {}

        for prefix, (p_blank, p_char) in beams.items():
            total = _add(p_blank, p_char)
            _bump(nxt, prefix, total + float(step[BLANK]), NEG_INF)  # emit blank
            last = prefix[-1] if prefix else None
            if last is not None:  # repeat the last character, no new one
                _bump(
                    nxt, prefix, NEG_INF, p_char + float(step[CHARSET.index(last) + 1])
                )
            for k in candidates:
                char = CHARSET[k - 1]
                new = prefix + char
                if new not in lm_score:
                    lm_score[new] = (
                        lm_score[prefix] + alpha * lm.log_prob(prefix, char) + beta
                    )
                # A repeated character needs a blank in between.
                base = p_blank if char == last else total
                _bump(nxt, new, NEG_INF, base + float(step[k]))

        ranked = sorted(
            nxt.items(),
            key=lambda kv: _add(kv[1][0], kv[1][1]) + lm_score[kv[0]],
            reverse=True,
        )[:beam]
        beams = {prefix: (b, c) for prefix, (b, c) in ranked}

    return max(beams, key=lambda p: _add(*beams[p]) + lm_score[p])


# Worker processes are forked after this is set, so they share the LM
# without pickling it.
_job: tuple[CharLM, float, float, int] | None = None


def _decode_one(log_probs: LogProbs) -> str:
    assert _job is not None
    lm, alpha, beta, beam = _job
    return beam_search(log_probs, lm, alpha, beta, beam)


def beam_decode(
    lines: list[LogProbs],
    lm: CharLM,
    alpha: float,
    beta: float,
    beam: int,
    workers: int | None = None,
) -> list[str]:
    """beam_search over many lines, spread over worker processes."""
    global _job
    _job = (lm, alpha, beta, beam)
    workers = min(workers or os.cpu_count() or 1, len(lines))
    if workers <= 1:
        return [_decode_one(x) for x in lines]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return pool.map(_decode_one, lines, chunksize=4)
