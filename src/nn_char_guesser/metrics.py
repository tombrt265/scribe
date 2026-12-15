def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two sequences."""
    return _distance(list(a), list(b))


def _distance[T](a: list[T], b: list[T]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rates(truths: list[str], preds: list[str]) -> tuple[float, float]:
    """(character error rate, word error rate) over a set of lines: total edit
    distance divided by the total length of the truth."""
    char_errors = sum(edit_distance(t, p) for t, p in zip(truths, preds))
    char_total = sum(len(t) for t in truths)
    word_errors = sum(_distance(t.split(), p.split()) for t, p in zip(truths, preds))
    word_total = sum(len(t.split()) for t in truths)
    return char_errors / max(char_total, 1), word_errors / max(word_total, 1)
