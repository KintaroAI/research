"""Inspect inserted words separately from host text and require identical prefixes."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dev"))
from memory_eval.nolima import load
from memory_eval.public import controls
from reading_index import terms


def check(root):
    lines = (root / "haystack/rand_shuffle/rand_book_1.txt").read_text().splitlines()
    overlap = Counter()
    fixed = list(load(root, fixed=True))
    if len(fixed) != 116:
        raise ValueError("need all 58 pairs")
    for small, large in zip(fixed[::2], fixed[1::2]):
        if (small.records != large.records[:16] or small.queries[0].support != large.queries[0].support
                or small.queries[0].text != large.queries[0].text):
            raise ValueError("prefix or query changed")
    for old, clean in zip(load(root), fixed, strict=True):
        q, = old.queries
        new, = clean.queries
        controls(new)
        pos, = q.support
        host = lines[pos-1].strip()
        sentence = clean.records[new.support[0]-1]
        if (old.records[pos-1] != host + " " + sentence or q.answers != new.answers
                or q.text != new.text or q.at != new.at):
            raise ValueError("inconsistent target")
        keys = set(terms(q.text))
        if keys.intersection(terms(sentence)):
            raise ValueError("unexpected literal target overlap")
        for word in keys.intersection(terms(host)):
            overlap[q.at, pos, word] += 1
    expected = {(16, 5, "been"): 8, (16, 9, "been"): 2}
    if overlap != expected:
        raise ValueError(f"unexpected host matches {overlap}")
    print("58 identical prefixes, zero target overlaps. Host matches", dict(overlap))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
