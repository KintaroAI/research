"""F636. Change names and verbs only after constructing the F627 owner schedule."""
from itertools import product
import re

import memory_boxes as boxes
from memory_covariance import WORDS
from . import read_cases
from .audit import require
from .read_cases import unique

CELLS = ("old", "names", "verbs", "new")
SPLITS = ("train", "pilot", "test")
# Raw events, distinct records, observed unordered pairs.
COUNTS = {"train": (2688, 2688, 84), "pilot": (64, 60, 9), "test": (512, 384, 24)}
NAMES = dict(zip(boxes.PEOPLE, WORDS[1], strict=True))
ORIGINAL = {new: old for old, new in NAMES.items()}
VERBS = {"gave": "handed", "received": "took"}
PATTERN = re.compile(r"(\w+) (gave|received|handed|took) the (\w+) box (to|from) (\w+)\.")


def _check(split, cell):
    require(split in SPLITS and cell in CELLS, (split, cell))
    require(len(NAMES) == len(ORIGINAL) == 16 and NAMES.keys().isdisjoint(ORIGINAL),
            "name mapping must be disjoint and bijective")


def _parse(event):
    match = PATTERN.fullmatch(event) if isinstance(event, str) else None
    require(match is not None, ("event syntax", event))
    x, verb, color, prep, y = match.groups()
    require(x != y and color in boxes.COLORS and
            ((x in NAMES and y in NAMES) or (x in ORIGINAL and y in ORIGINAL)) and
            (verb in ("gave", "handed")) == (prep == "to"), ("transfer", event))
    return x, verb, color, prep, y


def grammar(event):
    """Recover owners in chronological order, including the inverse 'took' form."""
    x, _, _, prep, y = _parse(event)
    return (x, y) if prep == "to" else (y, x)


def _name(word, cell):
    return NAMES[word] if cell in ("names", "new") else word


def _change(event, cell):
    x, verb, color, prep, y = _parse(event)
    if cell in ("verbs", "new"):
        verb = VERBS[verb]
    return f"{_name(x, cell)} {verb} the {color} box {prep} {_name(y, cell)}."


def events(split, cell):
    """Include repeats. The first occurrence of each string fixes its address."""
    _check(split, cell)
    return [_change(event, cell) for event in read_cases.events(split)]


def validate_events(items, split, cell):
    """Invert the vocabulary shift and check split, order, exposure and cardinality."""
    _check(split, cell)
    count, distinct, pairs = COUNTS[split]
    require(len(items) == count and len(unique(items)) == distinct, "record coverage")
    allowed = {frozenset(p) for p in boxes.partition(boxes.PEOPLE, split)}
    seen = set()
    seen_slots = set()
    for event, expected in zip(items, read_cases.events(split), strict=True):
        x, verb, color, prep, y = _parse(event)
        require((x in ORIGINAL) == (cell in ("names", "new")) and
                (verb in ("handed", "took")) == (cell in ("verbs", "new")),
                "wrong vocabulary")
        seen_slots.update(((x, 0), (y, 6)))
        a, b = ORIGINAL.get(x, x), ORIGINAL.get(y, y)
        pair = frozenset((a, b))
        require(pair in allowed, "name pair outside split")
        seen.add(pair)
        old_verb = "gave" if prep == "to" else "received"
        require(f"{a} {old_verb} the {color} box {prep} {b}." == expected,
                "F627 record order or content changed")
    require(len(seen) == pairs, "pair coverage")
    if split == "train":
        people = WORDS[1] if cell in ("names", "new") else boxes.PEOPLE
        require(seen_slots == set(product(people, (0, 6))), "actor slot exposure")
    return distinct


def queries(split, cell):
    """Keep the owner prompt, coordinates and all control addresses byte-for-byte."""
    _check(split, cell)
    require(split != "train", "no training queries")
    for r in read_cases.queries(split, "owner"):
        yield dict(r, event=_change(r["event"], cell), gold=_name(r["gold"], cell))


def validate(rows, split, cell):
    """Check every query against the event grid and an independent ownership parse."""
    _check(split, cell)
    require(split != "train" and len(rows) == 2 * COUNTS[split][0], "owner row count")
    items = events(split, cell)
    validate_events(items, split, cell)
    archive = unique(items)
    coords = ("panel", "order", "verb", "role", "assignment", "display")
    for i, (r, base) in enumerate(zip(rows, read_cases.queries(split, "owner"), strict=True)):
        require(isinstance(r, dict) and r.keys() >= base.keys(), "incomplete query")
        require(all(type(r[k]) is int and r[k] == base[k] for k in coords), "owner coordinates")
        event = items[i // 2]
        require(r["event"] == event and r["suffix"] == base["suffix"], "prompt mismatch")
        require(r["gold"] == grammar(event)[i % 2] == _name(base["gold"], cell),
                "incorrect owner")
        addresses = r["address"]
        require(isinstance(addresses, dict) and addresses == base["address"] and
                all(v is None or type(v) is int and 0 <= v < len(archive)
                    for v in addresses.values()), "control addresses")
        require(archive[addresses["Soft"]] == event and
                archive[addresses["Reverse"]] == items[(i // 2) ^ 2] and
                archive[addresses["Fixed"]] == items[(i // 2) & ~2] and
                set(grammar(archive[addresses["Unrelated"]])).isdisjoint(grammar(event)),
                "control identity")
    return len(rows)
