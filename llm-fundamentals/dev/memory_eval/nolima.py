"""Offline NoLiMa adaptation using the main needle set and one shuffled book."""

import json
import random
import re
from collections.abc import Iterator
from pathlib import Path

from .schema import Case, Query, text


SIZES = (16, 256)


def _strings(values: object) -> bool:
    return isinstance(values, list) and bool(values) and all(map(text, values))


def _render(template: str, args: list[str]) -> str:
    # Only substitute the one-based NoLiMa slots. Never evaluate format expressions.
    for index, arg in enumerate(args, 1):
        template = template.replace(f"{{{index}}}", arg)
    if "{" in template or "}" in template:
        raise ValueError("Unresolved or unsupported NoLiMa placeholder")
    return template.strip()


def load(path: Path, *, fixed=False) -> Iterator[Case]:
    """Yield a fresh history per question and size. See nolima.md for the protocol."""
    rows = json.loads((path / "needlesets/needle_set.json").read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty NoLiMa template list")
    book = path / "haystack/rand_shuffle/rand_book_1.txt"
    lines = [line.strip() for line in book.read_text(encoding="utf-8").splitlines()[:max(SIZES)]]
    if len(lines) < max(SIZES) or not all(lines):
        raise ValueError(f"Expected {max(SIZES)} non-empty opening lines in {book}")
    background = "\n".join(lines)
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not text(row.get("id")) or row["id"] in seen:
            raise ValueError("Missing or duplicate NoLiMa template id")
        template_id = row["id"]
        seen.add(template_id)
        needle, names = row.get("needle"), row.get("character_set")
        questions, tests = row.get("questions"), row.get("tests")
        if not (text(needle) and "{CHAR}" in needle and _strings(names)
                and isinstance(questions, dict) and questions
                and questions.keys() <= {"onehop", "twohop", "twohop2"}
                and all(map(text, questions.values()))
                and isinstance(tests, dict) and tests and "distractors" not in row):
            raise ValueError(f"Expected a main NoLiMa template at {template_id}")
        for test_id, test in tests.items():
            if not (text(test_id) and isinstance(test, dict) and _strings(test.get("input_args"))):
                raise ValueError(f"Invalid NoLiMa test at {template_id}/{test_id}")
            args = test["input_args"]
            # Pair the name and relative depth across sizes, hops and inverse wording.
            rng = random.Random(f"nolima:{template_id.removesuffix('Inv')}:{test_id}")
            name, depth = rng.choice(names), rng.random()
            sentence = _render(needle.replace("{CHAR}", name), args)
            answer = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
            if answer.search(background):
                raise ValueError(f"Ambiguous NoLiMa name in {book}")
            for hop, question in questions.items():
                prompt = _render(question, args)
                if answer.search(prompt):
                    raise ValueError(f"Answer in NoLiMa question at {template_id}/{test_id}")
                for size in SIZES:
                    records = lines[:size]
                    if fixed:
                        # The small archive must be an exact prefix of the long one.
                        index = int(depth * SIZES[0])
                        records[index] = sentence
                    else:
                        index = int(depth * size)
                        records[index] += " " + sentence
                    query = Query(prompt, size, (index + 1,), (name,), hop)
                    panel = "nolima-fixed" if fixed else "nolima"
                    yield Case(f"{panel}-{template_id}-{test_id}-{hop}-{size}", tuple(records), (query,))
