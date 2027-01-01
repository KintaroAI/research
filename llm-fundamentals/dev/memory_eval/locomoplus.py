"""Offline retrieval diagnostic for the Cognitive subset of LoCoMo-Plus."""

import json
import re
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

from .schema import Case, Query, text


def _rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a nonempty JSON list of objects in {path}")
    return rows


def _text(row: dict, field: str) -> str:
    value = row.get(field) if isinstance(row, dict) else None
    if not text(value):
        raise ValueError(f"Missing or empty LoCoMo-Plus field {field}")
    return value.strip()


def _history(row: dict) -> tuple[str, str, list[tuple[datetime, list[str]]]]:
    conv = row.get("conversation")
    a, b = _text(conv, "speaker_a"), _text(conv, "speaker_b")
    # Some dates in locomo10.json have no corresponding conversation.
    count = sum(bool(re.fullmatch(r"session_\d+", key)) for key in conv)
    if count == 0 or a == b:
        raise ValueError("Expected two speakers and dated LoCoMo sessions")
    sessions = []
    for i in range(1, count + 1):
        name = f"session_{i}"
        when = datetime.strptime(_text(conv, name + "_date_time"), "%I:%M %p on %d %B, %Y")
        turns = conv.get(name)
        if not isinstance(turns, list) or not turns or (sessions and when < sessions[-1][0]):
            raise ValueError(f"Missing, empty or out-of-order LoCoMo {name}")
        lines = []
        for turn in turns:
            speaker = _text(turn, "speaker")
            if speaker not in (a, b):
                raise ValueError(f"Unknown LoCoMo speaker in {name}")
            lines.append(f"{speaker}: {_text(turn, 'text')}")
        sessions.append((when, lines))
    return a, b, sessions


def _gap_days(gap: str) -> int:
    # The released builder places these vague intervals at the trigger time.
    if gap in {"several months later", "several years later", "several weeks later",
               "a couple of months later", "a few weeks later"}:
        return 0
    words = "one two three four five six seven eight nine ten eleven twelve".split()
    counts = {word: i for i, word in enumerate(words, 1)}
    counts.update(a=1, an=1)
    match = re.search(r"\b([a-z]+|\d+)\s+(week|month|year)s?\b", gap)
    if not match or (match[1] not in counts and not match[1].isdecimal()):
        raise ValueError(f"Unexpected LoCoMo-Plus interval {gap!r}")
    count = counts.get(match[1]) or int(match[1])
    return count * {"week": 7, "month": 30, "year": 365}[match[2]]


def load(path: Path) -> Iterator[Case]:
    """Read locomo_plus.json and the sibling locomo10.json in release order."""
    rows = _rows(path)
    histories = [_history(item) for item in _rows(path.with_name("locomo10.json"))]
    for i, row in enumerate(rows):
        a, b, sessions = histories[i % len(histories)]
        # The release uses real newlines, literal \n and spaces between A and B.
        raw = _text(row, "cue_dialogue").replace("\\n", "\n")
        cue = re.fullmatch(r"A:\s*(\S.*?)\s+B:\s*(\S.*)", raw)
        prompt = _text(row, "trigger_query").replace("\\n", "\n")
        trigger = re.fullmatch(r"A:\s*(\S.*)", prompt)
        relation = _text(row, "relation_type")
        if (not cue or not trigger or relation not in {"causal", "goal", "state", "value"}
                or any(re.search(r"\b[AB]:", s) for s in (*cue.groups(), trigger[1]))):
            raise ValueError(f"Invalid LoCoMo-Plus cue, trigger or relation at row {i + 1}")

        # A tie follows the original session and precedes the trigger.
        days = _gap_days(_text(row, "time_gap").lower())
        trigger_time = sessions[-1][0] + timedelta(days=7)
        before = sum(len(lines) for date, lines in sessions if (trigger_time - date).days >= days)
        records = [line for _, lines in sessions for line in lines]
        position = "adjacent" if before == len(records) else "interrupted"
        pair = [f"{a}: {cue[1]}", f"{b}: {cue[2]}"]
        question = f"{a}: {trigger[1]}"
        if any(line in records for line in pair) or question in pair or question in records:
            raise ValueError(f"Duplicate cue or exposed trigger at LoCoMo-Plus row {i + 1}")
        records[before:before] = pair
        support = (before + 1, before + 2)
        query = Query(question, len(records), support, None, f"{relation}-{position}")
        yield Case(f"locomoplus-{i + 1:04d}", tuple(records), (query,))
