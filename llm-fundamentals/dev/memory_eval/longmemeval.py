"""LongMemEval_S cleaned. One independent history and one record per session."""

import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import TextIO

from .schema import Case, Query, text


def _rows(stream: TextIO) -> Iterator[dict]:
    """Decode a JSON array incrementally so a small run can stop after a few rows."""
    decoder = json.JSONDecoder()
    chunk = 1 << 20
    buf = ""

    def peek():
        nonlocal buf
        buf = buf.lstrip()
        while not buf and (more := stream.read(chunk)):
            buf = more.lstrip()
        return buf[:1]

    if peek() != "[":
        raise ValueError("expected a LongMemEval JSON array")
    while True:
        buf = buf[1:]  # opening bracket or comma
        if peek() != "{":
            raise ValueError("expected a LongMemEval question object")
        while True:
            try:
                row, end = decoder.raw_decode(buf)
                break
            except json.JSONDecodeError:
                more = stream.read(max(chunk, len(buf)))
                if not more:
                    raise
                buf += more
        buf = buf[end:]
        separator = peek()
        if separator not in (",", "]"):
            raise ValueError("expected a comma or closing bracket")
        if separator == "]":
            buf = buf[1:]
            if peek():
                raise ValueError("extra data after the LongMemEval array")
            yield row
            return
        yield row


def _day(value):
    # Clocks in the release can run backward within a day, including on query day.
    return datetime.strptime(value, "%Y/%m/%d (%a) %H:%M").date()


def _record(day, turns):
    if not isinstance(turns, list) or not turns:
        raise ValueError("empty or malformed session")
    lines = [day.isoformat()]
    for turn in turns:
        role, content = turn["role"], turn["content"]
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise ValueError("invalid role or message")
        # Never serialize a whole turn. It may include the has_answer label.
        lines.append(f"{role}: {content}")
    if not any(turn["content"].strip() for turn in turns):
        raise ValueError("empty conversation")
    return "\n".join(lines)


def _case(row):
    ids, dates = row["haystack_session_ids"], row["haystack_dates"]
    sessions, gold = row["haystack_sessions"], row["answer_session_ids"]
    if (not all(isinstance(v, list) for v in (ids, dates, sessions, gold))
            or not ids or len(ids) != len(dates) or len(ids) != len(sessions)
            or not all(map(text, ids)) or not all(map(text, gold))):
        raise ValueError("malformed session IDs, timestamps or history")
    days = list(map(_day, dates))
    today = _day(row["question_date"])
    if days != sorted(days) or days[-1] > today:
        raise ValueError("out-of-order or future session day")
    records = tuple(_record(day, turns) for day, turns in zip(days, sessions))
    question, group = row["question"], row["question_type"]
    if not text(question) or not text(group):
        raise ValueError("missing question or type")
    if row["question_id"].endswith("_abs"):
        # These rows still carry answer_session_ids and reference text.
        support, answers, group = (), (), "abstention"
    else:
        # Repeated distractor IDs occur in the release. Keep all observations.
        if not gold or len(set(gold)) != len(gold) or any(ids.count(s) != 1 for s in gold):
            raise ValueError("missing or ambiguous evidence session")
        support = tuple(i for i, sid in enumerate(ids, 1) if sid in gold)
        answer = row["answer"]
        answers = (str(answer) if type(answer) is int else answer,)
    query = Query(f"{today.isoformat()}\n{question}", len(records), support, answers, group)
    return Case(row["question_id"], records, (query,))


def load(path: Path) -> Iterator[Case]:
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, row in enumerate(_rows(stream), 1):
            try:
                qid = row["question_id"]
                if not text(qid) or qid in seen:
                    raise ValueError("missing or duplicate question ID")
                seen.add(qid)
                yield _case(row)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path} row {number}: {exc}") from exc
