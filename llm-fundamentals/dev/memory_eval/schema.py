"""Evaluation-only types. A system receives strings, never a Case or a Query."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path


def text(x):
    return isinstance(x, str) and bool(x.strip()) and "\0" not in x


def positions(items, at, k):
    if (not isinstance(items, (tuple, list)) or len(items) > k
            or any(type(p) is not int or not 1 <= p <= at for p in items)
            or len(set(items)) != len(items)):
        raise ValueError(f"expected at most {k} unique record positions in 1..{at}")


@dataclass(frozen=True)
class Query:
    text: str
    at: int
    support: tuple[int, ...] | None   # None ungraded, () no supporting evidence
    answers: tuple[str, ...] | None   # None ungraded, () must abstain
    group: str

    def __post_init__(self):
        if type(self.at) is not int or self.at < 0 or not text(self.text) or not text(self.group):
            raise ValueError("invalid query, group or cutoff")
        if self.support is not None:
            positions(self.support, self.at, self.at)
        if self.answers is not None:
            if not isinstance(self.answers, tuple) or not all(map(text, self.answers)):
                raise ValueError("expected a tuple of nonempty answer strings")
            if self.support is not None and bool(self.answers) != bool(self.support):
                raise ValueError("inconsistent abstention labels")


@dataclass(frozen=True)
class Case:
    id: str
    records: tuple[str, ...]
    queries: tuple[Query, ...]

    def __post_init__(self):
        if not text(self.id) or not isinstance(self.records, tuple) or not all(map(text, self.records)):
            raise ValueError("invalid case identifier or observation")
        if not isinstance(self.queries, tuple) or not self.queries:
            raise ValueError("each case needs queries")
        last = 0
        for q in self.queries:
            if not isinstance(q, Query) or not last <= q.at <= len(self.records):
                raise ValueError("queries must follow the observation clock")
            last = q.at

    def digest(self):
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode()).hexdigest()


def load(path: Path):
    """Custom open JSONL. Require both label fields, even when explicitly null."""
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                item = json.loads(line)
                if set(item) != {"id", "records", "queries"} or not isinstance(item["records"], list):
                    raise ValueError("expected id, records array and queries")
                for q in item["queries"]:
                    for name in ("answers", "support"):
                        if q[name] is not None:
                            if not isinstance(q[name], list):
                                raise ValueError(f"expected array or null for {name}")
                            q[name] = tuple(q[name])
                yield Case(item["id"], tuple(item["records"]), tuple(Query(**q) for q in item["queries"]))
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{path}:{number}: {e}") from e
