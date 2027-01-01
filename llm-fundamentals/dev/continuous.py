"""A chronological record of observations. One writer, time-travel reads.

Keys and payloads are small tuples of strings. Append a new version for an
update. For accounts of the same incident, combine independent reports by
agreement. Keep at most two witnesses to a conflict in any read result.
The journal retains the originals. All timestamps are observation times.
"""
from __future__ import annotations

from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path

from memory_avl import Archive


def _fields(values, *, key=False):
    if (not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 32 or
            any(type(v) is not str or len(v) > 512 or (key and not v) for v in values)):
        raise ValueError("expected 1 to 32 short string fields")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class Fact:
    stamp: int
    key: tuple[str, ...]
    value: tuple[str, ...]
    text: str
    writer: str
    mode: str

    def dump(self) -> bytes:
        row = [1, self.stamp, self.key, self.value, self.text, self.writer, self.mode]
        return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()

    @classmethod
    def make(cls, stamp, key, value, text, writer, mode):
        if type(stamp) is not int or stamp <= 0:
            raise ValueError("invalid observation time")
        if not isinstance(text, str) or not 0 < len(text) <= 8192:
            raise ValueError("invalid source")
        if not isinstance(writer, str) or not 0 < len(writer) <= 256:
            raise ValueError("invalid writer")
        if mode not in ("update", "report"):
            raise ValueError("use update for a fresh version or report for equal authority")
        return cls(stamp, _fields(key, key=True), _fields(value), text, writer, mode)


@dataclass(frozen=True, slots=True)
class Hit:
    key: tuple[str, ...]
    at: int
    status: str
    value: tuple[str, ...]
    stamps: tuple[int, ...]
    visits: int

    def trace(self):
        return dict(key=list(self.key), at=self.at, status=self.status, value=list(self.value),
                    stamps=list(self.stamps), visits=self.visits)


class Journal:
    """In-memory by default. Use a context manager for a file-backed journal.

    Open once per process. Opening replays the file, never calls a model.
    Writes reach the OS on append. Call sync for an explicit durability point.
    No network coordination, multiple writers or automatic tail repair.
    """

    def __init__(self, path=None, *, readonly=False):
        self.index = Archive()
        self._rows = []
        self._witness = []
        self._stream = None
        self._readonly = readonly
        self._closed = False
        self.bytes = 0
        self.write_visits = 0
        self.max_write_visits = 0
        if path is not None:
            self._stream = Path(path).open("rb" if readonly else "a+b")
            try:
                flag = fcntl.LOCK_SH if readonly else fcntl.LOCK_EX
                fcntl.flock(self._stream, flag | fcntl.LOCK_NB)
                self._stream.seek(0)
                for line in self._stream:
                    if not line.endswith(b"\n"):
                        raise ValueError("truncated last observation")
                    row = json.loads(line)
                    if (not isinstance(row, list) or len(row) != 7 or
                            type(row[0]) is not int or row[0] != 1):
                        raise ValueError("unknown journal format")
                    fact = Fact.make(*row[1:])
                    if fact.stamp != self.clock + 1:
                        raise ValueError("non-contiguous observation times")
                    self._index(fact, len(line))
            except BaseException:
                self.close()
                raise

    @property
    def clock(self):
        return len(self._rows)

    def source(self, stamp):
        if type(stamp) is not int or not 1 <= stamp <= self.clock:
            raise ValueError("no observation at that time")
        return self._rows[stamp - 1]

    def _index(self, fact, size):
        previous = None
        comparisons = 0
        if fact.mode == "report":
            previous = self.index.before(fact.key, self.clock)
            comparisons += self.index.last_visits
        witnesses = (fact.stamp,)
        if previous:
            old = self._witness[previous - 1]
            if len(old) == 2:
                witnesses = old
            elif fact.value != self.source(previous).value:
                witnesses = (previous, fact.stamp)
        self.index.add(fact.key, fact.stamp)
        comparisons += self.index.last_visits
        self._rows.append(fact)
        self._witness.append(witnesses)
        self.write_visits += comparisons
        self.max_write_visits = max(self.max_write_visits, comparisons)
        self.bytes += size

    def append(self, key, value, text, writer, mode="update"):
        if self._readonly or self._closed:
            raise ValueError("journal is not open for writes")
        fact = Fact.make(self.clock + 1, key, value, text, writer, mode)
        line = fact.dump()
        if self._stream:
            try:
                self._stream.write(line)
                self._stream.flush()
            except BaseException:
                self.close()
                raise
        self._index(fact, len(line))
        return fact.stamp

    def read(self, key, at=None):
        at = self.clock if at is None else at
        if type(at) is not int or not 0 <= at <= self.clock:
            raise ValueError("cutoff must be an observed time")
        key = _fields(key, key=True)
        stamp = self.index.before(key, at)
        visits = self.index.last_visits
        if stamp is None:
            return Hit(key, at, "missing", (), (), visits)
        evidence = self._witness[stamp - 1]
        if len(evidence) > 1:
            return Hit(key, at, "conflict", (), evidence, visits)
        return Hit(key, at, "ok", self.source(stamp).value, evidence, visits)

    def sync(self):
        if self._stream and not self._readonly:
            self._stream.flush()
            os.fsync(self._stream.fileno())

    def close(self):
        self._closed = True
        if self._stream:
            self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
