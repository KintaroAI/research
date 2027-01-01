"""Small adapters. Only the evaluator knows which records constitute evidence."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import random

from reading_book import append, enable, retrieve
from reading_index import Library, MAX_TEXT


def chunks(record):
    for start in range(0, len(record), MAX_TEXT):
        chunk = record[start:start+MAX_TEXT]
        if chunk.strip():
            yield chunk


class Journal:
    """Unhinted lexical shortlist from ./memory. No notes, name options or fact keys."""

    def __init__(self, work, mode):
        self.db = Library(work / "archive.sqlite", create=True)
        self.mode = mode
        self.owner = [0]
        if mode != "newest":
            enable(self.db)

    def observe(self, record):
        # Batch observations between requests. The evaluator flushes before reading.
        if not self.db.db.in_transaction:
            self.db.db.execute("BEGIN")
        number = self.owner[-1] + 1
        for chunk in chunks(record):
            append(self.db, chunk)
            self.owner.append(number)

    def flush(self):
        self.db.db.commit()

    def ask(self, question, k):
        # Fetch the maximum shortlist so repeated chunks cannot get extra votes.
        trace = retrieve(self.db, question, k=32, mode=self.mode)
        ranking = list(dict.fromkeys(self.owner[h["stamp"]] for h in trace["hits"]))
        return dict(ranking=ranking[:k], candidates=len(trace["candidates"]), reads=trace["reads"])

    def close(self):
        self.db.db.close()


class Blind:
    def __init__(self, mode, seed):
        self.size = 0
        self.mode = mode
        self.rng = random.Random(seed)

    def observe(self, record):
        self.size += 1

    def ask(self, question, k):
        count = min(k, self.size)
        if self.mode == "recent":
            hits = list(range(self.size, self.size-count, -1))
        elif self.mode == "random":
            hits = self.rng.sample(range(1, self.size+1), count)
        else:
            hits = []
        return dict(ranking=hits)


def module(path):
    """Load only an explicitly requested, trusted Python file."""
    path = Path(path).expanduser().resolve()
    if path.suffix != ".py" or not path.is_file():
        raise ValueError(f"expected a built-in name or a local .py file, got {path}")
    import sys
    name = f"_memory_plugin_{path.stem}_{len(sys.modules)}"
    spec = importlib.util.spec_from_file_location(name, path)
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[name] = plugin
    spec.loader.exec_module(plugin)
    return plugin


def system(name, seed):
    if name in {"notebook", "newest", "spaced"}:
        mode = "pairs" if name == "notebook" else name
        return lambda work: Journal(work, mode)
    if name in {"recent", "random", "empty", "oracle"}:
        seeds = random.Random(seed)
        return lambda work: Blind(name, seeds.getrandbits(64))
    return module(name).create


def reader(name):
    if name is None:
        return None
    if name == "qwen":
        from .qwen import answer
        return answer
    return module(name).answer
