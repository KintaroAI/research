"""Minimal plugin. Reuse or replace either half. See MEMORY_EVAL.md."""
import re


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


class Overlap:
    def __init__(self):
        self.keys = []

    def observe(self, record):
        self.keys.append(words(record))

    def ask(self, question, k):
        cue = words(question)
        scores = [(len(cue & key), i) for i, key in enumerate(self.keys, 1)]
        ranking = [i for score, i in sorted(scores, reverse=True)[:k] if score]
        return dict(ranking=ranking, candidates=len(scores))


def create(work):
    return Overlap()


def answer(question, hits):
    """Copy a value from an exact two-word binding. Only useful on MQAR."""
    for _, record in hits:
        pair = record.split()
        if len(pair) == 2 and pair[0] == question:
            return {"answer": pair[1]}
    return {"answer": None}
