"""Bounded reads from the F603 journal. No model or evaluator dependencies."""
from __future__ import annotations

from dataclasses import dataclass
import random

from continuous import Hit, Journal

FINISH = "finish"
LETTERS = "ABCDEFGH"


def caption(hit: Hit):
    """Render the returned summary, never its original source text."""
    _, kind, name, *rest = hit.key
    if kind == "transfer":
        topic = f"Round {rest[0]} of the {name} box"
    elif kind == "visit":
        topic = f"Current city of {name}"
    else:
        topic = f"Location of the {name}"
    if hit.status == "missing":
        return topic + " is missing from the records."
    if hit.status == "conflict":
        return topic + " has conflicting reports."
    if kind == "transfer":
        first, last = (x or "[unreadable]" for x in hit.value)
        return topic + f" changed the owner from {first} to {last}."
    if kind == "contains":
        return f"The {name} has stayed in the {hit.value[0]} box."
    return f"{name} is now in {hit.value[0]}."


def describe(action):
    if action == FINISH:
        return "Finish with the evidence already here."
    kind, value = action.split(" ", 1)
    if kind == "visit":
        return f"Check which city {value} is in now."
    if kind == "transfer":
        return f"Read the change of ownership in round {value}."
    raise ValueError(action)


@dataclass(frozen=True)
class Request:
    activity: str
    item: str
    question: str
    at: int


class Browsing:
    """One question at a time. Only prompt text crosses into the model."""

    def __init__(self, journal: Journal, query: Request, *, hide_second=False):
        self.store = journal
        self.query = query
        self.hide_second = hide_second
        self.hits = [journal.read([query.activity, "contains", query.item], query.at)]
        self.chosen = []
        self.done = self.hits[0].status != "ok"

    def options(self):
        if self.done or len(self.hits) >= 3:
            return []
        options = [FINISH, "transfer 1", "transfer 2"]
        for h in self.hits:
            if h.key[1] == "transfer" and h.status == "ok":
                for name in h.value:
                    if name and "visit "+name not in options:
                        options.append("visit "+name)
        return [s for s in options if s not in self.chosen]

    def take(self, action):
        if action not in self.options():
            raise ValueError(f"invalid request {action!r}")
        self.chosen.append(action)
        if action == FINISH:
            self.done = True
            return
        kind, value = action.split(" ",1)
        if kind == "visit":
            key = (self.query.activity, "visit", value)
        else:
            key = (self.query.activity, "transfer", self.hits[0].value[0], value)
        hit = self.store.read(key, self.query.at)
        if action == "transfer 2" and self.hide_second:
            # Adverse test only. Charge the complete index traversal. No
            # information about the hidden fact crosses into the prompt.
            hit = Hit(key, self.query.at, "missing", (), (), hit.visits)
        self.hits.append(hit)

    def menu(self, seed):
        options = self.options()
        if not options:
            raise ValueError("no further requests")
        random.Random(seed).shuffle(options)
        choices = "\n".join(f"{c}. {describe(o)}" for c,o in zip(LETTERS,options))
        return options, (
            "Choose one operation to answer a question about two rounds of ownership. "
            "Read only evidence you still need. Finish if you have enough, or if a "
            "required report is missing or conflicting.\n"
            f"Question: {self.query.question}\n"
            + "\n".join(map(caption, self.hits))
            + "\n" + choices + "\nReply with only the letter of the operation."
        )

    @property
    def trace(self):
        return [h.trace() for h in self.hits]


def response_prompt(question, hits):
    facts = "\n".join(map(caption, hits)) or "No evidence available."
    return (
        "Use only the following evidence. Reply with just the name or city. "
        "Reply Unknown if necessary evidence is missing, unreadable or conflicting.\n"
        f"{facts}\nQuestion: {question}"
    )


def choose(options, scores):
    if len(options) != len(scores) or not options or len(set(options)) != len(options):
        raise ValueError("invalid menu")
    best = max(scores)
    return options[scores.index(best)] if scores.count(best) == 1 else None
