"""F603. Visible event schema and a deterministic interpreter for transfer questions.

Only the former and new owners can come from a model. Nothing here
consults the generator's answers, episode length or the other arms.
"""
import re

from continuous import Journal

QUESTIONS = ("initial", "middle", "current", "city")
TRANSFER = re.compile(r"(\w+) (gave|handed|received|took) the (\w+) box (to|from) (\w+)\.")
VISIT = re.compile(r"(\w+) is in (\w+)\.")
CONTENTS = re.compile(r"The (\w+) box has contained the (\w+) throughout\.")


def literal(text, position=False):
    first, verb, _, _, second = TRANSFER.fullmatch(text).groups()
    return [first, second] if position or verb in ("gave", "handed") else [second, first]


def observe(journal, activity, text, *, step=None, roles=None, writer="literal"):
    """Store a visible contents declaration, visit or numbered handover."""
    visit, contents = VISIT.fullmatch(text), CONTENTS.fullmatch(text)
    if step is None and roles is None:
        if visit:
            person, city = visit.groups()
            return journal.append([activity, "visit", person], [city], text, "visit")
        if contents:
            color, item = contents.groups()
            return journal.append([activity, "contains", item], [color], text, "contains", "report")
    match = TRANSFER.fullmatch(text)
    if not match or type(step) is not int or step not in (1, 2):
        raise ValueError("unrecognized observation or missing transfer round")
    _, verb, color, prep, _ = match.groups()
    if (verb in ("gave", "handed")) != (prep == "to"):
        raise ValueError("unrecognized direction")
    if roles is None:
        if writer != "literal":
            raise ValueError("missing predicted roles")
        roles = literal(text)
    if len(roles) != 2:
        raise ValueError("two role fields required")
    return journal.append([activity, "transfer", color, str(step)], roles, text, writer, "report")


class _Request(Exception):
    pass


def answer(journal, activity, item, ask, at=None, *, stale=False, by_color=False):
    """Resolve only required links. A city address is the predicted first owner."""
    if ask not in QUESTIONS:
        raise ValueError(ask)
    at = journal.clock if at is None else at
    trace = []

    def find(*fields, cutoff=at):
        hit = journal.read([activity, *fields], cutoff)
        trace.append(hit.trace())
        if hit.status != "ok":
            raise _Request(hit.status + "-" + fields[0])
        return hit.value

    def owner(step, role):
        value = find("transfer", color, str(step))[role]
        if not value:
            raise _Request("unreadable-role")
        return value

    try:
        if by_color:
            color = item
        else:
            color, = find("contains", item)
        if ask in ("initial", "city"):
            result = owner(1, 0)
            if ask == "city":
                person = result
                result, = find("visit", person)
                if stale:
                    result, = find("visit", person, cutoff=trace[-1]["stamps"][0]-1)
        elif ask == "middle":
            result = owner(1, 1)
            if result != owner(2, 0):
                raise _Request("conflict-handoff")
        else:
            result = owner(2, 1)
        return dict(status="ok", answer=result, trace=trace)
    except _Request as request:
        return dict(status=str(request), answer=None, trace=trace)


def proof(a):
    return [i for read in a["trace"] for i in read["stamps"]]


def semantic(a):
    """The AVL shape can change over time. A past proof must not."""
    return dict(a, trace=[{k: v for k, v in t.items() if k != "visits"} for t in a["trace"]])
