"""Two independent records. Only strings are passed to the reader."""
from itertools import combinations, product
import random

OBJECTS = "key coin book hat pen ball ring card toy cup bell leaf doll sock drum stone".split()
PEOPLE = "Alice Bob Tom Jane Jack Kate Sam Ben Amy Max Tim John Rose Emma Grace Mark".split()
COLORS = "red blue green yellow white black orange pink".split()
WORDINGS = ("direct", "inverse")


def partition(words, split):
    pairs = list(combinations(words, 2))
    random.Random(590 + ord(words[0][0])).shuffle(pairs)
    return {"train": pairs[:84], "pilot": pairs[84:96], "test": pairs[96:]}[split]


def scenes(split, n=None, seed=590):
    n = n or {"test": 128, "pilot": 32}[split]
    rng = random.Random(seed * 100 + ("train", "pilot", "test").index(split))
    objs, people = partition(OBJECTS, split), partition(PEOPLE, split)
    seen = set()
    while len(seen) < n:
        pair = (rng.choice(objs), rng.choice(people), tuple(sorted(rng.sample(COLORS, 2))))
        if pair in seen:
            continue
        seen.add(pair)
        yield dict(scene=len(seen)-1, objects=rng.sample(pair[0], 2),
                   names=rng.sample(pair[1], 2), colors=rng.sample(pair[2], 2),
                   order_a=rng.randrange(2), order_b=rng.randrange(2))


def facts(scene, a, b, wording):
    # Loop over colors in both records. Clause order differs independently.
    c, o, p = scene["colors"], scene["objects"], scene["names"]
    left = [(c[i], o[i ^ a]) for i in [scene["order_a"], 1-scene["order_a"]]]
    right = [(c[i], p[i ^ b]) for i in [scene["order_b"], 1-scene["order_b"]]]
    if wording == "direct":
        return (" ".join(f"The {x} box holds the {y}." for x, y in left),
                " ".join(f"{y} has the {x} box." for x, y in right))
    if wording == "inverse":
        return (" ".join(f"The {y} is in the {x} box." for x, y in left),
                " ".join(f"The {x} box is with {y}." for x, y in right))
    if wording == "compact":
        return (" ".join(f"{x}: {y}." for x, y in left),
                " ".join(f"{x}: {y}." for x, y in right))
    raise ValueError(wording)


def rows(split, wording, n=None, seed=590):
    for scene in scenes(split, n, seed):
        for q, a, b in product(range(2), repeat=3):
            left, right = facts(scene, a, b, wording)
            yield dict(**scene, wording=wording, q=q, a=a, b=b, left=left, right=right,
                       query=scene["objects"][q], gold=q ^ a ^ b)


def question(obj, explicit):
    hint = ("Match the object to its box, then the box to its owner. " if explicit else "")
    return f"{hint}Who has the {obj}? Reply with just the person's name."


def prompt(r, explicit, arm):
    left, right = r["left"], r["right"]
    if arm == "compact":
        left, right = facts(r, r["a"], r["b"], arm)
    elif arm == "erase_a":
        left = "(unknown)"
    elif arm == "erase_b":
        right = "(unknown)"
    elif arm not in ("full", "copy"):
        raise ValueError(arm)
    cue = ("The correct answer is " + r["names"][r["gold"]] + ".\n") if arm == "copy" else ""
    return f"{left}\n{right}\n{cue}" + question(r["query"], explicit)
