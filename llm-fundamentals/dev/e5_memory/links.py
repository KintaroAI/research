"""One fixed E5 ranking and a possible second cue from the first paragraph.
The policies see only ordered source addresses, visible text and query.
"""
import re
import unicodedata

from .audit import require

ARMS = ("Flat", "Question", "Link", "Shift")
STOP = frozenset("the of in on a an to at or by and for is it as from with".split())


def normalize(text):
    return unicodedata.normalize("NFKC", text)


def words(text):
    return " ".join(re.findall(r"[^\W_]+", normalize(text).casefold()))


def title_key(title):
    name = words(re.sub(r"\s*\([^()]*\)\s*$", "", normalize(title)))
    return name if any(len(w) > 1 and w not in STOP for w in name.split()) else ""


def prepare(records, titled=True):
    headers = [r.partition("\n") for r in records] if titled else [("", "", r) for r in records]
    return [(title_key(head), body) if sep else ("", r)
            for r, (head, sep, body) in zip(records, headers)]


def promote(order, picks):
    used = set(picks)
    return [order[0]] + (picks + [x for x in order[1:] if x not in used])[:3]


def shift(order, eligible, selected):
    """Keep all selected incumbents including their slots. Rotate outside flags."""
    incumbents = set(order[:4])
    outside = [x for x in eligible if x not in incumbents]
    picked = set(selected) - incumbents
    require(picked.issubset(outside), "outsider pool")
    rotated = sorted((i+len(outside)//2) % len(outside)
                     for i, address in enumerate(outside) if address in picked)
    replacements = iter(outside[i] for i in rotated)
    return [next(replacements) if address in picked else address for address in selected]


def choose(prepared, question, order):
    anchor, body = prepared[order[0]-1]
    seen = {anchor, ""}
    prefix = " " + words(question) + " "
    source = " " + words(body) + " "
    eligible, asked, linked = [], [], []
    for address in order[1:]:
        name = prepared[address-1][0]
        if name not in seen:
            seen.add(name)
            eligible.append(address)
            key = " " + name + " "
            in_question, in_anchor = key in prefix, key in source
            if in_question:
                asked.append(address)
            elif in_anchor:
                linked.append(address)
    link = promote(order, linked)
    ranking = dict(Flat=order[:4], Question=promote(order, asked),
                   Link=link, Shift=shift(order, eligible, link))
    return dict(eligible=eligible, asked=asked, linked=linked, ranking=ranking)
