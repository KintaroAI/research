"""F610. Measure the same shortlist with several budgets for rereading original text."""
from __future__ import annotations

from reading_likelihood import score
from reading_notes import encode, mask, stamp
from reading_panel import NAMES


def policies(items):
    """Cost in token positions includes the repeated cue. Every lookup pays full price."""
    by_note = sorted(items, key=lambda x: x["note"])
    def cost(subset, kind):
        return sum(r[kind + "_width"] for r in subset)
    def open_best(subset):
        return min(subset, key=lambda x: (x["source"], x["rank"]))["stamp"] if subset else None
    def first(subset):
        return subset[0]["stamp"] if subset else None
    notes = cost(items, "note")
    picks = dict(lex=first(items), note=first(by_note), source=open_best(items))
    charges = dict(lex=0, note=notes, source=cost(items, "source"))
    for n in (2,4):
        picks[f"open{n}"] = open_best(by_note[:n])
        charges[f"open{n}"] = notes + cost(by_note[:n], "source")
    picks["lex4"] = open_best(items[:4])
    charges["lex4"] = cost(items[:4], "source")
    spent = count = 0
    for r in items:
        if spent + r["source_width"] > charges["open4"]:
            break
        spent += r["source_width"]
        count += 1
    picks["budget"] = open_best(items[:count])
    charges["budget"] = spent
    return dict(picks=picks, costs=charges, count=count, notes=[v["stamp"] for v in by_note])


def rank(reader, docs, index, notes, rows, pilot):
    """Run separately per cutoff and cue length. Cross-policy deduplication is exact."""
    examples = []
    seen = {}
    sep = len(encode(reader, "\n\n"))
    assert len({r["stage"] for r in rows}) == 1
    for row in rows:
        suffix = encode(reader, mask(row["cue"], NAMES))
        row["suffix"] = suffix
        for key in ("global_search", "book"):
            for j, h in enumerate(row[key]["hits"]):
                i = h["stamp"] - 1
                assert 0 <= i < row["at"]
                doc = docs[i]
                original = mask(doc["body"], NAMES)
                if doc["alt"] is not None:
                    assert mask(doc["alt"], NAMES) == original
                memo = notes[index[i]["masked"]]
                assert stamp(original) == memo["source"]
                h["rank"] = j
                for kind, context in (("note",memo["ids"]), ("source",encode(reader, original))):
                    pair = (tuple(context), tuple(suffix))
                    if pair not in seen:
                        seen[pair] = len(examples)
                        examples.append((context, suffix))
                    h[kind + "_id"] = seen[pair]
                    h[kind + "_width"] = len(context) + sep + len(suffix) - 1
    del seen
    losses, cost = score(reader, examples, pilot)
    for row in rows:
        for key, short in (("global_search","global"), ("book","hint")):
            hits = row[key]["hits"]
            for h in hits:
                for kind in ("note","source"):
                    values = losses[h[kind + "_id"]]
                    assert len(values) == len(row["suffix"])
                    h[kind] = sum(values) / len(values)
            row[short] = policies(hits[:16])
            if short == "global" and row["stage"] == "final":
                row["wide"] = policies(hits)
    data = (dict(context=x, suffix=y, nll=z) for (x,y),z in zip(examples,losses,strict=True))
    return data, cost
