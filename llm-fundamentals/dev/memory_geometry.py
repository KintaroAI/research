"""F592 exploratory cosine matches on independent, question-free records."""
from collections import Counter
from math import fsum
import re

import torch

from memory_audit import PATTERNS, relation


FIELDS = ("source", "same", "swapped")
NEAR = 1e-6  # Descriptive only. Even tiny positive gaps count as strict wins.


def alternatives(source, role, objective):
    """Preserve color order for paraphrase, reverse it for reorder, in BOTH choices."""
    if role == "left":
        mapping = relation(source, PATTERNS["inverse"][0], "c", "o")
        direct, inverse = "The {} box holds the {}.", "The {1} is in the {0} box."
    elif role == "right":
        mapping = relation(source, PATTERNS["inverse"][1], "c", "n")
        direct, inverse = "{1} has the {0} box.", "The {} box is with {}."
    else:
        raise ValueError(role)
    pairs = list(mapping.items())
    if objective == "paraphrase":
        template = direct
    elif objective == "reorder":
        template = inverse
        pairs.reverse()
    else:
        raise ValueError(objective)
    (c, x), (d, y) = pairs
    return (template.format(c, x) + " " + template.format(d, y),
            template.format(c, y) + " " + template.format(d, x))


def word_counts(texts):
    counts = [Counter(re.findall(r"\w+", t.casefold())) for t in texts]
    words = sorted(set().union(*counts))
    return torch.tensor([[c[w] for w in words] for c in counts], dtype=torch.float64)


def unit_vectors(x):
    flat = x.to(device="cpu", dtype=torch.float64).flatten(1)
    norms = torch.linalg.vector_norm(flat, dim=1, keepdim=True)
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise ValueError("undefined cosine")
    return flat / norms


def compare(unit, indices):
    source, same, swapped = (unit[i] for i in indices.T)
    good = (source * same).sum(1).tolist()
    bad = (source * swapped).sum(1).tolist()
    return [dict(same=x, swapped=y, gap=x-y) for x, y in zip(good, bad)]


def summarize(records, representations):
    # Each pair sees identical alternatives. Across its two sources, the
    # correct choice changes. A preference for one candidate cannot win both.
    index = {(r["same"], r["swapped"]): i for i, r in enumerate(records)}
    if len(index) != len(records) or any((y, x) not in index for x, y in index):
        raise ValueError("missing or duplicate assignment in source panel")
    pairs = [(i, index[y, x]) for (x, y), i in index.items() if x < y]
    summary = dict(n=len(records))
    if "exact" in records[0]:
        exact = {f: sum(r["exact"][f] for r in records) for f in FIELDS}
        exact["all"] = sum(all(r["exact"].values()) for r in records)
        summary["exact"] = exact
    for name in representations:
        gaps = [r[name]["gap"] for r in records]
        summary[name] = dict(correct=sum(g > 0 for g in gaps),
                             ties=gaps.count(0.0),
                             near_nonzero=sum(0 < abs(g) <= NEAR for g in gaps),
                             paired=sum(gaps[i] > 0 and gaps[j] > 0 for i, j in pairs),
                             pairs=len(pairs), mean_gap=fsum(gaps) / len(gaps))
    return summary


@torch.no_grad()
def geometry(rows, writer, adapter):
    """Return role/objective counts and per-source comparisons, including decode failures."""
    rows = list(rows)
    if not rows:
        raise ValueError("empty panel")
    summary, raw = {}, []
    for role in ("left", "right"):
        sources = sorted({row[role] for row in rows})
        trials = {objective: [(t, *alternatives(t, role, objective)) for t in sources]
                  for objective in ("paraphrase", "reorder")}
        texts = sorted({t for triples in trials.values() for triple in triples for t in triple})
        ref = {t: i for i, t in enumerate(texts)}
        roots, decoded = writer.encode(texts)
        contents = adapter(roots.to(writer.device))
        if (roots.shape != (len(texts), 2, 256) or contents.shape != (len(texts), 4, 2048)
                or len(decoded) != len(texts)):
            raise ValueError("unexpected message or adapter output")
        vectors = dict(writer=unit_vectors(roots), adapter=unit_vectors(contents),
                       bag=unit_vectors(word_counts(texts)))
        summary[role] = {}
        for objective, triples in trials.items():
            indices = torch.tensor([[ref[t] for t in triple] for triple in triples])
            records = [dict(role=role, objective=objective, **dict(zip(FIELDS, triple)),
                            exact={f: bool(decoded[ref[t]]) for f, t in zip(FIELDS, triple)})
                       for triple in triples]
            for name, unit in vectors.items():
                for r, score in zip(records, compare(unit, indices)):
                    r[name] = score
            summary[role][objective] = summarize(records, vectors)
            raw.extend(records)
    return summary, raw
