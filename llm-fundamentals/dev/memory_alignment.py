"""F593 local two-way search with fixed vs best alignment of two blocks."""
import torch

from memory_geometry import FIELDS, alternatives, compare, summarize, unit_vectors


OBJECTIVES = ("paraphrase", "reorder", "verbs", "verbs_reorder")
METHODS = ("writer_aligned", "writer_max", "adapter_aligned", "adapter_max",
           "adapter_mean", "adapter_product")


def choices(source, role, objective):
    """Color order matches across candidates. Only the bindings differ."""
    if objective in ("paraphrase", "reorder"):
        return alternatives(source, role, objective)
    if objective not in ("verbs", "verbs_reorder"):
        raise ValueError(objective)
    same, swapped = alternatives(source, role, "reorder")
    old, new = (" is in ", " lies in ") if role == "left" else (" is with ", " belongs to ")

    def convert(text):
        if objective == "verbs":
            last, first = text[:-1].split(". ")
            text = first + ". " + last + "."
        return text.replace(old, new)

    return convert(same), convert(swapped)


def blocks(x):
    """Normalize each half separately, regardless of relative block magnitude."""
    return unit_vectors(x.reshape(len(x) * 2, -1)).reshape(len(x), 2, -1)


def block_scores(unit, indices):
    """Maximize independently for each candidate before taking a margin."""
    source, same, swapped = (unit[i] for i in indices.T)

    def similarity(candidate):
        return (source * candidate).sum(-1).mean(-1)

    a, b = similarity(same), similarity(swapped)
    c, d = similarity(same.flip(1)), similarity(swapped.flip(1))
    aligned = [dict(same=x, swapped=y, gap=x-y) for x, y in zip(a.tolist(), b.tolist())]
    best = [dict(same=x, swapped=y, gap=x-y, reversed_same=u, reversed_swapped=v)
            for x, y, u, v in zip(torch.maximum(a, c).tolist(), torch.maximum(b, d).tolist(),
                                  c.tolist(), d.tolist())]
    return aligned, best


@torch.no_grad()
def alignment(rows, writer, adapter):
    """Return role/objective counts and per-event F592-style scores without questions."""
    rows = list(rows)
    if not rows:
        raise ValueError("empty panel")
    summary, raw = {}, []
    for role in ("left", "right"):
        sources = sorted({row[role] for row in rows})
        trials = {obj: [(s, *choices(s, role, obj)) for s in sources] for obj in OBJECTIVES}
        texts = sorted({t for triples in trials.values() for triple in triples for t in triple})
        ref = {t: i for i, t in enumerate(texts)}
        roots, exact = writer.encode(texts)
        mapped = adapter(roots.to(writer.device)).to(device="cpu", dtype=torch.float64)
        if (roots.shape != (len(texts), 2, 256) or mapped.shape != (len(texts), 4, 2048)
                or len(exact) != len(texts)):
            raise ValueError("unexpected message or adapter output")
        root_pairs = blocks(roots)
        mapped_pairs = blocks(mapped)
        pooled = unit_vectors(mapped.mean(1))
        # The supervision fixes the order color, value, color, value.
        product = unit_vectors(mapped[:, 0] * mapped[:, 1] + mapped[:, 2] * mapped[:, 3])
        summary[role] = {}
        for obj, triples in trials.items():
            indices = torch.tensor([[ref[t] for t in triple] for triple in triples])
            scores = (*block_scores(root_pairs, indices), *block_scores(mapped_pairs, indices),
                      compare(pooled, indices), compare(product, indices))
            records = []
            for i, triple in enumerate(triples):
                r = dict(role=role, objective=obj, **dict(zip(FIELDS, triple)),
                         exact={f: bool(exact[ref[t]]) for f, t in zip(FIELDS, triple)})
                for method, values in zip(METHODS, scores, strict=True):
                    r[method] = values[i]
                records.append(r)
            summary[role][obj] = summarize(records, METHODS)
            raw.extend(records)
    return summary, raw
