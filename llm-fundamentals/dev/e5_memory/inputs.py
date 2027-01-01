"""One common open workload for F612 and F613."""
from memory_eval import probes, public, nolima


def cases(root):
    for family in probes.FAMILIES:
        for size in (16, 256, 4096):
            for case in probes.build(family, size, 610):
                yield "local", family, case
    for dataset, _, case in public.cases(root):
        yield "public", dataset, case
    for case in nolima.load(root / "nolima", fixed=True):
        yield "fixed", "nolima-fixed", case


def damaged(root):
    rows = list(nolima.load(root / "nolima", fixed=True))
    for size in (16, 256):
        group = [x for x in rows if len(x.records) == size]
        if len(group) != 58:
            raise ValueError("expected 58 template variants")
        for i, case in enumerate(group):
            other = group[(i+29) % len(group)]
            def family(c):
                return c.id.split("-")[2].removesuffix("Inv")
            if family(case) == family(other) or case.queries[0].text == other.queries[0].text:
                raise ValueError("ineffective cue swap")
            yield case, other.queries[0].text
