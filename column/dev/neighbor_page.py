"""Print an offline walkthrough. All predictions and counts come from LocalRule."""

import json
import operator
from pathlib import Path

from neighbor_cells import LocalRule


TILES = ((1, 0, 0, 1), (0, 1, 1, 0))
STRIP = [0, 0, 1, 1, 0]
SEED = [0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1]


def example(rule):
    # Simulator supplies only neighboring rows of pixels. No rule enters LocalRule.
    def actual(row):
        return [int(rule(a, b)) for a, b in zip(row, row[1:])]

    model = LocalRule()
    model.observe([TILES[i] for i in STRIP], [TILES[i] for i in actual(STRIP)])
    rows = [[model.encode(TILES[i]) for i in SEED]]
    check = SEED
    errors = 0
    while len(rows[-1]) > 1:
        rows.append(model.predict(rows[-1]))
        check = actual(check)
        errors += sum(model.decode(i) != TILES[b] for i, b in zip(rows[-1], check, strict=True))

    def restoration(revealed, gap=False, contradiction=False):
        known = [v if i in revealed else None for i, v in enumerate(rows[0])]
        below = rows[1].copy()
        if gap:
            below[len(below) // 2] = None
        if contradiction:
            below[0] = 1 - below[0]
        n, counts = model.complete(known, below)
        return dict(known=known, below=below, count=n, marginals=counts)

    return dict(tiles=model.centers, lesson=[STRIP, actual(STRIP)], rows=rows, errors=errors,
                rules=[[a, b, y] for (a, b), y in sorted(model.edges.items())],
                one=[restoration([i]) for i in range(len(SEED))],
                gap=[restoration([i], gap=True) for i in range(len(SEED))],
                none=restoration([]), conflict=restoration([0, 1], contradiction=True))


if __name__ == "__main__":
    examples = {"XOR": example(operator.xor), "XNOR": example(operator.eq),
                "AND": example(operator.and_), "OR": example(operator.or_)}
    template = Path(__file__).with_name("neighbor_page.html.in").read_text(encoding="utf-8")
    print(template.replace("__EXAMPLES__", json.dumps(examples, separators=(",", ":"))))
