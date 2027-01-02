"""F623. Vary only how many branches survive the first or last cut."""
from pathlib import Path
import sys

import numpy as np

from .audit import require
from .flat import dot, rank
from .middle_open import run
from .pairs import select
from .routing import expand
from .trial_open import History
from .verify_flat import check
from .verify_route import means, STAGES


WIDTHS = {"A": (32, 16, 8), "Early": (40, 16, 8), "Late": (32, 16, 16)}


def builders():
    return dict.fromkeys(WIDTHS, means)


class BudgetHistory(History):
    refs = ("A", "Early")
    mean_pairs = tuple(WIDTHS)
    widths = WIDTHS

    def check_layers(self):
        for arm, stack in self.stacks.items():
            require(all(np.array_equal(a, b) for a, b in zip(stack, self.stacks["A"])),
                    ("changed vectors", arm))

    def check_selections(self, traces, visits, cue):
        """Trace F617 winners on the same prefix in an untimed diagnostic pass."""
        pair, quartet, _ = self.stacks["A"]
        chosen = select(dot(quartet, cue), self.first[1], 16)
        pairs = expand(chosen, len(pair))
        winners = pairs[select(dot(pair[pairs], cue), self.first[0][pairs], 8)]
        ids = self.order[expand(winners, len(self.order))]
        scores = dot(self.keys[ids], cue)
        three = rank(ids, scores, self.owners, 4)
        best = {}
        for i, score in zip(ids, scores):
            address = int(self.owners[i])
            best[address] = max(score, best.get(address, -np.inf))
        tied = {int(i) for i, s in zip(ids, scores) if s == best[self.owners[i]]}

        for arm, t in traces.items():
            choices = expand(np.array(t["top_groups"]), len(quartet))
            keep = choices[select(dot(quartet[choices], cue), self.first[1][choices], 16)]
            t["middle_groups"] = sorted(keep.tolist())
            require(set(self.order[4*j+k] for j in keep for k in range(4)
                        if 4*j+k < len(self.order)) == visits[arm][1], "middle identities")
            t["three_ranking"] = three
            for stage, members in zip(STAGES, visits[arm]):
                t["best_three_"+stage] = sorted({int(self.owners[i]) for i in members & tied})
        require(visits["A"][:2] == visits["Late"][:2] and
                visits["A"][2] <= visits["Late"][2] and visits["A"][0] <= visits["Early"][0],
                "changed unrelated selections")
        require(all(traces["A"][k] == traces["Late"][k] for k in
                    ("top_groups","middle_groups","top_reads","middle_reads","bottom_reads")),
                "changed upstream work")


def parity(row, old):
    check(row, {k:v for k,v in old.items() if k!="arms"}, "F622 question")
    ref, now = (r["arms"]["A"] for r in (old, row))
    check(now, {k:v for k,v in ref.items() if k not in ("retrieval_ms","query_ms","trace")},
          (row["case"], "F622 ranking"))
    check(now["trace"], {k:v for k,v in ref["trace"].items() if not k.startswith("best_H_")},
          (row["case"], "F622 trace"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]), BudgetHistory, parity, builders, ("A",), tuple(WIDTHS))
