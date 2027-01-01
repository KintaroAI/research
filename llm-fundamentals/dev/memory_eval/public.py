"""Offline reference manifest and controls for the suite's four public adaptations."""
from collections import Counter
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from .metrics import score


FILES = {
    "nolima/needlesets/needle_set.json": "b197f5633668be11aa5855144716b3009d6246c5fb05a508c37db0d08303aa99",
    "nolima/haystack/rand_shuffle/rand_book_1.txt": "1f7bdc697141b888565c851e6c34dbd649aaf580280eae92199561c4f0e93dab",
    "longmemeval/longmemeval_s_cleaned.json": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    "musique/musique_ans_v1.0_dev.jsonl": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
    "locomoplus/locomo_plus.json": "af2fc6e5e0e88735e28d8dd1ef474b718861a73beb21779809e3b9e1a4fe3d23",
    "locomoplus/locomo10.json": "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
}
GROUPS = {
    "nolima": {"onehop": 64, "twohop": 40, "twohop2": 12},
    "longmemeval": {"temporal-reasoning": 127, "multi-session": 121, "knowledge-update": 72,
                    "single-session-user": 64, "single-session-assistant": 56, "abstention": 30,
                    "single-session-preference": 30},
    "musique": {"2-hop": 1252, "3-hop": 760, "4-hop": 405},
    "locomoplus": {"causal-interrupted": 96, "goal-interrupted": 95, "state-interrupted": 93,
                   "value-interrupted": 84, "value-adjacent": 16, "state-adjacent": 7,
                   "causal-adjacent": 5, "goal-adjacent": 5},
}


def verify_files(root):
    for path, expected in FILES.items():
        h = sha256()
        with (root / path).open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f"unexpected data revision for {path}, see MEMORY_EVAL.md")


def cases(root: Path):
    verify_files(root)
    for dataset in GROUPS:
        location = next(key for key in FILES if key.startswith(dataset + "/"))
        path = root / ("nolima" if dataset == "nolima" else location)
        for case in import_module("." + dataset, __package__).load(path):
            yield dataset, len(case.records) if dataset == "nolima" else "mixed", case


def controls(q):
    """Round-trip labels through the scorer. A dropped source must break complete support."""
    if q.support:
        answer = q.answers[0] if q.answers else None
        good = score(q, q.support, {"answer": answer})
        dropped = score(q, q.support[:-1], {"answer": answer})
        wrong = score(q, q.support, {"answer": None})
        if good["all"] != 1 or good["recall"] != 1 or dropped["all"] != 0:
            raise ValueError("failed retrieval control")
        if q.answers and (good["em_all"], dropped["em_all"], wrong["em"]) != (1, 0, 0):
            raise ValueError("failed answer control")
        if q.answers is None and "em" in good:
            raise ValueError("graded an unknown answer")
    elif q.support == () and q.answers == ():
        if (score(q, [], {"answer": None})["abstained"] != 1
                or score(q, [], {"answer": "guess"})["abstained"] != 0):
            raise ValueError("failed refusal control")
    else:
        raise ValueError("unlabelled retrieval task")


def check(root):
    counters = {name: Counter() for name in GROUPS}
    seen = set()
    for name, _, case in cases(root):
        if (name, case.id) in seen or len(case.queries) != 1:
            raise ValueError(f"duplicate public case or unexpected queries for {case.id}")
        seen.add((name, case.id))
        q, = case.queries
        controls(q)
        counters[name][q.group] += 1
    if counters != GROUPS:
        raise ValueError(f"unexpected public groups {counters}")
    print(f"Verified {len(FILES)} files and {len(seen)} public cases with gold and damaged controls.")
