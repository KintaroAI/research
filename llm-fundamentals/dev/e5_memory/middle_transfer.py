"""F622. Isolate the final pair selection on F621's held-out article archives.

Each search charges only reachable candidates. Whole-level scans, branch logs,
the reference comparison and the per-question replay are offline diagnostics.
"""
from pathlib import Path
import sys

import numpy as np

from .audit import load, require, save
from .middle import ARMS, builders, prior
from .model import digest
from .repair import reference
from .route_learn import dataset, partition, SIZE
from .route_transfer import best, consider
from .routing import SEED
from .trial_transfer import READS, summary, verify_pairs
from .verify_route import build
from .verify_transfer import descend, MASKS


CHECK = "dfa6736efc4a4a83fe48bfb6617e0d268009e1c83f48deebc70f9c0db50a6303"
STAGES = ("top", "middle", "pair")


def branches(stack, order, queries):
    """Log ordered IDs in similarity order, with ties resolved in archive order."""
    chosen = {}
    eligible = np.broadcast_to(np.arange(SIZE//8), (len(queries), SIZE//8))
    for j, stage in enumerate(STAGES):
        width = 8 >> j
        require(eligible.shape[1] == READS[j], (stage, "eligible scores"))
        priority = order.reshape(-1, width).min(1)
        dots = np.einsum("ik,jk->ij", queries, stack[2-j], dtype=np.float64)
        take = best(np.take_along_axis(dots, eligible, axis=1), priority[eligible], 32 >> j)
        ids = np.take_along_axis(eligible, take, axis=1)
        chosen[stage] = ids.astype(np.uint16 if width == 2 else np.uint8)
        eligible = (2*ids[:, :, None] + np.arange(2)).reshape(len(queries), -1)
    require(eligible.shape[1] == READS[-1], "eligible windows")
    return chosen


def trace(models, x, q, pos):
    """Score with F619's batched evaluator and keep exact selections at every cut."""
    archives = partition(x, pos, np.random.default_rng(SEED+2))
    shuffled = np.random.default_rng(SEED+2).permutation(len(x))
    data = {"flat": np.full((len(q), 4), -1, dtype=np.int64)}
    for i, group in enumerate(archives):
        ids = np.take(shuffled, np.arange(i*SIZE, (i+1)*SIZE), mode="wrap")
        inverse = np.full(len(x), -1)
        inverse[ids] = np.arange(SIZE)
        order = inverse[group.ids]
        require(np.array_equal(np.sort(order), np.arange(SIZE)), "archive order")
        leaves = x[group.ids]
        stacks = {a: make(leaves) for a, make in models.items()}
        require(np.array_equal(leaves, x[group.ids]), "mutated inputs")
        require(np.array_equal(stacks["H"][2], stacks["A"][2]), "hybrid top")
        for j, source in enumerate(("A", "H", "H")):
            got, expected = stacks["P"][j], stacks[source][j]
            require(got.dtype == expected.dtype and np.array_equal(got, expected),
                    (i, j, "wrong summary matrix"))
        for start in range(0, len(group.rows), 256):
            rows = group.rows[start:start+256]
            gold = group.pos[start:start+256]
            queries = q[rows]
            fine = np.einsum("ik,jk->ij", queries, leaves, dtype=np.float64)
            flat = best(fine, order, 4)
            data["flat"][rows] = group.ids[flat]
            for a, stack in stacks.items():
                batch = consider(stack, 1, queries, gold, flat[:, 0], order, fine)
                batch["ranking"] = group.ids[batch["ranking"]]
                batch.update(branches(stack, order, queries))
                for suffix, values in batch.items():
                    key = a+"_"+suffix
                    if key not in data:
                        data[key] = np.empty((len(q), values.shape[1]), dtype=values.dtype)
                    data[key][rows] = values
        print("Scored archive", i+1, len(group.rows), "questions", flush=True)
    require((data["flat"] >= 0).all(), "missing flat result")
    return data


def parity(data, previous):
    """Match both F621 controls and pin every unaffected decision for P."""
    fields = ["flat"] + [a+"_"+f for a in ("A", "H") for f in (*MASKS, "ranking", "top")]
    with np.load(previous/"transfer.npz") as old:
        for key in fields:
            require(np.array_equal(data[key], old[key]), ("F621 control", key))
    for key in ("top", "middle", "route", "route_best"):
        width = 2 if key.startswith("route") else None
        require(np.array_equal(data["P_"+key][:, :width], data["H_"+key][:, :width]),
                ("changed earlier selection", key))
    for key in ("direct", "direct_best", "direct16", "direct16_best"):
        expected = np.column_stack((data["A_"+key][:, 0], data["H_"+key][:, 1:]))
        require(np.array_equal(data["P_"+key], expected), ("changed level", key))
    return len(fields)


def replay(models, x, q, pos, data):
    """Rebuild P from the two controls, then filter full sorted levels by parent."""
    shuffled = np.random.default_rng(621).permutation(len(x))
    locations = np.argsort(shuffled)[pos]
    groups = np.resize(shuffled, ((len(x)+SIZE-1)//SIZE, SIZE))
    ties = {a: np.zeros(3, dtype=int) for a in models}
    leaf_ties, counts = 0, []
    for i, ids in enumerate(groups):
        rows = np.flatnonzero(locations//SIZE == i)
        require(len(np.unique(ids)) == SIZE and len(rows), ("membership", i))
        counts.append(len(rows))
        spans = [(int(j), int(j)+1) for j in ids]
        keys, _, order, stack = build(x, spans, {"H": models["H"]})
        stack["P"] = [stack["A"][0], stack["H"][1], stack["A"][2]]
        order = np.asarray(order)
        priority = [order.reshape(-1, width).min(1) for width in (8, 4, 2)]
        for row in rows:
            gold = locations[row] % SIZE
            require(ids[gold] == pos[row], (row, "target"))
            cue = q[row]
            scores = np.einsum("ij,j->i", keys, cue, dtype=np.float64)
            flat = np.argsort(-scores, kind="stable")
            leaf_ties += int(np.any(np.diff(scores[flat]) == 0))
            require(np.array_equal(data["flat"][row], ids[flat[:4]]), (row, "flat"))
            for a, tree in stack.items():
                masks, ranked, tied = descend(order, tree, cue, 1, gold, flat)
                ties[a] += tied
                require(np.array_equal(ids[ranked], data[a+"_ranking"][row]), (row, a, "ranking"))
                for field, mask in zip(MASKS, masks, strict=True):
                    require(np.array_equal(mask, data[a+"_"+field][row]), (row, a, field))
                eligible = np.ones(SIZE//8, dtype=bool)
                for j, stage in enumerate(STAGES):
                    dots = np.einsum("ij,j->i", tree[2-j], cue, dtype=np.float64)
                    full = np.lexsort((priority[j], -dots))
                    chosen = full[eligible[full]][:32 >> j]
                    require(np.array_equal(chosen, data[a+"_"+stage][row]), (row, a, stage))
                    eligible.fill(False)
                    eligible[chosen] = True
                    eligible = np.repeat(eligible, 2)
        print("Replayed archive", i+1, len(rows), "questions", flush=True)
    require(sum(counts) == len(q), "replay coverage")
    return dict(questions_per_archive=counts, rows_with_leaf_ties=leaf_ties,
                rows_with_node_ties_top_down={a: v.tolist() for a, v in ties.items()},
                rankings=len(q)*len(models), hybrid_top_checks=len(q), hybrid_middle_checks=len(q),
                comparisons_per_route=READS, comparisons=sum(READS))


def summarize(data, pos, labels, windows, archives):
    # F621's paired bootstrap and its independent count check use fixed reference
    # names A and C. Bind the second slot to H locally, then restore its name.
    slots = {("C_"+k[2:] if k.startswith("H_") else k): v for k, v in data.items()}
    report = summary(("A", "C", "P"), slots, pos, labels, windows, archives)
    verify_pairs(report, slots, pos, labels)
    arms = report["arms"]
    report["arms"] = dict(A=arms["A"], H=arms["C"], P=arms["P"])
    for result in report["arms"].values():
        result["vs_H"] = result.pop("vs_C")
    return report


def run(work, out):
    previous = prior()
    require(digest(previous/"transfer_check.json") == CHECK, "F621 transfer revision")
    old = load(previous/"transfer_check.json")
    require(digest(previous/"transfer.npz") == old["transfer_sha256"] and
            digest(work/"test.npz") == old["test_sha256"] and
            digest(work/"manifest.json") == reference()["manifest"], "changed reference or split")
    require(not any((out/f).exists() for f in ("transfer.npz", "transfer.json", "transfer_check.json")),
            "fresh transfer destination required")
    x, q, pos = dataset(work, "test")
    with np.load(work/"test.npz") as z:
        labels = z["article"][pos]
    require((len(x), len(q)) == (2654, 8439) and
            set(labels) == set(np.random.default_rng(619).permutation(442)[398:]), "article coverage")
    models = builders()
    require(tuple(models) == tuple(ARMS) == ("A", "H", "P"), "unexpected arms")
    path = out/"transfer.npz"
    np.savez(path, **trace(models, x, q, pos))
    with np.load(path) as z:
        saved = {k: z[k] for k in z.files}
    controls = parity(saved, previous)
    checked = replay(models, x, q, pos, saved)
    require(checked["questions_per_archive"] == old["questions_per_archive"], "archive coverage")
    report = summarize(saved, pos, labels, len(x), len(checked["questions_per_archive"]))
    require([report["arms"][a]["complete"] for a in ("A", "H")] == [7703, 7888],
            "reference scores")
    save(out/"transfer.json", report)
    checked.update(reference_arrays=controls, transfer_sha256=digest(path),
                   summary_sha256=digest(out/"transfer.json"), test_sha256=old["test_sha256"])
    save(out/"transfer_check.json", checked)
    for a, v in report["arms"].items():
        print(a, v["direct16"], v["route"], v["complete"], "vs A", v["vs_A"]["net"],
              "vs H", v["vs_H"]["net"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m e5_memory.middle_transfer WORK OUT")
    run(*map(Path, sys.argv[1:]))
