"""F619. Replay held-out SQuAD one question at a time on CPU.

Share frozen inputs, F444 ordering and merger forward passes with the suite
verifier. Reconstruct the archives, full-level sorts and eligible windows
without calling the training partitioner or transfer scorer.
"""
import os
from pathlib import Path
import sys

import numpy as np

from .audit import load, require, save
from .model import digest
from .route_learn import dataset
from .routing import load_merger
from .verify_flat import check
from .verify_route import SYSTEMS, TRAINED, build


SIZE = 1024
MASKS = ("direct", "direct_best", "direct16", "direct16_best", "route", "route_best")


def logs(path, n):
    with np.load(path) as z:
        data = {"flat": z["flat"]}
        for arm in SYSTEMS:
            for suffix in (*MASKS, "ranking"):
                key = arm + "_" + suffix
                data[key] = z[key]
    for key, a in data.items():
        if key == "flat" or key.endswith("_ranking"):
            require(a.shape == (n, 4) and a.dtype == np.int64, (key, "ranking format"))
        else:
            require(a.shape == (n, 3) and a.dtype == np.bool_, (key, "mask format"))
    return data


def descend(order, stack, cue, slots, gold, flat):
    """Keep windows in archive coordinates. A node is eligible as a whole."""
    active = np.ones(SIZE, dtype=bool)
    targets = [gold, flat[0]]
    direct, direct16, route, ties = [], [], [], []
    for width, opened, reads, matrix in zip((8, 4, 2), (32, 16, 8), (128, 64, 32),
                                            reversed(stack), strict=True):
        groups = order.reshape(-1, width * slots)
        dots = np.einsum("ij,j->i", matrix, cue, dtype=np.float64)
        score = dots.reshape(-1, slots).max(axis=1)
        ranked = np.lexsort((groups.min(axis=1), -score))
        ties.append(bool(np.any(np.diff(score[ranked]) == 0)))
        count = opened // slots
        windows = groups[ranked[:count]].ravel()
        direct.append(np.isin(targets, windows))
        direct16.append(np.isin(targets, windows[:16]))

        # Filter the complete sort by ancestry. Check that all siblings are
        # available together, and charge both slots even when one scores lower.
        eligible = active[groups[ranked]]
        require(np.array_equal(eligible.any(1), eligible.all(1)), "partial group")
        candidates = ranked[eligible.all(1)]
        require(len(candidates) * slots == reads, ("eligible comparisons", width))
        active.fill(False)
        active[groups[candidates[:count]]] = True
        route.append(active[targets])

    # The complete level diagnostics are reported from shallow to deep.
    # The conditional route is reported in the actual order of the cuts.
    require(active.sum() == 16, "leaf comparisons")
    masks = (*np.asarray(direct[::-1]).T, *np.asarray(direct16[::-1]).T,
             *np.asarray(route).T)
    return masks, flat[active[flat]][:4], ties


def replay(x, q, pos, mergers, data):
    shuffled = np.random.default_rng(621).permutation(len(x))
    locations = np.argsort(shuffled)[pos]
    # Only distractors wrap. Assign questions from the original permutation.
    archives = np.resize(shuffled, ((len(x)+SIZE-1)//SIZE, SIZE))
    counts = []
    tied = {arm: np.zeros(3, dtype=int) for arm in SYSTEMS}
    flat_ties = 0
    for i, ids in enumerate(archives):
        rows = np.flatnonzero(locations // SIZE == i)
        counts.append(len(rows))
        require(len(rows) and len(np.unique(ids)) == SIZE, (i, "archive membership"))
        spans = [(int(j), int(j)+1) for j in ids]
        keys, _, order, stacks = build(x, spans, mergers)
        order = np.asarray(order)
        for row in rows:
            gold = locations[row] % SIZE
            require(ids[gold] == pos[row], (row, "annotated window"))
            scores = np.einsum("ij,j->i", keys, q[row], dtype=np.float64)
            # Stability breaks ties in the pre-F444 order of this archive.
            flat = np.argsort(-scores, kind="stable")
            flat_ties += int(np.any(np.diff(scores[flat]) == 0))
            require(np.array_equal(ids[flat[:4]], data["flat"][row]), (row, "flat"))
            for arm, stack in stacks.items():
                slots = 2 if arm in ("D0", "D") else 1
                masks, ranking, ties = descend(order, stack, q[row], slots, gold, flat)
                tied[arm] += ties
                for field, mask in zip(MASKS, masks, strict=True):
                    key = arm + "_" + field
                    require(np.array_equal(mask, data[key][row]), (row, key))
                require(np.array_equal(ids[ranking], data[arm+"_ranking"][row]),
                        (row, arm, "ranking"))
        print(f"Verified archive {i+1}/{len(archives)} with {len(rows)} questions", flush=True)
    require(sum(counts) == len(q), "question coverage")

    def hits(ranking):
        return int((ranking == pos[:, None]).any(axis=1).sum())

    arms = {}
    for arm in SYSTEMS:
        totals = {name: data[arm+"_"+name].sum(axis=0).tolist() for name in MASKS}
        arms[arm] = dict(**totals, hits_at_4=hits(data[arm+"_ranking"]),
                         rows_with_node_ties_top_down=tied[arm].tolist())
    return dict(questions=len(q), windows=len(x), questions_per_archive=counts,
                comparisons_per_route=[128, 64, 32, 16], flat_hits_at_4=hits(data["flat"]),
                rows_with_leaf_ties=flat_ties, arms=arms)


def counts(summary, verified, data, pos):
    """Compare all published counts, including paired changes, before signing off.

    Uncertainty intervals are outside this check.
    """
    flat = data["flat"]
    check(summary, dict(questions=len(pos), articles=44, windows=verified["windows"],
          archives=len(verified["questions_per_archive"]), archive_size=SIZE,
          flat_all=verified["flat_hits_at_4"], flat_first=int((flat[:, 0] == pos).sum())),
          "transfer")
    require(summary["arms"].keys() == SYSTEMS.keys(), "reported arms")

    def hits(rankings):
        return {i for i, row in enumerate(rankings) if pos[i] in row}

    flat_hits = hits(flat)
    wins = {arm: hits(data[arm+"_ranking"]) for arm in SYSTEMS}
    for arm, current in wins.items():
        rank = data[arm+"_ranking"]
        ref = "D0" if arm in ("D", "D0") else "A"
        reported = summary["arms"][arm]
        expected = {name: verified["arms"][arm][name] for name in MASKS}
        expected.update(reference=ref, complete=len(current), first=int((rank[:, 0] == pos).sum()),
                        peak=int((rank[:, 0] == flat[:, 0]).sum()),
                        retained_flat=len(current & flat_hits))
        check(reported, expected, arm)
        for name, other in (("vs", wins[ref]), ("vs_A", wins["A"])):
            net = len(current) - len(other)
            check(reported[name], dict(kept=len(current & other), gained=len(current - other),
                  lost=len(other - current), net=net, n=len(pos)), (arm, name))
            require(abs(reported[name]["change_pp"] - 100*net/len(pos)) < 1e-10,
                    (arm, name, "change"))


def run(work, out):
    require(Path(os.environ["ROUTE_MODELS"]).resolve() == out.resolve(), "checkpoint directory")
    training = load(out/"training.json")
    require(training["seed"] == 619 and training["manifest"] == digest(work/"manifest.json"),
            "training inputs")
    x, q, pos = dataset(work, "test")
    require(len(q) == 8439 and pos.shape == (len(q),) and pos.dtype == np.int64,
            "held-out SQuAD questions")
    with np.load(work/"test.npz") as z:
        article = z["article"]
    expected = np.random.default_rng(619).permutation(442)[398:]
    require(article.shape == (len(x),) and set(article[pos]) == set(expected),
            "held-out SQuAD articles")
    path = out/"transfer.npz"
    data = logs(path, len(q))
    mergers = {arm: load_merger(arm) for arm in SYSTEMS if arm != "A"}
    checked = replay(x, q, pos, mergers, data)
    counts(load(out/"transfer.json"), checked, data, pos)
    checked.update(transfer_sha256=digest(path), summary_sha256=digest(out/"transfer.json"),
                   test_sha256=digest(work/"test.npz"),
                   checkpoints={arm: training["arms"][arm]["sha256"] for arm in TRAINED})
    save(out/"transfer_check.json", checked)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m e5_memory.verify_transfer WORK OUT")
    try:
        run(*map(Path, sys.argv[1:]))
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        sys.exit(f"F619 transfer verification failed: {exc}")
