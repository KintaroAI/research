"""F625 held-out SQuAD retrieval and paired article comparisons.

Direct masks refer to merges 1, 2, 3, tested independently. Route masks
follow the actual top-down search. Only the former at depth three with
room for 16 leaf positions determines the primary transfer decision.
"""
import os
from pathlib import Path
import sys

import numpy as np

from .audit import load, require, save
from .middle_transfer import CHECK
from .model import digest
from .repair import reference
from .route_learn import dataset
from .route_transfer import delta
from .trial_transfer import loss_stage, replay, summary, trace, verify_pairs
from .verify_transfer import MASKS


ARMS = ("A", "C", "H", "L", "J", "S", "R")
CONTROLS = ("A", "C", "H", "L")
REQUIRED = ("A", "C", "R", "S")


def parity(data, previous):
    """Compare every saved F621 control array, including ordered upper choices."""
    fields = ["flat"] + [a+"_"+k for a in CONTROLS for k in (*MASKS, "ranking", "top")]
    with np.load(previous/"transfer.npz") as old:
        for key in fields:
            expected = old[key]
            require(data[key].dtype == expected.dtype and np.array_equal(data[key], expected),
                    ("F621 array", key))
    return len(fields)


def checked_delta(labels):
    """Check the F619 article resampling calculation using article multiplicities."""
    ids, group = np.unique(labels, return_inverse=True)
    draws = np.random.default_rng(619).choice(len(ids), size=(20000, len(ids)))
    weights = np.zeros(draws.shape, dtype=np.int64)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    sizes = weights @ np.bincount(group)

    def paired(new, old):
        result = delta(new, old, labels)
        _, gained, lost, kept = np.bincount(old.astype(int)*2+new, minlength=4)
        require((gained, lost, kept, gained-lost) == tuple(result[k] for k in
                ("gained", "lost", "kept", "net")), "paired counts")
        shifts = np.bincount(group[new], minlength=len(ids)) - np.bincount(group[old], minlength=len(ids))
        ci = np.percentile(100*(weights @ shifts)/sizes, [2.5, 97.5])
        require(np.allclose(ci, result["ci95_pp"], rtol=0, atol=1.e-10), "article interval")
        return result

    return paired


def summarize(data, pos, labels, windows, archives):
    report = summary(ARMS, data, pos, labels, windows, archives)
    verify_pairs(report, data, pos, labels)
    paired = checked_delta(labels)
    arms = report["arms"]
    flat = (data["flat"] == pos[:, None]).any(1)
    hits = {a: (data[a+"_ranking"] == pos[:, None]).any(1) for a in ARMS}
    for a in ARMS:
        arms[a]["vs_flat"] = paired(hits[a], flat)
        require(arms[a]["vs_flat"]["kept"] == arms[a]["retained_flat"], (a, "flat retention"))
        if a == "J":
            continue
        pair = paired(hits["J"], hits[a])
        pair["lost_at"] = loss_stage(hits[a], hits["J"], data["J_route"])
        pair["gained_at"] = loss_stage(hits["J"], hits[a], data[a+"_route"])
        pair["peak"] = paired(data["J_route_best"][:, -1], data[a+"_route_best"][:, -1])
        for field in ("direct16", "route"):
            pair[field] = [paired(data["J_"+field][:, i], data[a+"_"+field][:, i]) for i in range(3)]
        # F621 already computes the A and C pairs apart from route intervals.
        name = "vs_"+a
        if name in arms["J"]:
            require(all(pair[k] == v for k, v in arms["J"][name].items()), (a, "F621 pair"))
        arms["J"][name] = pair

    articles = []
    for article in np.unique(labels):
        ix = labels == article
        scores = {a: dict(direct16=data[a+"_direct16"][ix].sum(0).tolist(),
                          route=data[a+"_route"][ix].sum(0).tolist(),
                          complete=int(hits[a][ix].sum())) for a in ARMS}
        articles.append(dict(article=int(article), questions=int(ix.sum()), flat_all=int(flat[ix].sum()),
                             arms=scores))
    report["by_article"] = articles
    report["bootstrap"] = dict(seed=619, draws=20000, unit="article", interval="percentile 95%")
    unseen = {a: arms["J"]["vs_"+a]["direct16"][2] for a in ARMS if a != "J"}
    passed = {a: unseen[a]["ci95_pp"][0] > 0 for a in REQUIRED}
    report["decision"] = dict(metric="direct16", merge=3, candidate="J",
                              required=list(REQUIRED), passed_by_control=passed,
                              passed=all(passed.values()), comparisons=unseen)
    return report


def run(work, out):
    from .latent_open import models

    previous = Path(os.environ["REPAIR_MODELS"])
    require(digest(previous/"transfer_check.json") == CHECK, "F621 transfer revision")
    old = load(previous/"transfer_check.json")
    require(digest(previous/"transfer.npz") == old["transfer_sha256"]
            and digest(work/"test.npz") == old["test_sha256"]
            and digest(work/"manifest.json") == reference()["manifest"], "changed reference or split")
    path = out/"transfer.npz"
    require(not path.exists() and not (out/"transfer.json").exists(), "fresh transfer destination")
    x, q, pos = dataset(work, "test")
    with np.load(work/"test.npz") as z:
        labels = z["article"][pos]
    require((len(x), len(q)) == (2654, 8439) and
            set(labels) == set(np.random.default_rng(619).permutation(442)[398:]), "article coverage")
    builders = models(out)
    require(set(builders) == set(ARMS), "unexpected arms")
    np.savez(path, **trace(builders, x, q, pos))
    with np.load(path) as z:
        data = {key: z[key] for key in z.files}
    controls = parity(data, previous)
    checked = replay(builders, x, q, pos, data)
    counts = checked["questions_per_archive"]
    require(counts == old["questions_per_archive"] == [3243, 3278, 1918]
            and checked["comparisons"] == 240, "archive coverage or work")
    report = summarize(data, pos, labels, len(x), len(counts))
    require(report["flat_all"] == 8154 and report["arms"]["L"]["direct16"][2] == 4973
            and [report["arms"][a]["complete"] for a in CONTROLS] == [7703, 7743, 7888, 7905],
            "F621 reference scores")
    checked.update(reference_arrays=controls, transfer_sha256=digest(path),
                   test_sha256=old["test_sha256"], reference_sha256=old["transfer_sha256"])
    report["replay"] = checked
    save(out/"transfer.json", report)
    for a, r in report["arms"].items():
        print(a, r["direct16"], r["route"], r["complete"], "retained flat", r["retained_flat"],
              flush=True)
    for a, pair in report["decision"]["comparisons"].items():
        print("J vs", a, "third merge net", pair["net"], "95% pp", pair["ci95_pp"], flush=True)
    print("Primary article target met", report["decision"]["passed"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m e5_memory.latent_transfer WORK OUT")
    run(*map(Path, sys.argv[1:]))
