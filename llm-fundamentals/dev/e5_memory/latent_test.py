"""F625. CPU diagnostics on unseen articles, separate from retrieval scoring.

Predict in document order from four visible paragraphs. Measure geometry on
the three similarity-ordered retrieval archives using F620's matched paths.
The auxiliary predictors never take part in constructing those archives.
"""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import torch

from .audit import require, save
from .geometry import archives, centered, paths, spectrum
from .latent_context import audit_contexts, contexts
from .route_learn import dataset


ARMS = ("A", "C", "H", "L", "J", "S", "R")
TRAINED = ("J", "S", "R")
ASSIGNMENTS = np.array(list(permutations(range(4))))


def norms(vectors):
    length = np.sqrt(np.einsum("...d,...d->...", vectors, vectors, dtype=np.float64))
    require(np.all(np.abs(length-1) < 1e-5), "non-unit or non-finite vector")
    return dict(norm_min=float(length.min()), norm_max=float(length.max()))


def normalize(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    require(np.all(np.isfinite(length) & (length > 1e-12)), "invalid centered direction")
    return x / length


def scores(predicted, targets, labels):
    """Average slot cosines within each context before comparing target choices."""
    n = len(labels)
    require(predicted.shape[:2] == (n, 4) and targets.shape == (n, 6, predicted.shape[2]),
            "prediction shape")
    limits = norms(predicted)
    dots = np.einsum("nid,njd->nij", predicted, targets, dtype=np.float64)
    gold, displaced = dots[:, :, 4:].mean(1).T
    # A different one-to-one matching is allowed for each context. Reusing one
    # easy target four times would overstate unordered reconstruction.
    matched = dots[:, np.arange(4), ASSIGNMENTS].mean(-1)
    ordered, unordered = matched[:, 0], matched.max(1)

    def summary(ix):
        delta = gold[ix] - displaced[ix]
        return dict(n=len(delta), true=float(gold[ix].mean()),
                    displaced=float(displaced[ix].mean()), gap=float(delta.mean()),
                    wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                    ordered=float(ordered[ix].mean()), unordered=float(unordered[ix].mean()))

    by_article = {str(a): summary(labels == a) for a in np.unique(labels)}
    return dict(**summary(slice(None)), **limits, by_article=by_article)


def encode(models, ordered):
    """Validate the three levels and verify the exact hybrid identities."""
    before = ordered.copy()
    stacks = {}
    for arm in ARMS:
        stages = models[arm](ordered)
        require(len(stages) == 3 and np.array_equal(ordered, before), (arm, "changed input"))
        for depth, v in enumerate(stages, 1):
            width = 2**depth
            require(v.shape == ((len(ordered)+width-1)//width, ordered.shape[1]),
                    (arm, depth, "summary shape"))
            norms(v)
        stacks[arm] = stages
    for i, source in enumerate(("C", "C", "A")):
        require(np.array_equal(stacks["H"][i], stacks[source][i]), (i, "hybrid stage"))
    return stacks


@torch.inference_mode()
def predict(models, heads, x, rows, center, labels):
    # Four contiguous leaves per example. At merge two each summary has one
    # context. Ignore merge three, which can combine adjacent examples.
    ordered = x[rows[:, :4]].reshape(-1, x.shape[1])
    stacks = encode(models, ordered)
    targets = normalize(x[rows] - center)
    norms(targets)
    report = {}
    for arm in ARMS:
        quartet = stacks[arm][1]
        direct = normalize(quartet - center)
        slots = np.broadcast_to(direct[:, None, :], (len(rows), 4, x.shape[1]))
        report[arm] = dict(direct=scores(slots, targets, labels), quartet=norms(quartet))
        if arm in TRAINED:
            head = heads[arm]
            require(not head.training and torch.equal(head.center, torch.from_numpy(center)),
                    (arm, "training mean or eval mode"))
            prediction = head(torch.from_numpy(quartet)).numpy()
            report[arm]["head"] = scores(prediction, targets, labels)
    require(report["H"]["direct"] == report["C"]["direct"], "hybrid context parity")
    return report


def pooled(groups):
    """Pool scatter after centering within each archive, as in F620."""
    z = np.concatenate(groups)
    gram = z @ z.T
    result = spectrum(gram, len(z))
    spread = result.pop("energy")
    require(abs(spread - np.square(z).sum()/len(z)) < 1e-10, "spread check")
    if result["rank"] is not None:
        rank = np.trace(gram)**2 / np.square(gram).sum()
        require(abs(rank - result["rank"]) < 1e-8, "participation rank check")
    return dict(spread=spread, **result)


def geometry(models, test):
    """Sample the same 128 octets per archive at all depths, for all arms."""
    trees, samples, counts = [], [], []
    for key, ordered, q, _, _, _ in archives(test):
        tree = encode(models, ordered)
        tree["raw"] = [ordered]
        trees.append(tree)
        samples.append(paths(key, len(ordered)))
        counts.append(len(q))
    require(counts == [3243, 3278, 1918] and
            all(len(first) == len(other) == 128 and np.array_equal(first//8, other//8)
                for first, other in samples), "held-out archive coverage")

    def stage(arm, depth):
        matrices = [tree[arm][max(0, depth-1)] for tree in trees]
        def draw(i):
            return pooled([centered(v[p[i] // (2**depth)].astype(np.float64))
                           for v, p in zip(matrices, samples, strict=True)])
        first = draw(0)
        second = first if depth == 3 else draw(1)
        return dict(depth=depth, **first, second=second, **norms(np.concatenate(matrices)))

    result = {a: [stage(a, depth) for depth in (1, 2, 3)] for a in ARMS}
    return stage("raw", 0), result


def run(work, out):
    from .latent_fit import predictor
    from .latent_open import models

    path = out/"latent.json"
    require(not path.exists(), "fresh latent diagnostic output required")
    torch.set_num_threads(1)
    rows = contexts(work, "test")
    require(audit_contexts(work, "test", rows) == 1693, "held-out contexts")
    test = dataset(work, "test")
    x, q, pos = test
    with np.load(work/"test.npz") as data:
        owners = data["article"]
    require((len(x), len(q), len(np.unique(owners[pos]))) == (2654, 8439, 44),
            "held-out split")
    labels = owners[rows[:, 4]]
    require(np.all(owners[rows] == labels[:, None]), "mixed articles")
    train, _, _ = dataset(work, "train")
    center = train.mean(0, dtype=np.float64).astype(np.float32)
    encoders = models(out)
    require(set(encoders) == set(ARMS), "unexpected models")
    heads = {arm: predictor(out, arm) for arm in TRAINED}
    results = predict(encoders, heads, x, rows, center, labels)
    raw, summaries = geometry(encoders, test)
    for arm, row in results.items():
        row["geometry"] = summaries[arm]
        metric = row.get("head", row["direct"])
        print(arm, "true", metric["true"], "displaced", metric["displaced"],
              "ordered", metric["ordered"], "unordered", metric["unordered"],
              "ranks", [g["rank"] for g in row["geometry"]], flush=True)
    save(path, dict(contexts=len(rows), articles=len(np.unique(labels)),
                    archives=3, paths=384, raw=raw, arms=results))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m e5_memory.latent_test WORK OUT")
    run(*map(Path, sys.argv[1:]))
