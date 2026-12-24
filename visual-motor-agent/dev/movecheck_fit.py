"""Task 00427. Fit linear diagnostics offline. The world model is never loaded here."""
import argparse
import json
from pathlib import Path

import numpy as np

from command_train import checked
import cursor_world as world
from folio_eval import archive
from movecheck import CODES, FULL, SCHEDULE, SOURCE, STAGES, TEST
from priming_audit import require
from ratecontrol import manifest
from stream_live import save

NULLS = 32
RIDGE = 0.001


def targets(labels):
    y = np.eye(4, dtype=np.float64)[labels]
    require(np.all(y.sum(0) == len(y)/4), "Expected a balanced probe fit")
    rng = np.random.default_rng(42702)
    return np.column_stack([y, *[y[rng.permutation(len(y))] for _ in range(NULLS)]])


def fit(train, y):
    """Solve in sample space. Return a single affine mapping including the intercept."""
    x = train.astype(np.float64)
    center = x.mean(0)
    x -= center
    energy = np.square(x).sum()
    gram = x @ x.T
    gram.flat[::len(x)+1] += RIDGE*energy if energy else 1.
    weights = x.T @ np.linalg.solve(gram, y-0.25)
    return np.vstack((weights, 0.25-center@weights))


def predict(inputs, weights):
    """One direction per example and head. Argmax resolves exact ties in UDLR order."""
    scores = inputs.astype(np.float64) @ weights[:-1] + weights[-1]
    require(np.isfinite(scores).all(), "Nonfinite direction scores")
    return scores.reshape(len(inputs), -1, 4).argmax(2).T.astype(np.uint8)


def metric(pairs, labels, pred):
    table = np.zeros((4, 6), np.int64)
    np.add.at(table, (labels, pred), 1)
    denom = table.sum(1)
    require(np.all(denom > 0), "Missing test direction")
    correct = table.diagonal()
    closer = sum(world.distance(world.move(int(c), CODES[p]), int(t))
                 < world.distance(int(c), int(t)) for (c, t), p in zip(pairs, pred, strict=True))
    return dict(correct=int(correct.sum()), closer=int(closer),
                balanced=float(100*(correct/denom).mean()), confusion=table.tolist())


def balanced_null(truth, predictions):
    recalls = [(predictions[:, truth == i] == i).mean(1) for i in range(4)]
    return 100*np.mean(recalls, axis=0)


def gates(rows):
    def balanced_at(t, kind):
        return rows[str(t)]["features"]["L6"][kind]["balanced"]
    held = balanced_at(300000, "locked")
    new = balanced_at(300000, "refit")
    vision = rows["300000"]["features"]["vision"]["refit"]["balanced"]
    shuffled = rows["300000"]["features"]["L6"]["null_max"]
    return dict(locked_useful=(held >= 80 and held >= balanced_at(100000, "locked")-10
                               and held >= balanced_at(0, "locked")+10),
                refit_advantage=(new >= max(vision, balanced_at(0, "refit"))+10 and new > shuffled))


def run(out, parent):
    files = manifest(parent, SOURCE)
    old = json.loads(checked(parent, files, "summary.json").read_text())
    with np.load(out/"boards.npz", allow_pickle=False) as f:
        pairs, labels = f["pairs"], f["labels"]
    require(pairs.shape == (408, 2) and labels.shape == (408,) and labels.max() < 4,
            "Bad inputs")
    held, truth = pairs[:TEST], labels[:TEST]
    y = targets(labels[TEST:])
    (out/"probes").mkdir(exist_ok=True)
    results, decisions = {}, {}
    for arm, ticks in SCHEDULE.items():
        rows, locked = {}, {}
        # At 100k fit one head on the 228 training boards. Reuse it without recentering.
        for t in (100000, *(k for k in ticks if k != 100000)):
            filename = f"{arm}_{t}.npz"
            with np.load(out/"features"/filename, allow_pickle=False) as f:
                data = dict(f)
            native = metric(held, truth, data["native"][:TEST])
            baseline = old["arms"][arm]["scores"][str(t)]["held"]
            require(native["correct"] == baseline["teacher"] and native["closer"] == baseline["closer"],
                    "Native first move differs from vm-00411")
            features, arrays = {}, {}
            for name in STAGES:
                x = data[name]
                coeff = fit(x[TEST:], y)
                current = coeff[:, :4].copy()
                if t == 100000:
                    locked[name] = current
                all_pred = predict(x[:TEST], coeff)
                original = predict(x[:TEST], locked[name])[0]
                nulls = balanced_null(truth, all_pred[1:])
                arrays["weights_"+name] = current
                arrays["pred_"+name] = np.stack((all_pred[0], original))
                arrays["null_"+name] = all_pred[1:]
                features[name] = dict(refit=metric(held, truth, all_pred[0]),
                                      locked=metric(held, truth, original),
                                      null_mean=float(nulls.mean()), null_max=float(nulls.max()))
                if t == 100000:
                    require(np.array_equal(all_pred[0], original), "Different locked start")
            save(out/"probes"/filename, arrays)
            rows[str(t)] = dict(native=native, hits=baseline["hit"], features=features)
            print(arm, t, "first move, locked, refit and clicks",
                  native["balanced"], features["L6"]["locked"]["balanced"],
                  features["L6"]["refit"]["balanced"], baseline["hit"], flush=True)
        results[arm] = {str(t): rows[str(t)] for t in ticks}
        if arm in FULL:
            decisions[arm] = gates(rows)
    archive(out/"summary.json", dict(number=412, arms=results, decisions=decisions), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
