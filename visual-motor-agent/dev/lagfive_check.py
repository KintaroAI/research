"""Task 00405. Verify the immediate and delayed suppliers on the fixed training logs."""
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np


ISSUE = range(24, 48000, 8)
ARMS = ("Greedy", "Quarter")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified(base, experiment, filename, inputs):
    key = f"exp_{experiment:05d}/{filename}"
    root = base/f"exp_{experiment:05d}"
    entries = [s.split(maxsplit=1) for s in (root/"SHA256RESULT").read_text().splitlines()]
    expected = [digest for digest, path in entries if path == filename]
    data = (base/key).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    require(expected == [digest], f"Missing, duplicate or altered input {key}")
    inputs[key] = digest
    return np.load(BytesIO(data), allow_pickle=False)


def decisions(scores, arm):
    """Recover every original writer, keyed by the tick when the evidence arrived."""
    require(scores.dtype == np.float32 and scores.shape == (len(ISSUE), 5, 2)
            and np.isfinite(scores).all() and (scores >= 0).all(), "Invalid scored forecasts")
    winner = None
    history = {}
    for t, row in zip(ISSUE, scores, strict=True):
        errors = [float(latent+pixel) for latent, pixel in row]
        best = min(range(5), key=errors.__getitem__)
        if (winner is None or arm == "Greedy"
                or 4*errors[best] < 3*errors[winner]):
            winner = best
        history[t+8] = winner
    return history


def verify_schedule(log, row):
    arm = row["arm"]
    scores = log["scores"]
    history = decisions(scores, arm)
    # Each block is observed in order under both clocks, so the same succession
    # of winners applies. At issue t, evidence through t or t-8 is available.
    immediate = [history.get(t, 0) for t in ISSUE]
    delayed = [history.get(t-8, 0) for t in ISSUE]
    require(row["immediate"] == immediate and row["delayed"] == delayed,
            f"{arm} supplier sequence")
    changes = [sum(a != b for a, b in zip(ids, ids[1:])) for ids in (immediate, delayed)]
    require(changes == row["switches"], f"{arm} wrong supplier switch counts")
    np.testing.assert_array_equal(log["active"], np.array(immediate, np.uint8), strict=True)
    np.testing.assert_array_equal(log["chosen"], np.array(list(history.values()), np.uint8),
                                  strict=True)

    # The final winner learns even though there is no further delivery.
    writes = np.full(48000-31, 5, np.uint8)
    losses = np.zeros((len(writes), 2), np.float32)
    for i, t in enumerate(ISSUE):
        end = t+8
        writer = history[end]
        writes[end-32] = writer
        losses[end-32] = scores[i, writer]
    np.testing.assert_array_equal(log["writes"], writes, strict=True)
    np.testing.assert_array_equal(log["losses"], losses, strict=True)
    return immediate, delayed, scores[:, :, 1].astype(np.float64)


def verify_costs(row, labels, immediate, delayed, costs):
    # Count transitions since the first tick. Index t denotes the state
    # after observing frame t, so the edge t to t+1 belongs to the targets.
    transitions = np.zeros(len(labels)+1, np.int64)
    transitions[2:] = np.cumsum(labels[1:] != labels[:-1])
    for clock, stride in (("full", 8), ("shared", 16)):
        groups = {name: [] for name in ("all", "pure", "context", "target")}
        for t in range(24, 48000, stride):
            i = (t-24)//8
            old, late = immediate[i], delayed[i]
            block = (costs[i, old], costs[i, late], min(costs[i]), int(old != late))
            if transitions[t+8] != transitions[t]:
                category = "target"
            elif transitions[t] != transitions[t-23]:
                category = "context"
            else:
                category = "pure"
            groups["all"].append(block)
            groups[category].append(block)
        require(set(row[clock]) == set(groups), f"Wrong groups for {clock}")
        for name, values in groups.items():
            summary = row[clock][name]
            key = f"{row['arm']} {clock} {name}"
            require(len(values) == summary["count"] > 0, f"{key} count")
            require(sum(v[3] for v in values) == summary["changed"], f"{key} changed count")
            for j, field in enumerate(("immediate", "delayed", "best")):
                expected = 1000*math.fsum(v[j] for v in values)/len(values)
                require(math.isclose(expected, summary[field], rel_tol=1e-12, abs_tol=1e-12),
                        f"{key} {field} cost")


def audit(out: Path, base: Path):
    summary = json.loads((out/"summary.json").read_text())
    rows = {row["arm"]: row for row in summary["records"]}
    require(len(summary["records"]) == 2 and set(rows) == set(ARMS), "Policy coverage")
    hashes = {}
    with verified(base, 309, "stream.npz", hashes) as stream:
        labels = stream["labels"]
    require(labels.shape == (48000,) and labels.dtype == np.uint8
            and set(labels) == {0, 1, 2}, "Invalid stream labels")
    for arm, row in rows.items():
        with verified(base, 385, f"{arm}/training.npz", hashes) as log:
            immediate, delayed, costs = verify_schedule(log, row)
        verify_costs(row, labels, immediate, delayed, costs)
        print(arm, "verified", len(ISSUE), "deliveries and writes,",
              len(ISSUE[::2]), "shared deliveries, switches", row["switches"])
    require(summary["inputs"] == hashes, "Source inventory or hash mismatch")
    print("Verified", len(hashes), "archived inputs")
