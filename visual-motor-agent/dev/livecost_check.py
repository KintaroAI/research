"""Task 00404. Audit delivered costs by walking the original decision logs in order."""
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np


SOURCES = {377: (324, 309, "stream.npz"),
           381: (321, 306, "stream.npz"),
           383: (395, 380, "stream/stream.npz")}
ARMS = ("Greedy", "Quarter")
ENDS = range(32, 48001, 16)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(base, number, filename, hashes):
    directory = f"exp_{number:05d}"
    key = f"{directory}/{filename}"
    root = base/directory
    entries = [line.split(maxsplit=1) for line in (root/"SHA256RESULT").read_text().splitlines()]
    expected = [digest for digest, name in entries if name == filename]
    raw = (root/filename).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(expected == [digest], f"Missing, ambiguous or altered source {key}")
    hashes[key] = digest
    return np.load(BytesIO(raw), allow_pickle=False)


def category(labels, end):
    """end is the one-based tick of the last target, also the exclusive array bound."""
    # Include the last observed frame so a switch into the first target counts.
    if len(set(labels[end-9:end])) > 1:
        return "target"
    if len(set(labels[end-32:end-8])) > 1:
        return "context"
    return "pure"


def choose(costs, previous, quarter):
    best = min(range(5), key=costs.__getitem__)
    if previous is not None and quarter and 4*costs[best] >= 3*costs[previous]:
        return previous
    return best


def close(value, expected, tag):
    require(math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12),
            f"{tag} expected {expected}, got {value}")


def replay(log, labels, record):
    tag = f"{record['n']} {record['arm']}"
    quarter = record["arm"] == "Quarter"
    costs = log["scores"]
    require(costs.shape == (len(ENDS), 5, 2) and costs.dtype == np.float32
            and np.isfinite(costs).all() and (costs >= 0).all(), f"{tag} invalid evidence")
    chosen, active = log["chosen"], log["active"]
    require(chosen.shape == active.shape == (len(ENDS),)
            and chosen.dtype == active.dtype == np.uint8, f"{tag} invalid schedule")
    writes = np.full(48000-31, 5, dtype=np.uint8)
    losses = np.zeros((len(writes), 2), np.float32)
    groups = {key: [] for key in ("all", "pure", "context", "target")}
    routes = {"original": [], "pixels": []}
    reference = alternate = None
    for i, end in enumerate(ENDS):
        # Suppliers were fixed at end-8, before this block's costs were known.
        a = 0 if reference is None else reference
        b = 0 if alternate is None else alternate
        require(active[i] == a, f"{tag} wrong supplier at tick {end-8}")
        routes["original"].append(a)
        routes["pixels"].append(b)
        pixel = [float(v) for v in costs[i, :, 1]]
        observation = (pixel[a], pixel[b], min(pixel), int(a != b))
        groups["all"].append(observation)
        groups[category(labels, end)].append(observation)

        # Addition in the training router is float32. The strict margin test
        # uses the resulting scalars in double precision. Both first choices
        # are unconditional even though T1 delivered the initial forecast.
        total = [float(latent+image) for latent, image in costs[i]]
        reference = choose(total, reference, quarter)
        alternate = choose(pixel, alternate, quarter)
        require(chosen[i] == reference, f"{tag} wrong decision at tick {end}")
        writes[end-32] = reference
        losses[end-32] = costs[i, reference]

    np.testing.assert_array_equal(log["writes"], writes, strict=True, err_msg=tag)
    np.testing.assert_array_equal(log["losses"], losses, strict=True, err_msg=tag)
    for key, ids in routes.items():
        require(record[key] == ids, f"{tag} incorrect {key} delivery sequence")
    switches = [sum(a != b for a, b in zip(ids, ids[1:])) for ids in routes.values()]
    require(record["switches"] == switches, f"{tag} incorrect supplier switches")
    require(set(record["groups"]) == set(groups), f"{tag} incorrect partition")
    for group, values in groups.items():
        result = record["groups"][group]
        require(len(values) == result["count"] > 0, f"{tag} {group} wrong count")
        require(sum(v[3] for v in values) == result["changed"], f"{tag} {group} changed")
        for j, key in enumerate(("original", "pixels", "best")):
            mean = math.fsum(v[j] for v in values)/len(values)
            close(result[key], 1000*mean, f"{tag} {group} {key}")
    mixed = groups["context"] + groups["target"]
    share = 100*math.fsum(v[0] for v in mixed)/math.fsum(v[0] for v in groups["all"])
    close(record["mixed_share"], share, f"{tag} mixed error share")
    print(tag, "verified", len(ENDS), "deliveries,", len(mixed), "mixed, switches", switches)


def audit(out: Path, base: Path):
    summary = json.loads((out/"summary.json").read_text())
    rows = {(v["n"], v["arm"]): v for v in summary["records"]}
    require(len(rows) == len(summary["records"])
            and set(rows) == {(n, arm) for n in SOURCES for arm in ARMS}, "Run coverage")
    hashes = {}
    for n, (seed, source, path) in SOURCES.items():
        with verified(base, source, path, hashes) as stream:
            labels = stream["labels"]
        require(labels.shape == (48000,) and labels.dtype == np.uint8
                and set(labels) == {0, 1, 2}, f"Bad labels for seed {seed}")
        for arm in ARMS:
            record = rows[n, arm]
            require(record["seed"] == seed, f"{n} {arm} incorrect recording")
            with verified(base, n, f"{arm}/training.npz", hashes) as log:
                replay(log, labels, record)
    require(summary["inputs"] == hashes, "Source inventory or digest mismatch")
    print("Verified", len(hashes), "archived inputs and", len(rows)*len(ENDS), "scored windows")
