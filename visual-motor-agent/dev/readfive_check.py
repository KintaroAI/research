"""Task 00403. Independently select and score the three readers on frozen open forecasts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from itertools import permutations, product
import json
from pathlib import Path
import re

import numpy as np

from folio_check import require
import writer_check


STUDIES = (377, 381, 383)
ARMS = ("Greedy", "Quarter")
TICKS = (0, 500, 1000, 3000, 6000, 12000, 24000, 36000, 48000)
READERS = ("Sum", "Latent", "Pixels")
SIZES = dict(A=896, D=896, Discs=1024)


def choose(loss, reader):
    """Challenge in model order. Retain the incumbent on an exact tie."""
    require(reader in READERS, "Unknown reader")
    if reader == "Sum":
        cost = loss[:, :, 0]+loss[:, :, 1]
    else:
        cost = loss[:, :, 0 if reader == "Latent" else 1]
    require(cost.shape[0] == 5 and np.isfinite(cost).all(), "Invalid reader costs")
    best = cost[0].copy()
    winner = np.zeros(len(best), np.uint8)
    for j in range(1, 5):
        replace = cost[j] < best
        winner[replace] = j
        best[replace] = cost[j, replace]
    return winner


def decode(raw, truth):
    """Read glyphs by integer template distances and count motion hits per history."""
    losses, hits = {}, {}
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        for world, n in SIZES.items():
            x, y = f[world+"_loss"], f[world+"_pixels"]
            require(x.dtype == np.float32 and x.shape == (n, 2) and np.isfinite(x).all()
                    and (x >= 0).all(), "Invalid observed errors")
            require(y.dtype == np.uint8 and y.shape == (n, 64, 64), "Invalid predictions")
            losses[world] = x
            answer = writer_check.decode(world, y, {})
            if world == "Discs":
                pairs = [answer[kind] for kind in ("food", "poison")]
                require(all((c[:, 0] == 2).all() for c in pairs), "Motion target count")
                hits[world] = np.column_stack([c[:, 1] for c in pairs])
            else:
                hits[world] = answer[0] == truth[world]
    return losses, hits


def distinct(hits, different):
    """Test all assignments of three separate models without using the reader."""
    a, d, food = hits["A"], hits["D"], hits["Discs"][:, :, 0]
    return any(100*a[i].sum() >= 80*14336 and 100*d[j].sum() >= 80*14336
               and 100*food[k].sum() >= 45*2048
               and 100*(a[i] & d[j] & different).sum() >= 60*13349
               for i, j, k in permutations(range(5), 3))


def recount(hits, ids, different):
    chosen = {w:np.take_along_axis(values, ids[w][None, :, None], axis=0)[0]
              for w, values in hits.items()}
    age = {w:chosen[w].reshape(7, 2048).sum(1).tolist() for w in ("A", "D")}
    both = np.count_nonzero(chosen["A"] & chosen["D"] & different)
    food, poison = chosen["Discs"].sum(0).tolist()
    pct = dict(A=100*sum(age["A"])/14336, D=100*sum(age["D"])/14336,
               joint=100*both/13349, Discs=100*food/2048, poison=100*poison/2048)
    return pct, age


def reading(key, candidates, different, original, records, selected):
    n, arm, t = key
    losses, hits = ({w:np.stack([v[i][w] for v in candidates]) for w in SIZES}
                    for i in (0, 1))
    available = distinct(hits, different)
    require(available == original["distinct"][str(t)]["all_three"], f"{key} original availability")
    baseline = {w:choose(x, "Sum") for w, x in losses.items()}
    for reader in READERS:
        tag = f"{n}_{arm}_{t}_{reader}"
        ids = {w:choose(x, reader) for w, x in losses.items()}
        for w, v in ids.items():
            name = f"{tag}_{w}"
            np.testing.assert_array_equal(selected[name], v, strict=True, err_msg=name)
        pct, age = recount(hits, ids, different)
        choice = {w:np.bincount(v, minlength=5).tolist() for w, v in ids.items()}
        changed = {w:np.count_nonzero(v != baseline[w]) for w, v in ids.items()}
        if reader == "Sum":
            auto = original["rows"][str(t)]["Auto"]
            require(pct == auto["pct"] and choice == auto["choice"], f"{tag} archived baseline")
        row = records[n, arm, t, reader]
        for k, v in dict(pct=pct, age=age, choice=choice, changed=changed, distinct=available).items():
            require(row[k] == v, f"{tag} incorrect {k}")


def study(root, n, pool, truth, different, inputs, records, selected):
    manifest = {}
    for line in (root/"SHA256RESULT").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(Path(name) not in manifest, f"Duplicate manifest entry {name}")
        manifest[Path(name)] = digest

    def verified(path):
        raw = (root/path).read_bytes()
        name = (Path(root.name)/path).as_posix()
        require(hashlib.sha256(raw).hexdigest() == manifest[path] == inputs[name],
                f"Wrong source hash {name}")
        return raw

    expected = {Path("summary.json")}
    prior = json.loads(verified(Path("summary.json")))
    require(prior["experiment"] == n and prior["saves"] == list(TICKS), "Wrong parent study")
    for arm in ARMS:
        original = prior["arms"][arm]
        weights = {}
        for t in TICKS:
            state, test = (Path(arm)/f"{prefix}_{t}.json" for prefix in ("state", "test"))
            expected.update((state, test))
            weights[t] = json.loads(verified(state))["weights"]
            require(len(weights[t]) == 5 and all(re.fullmatch("[0-9a-f]{64}", k) for k in weights[t]),
                    "Invalid predictor keys")
            require(json.loads(verified(test)) == original["rows"][str(t)], f"Inconsistent {test}")
        directory = Path(arm)/"forecasts"
        paths = {k:directory/f"{k}.npz" for row in weights.values() for k in row}
        files = set(paths.values())
        require(files == {p for p in manifest if p.parent == directory}
                == {p.relative_to(root) for p in (root/directory).glob("*.npz")}
                and len(files) == original["forecasts"], "Incomplete forecast inventory")
        expected.update(files)

        def load(token):
            return decode(verified(paths[token]), truth)

        # Initialize the four cached open Discs recordings before parallel reads.
        first = weights[0][0]
        cache = {first:load(first)}
        rest = [k for k in paths if k != first]
        cache.update(zip(rest, pool.map(load, rest), strict=True))
        for t, tokens in weights.items():
            reading((n, arm, t), [cache[k] for k in tokens], different,
                    original, records, selected)
        print(n, arm, "verified", len(paths), "forecasts and", len(TICKS)*len(READERS),
              "readings", flush=True)
    return {(Path(root.name)/path).as_posix() for path in expected}


def audit(out: Path, base: Path):
    summary = json.loads((out/"summary.json").read_text())
    records = {(r["n"], r["arm"], r["t"], r["reader"]):r for r in summary["records"]}
    keys = set(product(STUDIES, ARMS, TICKS, READERS))
    require(len(records) == len(summary["records"]) and set(records) == keys, "Reader coverage")
    names = {f"{n}_{arm}_{t}_{reader}_{w}" for n, arm, t, reader in keys for w in SIZES}
    truth = {w:values[0].reshape(896, 16) for w, values in writer_check.targets().items()}
    different = truth["A"] != truth["D"]
    require(different.sum() == 13349, "Wrong letter conflicts")
    expected = set()
    with np.load(out/"selected.npz", allow_pickle=False) as selected, ThreadPoolExecutor(8) as pool:
        require(len(selected.files) == len(names) and set(selected.files) == names, "Route coverage")
        for n in STUDIES:
            expected.update(study(base/f"exp_{n:05d}", n, pool, truth, different,
                                  summary["inputs"], records, selected))
    require(set(summary["inputs"]) == expected, "Input coverage")
    print("Verified", len(expected), "source files,", len(names), "routes and",
          len(keys), "readings", flush=True)
