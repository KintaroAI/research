"""Task 00349. Recount frozen predictions with a radius test at read time."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import competition_check as C
import envelope_check as E
from folio_check import require
from folio_eval import archive
import return_check as R
import synapse_check as Y
import veto_check as Q
import writer_check as W

DEVELOP = ("Loaded", "Empty")
TRANSFER = ("Fixed", "Shuffled", "Jitter")
ARMS = DEVELOP+TRANSFER
METHODS = ("Nearest", "Fallback", "Auto")
SIGNATURES = {
    "Loaded": "55be93ca29b8e41aa918c8041fe81f95dec4f1944d7b2277e35295fd02480cc8",
    "Empty": "6d5737127856f21a2d023bb152f9d545fb7291bee002330ee698ad940604e52f",
    "Fixed": "c1f29e16f241a52369aa833618a757a22f7325509944f46bff12435fb5ecb9f7",
    "Shuffled": "3625ac97ea43b5116ebad04ae62e8d9c42b7936cb058ce1bd806a2fb91d99dce",
    "Jitter": "d4fe00551aefd04d0d95e50e1f54645222bb6b99ea721a0f58b8c683d7689128"}
LETTER_KEYS = "276462b99456dd8c9a8a9a6615f5701d28f653d136a37e4d718a7e36e257de16"


def choose(x, sums, counts, high, mapping):
    """Use only signature and history. Do not filter candidates by the history's error."""
    available = np.flatnonzero(counts > 0)
    if not len(available):
        nearest = np.zeros(len(x), np.uint8)
        return np.full(len(x), 255, np.uint8), nearest, nearest.copy()
    norm = np.linalg.norm(sums[available].astype(np.float64), axis=1)
    require((norm > 0).all() and (mapping[available] < 3).all(), "Invalid occupied key")
    scores = (x @ sums[available].T)/norm
    best = np.argmax(scores, axis=1)
    raw = available[best].astype(np.uint8)
    nearest = mapping[raw]
    changed = nearest.copy()
    low = available[2*high[available] <= counts[available]]
    if len(low):
        require(len(np.unique(mapping[low])) == 1, "Expected one shared familiar destination")
        limit = np.maximum(.5, norm[best]/counts[raw]-.05)
        limit[counts[raw] < 32] = .5
        specialist = 2*high[raw] > counts[raw]
        below = scores[np.arange(len(x)), best] < limit
        changed[specialist & below] = mapping[low[0]]
    return raw, nearest, changed


def verify_routes(source, folder, name, cases):
    parent = E.archived(source/name/"selection.npz", SIGNATURES[name])
    ticks = tuple(sorted((*R.SAVES, 16000))) if name in TRANSFER else R.SAVES
    np.testing.assert_array_equal(parent["ticks"], np.asarray(ticks, np.int64), strict=True)
    readers = {}
    selection = dict(ticks=parent["ticks"])
    for i, t in enumerate(ticks):
        before, after = {}, {}
        state = [parent[k][i] for k in ("sums", "counts", "high", "mapping")]
        for w in Y.WORLDS:
            raw, before[w], after[w] = choose(cases[w], *state)
            np.testing.assert_array_equal(raw, parent["raw_"+w+"_route"][i], strict=True)
            np.testing.assert_array_equal(before[w], parent[w+"_route"][i], strict=True)
        readers[t] = before, after
    for w in Y.WORLDS:
        selection[w+"_route"] = np.stack([v[1][w] for v in readers.values()])
    with np.load(folder/"selection.npz") as f:
        require(set(f) == set(selection), "Unexpected fallback state")
        for k, x in selection.items():
            np.testing.assert_array_equal(f[k], x, strict=True, err_msg=f"{name} {k}")
    return readers


def inventory(source, name, readers):
    states = {}
    for t in readers:
        with np.load(source/name/f"{t}.npz") as f:
            values = f["values"]
            require(values.shape == (3, 15808) and values.dtype == np.float32 and np.isfinite(values).all(),
                    "Invalid visible predictor")
            states[t] = tuple(source/"forecasts"/(Q.fingerprint(v)+".npz") for v in values)
    return states


def decode(path):
    result = {}
    with np.load(path) as f:
        require(set(f) == {w+s for w in Y.WORLDS for s in ("_loss", "_pixels", "_sample")},
                "Invalid cached predictor")
        for w in Y.WORLDS:
            n, h, samples = (1024, 7, [0]) if w == "Discs" else (896, 6, [0, 384])
            loss, pixels, sample = (f[w+s] for s in ("_loss", "_pixels", "_sample"))
            require(loss.shape == (n, 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
                    and (loss >= 0).all() and pixels.shape == (n, 64, 64) and pixels.dtype == np.uint8
                    and sample.shape == (len(samples), 8, 64, 64), "Bad forecast layout")
            np.testing.assert_array_equal(sample[:, h], pixels[samples], strict=True)
            answers = W.decode(w, pixels, {})
            if w == "Discs":
                require(all((answers[k][:, 0] == 2).all() for k in ("food", "poison")), "Motion eligibility")
                hits = np.stack([answers[k][:, 1] for k in ("food", "poison")], 1)
            else:
                hits = answers[0]
            result[w] = loss.sum(1), hits
    return result


def compare(changed, left, right):
    """Compare history-level totals and retain both directions of per-position changes."""
    old = np.asarray(left, np.int64)
    new = np.asarray(right, np.int64)
    require(old.shape == new.shape and len(old) == len(changed) and old.ndim == 2, "Different target layouts")
    require(np.array_equal(old[~changed], new[~changed]), "New prediction without a read change")
    diff = new[changed]-old[changed]
    delta = diff.sum(1)
    return dict(total=len(changed), changed=int(changed.sum()), helpful=int((delta > 0).sum()),
                harmful=int((delta < 0).sum()), indifferent=int((delta == 0).sum()),
                corrected=int(np.maximum(diff, 0).sum()), lost=int(np.maximum(-diff, 0).sum()),
                before=int(old.sum()), after=int(new.sum()), before_changed=int(old[changed].sum()),
                after_changed=int(new[changed].sum()))


def count_changes(slots, readers, truth):
    changes, correct, switched = {}, {}, {}
    for w in Y.WORLDS:
        candidate = np.stack([s[w][1] for s in slots])
        before, after = [x[w] for x in readers]
        moved = switched[w] = before != after
        pair = [candidate[ix, np.arange(len(ix))] for ix in (before, after)]
        if w == "Discs":
            changes[w] = compare(moved, *pair)
            for i, metric in enumerate(("food", "poison")):
                changes[w][metric] = compare(moved, *[p[:, i:i+1] for p in pair])
        else:
            correct[w] = [p == truth[w] for p in pair]
            changes[w] = compare(moved, *correct[w])
            changes[w]["different_letters"] = int((pair[0] != pair[1]).sum())
    for metric, w in (("joint", "A"), ("DE", "E")):
        eligible = truth[w] != truth["D"]
        outcomes = [a & b & eligible for a, b in zip(correct[w], correct["D"], strict=True)]
        changes[metric] = compare(switched[w] | switched["D"], *outcomes)
        changes[metric]["eligible"] = int(eligible.sum())
    return changes


def reading(source, folder, t, slots, readers, truth):
    original, updated = [Y.scores(slots, x, truth) for x in readers]
    for path, expected in ((source, original), (folder, updated)):
        require(expected == json.loads((path/f"score_{t}.json").read_text()), f"Different readout {path} {t}")
    require(original["Auto"] == updated["Auto"], "Observed suffix scores moved")
    changes = count_changes(slots, readers, truth)
    for k in ("A", "D", "E", "joint", "DE", "Discs", "poison"):
        change = changes["Discs"]["food" if k == "Discs" else "poison"] if k in ("Discs", "poison") else changes[k]
        denominator = 2048 if k in ("Discs", "poison") else change.get("eligible", 14336)
        require(100*change["before"]/denominator == original["Key"]["pct"][k]
                and 100*change["after"]/denominator == updated["Key"]["pct"][k], "Score count drift")
    return dict(Nearest=original["Key"], Fallback=updated["Key"], Auto=original["Auto"], changes=changes)


def summarize(rows):
    late = [str(t) for t in range(24000, 48001, 4000)]
    means = {method: {metric: float(np.mean([rows[t][method]["pct"][metric] for t in late]))
                      for metric in rows[late[0]][method]["pct"]} for method in METHODS}
    delta = {k: v-means["Nearest"][k] for k, v in means["Fallback"].items()}
    failed = [int(t) for t in late if Y.floors(rows[t]["Fallback"]["pct"])]
    useful = delta["joint"] >= 2 and min(delta[k] for k in ("D", "E", "Discs", "poison")) >= -1
    return dict(rows=rows, means=means, delta=delta, failed=failed, advance=not failed and useful)


def audit(out, fresh, interleave, parent, letter, workers, arms=ARMS):
    require(workers > 0 and set(arms) <= set(ARMS) and len(set(arms)) == len(arms), "Invalid arms")
    torch.set_num_threads(1)
    cases = E.archived(parent/"keys.npz", E.KEYS)
    require(A.digest(fresh/"letter_keys.npy") == LETTER_KEYS, "Different open E signatures")
    cases["E"] = np.load(fresh/"letter_keys.npy")
    if set(arms) & set(TRANSFER):
        require(A.digest(interleave/"letter_keys.npy") == LETTER_KEYS, "Changed transfer E signatures")
    sources = {a: (fresh if a in DEVELOP else interleave) for a in arms}
    # All selection is complete before decoding test answers.
    routes = {a: verify_routes(sources[a], out/a, a, cases) for a in arms}
    states = {a: inventory(sources[a], a, routes[a]) for a in arms}
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    truth = {w: targets[0].reshape(896, 16) for w, targets in W.targets().items()}
    truth["E"] = C.questions(C.substitution())[1]
    W.cross_discs.cases()
    files = sorted({p for values in states.values() for entry in values.values() for p in entry})
    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        decoded = dict(zip(files, pool.map(decode, files), strict=True))
    results = {}
    for a, arm in routes.items():
        rows = {str(t): reading(sources[a]/a, out/a, t, [decoded[p] for p in states[a][t]], record, truth)
                for t, record in arm.items()}
        results[a] = summarize(rows)
        print(a, "Late mean changes and failures", results[a]["delta"], results[a]["failed"], flush=True)
    result = dict(arms=results, advance=all(results.get(a, {}).get("advance", False) for a in TRANSFER))
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "fresh", "interleave", "parent", "letter"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    audit(**vars(parser.parse_args()))
