"""Task 00403. Replay open retrieval from immutable forecasts without updating a model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

import cross_scores
import five_eval
import joint_scores
from stream_live import save

STUDIES = (377, 381, 383)
POLICIES = ("Greedy", "Quarter")
READERS = ("Sum", "Latent", "Pixels")
TICKS = (0, 500, 1000, 3000, 6000, 12000, 24000, 36000, 48000)
WORLDS = ("A", "D", "Discs")


def choose(reader, errors):
    """The only selector input is the observed 16-to-8 residual for each candidate."""
    if (errors.dtype != np.float32 or errors.ndim != 3 or errors.shape[0] != 5
            or errors.shape[-1] != 2 or not np.isfinite(errors).all() or (errors < 0).any()):
        raise ValueError("Invalid observed loss")
    if reader == "Sum":
        return five_eval.choose(errors)
    if reader not in READERS:
        raise ValueError("Unknown reader")
    column = 0 if reader == "Latent" else 1
    return errors[:, :, column].argmin(0).astype(np.uint8)


def measure(answers, choices, truth):
    letters = []
    for world in ("A", "D"):
        ids = choices[world]
        predictions = [ans[world] for ans in answers]
        letters.append(tuple(np.stack(field)[ids, np.arange(len(ids))].reshape(7,128,16)
                             for field in zip(*predictions, strict=True)))
    pairs = cross_scores.paired(*letters, truth["A"], truth["D"])
    age = {w:[pairs["ages"][str(i)]["all"][w] for i in range(7)] for w in ("A","D")}
    motion = five_eval.motion([a["Discs"] for a in answers], choices["Discs"])
    scores = joint_scores.percentages(pairs, motion["food"])
    scores["poison"] = 100*motion["poison"]["hits"]/motion["poison"]["n"]
    return dict(pct=scores, age=age,
                choice={w:np.bincount(v, minlength=5).tolist() for w,v in choices.items()})


def collect(out, base, workers):
    records, selected, hashes = [], {}, {}
    truth = {w:v[1]["correct"] for w,v in cross_scores.targets().items() if w in ("A","D")}

    def load(key):
        raw = (base/key).read_bytes()
        hashes[key] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def decode(key):
        raw = (base/key).read_bytes()
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            result = five_eval.decode_once(data)
        return result, hashlib.sha256(raw).hexdigest()

    for n in STUDIES:
        source = f"exp_{n:05}"
        original = load(f"{source}/summary.json")["arms"]
        for arm in POLICIES:
            folder = f"{source}/{arm}"
            paths = {}
            for t in TICKS:
                slots = load(f"{folder}/state_{t}.json")["weights"]
                if len(slots) != 5:
                    raise ValueError("Wrong number of predictors")
                paths[t] = [f"{folder}/forecasts/{name}.npz" for name in slots]
            keys = sorted({p for row in paths.values() for p in row})
            decoded = {}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for k, (pair, digest) in zip(keys, pool.map(decode, keys), strict=True):
                    decoded[k], hashes[k] = pair, digest
            for t in TICKS:
                costs, answers = zip(*(decoded[k] for k in paths[t]), strict=True)
                row = load(f"{folder}/test_{t}.json")["Auto"]
                if row != original[arm]["rows"][str(t)]["Auto"]:
                    raise ValueError("Original score mismatch")
                errors = {w:np.stack([c[w] for c in costs]) for w in WORLDS}
                baseline = {w:five_eval.choose(c) for w,c in errors.items()}
                distinct = original[arm]["distinct"][str(t)]["all_three"]
                for reader in READERS:
                    chosen = {w:choose(reader, c) for w,c in errors.items()}
                    for w, indices in chosen.items():
                        selected[f"{n}_{arm}_{t}_{reader}_{w}"] = indices
                    scores = measure(answers, chosen, truth)
                    if reader == "Sum" and (scores["choice"] != row["choice"] or scores["pct"] != row["pct"]):
                        raise ValueError("Baseline did not reproduce")
                    changed = {w:int((indices != baseline[w]).sum()) for w,indices in chosen.items()}
                    records.append(dict(n=n, arm=arm, t=t, reader=reader, changed=changed,
                                        distinct=distinct, **scores))
            print(n, arm, len(decoded), "unique forecast files", flush=True)
    save(out/"selected.npz", selected)
    (out/"summary.json").write_text(json.dumps(dict(arms={}, records=records, inputs=hashes),
                                               allow_nan=False, indent=1)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("collect","check","media"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.stage == "collect":
        collect(args.out, args.base, args.workers)
    elif args.stage == "check":
        import readfive_check
        readfive_check.audit(args.out, args.base)
    else:
        import readfive_media
        readfive_media.render(args.out)
