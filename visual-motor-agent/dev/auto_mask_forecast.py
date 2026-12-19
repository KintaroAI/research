"""Task 00215. Score fixed and automatically selected paths on the same stream.

One CPU worker per training seed and recording. The chosen path is fixed at
the forecast origin. The real future only enters the readers, never the model.
"""
import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path

import numpy as np
import torch

import auto_mask as A
import cadence_eval as C
import fixed_mask_eval as F
import worlds_eval as E


def starts(domain, offset):
    """Only observation 64 includes startup. All earlier probes require a switch."""
    e, s, g = A.indices(domain, offset)
    if offset == A.ANCHOR:
        return e, s, g
    switched = g >= A.VISIT
    return e[switched], s[switched], g[switched]


@torch.inference_mode()
def predictions(model, stream, e, g):
    """One uninterrupted rollout per row, with the archive's batch size and decoding."""
    if g.min() < A.CONTEXT - 1 or g.max() >= stream.shape[1]:
        raise ValueError("Incomplete history")
    frames = []
    for i in range(0, len(e), E.BATCH):
        part = slice(i, i + E.BATCH)
        past = stream[e[part, None], g[part, None] + np.arange(1 - A.CONTEXT, 1)]
        frames.append(model.model.dream(torch.from_numpy(past), C.TICKS[-1]).numpy())
    return np.concatenate(frames)


def score(model, stream, exam, e, s, g):
    """Read the shifted targets with the same object and pixel readers as cadence_eval.score."""
    ticks = np.array(C.TICKS)
    selected = predictions(model, stream, e, g)[:, ticks - 1]
    truth = exam.frames[e[:, None], s[:, None] + ticks]
    np.testing.assert_array_equal(truth, stream[e[:, None], g[:, None] + ticks])
    rows = []
    for h, f in zip(ticks, selected.transpose(1, 0, 2, 3), strict=True):
        dist, found, kinds = E.W.read_things(exam, e, s + h - 1, f[:, None])
        row = dict(dist=dist[..., 0], found=found[..., 0])
        if exam.kind == "watch":
            values = [E.TW.centre(f, th) for th in exam.things(e, s + h)]
            row["cdist"], row["cfound"], row["area"] = map(np.stack, zip(*values))
        rows.append(row)
    raw = dict(e=e, s=s, g=g, ticks=ticks, kinds=np.array(kinds), sq=E.W.sq(selected, truth))
    for key in rows[0]:
        raw[key] = np.stack([row[key] for row in rows], axis=-1)
    return raw


def automatic(raw, route):
    """Select one entire row, including every object and horizon, before aggregating."""
    a, b = (raw[d] for d in A.ROUTES)
    if route.shape != a["e"].shape or not np.isin(route, [0, 1]).all():
        raise ValueError("Missing path at forecast origin")
    result = {}
    for field in a:
        if field in ("e", "s", "g", "ticks", "kinds"):
            np.testing.assert_array_equal(a[field], b[field])
            result[field] = a[field]
        else:
            # Pixel errors are [start, horizon], object records [object, start, horizon].
            result[field] = np.where(route[:, None], b[field], a[field])
    return result


def inputs(out, previous, mixed, seed, name, verify_weights):
    choice, _ = A.read(out, mixed, seed, name)
    path, _ = A.record(out, mixed, seed, name)
    lock = json.loads(path.with_suffix(".json").read_text())
    if verify_weights and lock["weights"] != A.digests(previous, seed):
        raise ValueError(f"Choices used different weights at {path}")
    meta = dict(training_seed=seed, step=A.STEP, exam=name, seed=E.EXAMS[name],
                frames=lock["frames"], weights=lock["weights"], choices_sha256=lock["sha256"],
                mask_sha256=F.MASK_HASH, ticks=list(C.TICKS), batch=E.BATCH, context=A.CONTEXT)
    return choice, meta


def records(out, meta, domain, offset):
    folder = out / "forecasts" / domain / meta["exam"]
    n = len(starts(domain, offset)[0])
    for arm in (*A.ROUTES, "auto"):
        path = folder / f"s{meta['training_seed']}_{offset}_{arm}"
        yield arm, path, dict(meta, domain=domain, offset=offset, starts=n, arm=arm)


def load(path, meta):
    if not E.complete(path, meta):
        raise ValueError(f"Missing or damaged forecast at {path}")
    with np.load(path.with_suffix(".npz")) as f:
        raw = dict(f)
    domain = meta["domain"]
    values = C.measure(raw, domain)
    held = json.loads(path.with_suffix(".json").read_text())["held"]
    np.testing.assert_equal({k: values[k] for k in E.KINDS[domain]}, held, err_msg=str(path))
    return raw, values


def match(actual, expected, label):
    if actual.keys() != expected.keys():
        raise ValueError(f"Mismatched fields for {label}")
    for field, val in expected.items():
        np.testing.assert_array_equal(actual[field], val, strict=True, err_msg=f"{label} {field}")


def check_previous(previous, mixed, meta, domain, raw):
    """The last phase at 240k is the second world in each training seed."""
    seed, name = meta["training_seed"], meta["exam"]
    last = next(d for d in A.ROUTES if d != C.FIRST[seed])
    series = F.records(previous, "Routed", seed, A.STEP, last, domain, F.marks(mixed))
    path, old = next((p, m) for p, m in series if m["exam"] == name)
    expected, _ = load(path, old)
    match({k: v for k, v in raw.items() if k != "g"}, expected, path)


def checked(out, previous, mixed, choice, meta, domain, offset):
    e, s, g = starts(domain, offset)
    kinds = np.repeat(E.KINDS[domain], 2 if domain == "discs" else 1)
    raw, values = {}, {}
    for arm, path, record in records(out, meta, domain, offset):
        a, values[arm] = load(path, record)
        for key, val in dict(e=e, s=s, g=g, ticks=C.TICKS, kinds=kinds).items():
            np.testing.assert_array_equal(a[key], val, err_msg=str(path))
        if domain == "discs":
            np.testing.assert_array_equal(np.isfinite(a["dist"]), np.isfinite(a["cdist"]))
        raw[arm] = a
    np.testing.assert_array_equal(np.isfinite(raw["court"]["dist"]), np.isfinite(raw["discs"]["dist"]))
    match(raw["auto"], automatic(raw, choice[e, g]), "automatic")
    if offset == A.ANCHOR:
        check_previous(previous, mixed, meta, domain, raw[domain])
    return values


def readings(out, previous, mixed, seed, name, domain, offset):
    choice, meta = inputs(out, previous, mixed, seed, name, verify_weights=offset == A.ANCHOR)
    return checked(out, previous, mixed, choice, meta, domain, offset)


def evaluate(out, previous, mixed, seed, name):
    choice, meta = inputs(out, previous, mixed, seed, name, verify_weights=True)
    exams = A.exams(mixed, name)
    stream = A.stream(exams)
    with ExitStack() as stack:
        models = {d: stack.enter_context(closing(F.adapter(previous, "Routed", seed, A.STEP, d)))
                  for d in A.ROUTES}
        for domain, exam in exams.items():
            for offset in A.OFFSETS:
                e, s, g = starts(domain, offset)
                raw = {}
                for arm, path, record in records(out, meta, domain, offset):
                    if E.complete(path, record):
                        raw[arm], _ = load(path, record)
                        continue
                    if arm == "auto":
                        a = automatic(raw, choice[e, g])
                    else:
                        a = score(models[arm], stream, exam, e, s, g)
                    raw[arm] = a
                    values = C.measure(a, domain)
                    E.save(path, a, dict(record, held={k: values[k] for k in E.KINDS[domain]}))
                checked(out, previous, mixed, choice, meta, domain, offset)
                print(seed, name, domain, offset, len(e), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "mixed"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=C.FIRST, required=True)
    parser.add_argument("--name", choices=E.EXAMS, required=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    evaluate(**vars(parser.parse_args()))
