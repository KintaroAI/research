"""Tasks 00219 and 00220. Score three frozen paths from the same observed history on each open world.

The archive stores the raw winner, the label and each path's complete object
readings. load() reconstructs both selectors and the treatment's active one.
"""
import argparse
from contextlib import ExitStack, closing
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import product
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from auto_mask import BATCH, CONTEXT, RECENT, WIDTH
from cadence_check import MODEL
import cadence_eval as C
from cadence_eval import TICKS
import fixed_mask_eval as F
import orbit
from recruit_model import MASK_HASH, load_mask
from recruit_plan import BRANCH, CHECKPOINTS, ROUTES, SPECS
import worlds_eval as E


KINDS = dict(E.KINDS, orbit=("square",))
FIXED = ("e", "s", "ticks", "kinds")


def steps(run):
    return (BRANCH,) if SPECS[run][0] == "Base" else CHECKPOINTS


@dataclass(frozen=True)
class Layout:
    """Keep training identities, checkpoint schedule and active coordinates together."""
    specs: dict
    steps: Callable
    mask_hash: str
    active: Callable
    name: str | None = None


def third(out, model, route):
    ids, _ = load_mask(out, model)
    return ids == ROUTES.index(route)


def thirds():
    return Layout(SPECS, steps, MASK_HASH, third)


@lru_cache(maxsize=4)
def orbit_exam(name):
    return orbit.exam(E.EXAMS[name])


def marks(mixed):
    return dict(F.marks(mixed), orbit={name: E.fingerprint(orbit_exam(name)) for name in E.EXAMS})


def exam_for(domain, name):
    if domain not in ROUTES or name not in E.EXAMS:
        raise ValueError("Only open recordings are allowed")
    return orbit_exam(name) if domain == "orbit" else E.exam_for(F.env(domain), name)


@torch.no_grad()
def adapter(out, run, step, route, *, layout=None):
    layout = layout or thirds()
    rule, seed = layout.specs[run]
    if step not in layout.steps(run) or route not in ROUTES:
        raise ValueError("Unexpected path or checkpoint")
    folder = out / run
    info = json.loads((folder / "info.json").read_text())
    if (info["rule"] != rule or info["seed"] != seed or info["mask_sha256"] != layout.mask_hash
            or (layout.name is not None and info.get("layout") != layout.name)):
        raise ValueError(f"Wrong training run at {folder}")
    np.testing.assert_equal(info["config"]["model"], MODEL)
    path = folder / route / f"ckpt_{step:08d}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["domain"] != route or saved["mask_sha256"] != layout.mask_hash:
        raise ValueError(f"Unexpected path or partition at {path}")
    model = E.L.Latent(folder / route, step, device="cpu")
    np.testing.assert_equal(model.model.cfg, MODEL)
    active = layout.active(out, model.model, route)
    weights = torch.nn.utils.parameters_to_vector(model.model.parameters()).numpy()
    if (active.dtype != bool or weights.shape != active.shape
            or not np.isfinite(weights).all() or weights[~active].any()):
        raise ValueError(f"Invalid effective weights at {path}")
    return model


def digests(out, run, step):
    return [hashlib.sha256((out / run / r / f"ckpt_{step:08d}.pt").read_bytes()).hexdigest()
            for r in ROUTES]


def record(out, run, step, domain, name, fingerprints, weights, *, layout=None):
    layout = layout or thirds()
    rule, seed = layout.specs[run]
    if step not in layout.steps(run) or domain not in ROUTES or name not in E.EXAMS:
        raise ValueError("Unexpected checkpoint or exam")
    path = out / "exams" / domain / name / f"{run}_{step}"
    meta = dict(run=run, rule=rule, training_seed=seed, step=step, domain=domain, exam=name,
                seed=E.EXAMS[name], frames=fingerprints[domain][name], mask_sha256=layout.mask_hash,
                routes=list(ROUTES), weights=weights, starts=256, context=CONTEXT, recent=RECENT,
                select_batch=BATCH, ticks=list(TICKS), batch=E.BATCH)
    return path, meta


@torch.inference_mode()
def classify(models, exam):
    """Score each final eight observed frames from the immediately preceding 24."""
    e, s = exam.regular()
    if s.min() < WIDTH-1:
        raise ValueError("Incomplete history")
    error = np.empty((len(e), len(ROUTES)), np.int64)
    for j in range(0, len(e), BATCH):
        part = slice(j, j+BATCH)
        history = torch.from_numpy(exam.frames[e[part, None], s[part, None] + np.arange(1-WIDTH, 1)])
        past, actual = history[:, :CONTEXT].contiguous(), history[:, CONTEXT:].int()
        for i, route in enumerate(ROUTES):
            prediction = models[route].model.dream(past, RECENT)
            if prediction.dtype != torch.uint8 or prediction.shape != actual.shape:
                raise ValueError("Invalid forecast")
            error[part, i] = (prediction.int() - actual).square().sum((1, 2, 3), dtype=torch.int64).numpy()
    return error.argmin(1).astype(np.int8), error


@torch.inference_mode()
def score_orbit(model, exam):
    """A None model copies the last observation. Missing squares are still eligible."""
    e, s = exam.regular()
    if exam.seed not in E.EXAMS.values() or s.min() < 63 or s.max()+TICKS[-1] >= exam.T:
        raise ValueError("Expected an open Orbit exam with complete windows")
    selected = np.empty((len(e), len(TICKS), 64, 64), np.uint8)
    if model is None:
        selected[:] = exam.frames[e, s][:, None]
    else:
        for j in range(0, len(e), E.BATCH):
            part = slice(j, j+E.BATCH)
            frames, _ = E.W.dreams(model, exam, e[part], s[part], TICKS[-1], warm=64)
            selected[part] = frames[:, np.array(TICKS)-1]
    xy, found = orbit.detect(selected)
    future = e[:, None], s[:, None] + np.array(TICKS)
    distance = np.linalg.norm(xy - exam.centres[future], axis=-1)
    return dict(e=e, s=s, ticks=TICKS, kinds=np.array(["square"]), sq=E.W.sq(selected, exam.frames[future]),
                found=found[None], dist=np.where(found, distance, 0.)[None])


def measure(raw, domain):
    if domain != "orbit":
        return C.measure(raw, domain)
    held = E.W.hold_summary(raw["dist"], raw["found"], raw["kinds"])["square"]
    return dict(square=held["held"], lost=held["lost"], n=np.isfinite(raw["dist"][0]).sum(0),
                rmse=np.sqrt(raw["sq"].mean(0) / 64**2))


def select(raw, choice):
    """Each origin keeps one path for every object and forecast horizon."""
    if choice.shape != raw[ROUTES[0]]["e"].shape or not np.isin(choice, range(len(ROUTES))).all():
        raise ValueError("Missing or invalid path")
    result = raw[ROUTES[0]].copy()
    for i, route in enumerate(ROUTES[1:], 1):
        for field, value in raw[route].items():
            if field in FIXED:
                np.testing.assert_array_equal(result[field], value)
            else:
                # Pixel errors [origin, tick], object readings [object, origin, tick].
                result[field] = np.where((choice == i)[:, None], value, result[field])
    return result


def selectors(raw, choice, domain, rule):
    raw["automatic"] = select(raw, choice)
    raw["known"] = raw[domain]
    raw["selected"] = raw["known" if rule in ("Base", "Known") else "automatic"]


def held(raw, domain):
    score = measure(raw["selected"], domain)
    return {kind: score[kind] for kind in KINDS[domain]}


def validate(raw, domain, path):
    """Check origin order and object availability before using the selected rows."""
    fixed = dict(e=np.repeat(np.arange(E.W.COPIES), len(E.W.STARTS)),
                 s=np.tile(E.W.STARTS, E.W.COPIES), ticks=TICKS,
                 kinds=np.repeat(KINDS[domain], 2 if domain == "discs" else 1))
    fields = {*fixed, "dist", "found", "sq"}
    if domain == "discs":
        fields.update(("cdist", "cfound", "area"))
    shape = (len(fixed["kinds"]), len(fixed["e"]), len(TICKS))
    eligible = np.ones(shape, bool)
    if domain == "court":
        eligible[0] = np.isfinite(raw["court"]["dist"][0])
    for a in raw.values():
        if a.keys() != fields:
            raise ValueError(f"Unexpected detector fields at {path}")
        for key, value in fixed.items():
            np.testing.assert_array_equal(a[key], value, err_msg=str(path))
        sq = a["sq"]
        if sq.shape != shape[1:] or not ((0 <= sq) & (sq <= 64**2 * 255**2)).all():
            raise ValueError(f"Invalid pixel readings at {path}")
        for prefix in (("", "c") if domain == "discs" else ("",)):
            dist, found = a[prefix+"dist"], a[prefix+"found"]
            if (found.dtype != bool or found.shape != shape or not np.array_equal(np.isfinite(dist), eligible)
                    or np.isinf(dist).any() or (dist < 0).any() or (found & ~eligible).any()):
                raise ValueError(f"Invalid object readings at {path}")
        if domain == "discs" and a["area"].shape != shape:
            raise ValueError(f"Invalid painted areas at {path}")


def load(out, run, step, domain, name, fingerprints, weights=None, *, layout=None):
    """Return per-path results and derived selectors, raw choices and past errors."""
    if weights is None:
        weights = digests(out, run, step)
    path, meta = record(out, run, step, domain, name, fingerprints, weights, layout=layout)
    if not E.complete(path, meta):
        raise ValueError(f"Missing or damaged forecast at {path}")
    paths = (*ROUTES, "copy") if domain == "orbit" else ROUTES
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        choice, error, label = data["choice"], data["error"], data["label"]
        raw = {r: {k.removeprefix(r+"_"): data[k] for k in data if k.startswith(r+"_")} for r in paths}
        if len(data) != 3 + sum(map(len, raw.values())):
            raise ValueError(f"Unknown forecast arrays at {path}")
    if (choice.dtype != np.int8 or choice.shape != (meta["starts"],)
            or error.dtype != np.int64 or error.shape != (len(choice), len(ROUTES))
            or error.min() < 0 or error.max() > RECENT * 64**2 * 255**2):
        raise ValueError(f"Invalid selection arrays at {path}")
    np.testing.assert_array_equal(choice, error.argmin(1), err_msg=str(path))
    np.testing.assert_array_equal(label, np.full_like(choice, ROUTES.index(domain)), strict=True, err_msg=str(path))
    validate(raw, domain, path)
    selectors(raw, choice, domain, meta["rule"])
    saved = json.loads(path.with_suffix(".json").read_text())
    np.testing.assert_equal(held(raw, domain), saved["held"], err_msg=str(path))
    return raw, choice, error


def evaluate(out, run, fingerprints, follow=False):
    score_all(out, run, fingerprints, follow, steps=steps, adapter=adapter, record=record, load=load)


def score_all(out, run, fingerprints, follow, *, steps, adapter, record, load):
    exams = {}
    for step in steps(run):
        if follow:
            for route in ROUTES:
                F.wait_for_checkpoint(out / run, route, step)
        weights = digests(out, run, step)
        with ExitStack() as stack:
            models = None
            for d, name in product(ROUTES, E.EXAMS):
                path, meta = record(out, run, step, d, name, fingerprints, weights)
                if E.complete(path, meta):
                    load(out, run, step, d, name, fingerprints, weights)
                    continue
                if models is None:
                    models = {r: stack.enter_context(closing(adapter(out, run, step, r))) for r in ROUTES}
                if (d, name) not in exams:
                    exam = exams[d, name] = exam_for(d, name)
                    if E.fingerprint(exam) != meta["frames"] or len(exam.regular()[0]) != meta["starts"]:
                        raise ValueError(f"Unexpected recording for {d} {name}")
                exam = exams[d, name]
                choice, error = classify(models, exam)
                label = np.full_like(choice, ROUTES.index(d))
                score = score_orbit if d == "orbit" else C.score
                raw = {r: score(models[r], exam) for r in ROUTES}
                if d == "orbit":
                    raw["copy"] = score_orbit(None, exam)
                arrays = {f"{r}_{k}": v for r, row in raw.items() for k, v in row.items()}
                selectors(raw, choice, d, meta["rule"])
                E.save(path, dict(arrays, choice=choice, error=error, label=label),
                       dict(meta, held=held(raw, d)))
                load(out, run, step, d, name, fingerprints, weights)
                print(run, step, d, name, flush=True)


def main(description, specs, evaluate):
    parser = argparse.ArgumentParser(description=description)
    for arg in ("out", "mixed"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--run", choices=tuple(specs), required=True)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    evaluate(args.out, args.run, marks(args.mixed), args.follow)


if __name__ == "__main__":
    main(__doc__, SPECS, evaluate)
