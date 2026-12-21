"""Task 00235. Frozen team forecasts on open Breakout, Discs and printed text."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from challenge_eval import predict
import latent_wm as L
from pages_train import DOMAIN, STEPS, VALID, digest, visual_interface
from pages_teams import teams
from printed_exam import DEFAULT_CORPUS, OPEN, PrintedExam
from consolidation_eval import env
import worlds_eval as E
from printed_read import HORIZONS, read
import printed_train as V
from shuffle_eval import archive


MOTION = (8, 16, 32)
STARTS = dict(court=256, discs=256, text=128)
MOVIE = 16


def motion_exam(shared, domain, name):
    """Require both the frames and all 256 origins of the original Shared exam."""
    exam = E.exam_for(env(domain), name)
    e, s = exam.regular()
    path = shared / "exams" / domain / name / "Shared_s1_240000"
    meta = json.loads(path.with_suffix(".json").read_text())
    if (meta["frames"] != E.fingerprint(exam) or exam.seed != meta["seed"]
            or exam.seed != E.EXAMS[name] or len(e) != 256):
        raise ValueError(f"Unexpected recording for {domain} {name}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        np.testing.assert_array_equal(e, data["e"])
        np.testing.assert_array_equal(s, data["s"])
    return exam


def checkpoint(folder, seed, tick, base, width, size=20):
    """Validate the deployed team, the requested alternatives and the private update clocks."""
    data = torch.load(folder / f"{tick}.pt", map_location="cpu", weights_only=True, mmap=True)
    updates = tick//500 * VALID
    meta = dict(arm="Pages", seed=seed, tick=tick, updates=updates, base_sha256=base)
    if tick not in STEPS or any(data[key] != value for key, value in meta.items()):
        raise ValueError("Wrong checkpoint or shared vision source")
    active, weights, steps = (data[key] for key in ("active", "weights", "steps"))
    if (size not in (4, 20) or steps.shape != (size,) or steps.dtype != torch.long or (steps < 0).any()
            or steps.sum().item() != 3*updates or (steps > updates).any()):
        raise ValueError("Invalid private optimizer clocks")
    if weights.shape != (size, width) or weights.dtype != torch.float32:
        raise ValueError("Invalid predictor bank")
    labels = teams(folder, tick)
    expected = ["selected"]
    if tick == 180000:
        expected.extend(DOMAIN)
    if tick in (240000, 246000):
        expected.append("original")
    if (list(labels) != expected or active.shape != (3,) or active.dtype != torch.long
            or labels["selected"] != active.tolist()):
        raise ValueError("Unexpected team labels or selected trio")
    for ids in labels.values():
        if len(ids) != 3 or len(set(ids)) != 3 or any(type(i) is not int or not 0 <= i < size for i in ids):
            raise ValueError("Expected three distinct predictor IDs")
    return weights, labels


@torch.inference_mode()
def observations(codec, shared, corpus, device):
    """Cache only 24-frame encodings. The exam objects stay on the scoring side."""
    if tuple(E.EXAMS.values()) != OPEN or E.W.HOLD != 2:
        raise ValueError("Unexpected open recordings or recovery radius")
    exams, histories = {}, {}
    for domain in DOMAIN:
        exams[domain], histories[domain] = [], []
        for name, recording in E.EXAMS.items():
            if domain == "text":
                exam = PrintedExam(recording, V.CELL, corpus)
                frames = exam.observed()
            else:
                exam = motion_exam(shared, domain, name)
                e, s = exam.regular()
                frames = exam.frames[e[:, None], s[:, None] + np.arange(-23, 1)]
            if frames.shape != (STARTS[domain], 24, 64, 64) or frames.dtype != np.uint8:
                raise ValueError("Expected complete byte histories")
            histories[domain].append(codec.codes(torch.from_numpy(frames).to(device)))
            exams[domain].append(exam)
    return exams, histories


def motion_scores(exam, e, s, images, kind):
    """Use the open detector with one target tick per call. Missing balls have no denominator."""
    fields = dict(eligible=[], held=[], lost=[])
    scores = {}
    for j, h in enumerate(MOTION):
        dist, found, kinds = E.W.read_things(exam, e, s+h-1, images[:, j:j+1])
        summary = E.W.hold_summary(dist, found, kinds)[kind]
        if not summary["n"]:
            raise ValueError("No available targets")
        keep = np.asarray(kinds) == kind
        d, f = dist[keep, :, 0].T, found[keep, :, 0].T
        eligible = ~np.isnan(d)
        held = eligible & f & (d <= E.W.HOLD)
        fields["eligible"].append(eligible)
        fields["held"].append(held)
        fields["lost"].append(eligible & ~f)
        scores[str(h)] = dict(n=summary["n"], held=summary["held"][0], lost=summary["lost"][0],
                              hits=int(held.sum()))
    return {k: np.stack(v, axis=-1) for k, v in fields.items()}, scores


def text_scores(exam, e, s, images, pixels):
    """Keep individual target IDs and answers as well as the registered integer counts."""
    ticks = s[:, None] + np.array(HORIZONS)
    last = exam.frames[e, s]
    answers, clear = read(images.reshape(-1, 64, 64), ticks.ravel(), exam.cell)
    copied, _ = read(np.repeat(last, len(HORIZONS), axis=0), ticks.ravel(), exam.cell)
    on_page = (64//exam.cell)**2
    ids = dict(truth=exam.truth, model=answers.reshape(ticks.shape), copy=copied.reshape(ticks.shape),
               **exam.baselines)
    fields = {k: v.astype(np.uint8) for k, v in ids.items()}
    fields.update(clear=clear.reshape(ticks.shape), same_page=ticks//on_page == s[:, None]//on_page)
    return fields, {str(h): row for h, row in exam.score(pixels).items()}


def save(path, fields, verify):
    """An interrupted run can reuse archives only after an exact replay of every field."""
    check = verify or path.exists()
    if check:
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(fields):
                raise ValueError(f"Changed archive fields in {path}")
    archive(path, fields, check)


def score(folder, seed, tick, labels, domain, exams, forecasts, verify):
    """Record all scored frames. A short continuous video sample includes the 24 input frames."""
    horizons = HORIZONS if domain == "text" else MOTION
    entries, scores = [], {}
    data = dict(recordings=np.array(OPEN), horizons=np.array(horizons))
    for recording, exam, pixels in zip(OPEN, exams, forecasts, strict=True):
        images = pixels[:, np.array(horizons)-1]
        if domain == "text":
            e, s = exam.episodes, exam.origins
            fields, row = text_scores(exam, e, s, images, pixels)
        else:
            e, s = exam.regular()
            fields, row = motion_scores(exam, e, s, images, E.KINDS[domain][0])
        scores[str(recording)] = row
        entries.append(dict(images=images, episodes=e, origins=s, **fields))
        if seed == 1 and recording == OPEN[0]:
            truth = exam.frames[e[:MOVIE, None], s[:MOVIE, None] + np.arange(-23, 33)]
            data.update(observed=truth[:, :24], future=truth[:, 24:], movie=pixels[:MOVIE])
    for key in entries[0]:
        data[key] = np.stack([row[key] for row in entries])
    for label, ids in labels.items():
        path = folder / f"forecast_{tick}_{label}_{domain}.npz"
        save(path, dict(data, ids=np.array(ids)), verify)
    return scores


def run_tick(folder, seed, tick, codec, team, base, exams, histories, device, verify, size=20):
    target = folder / f"forecast_{tick}.json"
    verify = verify or target.exists()
    weights, labels = checkpoint(folder, seed, tick, base, L.n_params(team[0]), size)
    # Canonical summation order removes rounding differences between ranked permutations.
    groups = {}
    for label, ids in labels.items():
        groups.setdefault(tuple(sorted(ids)), {})[label] = ids
    scores = {label: {} for label in labels}
    jobs = deque()

    def collect():
        aliases, world, job = jobs.popleft()
        result = job.result()
        for label in aliases:
            scores[label][world] = result

    with ThreadPoolExecutor(max_workers=3) as workers:
        for ids, aliases in groups.items():
            rows = weights[list(ids)]
            if not torch.isfinite(rows).all():
                raise ValueError("Non-finite team weights")
            for row, net in zip(rows.to(device), team, strict=True):
                vector_to_parameters(row, net.parameters())
            for domain in DOMAIN:
                if len(jobs) == 3:
                    collect()
                pixels = [predict(codec, team, history).cpu().numpy() for history in histories[domain]]
                job = workers.submit(score, folder, seed, tick, aliases, domain, exams[domain], pixels, verify)
                jobs.append((aliases, domain, job))
        while jobs:
            collect()

    report = dict(arm="Pages", seed=seed, tick=tick, teams=labels, scores=scores, recordings=list(OPEN),
                  base_sha256=base, starts=STARTS, cell=V.CELL,
                  horizons={d: list(HORIZONS if d == "text" else MOTION) for d in DOMAIN})
    if verify:
        if report != json.loads(target.read_text()):
            raise ValueError(f"Changed summary or team IDs in {target}")
    else:
        tmp = target.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        tmp.replace(target)
    return labels


def evaluate(out, vision, shared, corpus, seed, tick, verify=False, device="cuda", size=20):
    start = time.monotonic()
    ticks = [tick] if isinstance(tick, int) else tick
    if seed not in (1, 2) or not ticks or any(t not in STEPS for t in ticks):
        raise ValueError("Expected a registered seed and checkpoint")
    folder = out / f"Pages_s{seed}"
    if size == 20:
        base = digest(vision / "vision_40000.pt")
        codec = V.load(vision, 40000, device)
    else:
        codec, base = visual_interface(vision, size, device)
    template = L.Model(codec.cfg).predictor.to(device).eval().requires_grad_(False)
    team = [copy.deepcopy(template) for _ in range(3)]
    exams, histories = observations(codec, shared, corpus, device)
    for t in ticks:
        labels = run_tick(folder, seed, t, codec, team, base, exams, histories, device, verify, size)
        print(folder.name, t, labels, round(time.monotonic()-start, 1), "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "vision", "shared"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True)
    parser.add_argument("--tick", type=int, choices=STEPS, required=True, nargs="+")
    parser.add_argument("--size", type=int, choices=(4, 20), default=20)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--device", default="cuda")
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
