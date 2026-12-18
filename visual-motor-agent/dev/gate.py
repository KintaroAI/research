"""Tasks 00205 and 00206. Choose between frozen forecasts using only observed pixels.

Run once per order and seed. No training or loading of future forecast scores.
A separate pass joins these choices to the two archived 100-frame forecasts.
With --ordinary the slow_sq field describes the frozen switch, combined_sq
describes the ordinary continuation and fast selects that continuation.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import consolidation_eval as A
import worlds_eval as E


CONTEXT = 24
RECENT = 8


def records(out, first, domain, arm, seed, step, fingerprints):
    if (first not in A.ORDERS or domain not in E.DOMAINS or arm not in (*A.SPLIT, "Ordinary")
            or seed not in (1, 2) or step not in A.STEPS):
        raise ValueError("Invalid gate series")
    for name, exam_seed in E.EXAMS.items():
        path = out / "choices" / domain / name / f"{first}_{arm}_s{seed}_{step}"
        meta = dict(first=first, domain=domain, arm=arm, seed=seed, step=step,
                    exam=name, exam_seed=exam_seed, frames=fingerprints[domain][name],
                    context=CONTEXT, recent=RECENT, starts=256,
                    tie="ordinary" if arm == "Ordinary" else "combined")
        yield path, meta


def histories(frames, e, s):
    """Extract [s−31, s]. Clip nothing, including at the left recording boundary."""
    if (e.ndim != 1 or e.shape != s.shape or not len(e) or not np.issubdtype(e.dtype, np.integer)
            or not np.issubdtype(s.dtype, np.integer) or e.min() < 0 or e.max() >= len(frames)
            or s.min() < CONTEXT + RECENT - 1 or s.max() >= frames.shape[1]):
        raise ValueError("Incomplete history")
    offsets = np.arange(1 - CONTEXT - RECENT, 1)
    return frames[e[:, None], s.astype(np.int64)[:, None] + offsets]


@torch.inference_mode()
def recent_error(model, history):
    """One 8-frame hindcast per row. The choice is independent of all future inputs."""
    if (history.ndim != 4 or history.shape[1:] != (CONTEXT + RECENT, 64, 64)
            or history.dtype != np.uint8 or not len(history)):
        raise ValueError("Expected 32 observed grey frames per start")
    errors = []
    for i in range(0, len(history), E.BATCH):
        x = torch.from_numpy(history[i:i + E.BATCH])
        prediction = model.dream(x[:, :CONTEXT].contiguous(), RECENT)
        target = x[:, CONTEXT:]
        if prediction.dtype != torch.uint8 or prediction.shape != target.shape:
            raise ValueError("Invalid decoded forecast")
        difference = prediction.int() - target.int()
        errors.append(difference.square().sum(dim=(1, 2, 3), dtype=torch.int64))
    return torch.cat(errors).numpy()


def choose(slow_sq, combined_sq):
    if (slow_sq.ndim != 1 or slow_sq.shape != combined_sq.shape
            or any(x.dtype != np.int64 or np.any(x < 0) or np.any(x > RECENT*64**2*255**2)
                   for x in (slow_sq, combined_sq))):
        raise ValueError("Invalid per-start errors")
    return combined_sq <= slow_sq


@torch.inference_mode()
def forecast(slow, combined, history, horizon=100):
    """Reference execution without the score archive. Make one choice per observation history."""
    fast = choose(recent_error(slow, history), recent_error(combined, history))
    result = np.empty((len(history), horizon, 64, 64), dtype=np.uint8)
    for use_fast, model in ((False, slow), (True, combined)):
        indices = np.flatnonzero(fast == use_fast)
        for i in range(0, len(indices), E.BATCH):
            take = indices[i:i+E.BATCH]
            context = torch.from_numpy(history[take, -CONTEXT:])
            result[take] = model.dream(context, horizon).numpy()
    return result, fast


def observations(fingerprints):
    inputs = {}
    for domain in E.DOMAINS:
        for name in E.EXAMS:
            exam = E.exam_for(A.env(domain), name)
            e, s = exam.regular()
            if (E.fingerprint(exam) != fingerprints[domain][name] or len(e) != 256
                    or s.min() < 63 or s.max() + 100 >= exam.T):
                raise ValueError(f"Unexpected source for {domain} {name}")
            inputs[domain, name] = e, s, histories(exam.frames, e, s)
    return inputs


def run(out, previous, mixed, first, seed, ordinary=False):
    marks = A.marks(mixed)
    inputs = observations(marks)
    frozen = {}
    for arm in (("Ordinary",) if ordinary else A.SPLIT):
        for step in A.STEPS:
            pending = [(path, meta) for d in E.DOMAINS
                       for path, meta in records(out, first, d, arm, seed, step, marks)
                       if not E.complete(path, meta)]
            if not pending:
                continue
            # vm-00190 verified every Decay slow checkpoint against the switch.
            use_switch = arm in ("Decay", "Ordinary")
            source, tick = ("Before", 0) if use_switch else ("Slow", step)
            slow = A.adapter(previous, first, source, seed, tick)
            combined = A.adapter(previous, first, arm, seed, step)
            try:
                for path, meta in pending:
                    key = meta["domain"], meta["exam"]
                    e, s, history = inputs[key]
                    if use_switch and key in frozen:
                        slow_sq = frozen[key]
                    else:
                        slow_sq = recent_error(slow.model, history)
                        if use_switch:
                            frozen[key] = slow_sq
                    combined_sq = recent_error(combined.model, history)
                    fast = choose(slow_sq, combined_sq)
                    E.save(path, dict(e=e, s=s, slow_sq=slow_sq, combined_sq=combined_sq, fast=fast), meta)
                    print(*key, path.name, flush=True)
            finally:
                slow.close()
                combined.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, default=E.DATA / "exp_00190")
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--first", choices=A.ORDERS, required=True)
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    p.add_argument("--ordinary", action="store_true", help="vm-00192 switch vs ordinary continuation")
    run(**vars(p.parse_args()))
