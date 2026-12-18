"""Task 00209. Store compressed copies or differences and test a history-only gate."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch

import gate as G
import gate_eval as T
from parts import sources, C, E


STEP = 20000
FORMATS = ("Half", "Old4", "Diff4", "Old8", "Diff8")
GROUP = 64


def payload(out, first, fmt, seed):
    if fmt not in FORMATS or first not in C.ORDERS or seed not in (1, 2):
        raise ValueError("Unexpected compression case")
    return out / "packed" / f"{first}_{fmt}_s{seed}.bin"


def encode(old, current, fmt):
    if fmt not in FORMATS or old.ndim != 1 or old.shape != current.shape:
        raise ValueError("Expected paired vectors")
    if not np.isfinite(old).all() or not np.isfinite(current).all():
        raise ValueError("Nonfinite parameter")
    if fmt == "Half":
        return old.astype("<f2").tobytes()
    values = old - current if fmt.startswith("Diff") else old
    rows = np.pad(values, (0, -len(values) % GROUP)).reshape(-1, GROUP)
    m = 7 if fmt.endswith("4") else 127
    scales = (np.abs(rows).max(axis=1) / m).astype("<f4")
    scales[scales == 0] = 1
    codes = (np.rint(rows / scales[:, None]).clip(-m, m) + m).astype(np.uint8).ravel()
    if m == 7:
        codes = codes[::2] | (codes[1::2] << 4)
    return scales.tobytes() + codes.tobytes()


def decode(buf, current, fmt):
    if fmt not in FORMATS or current.ndim != 1:
        raise ValueError("Invalid format or vector")
    if fmt == "Half":
        if len(buf) != 2 * current.size:
            raise ValueError("Bad half payload")
        return np.frombuffer(buf, dtype="<f2").astype(np.float32)
    n = (len(current) + GROUP - 1) // GROUP
    m = 7 if fmt.endswith("4") else 127
    if len(buf) != n * (4 + (GROUP // 2 if m == 7 else GROUP)):
        raise ValueError("Bad packed size")
    scales = np.frombuffer(buf, dtype="<f4", count=n)
    codes = np.frombuffer(buf, dtype=np.uint8, offset=4*n)
    if m == 7:
        codes = np.stack((codes & 15, codes >> 4), 1).ravel()
    if (codes > 2*m).any() or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Invalid scale or code")
    values = ((codes.astype(np.float32).reshape(n, GROUP) - m) * scales[:, None]).ravel()[:len(current)]
    return current + values if fmt.startswith("Diff") else values


def vector(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu().numpy()


def adapter(out, previous, first, fmt, seed):
    if fmt == "Full":
        return C.adapter(previous, first, "Before", seed, 0)
    candidate = C.adapter(previous, first, "Ordinary", seed, STEP)
    raw = payload(out, first, fmt, seed).read_bytes()
    recovered = decode(raw, vector(candidate.model), fmt)
    if not np.isfinite(recovered).all():
        raise ValueError("Invalid decoded model")
    torch.nn.utils.vector_to_parameters(torch.from_numpy(recovered), candidate.model.parameters())
    return candidate


def records(out, previous, gates, first, fmt, seed, domain, marks):
    gate = G.records(gates, first, domain, "Ordinary", seed, STEP, marks)
    old = C.records(previous, first, domain, "Before", seed, 0, marks)
    live = C.records(previous, first, domain, "Ordinary", seed, STEP, marks)
    if fmt != "Full":
        packed = payload(out, first, fmt, seed).read_bytes()
        digest = hashlib.sha256(packed).hexdigest()
    for name, a, b, c in zip(E.EXAMS, gate, old, live, strict=True):
        if any(rec[1]["exam"] != name for rec in (a, b, c)):
            raise ValueError("Unequal recordings")
        if fmt == "Full":
            yield None, None, a, b, c
            continue
        path = Path(domain) / name / f"{first}_{fmt}_s{seed}"
        extra = dict(fmt=fmt, packed=digest, size=len(packed))
        choice = out / "choices" / path, dict(a[1], **extra, arm="Compressed")
        forecast = out / "exams" / path, dict(c[1], **extra, arm="Compressed", life=path.name)
        yield choice, forecast, a, b, c


def score(out, previous, gates, mixed, first, fmt, seed):
    marks = C.marks(mixed)
    sources(previous, first, seed, STEP)
    path = payload(out, first, fmt, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = C.adapter(previous, first, "Before", seed, 0)
    live = C.adapter(previous, first, "Ordinary", seed, STEP)
    raw = encode(vector(old.model), vector(live.model), fmt)
    if path.exists():
        if raw != path.read_bytes():
            raise ValueError("Inconsistent payload")
    else:
        path.write_bytes(raw)
    old.close()
    live.close()
    del old, live, raw
    candidate = adapter(out, previous, first, fmt, seed)
    for d in E.DOMAINS:
        for choice, forecast, gate, _, _ in records(out, previous, gates, first, fmt, seed, d, marks):
            if E.complete(*choice) and E.complete(*forecast):
                continue
            name = choice[1]["exam"]
            exam = E.exam_for(C.env(d), name)
            if E.fingerprint(exam) != marks[d][name]:
                raise ValueError("Unexpected recording")
            e, s = exam.regular()
            stored = T.read(*gate)
            np.testing.assert_array_equal(e, stored["e"])
            np.testing.assert_array_equal(s, stored["s"])
            slow = G.recent_error(candidate.model, G.histories(exam.frames, e, s))
            ordinary = stored["combined_sq"]
            use = G.choose(slow, ordinary)
            E.save(choice[0], dict(e=e, s=s, slow_sq=slow, combined_sq=ordinary, fast=use), choice[1])
            # Forecast only after the history-only choices have been published.
            arrays = E.score(candidate, exam)
            metrics = E.measure(arrays, d)
            E.save(forecast[0], arrays, dict(forecast[1], held={k: metrics[k] for k in E.KINDS[d]}))
            print(path.name, d, name, flush=True)
    candidate.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "mixed", "gates"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--first", choices=C.ORDERS, required=True)
    p.add_argument("--fmt", choices=FORMATS, required=True)
    p.add_argument("--seed", choices=(1, 2), type=int, required=True)
    score(**vars(p.parse_args()))
