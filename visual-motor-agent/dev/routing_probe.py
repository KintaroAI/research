"""Task 00279. Inspect ordered context and simultaneous forecasts of frozen vm-00263.

No updates or controller interventions. The route diagnostic receives only
observed pixels and the frozen codes from the original forward pass.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_data
import cross_discs
import cross_scores
from folio_eval import archive, decode
import recovery_eval
import shift_train
from shift_scores import GLYPHS


SOURCE = {
    "summary.json": "8350f05214f2111074124aa2ef6cfb5d1d2bd226d3cf9ecb6bd7ba408daa5f96",
    "Run/48000.pt": "c6e442c0afa30baf20c2601a10f36640dde5bcb979ba75415817cddb8902f90f",
    "Run/48000.npz": "c02ee13640771fd6239ebd66e9ff870cd186ead13c14b26abce23842c469447c",
}
RULES = ("A", "D")


def tiles(image):
    """Match the 4 by 4 spatial grid of frozen vision."""
    return image.reshape(4, 16, 4, 16).transpose(0, 2, 1, 3).reshape(16, 256)


def match(source, destination):
    """For each destination, find the nearest source and flag tied minima."""
    diff = destination[:, None].astype(np.float64)-source[None]
    cost = np.einsum("ijk,ijk->ij", diff, diff)
    indices = cost.argmin(1)
    unique = (cost == cost.min(1, keepdims=True)).sum(1) == 1
    return indices, unique


def stable_clip(start, stop, size=4):
    """Latest original non-overlapping clip fully inside [start, stop)."""
    i = stop//size-1
    return i if i*size >= start else None


@dataclass
class Context:
    indices: np.ndarray
    unique: np.ndarray
    observed: np.ndarray
    reference: np.ndarray
    mismatch: np.ndarray
    reverse: np.ndarray
    changed: np.ndarray
    code: tuple | None
    age: int
    interval: int


def extract(history, codes=None):
    """U, V and W are the last three runs of identical frames.

    Estimate the association strictly on U and V. Only then use W to check it.
    No labels, glyph templates, age input or forecast targets are arguments.
    """
    if history.shape != (24, 64, 64) or history.dtype != np.uint8:
        raise ValueError("Expected 24 observed grayscale frames")
    starts = np.r_[0, 1+np.flatnonzero(np.any(history[1:] != history[:-1], axis=(1, 2)))]
    if len(starts) < 3:
        return None
    a, b, c = map(int, starts[-3:])
    u, v, w = (tiles(history[i]) for i in (a, b, c))
    ids, unique = match(u, v)
    backwards, _ = match(v, u)
    ca, cb = stable_clip(a, b), stable_clip(b, c)
    code = None
    if codes is not None and ca is not None and cb is not None:
        if codes.shape != (6, 64, 4, 4):
            raise ValueError("Expected six original clips")
        code = match(codes[ca].reshape(64, 16).T, codes[cb].reshape(64, 16).T)

    def error(estimate):
        return ((estimate.astype(np.int32)-w)**2).sum(1, dtype=np.int64)

    reference = error(v)
    return Context(ids, unique, w, reference, error(v[ids]), error(v[backwards]),
                   reference > 0, code, 23-c, c-b)


def summarize(contexts):
    """Summarize the observed V → W change, excluding static destinations."""
    counts = Counter()
    ages, intervals, maps = Counter(), Counter(), Counter()
    for r in contexts:
        if r is None:
            continue
        ages[str(r.age)] += 1
        intervals[str(r.interval)] += 1
        maps[tuple(r.indices)] += 1
        active = r.changed
        counts.update(dict(
            supported=1, slots=len(active), changed=active.sum(),
            unique_changed=r.unique[active].sum(), copy_sse=r.reference.sum(),
            map_sse=r.mismatch[active].sum(), reverse_sse=r.reverse[active].sum(),
            exact_changed=(r.mismatch[active] == 0).sum(),
            reverse_exact_changed=(r.reverse[active] == 0).sum(),
            better_changed=(r.mismatch[active] < r.reference[active]).sum(),
            improved=int(r.mismatch[active].sum() < r.reference.sum()),
            exact_pages=int(not r.mismatch.any())))
        if r.code is not None:
            idx, valid = r.code
            counts.update(dict(code_histories=1, code_slots=len(idx), code_ties=(~valid).sum(),
                               code_agreement=((idx == r.indices) & valid & r.unique).sum(),
                               code_exact_pages=int(np.all((idx == r.indices) & valid & r.unique))))
    return dict(total=len(contexts), ages=ages, intervals=intervals, distinct_maps=len(maps),
                **{k: int(v) for k, v in counts.items()})


def timing(pages, targets):
    """Compare the simultaneous +7 and +8 on the identical age-zero target."""
    ans, copy, truth = {}, {}, {}
    for key in RULES:
        controls = targets[key][1]
        glyphs = GLYPHS[cross_data.exam(key)["future"]]
        np.testing.assert_array_equal(glyphs[0, :, 6], glyphs[0, :, 7])
        truth[key] = controls["correct"][0]
        copy[key] = controls["copy"][0]
        np.testing.assert_array_equal(glyphs[0, :, 6], truth[key])
        ans[key] = decode(pages[key][:, 6:8], np.broadcast_to(np.arange(16), (128, 2, 16)))[0]
    mask = truth["A"] != truth["D"]
    def paired(j):
        return ((ans["A"][:, j] == truth["A"]) & (ans["D"][:, j] == truth["D"]))[mask]
    p, q = paired(0), paired(1)
    wrong = {}
    for k in RULES:
        bad = mask & (ans[k][:, 0] != truth[k])
        wrong[k] = dict(misses=int(bad.sum()), copy=int((ans[k][:, 0][bad] == copy[k][bad]).sum()))
    return dict(total=int(mask.sum()), plus7=int(p.sum()), plus8=int(q.sum()),
                gained=int((~p & q).sum()), lost=int((p & ~q).sum()), wrong_at_7=wrong)


def positions(contexts, targets):
    """Count retained information in the directed matches. No decoding by the network."""
    indices, last, correct, evidence = {}, {}, {}, {}
    for key in RULES:
        rows = contexts[key]
        indices[key] = np.stack([r.indices for r in rows]).reshape(7, 128, 16)
        last[key] = np.stack([r.observed for r in rows]).reshape(7, 128, 16, 256)
        expected = targets[key][1]["correct"]
        correct[key] = expected
        current = targets[key][1]["copy"]
        gathered = np.take_along_axis(current, indices[key], axis=2)
        evidence[key] = gathered == expected
    np.testing.assert_array_equal(last["A"], last["D"])
    conflict = correct["A"] != correct["D"]
    different = indices["A"] != indices["D"]
    return dict(identical_final_pairs=int(np.prod(conflict.shape[:2])),
                different_maps=int(different.any(2).sum()), different_sources=int(different.sum()),
                conflicts=int(conflict.sum()), separated_conflicts=int(different[conflict].sum()),
                matching_both=int((evidence["A"] & evidence["D"])[conflict].sum()))


@torch.inference_mode()
def probe(out, vision, parent):
    for name, digest in SOURCE.items():
        if hashlib.sha256((parent/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed vm-00263 source {name}")
    state = shift_train.checkpoint(parent/"Run", 48000, "Pixels")
    codec, model = shift_train.initial(vision, "cuda")
    shift_train.M.bind(state["weights"].cuda(), model.parameters())
    histories, contexts, frames, age0, read = {}, {}, {}, {}, {}
    for key in RULES:
        ids = cross_data.exam(key)["history"].reshape(-1, 24, 16)
        batches = list(recovery_eval.batches(codec, ids, True))
        forecast = recovery_eval.decode(codec, model, batches).reshape(7, 128, 8, 64, 64)
        with np.load(parent/"Run/48000.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(forecast[:, :, 6], saved[key], strict=True)
            np.testing.assert_array_equal(forecast[:, 0], saved[key+"_video"], strict=True)
        age0[key] = forecast[0].copy()
        histories[key] = cross_data.render(ids[0])
        codes = torch.cat(batches).cpu().numpy()
        contexts[key] = [extract(cross_data.render(x), z) for x, z in zip(ids, codes, strict=True)]
        frames[key] = forecast[:, :, 6].copy()
    motion = [extract(h) for h in cross_discs.cases()[0]]
    # All features and original forecasts are fixed before consulting the scoring key.
    targets = cross_scores.targets()
    for key in RULES:
        read[key] = decode(frames[key], np.broadcast_to(np.arange(16), (7, 128, 16)))
    pairs = cross_scores.paired(read["A"], read["D"], *(targets[k][1]["correct"] for k in RULES))
    published = json.loads((parent/"summary.json").read_text())["rows"]["48000"]["pairs"]
    if pairs != published:
        raise ValueError("Open paired counts differ from the published result")
    counts = timing(age0, targets)
    if counts["plus7"] != pairs["ages"]["0"]["disagree"]["both"]:
        raise ValueError("Inconsistent horizon scoring")
    metrics = dict(positions=positions(contexts, targets), age_zero=counts,
                   A=summarize(contexts["A"]), D=summarize(contexts["D"]), Discs=summarize(motion),
                   source=SOURCE)
    example = dict(history=np.stack([histories[k] for k in RULES]),
                   routes=np.stack([contexts[k][0].indices for k in RULES]),
                   forecast=np.stack([age0[k][0] for k in RULES]),
                   future=np.stack([cross_data.render(cross_data.exam(k)["future"][0, 0])
                                    for k in RULES]))
    out.mkdir(parents=True, exist_ok=True)
    for name, arrays in (("example", example), ("age0", age0)):
        with (out/f"{name}.npz").open("xb") as f:
            np.savez_compressed(f, **arrays)
    archive(out/"summary.json", metrics, False)
    print("Matched original +7 images, complete video examples and all paired counts.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("out", "vision", "parent"):
        parser.add_argument("--"+option, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        probe(**vars(parser.parse_args()))
