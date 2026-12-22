"""Task 00335 onward. Evaluate each distinct predictor once across four open worlds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

import assignment_eval as base
import cross_discs
import cross_scores
from folio_eval import archive, decode
from folio_train import initial
import fourth_eval as court
from priming_audit import require
from stream_live import save
from trace_train import original
from vectors_eval import reconstruct
import vectors_train as vectors


ROWS = {**base.ROWS, "Breakout": court.ROWS}
NAMES = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth",
         "Ninth", "Tenth", "Eleventh", "Twelfth", "Thirteenth", "Fourteenth", "Fifteenth",
         "Sixteenth", "Seventeenth", "Eighteenth", "Nineteenth", "Twentieth")


def methods(n):
    return tuple(NAMES[i] if i < len(NAMES) else f"Slot{i+1}" for i in range(n))


def fingerprint(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def inventory(out):
    with np.load(out/"selection.npz") as f:
        ticks = f["ticks"]
        require(ticks.ndim == 1 and ticks.dtype == np.int64 and len(ticks) and ticks[0] >= 0
                and (np.diff(ticks) > 0).all(), "Invalid checkpoint times")
        routes = {w: f[w+"_route"] for w in ROWS}
        for w, v in routes.items():
            require(v.shape == (len(ticks), ROWS[w]) and v.dtype == np.uint8, "Invalid visual routes")
    indices, unique, records = None, {}, {}
    for i, t in enumerate(ticks):
        with np.load(out/f"{t}.npz") as f:
            ids, values = f["indices"], f["values"]
        if indices is None:
            indices = ids
            require(ids.shape == (vectors.PRIVATE,) and ids.dtype == np.int64
                    and 0 <= ids[0] and ids[-1] < vectors.WIDTH and (np.diff(ids) > 0).all(),
                    "Bad private coordinates")
        np.testing.assert_array_equal(ids, indices, strict=True)
        require(values.ndim == 2 and values.shape[1] == len(indices) and len(values) >= 3
                and values.dtype == np.float32 and np.isfinite(values).all(), "Invalid private values")
        names = tuple(fingerprint(v) for v in values)
        unique.update(zip(names, values, strict=True))
        key = {w: v[i] for w, v in routes.items()}
        require(all((v < len(names)).all() for v in key.values()), "Invalid slot number")
        records[int(t)] = names, key
    return indices, unique, records


def court_inputs(codec):
    chunks = []
    for frames in np.split(court.visible(), court.ROWS//64):
        x = torch.from_numpy(frames).cuda()
        masked = x.clone()
        masked[:, 16:] = 0
        prefix = codec.codes(masked)[:, :4].contiguous()
        masked[:, :16] = 0
        masked[:, 16:] = x[:, 16:]
        target = codec.codes(masked)[:, 4:]
        whole = codec.codes(x)
        require(torch.equal(torch.cat((prefix, target), 1), whole), "Evidence crossed the split")
        chunks.append((prefix, target, x[:, 16:], whole))
    return chunks


@torch.inference_mode()
def forecasts(out, vision, discs, indices, unique):
    torch.use_deterministic_algorithms(True)
    state, _ = original(discs, 960000)
    codec, net = initial(vision, "cuda")
    np.testing.assert_array_equal(indices, vectors.indices("Vectors", net), strict=True)
    cases = {w: base.inputs(codec, w) for w in base.WORLDS}
    # Both moving worlds use +8 and keep one full forecast for the same first row.
    breakout = {"Discs": court_inputs(codec)}
    folder = out/"forecasts"
    folder.mkdir(exist_ok=True)
    for i, (name, values) in enumerate(unique.items(), 1):
        weights = reconstruct(state["weights"].numpy(), indices, values)
        data = base.candidate(codec, net, weights, cases)
        extra = base.candidate(codec, net, weights, breakout)
        data.update({k.replace("Discs", "Breakout"): v for k, v in extra.items()})
        save(folder/f"{name}.npz", data)
        print("Saved predictor", i, "of", len(unique), name, flush=True)


def detect(images):
    """One [eligible, hit, missed] triple per object and open +8 forecast."""
    batches = []
    for seed, part in zip(court.FRAMES, np.split(images, len(court.FRAMES)), strict=True):
        exam, e, s = court.recording(seed)
        distance, found, kinds = court.W.read_things(exam, e, s+7, part[:, None])
        require(tuple(kinds) == court.KINDS, "Wrong court targets")
        valid = ~np.isnan(distance)
        triples = np.stack((valid, valid & found & (distance <= court.W.HOLD), valid & ~found), -1)
        batches.append(triples[:, :, 0].transpose(1, 0, 2))
    return np.concatenate(batches)


def unpack(data):
    """Cache only the observation errors and each row's answer or detector counts."""
    result = {}
    for w, size in ROWS.items():
        layout = "Discs" if w == "Breakout" else w
        samples = list(base.SAMPLES[layout])
        loss, pixels, sample = (data[w+k] for k in ("_loss", "_pixels", "_sample"))
        require(loss.shape == (size, 2) and loss.dtype == np.float32 and (loss >= 0).all()
                and np.isfinite(loss.sum(1)).all(), "Invalid observation loss")
        require(pixels.shape == (size, 64, 64) and sample.shape == (len(samples), 8, 64, 64)
                and pixels.dtype == sample.dtype == np.uint8, "Invalid forecast")
        np.testing.assert_array_equal(sample[:, base.HORIZON[layout]-1], pixels[samples], strict=True)
        if w in ("A", "D"):
            cells = np.broadcast_to(np.arange(16), (7, 128, 16))
            answer = decode(pixels.reshape(7, 128, 64, 64), cells)[0].reshape(size, 16)
        elif w == "Discs":
            motion = cross_discs.read(np.arange(size), pixels)
            answer = np.stack([motion[k]["hits"] for k in ("food", "poison")], axis=1)
        else:
            answer = detect(pixels)
        result[w] = loss.sum(1), answer
    return result


def table(slots, key, truth, copy):
    n = len(slots)
    evidence = {w: np.stack([v[w][0] for v in slots]) for w in ROWS}
    answers = {w: np.stack([v[w][1] for v in slots]) for w in ROWS}
    choices = {"Key": key, "Auto": {w: x.argmin(0) for w, x in evidence.items()}}
    for i, name in enumerate(methods(n)):
        choices[name] = {w: np.full(size, i) for w, size in ROWS.items()}
    result = {}
    for method, ids in choices.items():
        chosen = {w: answers[w][v, np.arange(len(v))] for w, v in ids.items()}
        a, d = (chosen[w] == truth[w] for w in ("A", "D"))
        diff = truth["A"] != truth["D"]
        food, poison = chosen["Discs"].sum(0)
        pct = dict(A=100*int(a.sum())/a.size, D=100*int(d.sum())/d.size,
                   Discs=100*int(food)/2048, poison=100*int(poison)/2048,
                   joint=100*int((a & d & diff).sum())/int(diff.sum()))
        row = dict(pct=pct, choice={w: np.bincount(v, minlength=n).tolist() for w, v in ids.items()})
        for k, counts in zip(court.KINDS, chosen["Breakout"].sum(0), strict=True):
            row[k] = dict(zip(("n", "hits", "misses"), counts.tolist(), strict=True))
        result[method] = row
    result["Copy"] = copy
    return result


def score(out, unique, records, workers):
    truth = {w: t[1]["correct"].reshape(896, 16) for w, t in cross_scores.targets().items()}
    require((truth["A"] != truth["D"]).sum() == 13349, "Wrong joint denominator")
    cross_discs.cases()
    copy = court.measure(court.visible()[:, -1])

    def one(name):
        with np.load(out/"forecasts"/f"{name}.npz") as f:
            return unpack(f)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cached = dict(zip(unique, pool.map(one, unique), strict=True))
    rows = {}
    for tick, (names, key) in records.items():
        rows[str(tick)] = table([cached[k] for k in names], key, truth, copy)
        print(tick, rows[str(tick)]["Key"], flush=True)
    archive(out/"scores.json", rows, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vision", type=Path)
    p.add_argument("--discs", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", choices=("eval", "score"))
    args = p.parse_args()
    if args.workers < 1 or (args.only != "score" and (args.vision is None or args.discs is None)):
        p.error("Provide positive workers and both model paths for inference")
    indices, unique, records = inventory(args.out)
    if args.only != "score":
        forecasts(args.out, args.vision, args.discs, indices, unique)
    if args.only != "eval":
        score(args.out, unique, records, args.workers)
