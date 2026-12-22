"""Open A/D/E and motion tests for private-vector continuations of vm-00317."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import assignment_eval as base
import competition_eval
from competition_inputs import SAVES, exam
import cross_data
import cross_discs
import cross_scores
from folio_eval import archive, decode
from folio_train import initial
from priming_audit import require
from stream_live import save
from trace_train import original
from vectors_eval import reconstruct
import vectors_train as vectors
from veto_eval import fingerprint, methods


ROWS = {**base.ROWS, "E": 896}


def selection(out, letter, arm):
    """Prefer an arm's own routes. Otherwise use the original vm-00318 trace."""
    path = out/arm/"selection.npz"
    if not path.exists():
        path = letter/"Steady"/"selection.npz"
    with np.load(path) as f:
        ticks = f["ticks"] if "ticks" in f else np.asarray(SAVES)
        require(ticks.ndim == 1 and ticks.dtype == np.int64 and len(ticks)
                and (np.diff(ticks) > 0).all(), "Invalid route times")
        routes = {w: f[w+"_route"] for w in ROWS}
    for w, v in routes.items():
        require(v.shape == (len(ticks), ROWS[w]) and v.dtype == np.uint8, "Invalid visual routes")
    return {int(t): {w: r[i] for w, r in routes.items()} for i, t in enumerate(ticks)}


def inventory(out, letter, arms, ticks):
    ids, unique, records = None, {}, {}
    for arm in arms:
        keys = selection(out, letter, arm)
        for t in ticks:
            require(t in keys, "Reading missing from selected routing trace")
            with np.load(out/arm/f"{t}.npz") as f:
                current, values = f["indices"], f["values"]
            if ids is None:
                ids = current
                require(ids.shape == (vectors.PRIVATE,) and ids.dtype == np.int64
                        and 0 <= ids[0] and ids[-1] < vectors.WIDTH and (np.diff(ids) > 0).all(),
                        "Invalid private coordinates")
            np.testing.assert_array_equal(current, ids, strict=True)
            require(values.ndim == 2 and values.shape[1] == len(ids) and len(values) >= 3
                    and values.dtype == np.float32 and np.isfinite(values).all(), "Invalid vectors")
            require(all((r < len(values)).all() for r in keys[t].values()), "Invalid slot number")
            names = tuple(fingerprint(row) for row in values)
            unique.update(zip(names, values, strict=True))
            records[arm, t] = names, keys[t]
    return ids, unique, records


def extra_inputs(codec):
    chunks = []
    histories = exam()["history"].reshape(896, 24, 16)
    for pages in np.split(histories, 14):
        x = torch.from_numpy(cross_data.render(pages)).cuda()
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
def forecasts(out, vision, discs, ids, unique):
    folder = out/"forecasts"
    folder.mkdir(exist_ok=True)
    pending = {k: v for k, v in unique.items() if not (folder/f"{k}.npz").is_file()}
    if not pending:
        return
    torch.use_deterministic_algorithms(True)
    state, _ = original(discs, 960000)
    codec, net = initial(vision, "cuda")
    np.testing.assert_array_equal(ids, vectors.indices("Vectors", net), strict=True)
    cases = {w: base.inputs(codec, w) for w in base.WORLDS}
    # The D layout stores the correct +7 horizon and samples for E too.
    extra = {"D": extra_inputs(codec)}
    for i, (name, values) in enumerate(pending.items(), 1):
        weights = reconstruct(state["weights"].numpy(), ids, values)
        data = base.candidate(codec, net, weights, cases)
        data.update({"E"+k[1:]: v for k, v in base.candidate(codec, net, weights, extra).items()})
        save(folder/f"{name}.npz", data)
        print("Saved predictor", i, "of", len(pending), name, flush=True)


def unpack(data):
    """Store compact row-level answers for repeated use across arms and checkpoints."""
    result = {}
    for w, size in ROWS.items():
        layout = "D" if w == "E" else w
        samples = list(base.SAMPLES[layout])
        loss, pixels, sample = (data[w+k] for k in ("_loss", "_pixels", "_sample"))
        require(loss.shape == (size, 2) and loss.dtype == np.float32 and (loss >= 0).all()
                and np.isfinite(loss.sum(1)).all(), "Invalid observation loss")
        require(pixels.shape == (size, 64, 64) and sample.shape == (len(samples), 8, 64, 64)
                and pixels.dtype == sample.dtype == np.uint8, "Invalid forecast")
        np.testing.assert_array_equal(sample[:, base.HORIZON[layout]-1], pixels[samples], strict=True)
        if w == "Discs":
            motion = cross_discs.read(np.arange(size), pixels)
            answer = np.stack([motion[k]["hits"] for k in ("food", "poison")], axis=1)
        else:
            cells = np.broadcast_to(np.arange(16), (7, 128, 16))
            answer = decode(pixels.reshape(7, 128, 64, 64), cells)[0].reshape(size, 16)
        result[w] = loss.sum(1), answer
    return result


def targets():
    truth = competition_eval.targets()
    truth["A"] = cross_scores.targets()["A"][1]["correct"].reshape(896, 16)
    require((truth["A"] != truth["D"]).sum() == 13349, "Wrong A/D denominator")
    return truth


def table(slots, key, truth):
    n = len(slots)
    evidence = {w: np.stack([v[w][0] for v in slots]) for w in ROWS}
    answers = {w: np.stack([v[w][1] for v in slots]) for w in ROWS}
    choices = {"Key": key, "Auto": {w: x.argmin(0) for w, x in evidence.items()}}
    for i, name in enumerate(methods(n)):
        choices[name] = {w: np.full(size, i) for w, size in ROWS.items()}
    different = truth["A"] != truth["D"]
    result = {}
    for method, ids in choices.items():
        selected = {w: answers[w][v, np.arange(len(v))] for w, v in ids.items()}
        a, d, e = (selected[w] == truth[w] for w in ("A", "D", "E"))
        food, poison = selected["Discs"].sum(0)
        both = int((d & e).sum())
        pct = dict(A=100*int(a.sum())/a.size, D=100*int(d.sum())/d.size, E=100*int(e.sum())/e.size,
                   Discs=100*int(food)/2048, poison=100*int(poison)/2048,
                   joint=100*int((a & d & different).sum())/int(different.sum()), DE=100*both/d.size)
        result[method] = dict(pct=pct, choice={w: np.bincount(v, minlength=n).tolist()
                                              for w, v in ids.items()},
                              D=int(d.sum()), E=int(e.sum()), both=both,
                              replacement=int((selected["D"] == truth["E"]).sum()),
                              reverse=int((selected["E"] == truth["D"]).sum()))
    return result


def score(out, unique, records, workers):
    truth = targets()
    cross_discs.cases()

    def one(name):
        with np.load(out/"forecasts"/f"{name}.npz") as f:
            return unpack(f)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cached = dict(zip(unique, pool.map(one, unique), strict=True))
    for (arm, tick), (names, key) in records.items():
        rows = table([cached[k] for k in names], key, truth)
        archive(out/arm/f"score_{tick}.json", rows, False)
        print(arm, tick, "Key", rows["Key"]["pct"], "Second", rows["Second"]["pct"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "letter", "vision", "discs"):
        p.add_argument("--"+name, type=Path, required=name in ("out", "letter"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", choices=("eval", "score"))
    p.add_argument("--ticks", type=int, choices=SAVES, nargs="+", default=SAVES)
    p.add_argument("--arms", nargs="+", default=("Ranked", "Shuffled"))
    args = p.parse_args()
    if args.workers < 1 or (args.only != "score" and (args.vision is None or args.discs is None)):
        p.error("Provide positive workers and both model paths for inference")
    if len(set(args.ticks)) != len(args.ticks) or len(set(args.arms)) != len(args.arms):
        p.error("Require distinct ticks and arms")
    ids, unique, records = inventory(args.out, args.letter, args.arms, args.ticks)
    if args.only != "score":
        forecasts(args.out, args.vision, args.discs, ids, unique)
    if args.only != "eval":
        score(args.out, unique, records, args.workers)
