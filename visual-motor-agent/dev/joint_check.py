"""CPU audit of joint A/D acquisition with different amounts of A practice.

The reported time and cumulative input digest advance on D alone. Every A
window advances the AdamW clock and occupies a separate row in the loss trace.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import balance_check as B
import cross_check as X
import recall_check as R
import recovery_check as K
import revisit_check as V
import shift_check as C
from folio_check import require


TIMES = (0, 500, 3000, 6000, 12000, 24000)
CONFIRM = 48000
GENTLE = "abadf69ec63c9e1811c7ce28be96b968213f33c9d2f60e9c405ffcf3a1639199"
TRACE = "65a09d768d8ce9f64e8d86740493feb8fe4d06723909f7754b182ca44d49429c"
SHAPES = dict(K.SHAPES, D=K.SHAPES["A"], D_video=K.SHAPES["A_video"])


def replay_ids(episodes, stride):
    """Start with Gentle's twelve A episodes, then draw other original A episodes."""
    require(stride > 0 and 0 < episodes <= 96, "Bad episode count or replay stride")
    initial = V.shift_ids()
    remaining = np.setdiff1d(np.arange(0, 1920, 2), initial)
    extra = np.random.default_rng(275).choice(remaining, 84, replace=False)
    return (initial+extra.tolist())[:(episodes+stride-1)//stride]


def inserted(n, stride):
    """A windows already consumed after exactly n D updates."""
    return (n+stride-1)//stride


def next_input(n, stride, ids, current):
    if n % stride:
        return current[:32]
    # One new A window is due now, before the next D update.
    block, index = divmod(n//stride, 469)
    replay = B.frames("A", ids[block], None)
    return replay[index:index+32]


def trace(folder, baseline, episodes, stride, lr, ids, old):
    with np.load(folder/"training.npz", allow_pickle=False) as data:
        require(set(data.files) == {"losses", "sha256", "replay_sha256"}, "Wrong trace fields")
        losses, hashes = data["losses"], data["sha256"]
        np.testing.assert_array_equal(data["replay_sha256"], old[ids], strict=True)
    n = episodes*469
    require(losses.shape == (n+inserted(n, stride), 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Bad loss trace")
    require(hashes.shape == (episodes, 32) and hashes.dtype == np.uint8, "Bad D input hashes")
    for i in ids:
        require(hashlib.sha256(B.frames("A", i, None)).digest() == old[i].tobytes(),
                f"Replay data differs from original A episode {i}")
    path = baseline/"Gentle/training.npz"
    require(V.fingerprint(path) == TRACE, "Changed Gentle trace")
    with np.load(path, allow_pickle=False) as gentle:
        np.testing.assert_array_equal(hashes, gentle["sha256"][:episodes], strict=True)
        # Same initial A update, then D windows until one of the two schedules
        # inserts another A. A different learning rate changes the second loss.
        shared = len(losses) if stride == 16 else 1+min(stride, 16)
        count = shared if lr == 7.5e-6 else 1
        np.testing.assert_array_equal(losses[:count], gentle["losses"][:count], strict=True)
    return hashes, losses


def archive(path):
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == set(SHAPES), f"Wrong forecast fields at {path}")
        data = {name: f[name] for name in SHAPES}
    for name, shape in SHAPES.items():
        require(data[name].shape == shape and data[name].dtype == np.uint8, f"Bad {name} images at {path}")
    for k in ("A", "D"):
        np.testing.assert_array_equal(data[k][:, 0], data[k+"_video"][:, 6])
    np.testing.assert_array_equal(data["Discs"][0], data["Discs_video"][7])
    return data


def percentages(row):
    joint = row["pairs"]["disagree"]
    require(joint["total"] == 13349 and row["A"]["total"] == row["D"]["total"] == 14336
            and row["Discs"]["food"]["n"] == 2048, "Wrong open controls or denominator")
    return dict(A=100*row["A"]["correct"]/14336, D=100*row["D"]["correct"]/14336,
                Discs=100*row["Discs"]["food"]["hits"]/2048, joint=100*joint["both"]/13349)


def reference(baseline, times):
    raw = (baseline/"summary.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == GENTLE, "Changed vm-00253 scores")
    original = json.loads(raw)["arms"]["Gentle"]
    result = {}
    for t in times:
        if t == 6000:
            continue
        key = f"forecast_{t}"
        saved = original["checkpoints"][str(t)]
        row = {k: original["results"][k][key]["plus7"]["external"] for k in ("A", "D")}
        row.update(pairs=saved["pairs"], Discs=original["results"]["Discs"][key])
        result[str(t)] = percentages(row)
    return result


def decision(rows):
    """Apply integer comparisons at full precision, including the continuation rule."""
    def passes(t):
        r = rows[str(t)]
        return (100*r["pairs"]["disagree"]["both"] >= 60*13349
                and 100*r["D"]["correct"] >= 80*14336
                and 100*r["Discs"]["food"]["hits"] >= 45*2048)

    first = next((t for t in TIMES[1:] if passes(t)), None)
    require((str(CONFIRM) in rows) == (first is not None), "Invalid 24k continuation decision")
    return first, first is not None and passes(24000) and passes(CONFIRM)


def training(folder, model, discs, baseline, stride, lr):
    require(stride in (16, 8, 4, 2, 1) and np.isfinite(lr) and lr > 0, "Invalid training configuration")
    info = json.loads((folder/"info.json").read_text())
    times = tuple(info["saves"])
    require(times in (TIMES, (*TIMES, CONFIRM)) and all(type(t) is int for t in times), "Wrong saves")
    episodes = times[-1]//500
    ids = replay_ids(episodes, stride)
    source, state = R.parent("Reverse", None, discs)
    weights, previous, prior = R.initial(folder, state, False)
    expected = dict(mode="Pixels", seed=1, prior_updates=900480, model=model.cfg, source=source,
                    lr=lr, stride=stride, replay_ids=ids, base_sha256=C.F.SHA256,
                    device="NVIDIA GeForce RTX 3090")
    for k, v in expected.items():
        require(info.get(k) == v, f"Incorrect {k}")
    require({p.name for p in folder.glob("*.pt")} == {f"{t}.pt" for t in times}, "Wrong checkpoint files")
    require({p.name for p in folder.glob("*.npz")} == {"training.npz", *(f"{t}.npz" for t in times)},
            "Wrong forecast files")
    _, original = V.original(discs)
    hashes, losses = trace(folder, baseline, episodes, stride, lr, ids, original)
    stream = hashlib.sha256()
    for ep in range(episodes):
        d = B.frames("D", ep, None)
        require(hashlib.sha256(d).digest() == hashes[ep].tobytes(), f"Wrong D episode {ep}")
        if ep*500 in times:
            torch.nn.utils.vector_to_parameters(weights, model.predictor.parameters())
            n = ep*469
            sample = next_input(n, stride, ids, d)
            C.F.loss_probe(model, sample.copy(), losses[n+inserted(n, stride)])
        stream.update(d)
        t = (ep+1)*500
        if t in times:
            extra = inserted((ep+1)*469, stride)
            weights, previous = C.checkpoint(folder, "Pixels", t, prior+extra, stream.hexdigest(), previous)
    print("Checked", episodes*469, "D updates and", extra, "A updates, inputs, clocks and sampled losses.",
          flush=True)
    return times


@torch.inference_mode()
def exam(model):
    a, templates, codes = K.exam(model)
    past, future, last, _, other = X.letters("D")
    d = C.IDS[future[:, :, 6]], C.IDS[last], C.IDS[other]
    np.testing.assert_array_equal(a[1], d[1])
    require(np.count_nonzero(a[0] != d[0]) == 13349, "Wrong paired targets")
    grid = C.pixels(past[:, K.SAMPLE_A]).reshape(-1, 24, 64, 64)
    d_codes = model.codes(torch.from_numpy(grid))
    both = torch.cat([d_codes, codes[len(grid):]])
    return {"A": a, "D": d}, templates, {"A": codes, "D": both}


def recount(images, answers, templates):
    hits, target, row = {}, {}, {}
    for key in ("A", "D"):
        truth, last, other = answers[key]
        target[key] = truth
        ids, clear = C.F.read_pixels(images[key], np.broadcast_to(np.arange(16), truth.shape))
        row[key] = C.counts(truth, ids, clear, last, other)
        correct = ids == truth
        hits[key] = {0: (correct, correct & clear)}
    row["pairs"] = X.paired(hits, target, 0)
    row["Discs"] = K.motion(images["Discs"], templates)
    row["pct"] = percentages(row)
    return row


def check(out, vision, discs, baseline, stride=8, lr=7.5e-6):
    model = C.F.initial(vision)
    folder = out/"Run"
    times = training(folder, model, discs, baseline, stride, lr)
    report = json.loads((out/"summary.json").read_text())
    answers, templates, codes = exam(model)
    rows = {}
    for t in times:
        X.restore(folder, t, model)
        images = archive(folder/f"{t}.npz")
        worst = 0.
        for k in ("A", "D"):
            samples = images[k][:, K.SAMPLE_A], images["Discs"][K.SAMPLE_MOTION], images[k+"_video"], images["Discs_video"]
            worst = max(worst, K.predict(model, codes[k], samples))
        row = recount(images, answers, templates)
        require(row == report["rows"][str(t)], f"Wrong score at {t}")
        rows[str(t)] = row
        print(t, row["pct"], "maximum sampled CPU RMSE", round(worst, 5), flush=True)
    gentle = reference(baseline, times)
    require(gentle["0"] == rows["0"]["pct"], "Different initial readings")
    first, confirmed = decision(rows)
    expected = dict(rows=rows, baseline=gentle, first_pass=first, confirmed=confirmed)
    require(expected == report, "Different baseline, first pass or confirmation")
    print("Verified all open scores, paired targets, first pass and confirmation.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "vision", "discs", "baseline"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=7.5e-6)
    torch.set_num_threads(4)
    check(**vars(parser.parse_args()))
