"""Task 00212. Compare controlled updates on disposable copies of each Feedback endpoint."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cadence as C
import cadence_check as check
from cadence_check import require
import returns_plan as P


STEPS = (0, 1, 8, 32, 64)
SPLIT = 1536
BOUNDARY = 120000
HALF, DECAY = P.FEEDBACK
KEY = f"H{HALF}"


def rms(x):
    return float(x.double().square().mean().sqrt())


def history(run, model):
    params = dict(model.named_parameters())
    rows = []
    for end in P.EARLY:
        for t in (end-2000, end):
            def weights(view):
                path = run / view / f"ckpt_{t:08d}.pt"
                return check.vector(check.load(path)["state"], params, path).double()
            w, s = weights("Live"), weights(KEY)
            rows.append(dict(tick=t, slow_rms=rms(s), fast_rms=rms(w-s),
                             slow_block_move=rms(s-prev) if t == end else None))
            prev = s
    return rows


def restore(model, trained):
    """Never share mutable moment, clock or average tensors with a saved endpoint."""
    model.load_state_dict(trained["state"])
    tr = C.Trainer(model, "Feedback", graph=False, halves=(HALF,), feedback=P.FEEDBACK)
    tr.average.values[KEY].copy_(trained["averages"][KEY])
    for opt, saved in zip(tr.opts, trained["optimizers"], strict=True):
        state = copy.deepcopy(saved)
        for group in state["param_groups"]:
            group.update(capturable=False, fused=False, foreach=False)
        opt.load_state_dict(state)
        for param, idx in zip(opt.param_groups[0]["params"], saved["param_groups"][0]["params"], strict=True):
            for k in ("step", "exp_avg", "exp_avg_sq"):
                value, original = opt.state[param][k], saved["state"][idx][k]
                require(value.data_ptr() != original.data_ptr() and torch.equal(value, original), k)
    require(torch.equal(tr.average.values[KEY], trained["averages"][KEY]), "slow restore")
    for name, p in model.named_parameters():
        require(torch.equal(p, trained["state"][name]), name)
    return tr


def offsets(j):
    # The final update window ends at index 1535 or earlier. The check begins at 1536.
    order = np.random.default_rng([212, j]).permutation(SPLIT-32+1)
    return order[:512].reshape(64, 8), np.linspace(SPLIT, 2000-32, 16, dtype=np.int64)


def repeats(frames, boundary=BOUNDARY):
    """Count exact prior clips. A new time index can still repeat prior images."""
    lookup = {}
    for start in range(boundary-31):
        tag = hashlib.sha256(frames[start]).digest()
        lookup.setdefault(tag, []).append(start)

    def count(starts):
        def seen(i):
            tag = hashlib.sha256(frames[i]).digest()
            return any(np.array_equal(frames[i:i+32], frames[k:k+32]) for k in lookup.get(tag, []))
        return sum(seen(i) for i in starts.ravel())

    return count


def batches(frames, j, exposure):
    if j not in range(4) or exposure not in ("seen", "unseen"):
        raise ValueError("Unknown probe")
    start = BOUNDARY + 2000 * (-1-j if exposure == "seen" else j)
    span = torch.from_numpy(frames[start:start+2000].copy())
    windows = span.unfold(0, 32, 1).movedim(-1, 1)
    train, hold = offsets(j)
    return start, windows[train], windows[hold]


@torch.no_grad()
def rmse(model, hold):
    z = model.codes(hold[:, :24])
    forecast = model.paint(model.block_codes(z))
    return rms(255 * forecast - hold[:, 24:].float())


def idle_path(live, slow, steps=STEPS):
    """The counterfactual with vanishing optimizer displacements, including rounding."""
    w, s = live.clone(), slow.clone()
    yield 0, w, s
    for i in range(1, steps[-1]+1):
        u = w.double()
        s = torch.lerp(s, u, C.rate(HALF))
        w = torch.lerp(u, s, C.rate(DECAY)).float()
        if i in steps:
            yield i, w, s


def probe(model, reader, trained, train, hold, idle):
    tr = restore(model, trained)
    w, s = tr.average.live, tr.average.values[KEY]
    before = s.clone()
    result = []
    for step in range(STEPS[-1]+1):
        if step:
            tr.step(train[step-1])
        if step not in STEPS:
            continue
        w0, s0 = idle[step]
        residual = w.double()-s
        with torch.no_grad():
            # The reader owns separate FP32 storage, independent of the live model.
            C.vector_to_parameters(s.float(), reader.parameters())
            result.append(dict(step=step, slow_rmse=rmse(reader, hold), live_rmse=rmse(model, hold),
                               fast_rms=rms(residual), slow_move=rms(s-before),
                               slow_extra=rms(s-s0), fast_extra=rms(residual-(w0.double()-s0))))
    for opt in tr.opts:
        require(all(state["step"].item() == trained["updates"]+STEPS[-1] for state in opt.state.values()),
                "AdamW clock")
    return result


def run(out, dest, domain, seed):
    folder = out / f"Feedback_s{seed}"
    require(folder.with_suffix(".status").read_text().strip() == "0", "unfinished Feedback run")
    info = check.read(folder / "info.json")
    require(info["arm"] == "Feedback" and info["seed"] == seed and info["block"] == 2000 and
            info["feedback"] == dict(transfer=HALF, decay=DECAY), "unexpected run settings")
    cfg = info["config"]["model"]
    require(cfg == check.MODEL, "wrong model")
    model, reader = C.L.Model(cfg), C.L.Model(cfg)
    trained = check.load(folder / "training.pt")
    require(trained["updates"] == 239938, "wrong endpoint")
    check.check_optimizers(trained["optimizers"], model, trained["updates"])
    live = check.vector(trained["state"], dict(model.named_parameters()), folder)
    idle = {i:(w,s) for i,w,s in idle_path(live, trained["averages"][KEY])}
    frames, _, _, tape = C.T.load(out, domain, seed, length=P.LENGTH)
    require(C.T.digest(frames[:BOUNDARY]) == check.read(folder / "streams.json")[domain]["frames"],
            "different exposure")
    last = check.DOMAINS[int(np.load(folder / "events.npy", mmap_mode="r")[-1,0])]
    require(last == check.DOMAINS[2-seed], "wrong last world")
    data = dict(seed=seed, domain=domain, last=last, tape=tape["frames"], torch=str(torch.__version__),
                history=history(folder, model), probes=[])
    count_repeats = repeats(frames)
    for j in range(4):
        for exposure in ("seen", "unseen"):
            start, train, hold = batches(frames, j, exposure)
            values = probe(model, reader, trained, train, hold, idle)
            update_offsets, check_offsets = offsets(j)
            data["probes"].append(dict(segment=j, exposure=exposure, start=start, timeline=values,
                                       prior_update_clips=count_repeats(start+update_offsets),
                                       prior_check_clips=count_repeats(start+check_offsets)))
            print(domain, seed, exposure, j, "complete", flush=True)
    folder = dest / "familiarity"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{domain}_s{seed}.json"
    tmp = path.with_suffix(".tmp")
    C.json_file(tmp, data)
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--domain", choices=check.DOMAINS, required=True)
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    torch.use_deterministic_algorithms(True)
    run(**vars(p.parse_args()))
