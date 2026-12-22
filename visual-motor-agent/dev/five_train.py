"""Task 00382. Five complete, independent predictors compete on observed errors."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import assignment_train as A
from correction_model import check_base
from folio_eval import archive
from priming_audit import require

N = 5
ARMS = ("Greedy", "Quarter")
MARGINS = {"Greedy":0., "Quarter":.25}
VISITS = (("A", 2000, 48), ("D", 0, 48), ("Discs", 960, 48), ("A", 2048, 24), ("D", 48, 24))
PLAN, SAVES = A.schedule(VISITS)


def choose(loss, previous, margin):
    """At zero margin use the lowest-index minimum. Otherwise favor the incumbent."""
    total = loss.sum(axis=1)
    require(loss.shape == (N, 2) and (loss >= 0).all() and np.isfinite(total).all()
            and 0 <= margin < 1, "Invalid evidence")
    best = int(total.argmin())
    if previous is None or not margin:
        return best
    require(0 <= previous < N, "Unknown incumbent")
    return best if float(total[best]) < (1-margin)*float(total[previous]) else previous


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def store(folder, x):
    """Write immutable rows only once, even when the same writer wins repeatedly."""
    name = digest(x)
    path = folder/(name+".npy")
    if not path.exists():
        tmp = path.with_suffix(".pending")
        with tmp.open("xb") as f:
            np.save(f, x, allow_pickle=False)
        tmp.rename(path)
    return name


def snapshot(folder, tick, trainers, full):
    rows = [s.bank.rows[0].detach().cpu().numpy() for s in trainers]
    for row in rows:
        require(row.shape == (3, 2699200) and row.dtype == np.float32 and np.isfinite(row).all()
                and (row[2] >= 0).all(), "Invalid predictor")
    state = dict(weights=[store(folder/"weights", r[0]) for r in rows],
                 moments=[store(folder/"moments", r[1:]) for r in rows] if full else None,
                 steps=[int(s.bank.steps.item()) for s in trainers])
    archive(folder/f"state_{tick}.json", state, False)


def repository(folder, tick):
    return json.loads((folder/f"state_{tick}.json").read_text())


def load_rows(folder, names, shape):
    rows = {}
    for name in dict.fromkeys(names):
        require(len(name) == 64 and all(c in "0123456789abcdef" for c in name), "Invalid row name")
        x = np.load(folder/(name+".npy"), allow_pickle=False)
        require(x.shape == shape and x.dtype == np.float32 and digest(x) == name
                and np.isfinite(x).all(), "Changed model row")
        rows[name] = x
    require(len(names) == N, "Wrong bank size")
    return np.stack([rows[name] for name in names])


def load_weights(folder, tick):
    return load_rows(folder/"weights", repository(folder, tick)["weights"], (2699200,))


def load_state(folder, tick):
    state = repository(folder, tick)
    m = state["moments"]
    moments = load_rows(folder/"moments", m, (2, 2699200)) if m is not None else None
    return load_weights(folder, tick), moments, np.array(state["steps"], np.int64)


def prepare(out, arm, codec, source, visits, saves, margin):
    folder = out/arm
    folder.mkdir(parents=True, exist_ok=False)
    for part in ("weights", "moments"):
        (folder/part).mkdir()
    info = dict(arm=arm, source=source, seed=1, visits=visits, saves=saves, n=N, margin=margin,
                base_sha256=A.shared_vision.SHA256, frames_sha256=A.TAPE_DIGEST,
                prior_updates=A.PRIOR, model=codec.cfg, lr=A.T.M.LR,
                torch=str(torch.__version__), cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    archive(folder/"info.json", info, False)
    return folder


def row_digest(learner):
    return np.frombuffer(hashlib.sha256(learner.bank.rows[0].detach().cpu().numpy()).digest(), np.uint8)


def fit(out, arm, vision, discs, tape, *, visits=VISITS, margin=None):
    """Use only completed observations. The data source alone knows the visits."""
    plan, saves = A.schedule(visits)
    A.check_schedule(plan)
    frames = A.read_tape(tape, True)
    require(hashlib.sha256(frames).hexdigest() == A.TAPE_DIGEST, "Unexpected Discs recording")
    codec, trainers, source = A.initialize(vision, discs, N)
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    if margin is None:
        margin = MARGINS[arm]
    folder = prepare(out, arm, codec, source, visits, saves, margin)
    chosen = np.empty(len(plan), np.uint8)
    scores = np.empty((len(plan), N, 2), np.float32)
    hashes = np.empty((len(plan), 32), np.uint8)
    losses = trainers[0].bank.rows.new_empty((len(plan), 469, 2))
    rows = np.empty((len(plan)+1, N, 32), np.uint8)
    rows[0] = np.stack([row_digest(t) for t in trainers])
    ends = set(500*np.cumsum([v[2] for v in visits]))
    snapshot(folder, 0, trainers, True)
    start = time.monotonic()
    for i, task in enumerate(plan):
        x = A.data.frames(*task, frames)
        hashes[i] = np.frombuffer(hashlib.sha256(x).digest(), np.uint8)
        batch = torch.from_numpy(x).cuda()
        scores[i] = A.evidence(codec, trainers, batch[:24].clone())
        winner = choose(scores[i], int(chosen[i-1]) if i else None, margin)
        chosen[i] = winner
        frozen = [(t.bank, t.bank.rows.clone()) for j,t in enumerate(trainers) if j != winner]
        for j in range(469):
            losses[i,j].copy_(trainers[winner].step(batch[None,j:j+32])[2:4])
        for bank, before in frozen:
            require(torch.equal(bank.rows, before), "Idle model or moments changed")
        rows[i+1] = rows[i]
        rows[i+1,winner] = row_digest(trainers[winner])
        for j,t in enumerate(trainers):
            count = int((chosen[:i+1] == j).sum())*469
            require(t.count == count and t.bank.steps.item() == A.PRIOR+count, "Wrong clock")
        tick = (i+1)*500
        if tick in saves:
            check_base(codec, visual)
            require(torch.isfinite(losses[:i+1]).all().item(), "Nonfinite loss")
            snapshot(folder, tick, trainers, tick in ends)
            print(arm, tick, np.bincount(chosen[:i+1], minlength=N).tolist(),
                  "writer", winner+1, round(time.monotonic()-start, 2), "seconds", flush=True)
    np.savez(folder/"training.npz", sha256=hashes, chosen=chosen, scores=scores,
             losses=losses.cpu().numpy(), row_sha256=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "discs", "tape"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        fit(**vars(p.parse_args()))
