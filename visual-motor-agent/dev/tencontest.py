"""Task 00406. Two independent online learners, one read-only trial at a time."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import Trainer, M, C, errors, archive as arrays
from correction_model import check_base
from five_train import store
from folio_eval import archive
from priming_audit import require
import shared_vision

N = 10
END = 1_000_000
SAVES = (0, 6000, 30000, 60000, 120000, 240000, 480000, 720000,
         820000, 850000, 880000, 910000, 940000, 970000, END)
FULL = (0, 6000, 120000, 480000, 820000, 970000, END)
ORIGINS = np.arange(40, END-7, 16, dtype=np.int64)
MODEL_SEED = 23301


class Contest:
    def __init__(self, size=N):
        self.size = size
        self.rng = np.random.default_rng([406,1])
        self.waiting = []
        self.active = []

    def start(self, scores):
        require(scores.shape == (self.size,) and np.isfinite(scores).all() and (scores >= 0).all(),
                "Invalid opening scores")
        self.active = np.argsort(scores, kind="stable")[:2].tolist()

    def entrants(self):
        if not self.waiting:
            inactive = [k for k in range(self.size) if k not in self.active]
            self.waiting = self.rng.permutation(inactive).tolist()
        return [*self.active, self.waiting.pop()]

    def decide(self, ids, scores):
        require(list(ids[:2]) == self.active and len(set(ids)) == 3 and min(ids) >= 0 and max(ids) < self.size
                and scores.shape == (3,) and np.isfinite(scores).all() and (scores >= 0).all(),
                "Invalid contest")
        # An incumbent keeps a tie against the challenger. Rank tied incumbents by ID.
        order = sorted(range(3), key=lambda i: (scores[i], i == 2, ids[i]))
        if order[-1] != 2:
            self.waiting.clear()
        self.active = [ids[i] for i in order[:2]]


def initialize(vision, device="cuda", *, graph=True):
    codec = shared_vision.load(device, folder=vision)
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(MODEL_SEED).get_state())
        template = C.L.Model(codec.cfg).predictor.to(device).eval().requires_grad_(False)
        bank = M.Bank(template, N, 2)
        for row in bank.rows[1:]:
            row[0].copy_(M.flat(C.L.Model(codec.cfg).predictor.parameters()).detach())
    require(bank.rows.shape == (N,3,2699200) and not bank.steps.any()
            and not bank.rows[:,1:].any(), "Bad initialization")
    return Pair(codec, template, bank, graph=graph)


class Pair(Trainer):
    """Reuse the individual objectives and private AdamW states of vm-00218."""
    def __init__(self, codec, template, bank, *, graph):
        super().__init__(codec, template, bank, graph=graph)
        self.ids = self.ids[:2]
        self.trial_ids = self.ids.new_empty(3)
        self.history = self.batch.new_empty((1,24,64,64))
        self.trial_graph = None
        self.issued = 0

    def _forecast(self):
        z = self.codec.codes(self.history)
        torch.index_select(self.bank.rows[:,0], 0, self.trial_ids, out=self.buffers[:3])
        nxt = z[:,-1:] + torch.cat([net.ahead_block(z) for net in self.readers[:3]])
        return self.codec.paint(nxt)

    @torch.no_grad()
    def issue(self, history, ids):
        """Return an immutable forecast before advancing any optimizer for this tick."""
        require(history.shape == self.history.shape and len(ids) == 3, "Invalid trial")
        self.history.copy_(history)
        self.trial_ids.copy_(torch.tensor(ids, dtype=torch.long))
        self.issued += 1
        if self.issued <= 5 or not self.graph:
            return self._forecast()
        if self.trial_graph is None:
            self.trial_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.trial_graph, stream=torch.cuda.current_stream()):
                self.answer = self._forecast()
        self.trial_graph.replay()
        return self.answer.clone()

    def calibrate(self, history):
        chunks = []
        size = len(self.bank.rows)
        for j in range(0, size, 3):
            ids = list(range(j, min(j+3,size)))
            chunks.append(self.issue(history, (ids+[0,1])[:3])[:len(ids)])
        return torch.cat(chunks)

    def activate(self, active):
        self.ids.copy_(torch.tensor(active, dtype=torch.long))


def snapshot(folder, tick, trainer, active, full=FULL):
    data = trainer.bank.rows.detach().cpu().numpy()
    require(np.isfinite(data).all() and (data[:,2] >= 0).all(), "Invalid state")
    weights = [store(folder/"weights", r[0]) for r in data]
    moments = [store(folder/"moments", r[1:]) for r in data] if tick in full else None
    if tick == 0:
        require(len(set(weights)) == len(data), "Identical initial predictors")
    state = dict(weights=weights, moments=moments, active=list(active),
                 steps=trainer.bank.steps.cpu().long().tolist())
    archive(folder/f"state_{tick}.json", state, False)


def read_frames(tape, end=END):
    meta = json.loads((tape/"inputs.json").read_text())
    frames = np.load(tape/"frames.npy", mmap_mode="c", allow_pickle=False)
    require(frames.shape == (end,64,64) and frames.dtype == np.uint8
            and hashlib.sha256(frames).hexdigest() == meta["sha256"], "Damaged movie")
    return torch.from_numpy(frames).cuda(), meta["sha256"]


def sampled(origins):
    # Dense windows around three stretches of switches plus a regular sample.
    keep = np.arange(len(origins)) % 125 == 0
    for start in (0, 498000, 990000):
        keep |= (origins >= start) & (origins < start+10000)
    return np.flatnonzero(keep)


def fit(out, vision, tape, *, name="Cold", saves=SAVES, full=FULL, seed=MODEL_SEED,
        initialize_pair=initialize, sample=sampled):
    """The same routing and update loop for cold and mixed-start banks."""
    end = saves[-1]
    origins = np.arange(40, end-7, 16, dtype=np.int64)
    folder = out/name
    folder.mkdir(parents=True, exist_ok=False)
    for key in ("weights","moments"):
        (folder/key).mkdir()
    frames, digest = read_frames(tape, end)
    learner = initialize_pair(vision)
    size = len(learner.bank.rows)
    codec = learner.codec
    original = {k:x.cpu() for k,x in codec.state_dict().items()}
    info = dict(n=size, seed=seed, active=2, period=16, model=codec.cfg, steps=saves,
                frames_sha256=digest, base_sha256=shared_vision.SHA256, lr=M.LR,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    archive(folder/"info.json", info, False)
    route = Contest(size)
    snapshot(folder, 0, learner, route.active, full)
    first = learner.calibrate(frames[None,:24])
    opening = errors(first, frames[None,24:32])
    route.start(opening)
    arrays(folder/"calibration.npz", errors=opening, active=np.array(route.active,np.uint8),
           pixels=first.cpu().numpy())
    learner.activate(route.active)
    n = len(origins)
    ids = np.empty((n,3),np.uint8)
    after = np.empty((n,2),np.uint8)
    trial_errors = np.empty((n,3),np.float32)
    means = np.empty(n,np.float32)
    writes = np.empty((end-31,2),np.uint8)
    losses = learner.bank.rows.new_empty((len(writes),2,2))
    indices = sample(origins)
    samples = frames.new_empty((len(indices),3,8,64,64))
    start = time.monotonic()
    j = k = 0
    pending = None
    with (folder/"progress.jsonl").open("x",buffering=1) as progress:
        for t in range(32, end+1):
            if t >= 40 and t % 16 == 8:
                require(pending is None and origins[j] == t, "Out of sequence")
                entrants = route.entrants()
                ids[j] = entrants
                pending = learner.issue(frames[None,t-24:t], entrants)
                if k < len(indices) and indices[k] == j:
                    samples[k].copy_((255*pending).round().clamp_(0,255).byte())
                    k += 1
            # Both old incumbents get this tick, including a pending contest's final target.
            writes[t-32] = route.active
            losses[t-32].copy_(learner.step(frames[None,t-32:t]))
            if t >= 48 and t % 16 == 0:
                require(pending is not None and origins[j]+8 == t, "No matching forecast")
                forecasts = torch.cat([pending,pending[:2].mean(0,keepdim=True)])
                score = errors(forecasts,frames[None,t-8:t])
                trial_errors[j], means[j] = score[:3], score[3]
                route.decide(entrants, trial_errors[j])
                after[j] = route.active
                learner.activate(route.active)
                pending = None
                j += 1
            if t % 2000 == 0:
                steps = np.bincount(writes[:t-31].ravel(), minlength=size)
                require(learner.count == t-31 and np.array_equal(steps,learner.bank.steps.cpu().numpy()),
                        "Optimizer clock mismatch")
                require(torch.isfinite(losses[max(0,t-2031):t-31]).all().item(), "Non-finite loss")
                cut = max(0, j-125)
                row = dict(tick=t, steps=steps.tolist(), active=route.active, contests=j,
                           admits=int((after[cut:j] == ids[cut:j,2:3]).sum()))
                print(json.dumps(row), file=progress)
                print(t, steps.tolist(), "next",route.active,"seconds",round(time.monotonic()-start,2),
                      flush=True)
            if t in saves:
                check_base(codec, original)
                snapshot(folder, t, learner, route.active, full)
    require(k == len(indices) and j == n and pending is None, "Incomplete trace")
    arrays(folder/"training.npz", origin=origins, ids=ids, errors=trial_errors, after=after,
           mean=means, writes=writes, losses=losses.cpu().numpy())
    arrays(folder/"samples.npz", indices=indices, pixels=samples.cpu().numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","vision","tape"):
        parser.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        fit(**vars(parser.parse_args()))
