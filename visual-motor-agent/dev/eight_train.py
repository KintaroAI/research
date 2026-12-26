"""Task 00460. Online rolling eight-frame supervision and real-board feedback."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from correction_model import check_base
import cursorblock_world as board
import eight as E
from priming_audit import require
from salience import Trainer, WIDTH


def learner(vision, phase, parent):
    codec, net = E.initial(vision, "cuda")
    weights = parameters_to_vector(net.parameters()).detach()
    source = 0
    if phase == "play":
        with np.load(parent/"demo/optimizer/100000.npz", allow_pickle=False) as state:
            weights.copy_(torch.from_numpy(state["weights"]))
            source = int(state["steps"])
            require(source == E.SAVES["demo"][-1]-7, "Incorrect Adam age")
            model = Trainer(codec, net, weights, "Dense", lr=E.RATE[phase], k=WIDTH)
            for k in ("m", "v"):
                getattr(model.opt, k).copy_(torch.from_numpy(state[k]))
            model.opt.steps.fill_(source)
            model.opt.mask.fill_(True)
    else:
        model = Trainer(codec, net, weights, "Dense", lr=E.RATE[phase], k=WIDTH)
    return model, source


def snapshot(folder, model, phase, tick, source):
    opt = model.opt
    age = source + max(0, tick-7)
    require(model.count == age-source and (opt.steps == age).all() and
            (not age or opt.mask.all()), "Unexpected optimizer clock")
    w = opt.weights.cpu().numpy()
    require(np.isfinite(w).all(), "Nonfinite weights")
    if tick in E.AUDIT[phase]:
        np.savez(folder/"optimizer"/f"{tick}.npz", weights=w, m=opt.m.cpu().numpy(),
                 v=opt.v.cpu().numpy(), steps=np.int64(age))
    if tick in E.SAVES[phase]:
        np.save(folder/"weights"/f"{tick}.npy", w, allow_pickle=False)


class Observer:
    """Only the most recent 24 real frames enter this graph. Parameter storage is live."""
    def __init__(self, model):
        self.model = model
        self.history = torch.empty((1, E.PAST, 64, 64), dtype=torch.uint8, device="cuda")
        self.graph = None

    def predict(self):
        return E.forecast(self.model.codec, self.model.net, self.history)

    def read(self, history, i):
        self.history.copy_(history[None])
        if i < 5:
            return self.predict()[0].cpu().numpy()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.result = self.predict()
        self.graph.replay()
        return self.result[0].cpu().numpy()


def train(out, vision, phase, replay=None):
    model, source = learner(vision, phase, replay or out)
    frozen = {k: v.cpu().clone() for k, v in model.codec.state_dict().items()}
    folder = out/phase
    (folder/"weights").mkdir(parents=True)
    (folder/"optimizer").mkdir()
    n = 500 if replay else E.SAVES[phase][-1]
    live = phase == "play"
    info = dict(phase=phase, n=n, start_age=source, rate=E.RATE[phase], predictor=E.RANDOM,
                vision=E.VISION, params=WIDTH, seed=E.SEED, world=E.WORLD[phase], light=E.LIGHT[phase],
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    (folder/"config.json").write_text(json.dumps(info, indent=2)+"\n")
    if live:
        game, data = E.Game(phase), E.stream(phase, n)
        reader = Observer(model)
        forecasts = np.empty((n, 8, 64, 64), np.uint8)
        video = torch.empty((E.PAST+n, 64, 64), dtype=torch.uint8, device="cuda")
        video[:E.PAST].copy_(torch.from_numpy(board.draw(*game.current)))
        first = []
    else:
        snapshot(folder, model, phase, 0, source)
        data, observations = E.demonstrations(n)
        video = torch.from_numpy(observations).cuda()
    losses = torch.empty((n-7, 2), device="cuda")
    audits = {8, 9, 12, 13, 14, 15, 16, 31, 32, 33, 499, 500, 501, n-1, n}
    audits.update(t+1 for t in E.SAVES[phase])
    ticks, windows, hands = [], [], []
    begin = time.monotonic()
    for i in range(n):
        t = i+1
        if live:
            # Issue and store the original forecast before acting or training at this tick.
            forecasts[i] = reader.read(video[i:i+E.PAST], i)
            if i < 8:
                first.append(reader.history[0].cpu().numpy())
            command = int(E.actions(forecasts[i, 0]))
            observation = E.advance(game, data, i, command)
            video[E.PAST+i].copy_(torch.from_numpy(observation))
            if data["timeout"][i] and t <= 60:
                audits.update((t, t+1))
        if t < 8:
            continue
        # The origin was i-7. Recompute on its own history under current weights.
        metrics = model.step(E.complete(video, t)[None])
        losses[t-8].copy_(metrics[:2])
        if t in audits:
            ticks.append(t)
            windows.append(model.batch[0].cpu().numpy())
            if live:
                hands.append(reader.history[0].cpu().numpy())
        if t in E.SAVES[phase]:
            snapshot(folder, model, phase, t, source)
        if t % 1000 == 0 or t in E.SAVES[phase]:
            recent = losses[max(0, t-507):t-7].mean(0).tolist()
            require(np.isfinite(recent).all(), "Nonfinite loss")
            print(phase, t, "updates", model.count, "losses", *recent, "clicks", data["hit"][:t].sum(),
                  "seconds", round(time.monotonic()-begin, 2), flush=True)
    check_base(model.codec, frozen)
    require(model.count == n-7 and torch.isfinite(losses).all(), "Incomplete training")
    np.save(folder/"losses.npy", losses.cpu().numpy(), allow_pickle=False)
    np.savez_compressed(folder/"stream.npz", **data)
    audit = dict(ticks=np.asarray(ticks), windows=np.stack(windows))
    if live:
        audit["hands"] = np.stack(hands)
        np.save(folder/"forecasts.npy", forecasts, allow_pickle=False)
        np.save(folder/"first.npy", np.stack(first), allow_pickle=False)
    np.savez_compressed(folder/"audit.npz", **audit)
    print(phase, "frozen vision unchanged, saved", n, "ticks", model.count, "updates")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=E.SAVES)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vision", type=Path, required=True)
    ap.add_argument("--replay", type=Path, help="Repeat 500 ticks only, using original demo endpoint for play")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args.out, args.vision, args.phase, args.replay)
