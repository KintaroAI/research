"""Task 00286. Choose before seeing the target, then revise and assign credit."""
import argparse
import json
import math
from pathlib import Path

import torch

from hidden_data import ARMS
from hidden_model import Candidate, revise
from loop_train import restore
from reserve_cache import verify
from reserve_model import Reserve, available
import shared_vision
from stream_model import TIMES, LiveTrainer, new_state, scan
from stream_train import read


class Learner:
    def __init__(self, slot, net, parent, codec, example):
        branch = Reserve(net, slot)
        self.trainer = LiveTrainer(net, codec, branch, branch.optimizer(parent),
                                   new_state(None, "cuda"), example)
        self.candidate = Candidate(self.trainer)
        self.current = slot
        self.pending = []
        self.trace = []

    def update(self, data):
        if len(self.pending) != 4:
            raise ValueError("Expected a complete FIFO batch")
        ids = torch.tensor(self.pending, device="cuda")
        errors, _ = self.trainer.step({k:v[ids] for k,v in data.items()})
        self.trace.append(errors.clone())
        self.pending.clear()


def checkpoint(folder, t, net, parent, learners):
    states = {s:[v.detach() for v in x.trainer.initial.learn] for s,x in learners.items()}
    pending = {s:torch.tensor(x.pending, dtype=torch.long) for s,x in learners.items()}
    active = {s:x.current for s,x in learners.items()}
    steps = {s:x.trainer.calls for s,x in learners.items()}
    tensors = [*net.parameters(), *(v for group in parent.state.values() for v in group),
               *(v for group in states.values() for v in group)]
    if not all(v.isfinite().all() for v in tensors):
        raise ArithmeticError("Nonfinite checkpoint")
    with (folder/f"{t}.pt").open("xb") as f:
        torch.save(dict(rows=t, model=net.state_dict(), adam=parent.state,
                        states=states, pending=pending, active=active), f)
    print(folder.name, t, "steps", steps, "active", active, flush=True)


def continuation(folder, source, cache, codec):
    folder.mkdir()
    net, parent = restore(source/"Run", "Budget", "cuda")
    net.requires_grad_(False)
    stream, default = read(cache/"stream.pt"), read(cache/"default.pt")
    calibration = read(source/"Run/Budget_calibrate_trace.pt")
    _, baseline = available(calibration)
    idle = (~calibration[-1024:, 6:10].bool().any(0)).nonzero().flatten().tolist()
    # Discovery sees only consecutive *unmatched* examples. A return to the
    # frozen prediction on a matched key leaves that key in place.
    found = scan(stream["z"], stream["length"], default["loss"], baseline, idle)
    match, event = found["route"], found["event"]
    threshold = 4*baseline
    if len(match) != TIMES[-1] or not torch.isfinite(default["loss"]).all():
        raise ValueError("Invalid stream")
    control = dict(keys=found["keys"], match=match, event=event, threshold=threshold,
                   route=torch.full_like(match, -1), after=event.clone(),
                   learnslot=found["learnslot"].clone(), probe=torch.zeros_like(match,dtype=torch.bool),
                   loss=default["loss"].clone(), spare=torch.zeros_like(default["loss"]))
    data = {k:v.cuda() for k,v in stream.items()}
    live = default["prediction"].cuda()
    frozen = default["loss"].tolist()
    slots, events = match.tolist(), event.tolist()
    learners = {}
    i = 0
    for t in TIMES:
        while i < t:
            slot = slots[i]
            if slot < 0:
                # Predictions for all four triggering examples stay frozen.
                if events[i] >= 0:
                    s = events[i]
                    example = {k:v[i-3:i+1] for k,v in data.items()}
                    learners[s] = learner = Learner(s, net, parent, codec, example)
                    learner.pending.extend(range(i-3,i+1))
                    learner.update(data)
                i += 1
                continue
            learner = learners[slot]
            # No optimizer update can intervene in these candidate forecasts.
            end = i+1
            while end < min(i+4-len(learner.pending),t) and slots[end] == slot:
                end += 1
            scores, images = learner.candidate({k:v[i:end] for k,v in data.items()})
            for j, cost in enumerate(scores):
                if not math.isfinite(cost):
                    raise ArithmeticError("Nonfinite candidate")
                current = learner.current
                control["route"][i] = current
                if current == slot:
                    live[i].copy_(images[j])
                    control["loss"][i] = cost
                # Only now may this outcome affect the next prediction.
                decision = revise(slot, current, frozen[i], cost, threshold)
                learner.current = decision.after
                control["spare"][i] = cost
                control["after"][i] = decision.after
                control["probe"][i] = decision.probe
                control["learnslot"][i] = decision.learn
                if decision.learn >= 0:
                    learner.pending.append(i)
                i += 1
            if len(learner.pending) == 4:
                learner.update(data)
        checkpoint(folder, t, net, parent, learners)
    traces = {s:torch.stack(x.trace).cpu() for s,x in learners.items()}
    if any(not torch.isfinite(v).all() for v in traces.values()):
        raise ArithmeticError("Invalid training trace")
    torch.save(traces, folder/"trace.pt")
    torch.save(control, folder/"controller.pt")
    torch.save(live.cpu(), folder/"live.pt")


def train(out, source, cache, vision):
    verify(source)
    folder = out/"Run"
    folder.mkdir(parents=True)
    codec = shared_vision.load("cuda", folder=vision)
    if any(p.requires_grad for p in codec.parameters()):
        raise ValueError("Vision must be frozen")
    for name in ARMS:
        continuation(folder/name, source, cache/name, codec)
    info = dict(batch=4, rows=TIMES[-1], version=str(torch.__version__),
                device=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    (folder/"continue.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "cache", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
