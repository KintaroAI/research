"""Task 00285. Unannounced switches with persistent, independently updated branches."""
import argparse
import json
from pathlib import Path

import torch

from loop_train import restore
from reserve_cache import verify
from reserve_model import Reserve, available
import shared_vision
import stream_bank
from stream_model import ARMS, TIMES, LiveTrainer, frame, new_state, scan


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


class Queue:
    """Four successive requests to the same slot form one update, even across visits."""
    def __init__(self, slot, control, data):
        self.ids = (control["learnslot"] == slot).nonzero().flatten()
        self.data = {k:torch.index_select(v, 0, self.ids).cuda() for k,v in data.items()}
        self.trace = torch.empty(len(self.ids)//4, 2, device="cuda")
        self.live = torch.empty(len(self.ids), 64, 64, dtype=torch.uint8, device="cuda")

    def sample(self, i):
        return {k:v[i:i+4] for k,v in self.data.items()}


def continuation(source, folder, codec, control, queues, default, bank, arm):
    folder.mkdir()
    net, parent = restore(source/"Run", "Budget", "cuda")
    net.requires_grad_(False)
    schedules = sorted((row+1, slot, j*4) for slot,q in queues.items()
                       for j,row in enumerate(q.ids[3::4].tolist()))
    trainers = {}
    index = 0
    for t in TIMES:
        while index < len(schedules) and schedules[index][0] <= t:
            _, slot, i = schedules[index]
            q = queues[slot]
            batch = q.sample(i)
            if slot not in trainers:
                branch = Reserve(net, slot)
                seed = bank[slot] if arm == "Retrieved" else None
                initial = new_state(seed, "cuda")
                trainers[slot] = LiveTrainer(net, codec, branch, branch.optimizer(parent), initial, batch)
            errors, images = trainers[slot].step(batch)
            q.trace[i//4].copy_(errors)
            q.live[i:i+4].copy_(images)
            index += 1
        states, pending = {}, {}
        for slot, trainer in trainers.items():
            q = queues[slot]
            count = int((q.ids < t).sum())
            if trainer.calls != count//4 or not torch.isfinite(q.trace[:trainer.calls]).all():
                raise ArithmeticError("Invalid update trace")
            pending[slot] = q.ids[trainer.calls*4:count].clone()
            states[slot] = [x.detach() for x in trainer.initial.learn]
        tensors = [*net.parameters(), *(x for group in parent.state.values() for x in group),
                   *(x for group in states.values() for x in group)]
        if not all(v.isfinite().all() for v in tensors):
            raise ArithmeticError("Nonfinite checkpoint")
        with (folder/f"{t}.pt").open("xb") as f:
            torch.save(dict(rows=t, model=net.state_dict(), adam=parent.state,
                            states=states, pending=pending), f)
        print(arm, t, "steps", {s:v.calls for s,v in trainers.items()}, flush=True)

    # A spare has no interactions with the other slot. The predictions before
    # each update are valid for all four windows. Never replace the *default*
    # predictions that originally caused recruitment.
    live = default.clone()
    for slot, trainer in trainers.items():
        q = queues[slot]
        start = trainer.calls*4
        if start < len(q.ids):
            with torch.no_grad():
                q.live[start:].copy_(frame(trainer.predict(q.sample(start))[1]))
        use = control["route"][q.ids] == slot
        live[q.ids[use]] = q.live.cpu()[use]
    torch.save(live, folder/"live.pt")
    torch.save({s:q.trace.cpu() for s,q in queues.items()}, folder/"trace.pt")


def train(out, source, cache, vision, parent):
    verify(source)
    folder = out/"Run"
    folder.mkdir(parents=True)
    data, default = read(cache/"stream.pt"), read(cache/"default.pt")
    if len(data["length"]) != TIMES[-1]:
        raise ValueError("Stream length mismatch")
    trace = read(source/"Run/Budget_calibrate_trace.pt")
    _, baseline = available(trace)
    idle = (~trace[-1024:, 6:10].bool().any(0)).nonzero().flatten().tolist()
    control = scan(data["z"], data["length"], default["loss"], baseline, idle)
    torch.save(control, folder/"controller.pt")
    for k in control["keys"]:
        print("Activation", k["at"], k["slot"], k["loss"], flush=True)
    bank = stream_bank.build(vision, parent, source, control["keys"], cache, out)
    codec = shared_vision.load("cuda", folder=vision)
    if any(p.requires_grad for p in codec.parameters()):
        raise ValueError("Expected frozen vision")
    queues = {k["slot"]:Queue(k["slot"], control, data) for k in control["keys"]}
    for arm in ARMS:
        continuation(source, folder/arm, codec, control, queues, default["prediction"], bank, arm)
    info = dict(batch=4, rows=TIMES[-1], version=str(torch.__version__),
                device=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    (folder/"continue.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "cache", "vision", "parent"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
