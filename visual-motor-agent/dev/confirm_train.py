"""Task 00287. Compare two switching policies with the same observed outcomes."""
import argparse
import json
import math
from pathlib import Path

import torch

from confirm_model import REQUIRED, decide
from hidden_train import Learner
from loop_train import restore
from reserve_cache import verify
from reserve_model import available
import shared_vision
from stream_model import TIMES, scan
from stream_train import read


def checkpoint(folder, t, net, parent, learners, wins, router=None):
    states = {s:[v.detach() for v in x.trainer.initial.learn] for s,x in learners.items()}
    pending = {s:torch.tensor(x.pending,dtype=torch.long) for s,x in learners.items()}
    active = {s:x.current for s,x in learners.items()}
    tensors = [*net.parameters(), *(v for group in parent.state.values() for v in group),
               *(v for group in states.values() for v in group)]
    if not all(v.isfinite().all() for v in tensors):
        raise ArithmeticError("Nonfinite checkpoint")
    with (folder/f"{t}.pt").open("xb") as f:
        torch.save(dict(rows=t, model=net.state_dict(), adam=parent.state, states=states,
                        pending=pending, active=active, streaks=wins,
                        **({} if router is None else {"band":router.state})), f)
    print(folder.name,t,"steps",{s:x.trainer.calls for s,x in learners.items()},
          "active",active,"streaks",wins,flush=True)


def continuation(folder, required, source, stream, default, codec, found, router=None, *, record=False):
    folder.mkdir()
    net, parent = restore(source/"Run","Budget","cuda")
    net.requires_grad_(False)
    match, event = found["route"], found["event"]
    threshold = 4*found["baseline"]
    control = dict(keys=found["keys"], match=match, event=event, threshold=threshold,
                   route=torch.full_like(match,-1), after=event.clone(),
                   learnslot=found["learnslot"].clone(), probe=torch.zeros_like(match,dtype=torch.bool),
                   loss=default["loss"].clone(), spare=torch.zeros_like(default["loss"]),
                   streak=torch.zeros_like(match))
    log = {k:v.numpy() for k,v in control.items() if torch.is_tensor(v)}
    slots, events = match.tolist(),event.tolist()
    data = {k:v.cuda() for k,v in stream.items()}
    live = default["prediction"].cuda()
    # A controller replay needs the spare even on examples where it lost.
    # Keep the frozen page on unmatched openings. Never expose pages to the router.
    candidates = live.clone() if record else None
    frozen = default["loss"].tolist()
    learners, wins = {}, {}
    i = 0
    for t in TIMES:
        while i < t:
            s = slots[i]
            if s < 0:
                # All policies use the same unmodified four-example trigger.
                if events[i] >= 0:
                    new = events[i]
                    example = {k:v[i-3:i+1] for k,v in data.items()}
                    learners[new] = learner = Learner(new,net,parent,codec,example)
                    learner.pending.extend(range(i-3,i+1))
                    learner.update(data)
                    wins[new] = 0
                i += 1
                continue
            learner = learners[s]
            # Prepare both candidates only up to the next possible optimizer step.
            end = i+1
            while end < min(t,i+4-len(learner.pending)) and slots[end] == s:
                end += 1
            scores, images = learner.candidate({k:v[i:end] for k,v in data.items()})
            if record:
                candidates[i:end].copy_(images)
            for j,cost in enumerate(scores):
                if not math.isfinite(cost):
                    raise ArithmeticError("Invalid candidate")
                current = learner.current
                log["route"][i] = current
                if current == s:
                    live[i].copy_(images[j])
                    log["loss"][i] = cost
                inputs = (s,current,wins[s],frozen[i],cost,threshold)
                decision = (decide(required,*inputs) if router is None else router.step(i,*inputs))
                learner.current, wins[s] = decision.after, decision.streak
                log["spare"][i] = cost
                for field, value in zip(("after","streak","probe","learnslot"),decision,strict=True):
                    log[field][i] = value
                if decision.learn >= 0:
                    learner.pending.append(i)
                i += 1
            if len(learner.pending) == 4:
                learner.update(data)
        checkpoint(folder,t,net,parent,learners,wins,router)
    traces = {s:torch.stack(x.trace).cpu() for s,x in learners.items()}
    if any(not torch.isfinite(v).all() for v in traces.values()):
        raise ArithmeticError("Invalid trace")
    torch.save(traces,folder/"trace.pt")
    torch.save(control,folder/"controller.pt")
    torch.save(live.cpu(),folder/"live.pt")
    if record:
        torch.save(candidates.cpu(),folder/"candidates.pt")


def train(out,source,cache,vision, *, policies=REQUIRED, routers=None, record=False):
    verify(source)
    folder = out/"Run"
    folder.mkdir(parents=True)
    codec = shared_vision.load("cuda",folder=vision)
    if any(p.requires_grad for p in codec.parameters()):
        raise ValueError("Vision must be frozen")
    # No access to the clean targets, task labels, schedule or corruption mask.
    stream, default = read(cache/"stream.pt"),read(cache/"default.pt")
    trace = read(source/"Run/Budget_calibrate_trace.pt")
    _, baseline = available(trace)
    idle = (~trace[-1024:,6:10].bool().any(0)).nonzero().flatten().tolist()
    found = scan(stream["z"],stream["length"],default["loss"],baseline,idle)
    if len(found["route"]) != TIMES[-1]:
        raise ValueError("Unexpected stream length")
    for name,required in policies.items():
        continuation(folder/name,required,source,stream,default,codec,found,
                     None if routers is None else routers[name], record=record)
    info = dict(batch=4,rows=TIMES[-1],version=str(torch.__version__),
                device=torch.cuda.get_device_name(),cuda=torch.version.cuda)
    (folder/"continue.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","source","cache","vision"):
        p.add_argument("--"+name,type=Path,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
