"""Tasks 00264–267 and 00273. Retention, acquisition and replay from a shared start."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from correction_model import check_base
import cross_data as data
import shared_vision
import shift_train as T
import trace_train as parent

NEW = ("Standard", "Reduced", "Dual")
ARMS = ("Quarter", "QuarterLong", *NEW, "DualReplay", "Long", "LongSlow")
MEMORY = ("Dual", "DualReplay", "Long")
LIVE_HASH = "259af91b787bfc47d4dfbb591514ba90f0ba89446cc0bd26b8e10eaccb6771af"
SLOW_HASH = "ed0474a24f6fea7be4b2acbf3963f3d6d3982a12470944b2779ff7d35fdbcaa4"


def schedule(arm):
    if arm == "Quarter":
        return parent.schedule("Live")
    if arm == "QuarterLong":
        # vm-00249 followed by the same 760k A ticks as vm-00252.
        letters = parent.schedule("Live")[0] + parent.schedule("Main")[0]
        return letters, list(range(0, 1000001, 40000))
    if arm in NEW:
        return data.schedule("D", True), [0, 500, 3000, 12000, 24000, 48000, 72000, 96000]
    if arm == "DualReplay":
        return parent.schedule("Replay")
    if arm == "Long":
        return parent.schedule("Main")
    if arm == "LongSlow":
        return [], parent.schedule("Main")[1]
    raise ValueError("Unknown arm")


def learning_rate(arm):
    return T.M.LR / 4 if arm in ("Quarter", "QuarterLong", "Reduced") else T.M.LR


def continued(folder):
    for name, expected in (("240000", LIVE_HASH), ("slow_240000", SLOW_HASH)):
        if hashlib.sha256((folder/f"{name}.pt").read_bytes()).hexdigest() != expected:
            raise ValueError("Wrong vm-00247 source")
    state = T.checkpoint(folder, 240000, "Pixels")
    slow = torch.load(folder/"slow_240000.pt", map_location="cpu", weights_only=True)
    if slow.shape != state["weights"].shape or slow.dtype != torch.float64 or not slow.isfinite().all():
        raise ValueError("Invalid slow state")
    return state, slow, dict(experiment=247, tick=240000, sha256=LIVE_HASH, slow_sha256=SLOW_HASH)


def restore(arm, trainer, discs, consolidate):
    if arm == "Long":
        state, slow, source = continued(consolidate/"Live")
    else:
        state, source = parent.original(discs, 960000)
        slow = state["weights"]
    if state["updates"] != (1125600 if arm == "Long" else 900480):
        raise ValueError("Unexpected starting step")
    bank = trainer.bank
    bank.rows[0,0].copy_(state["weights"])
    bank.rows[0,1:].copy_(state["moments"])
    bank.steps.fill_(state["updates"])
    for group in bank.opt.param_groups:
        group["lr"] = learning_rate(arm)
    if arm in MEMORY:
        trainer.slow.copy_(slow)
    return source


def parity_check(arm, codec, predictor, trainer, first):
    """Compare to separate AdamW states per tensor after restoring the trained clock."""
    bank = trainer.bank
    prior = int(bank.steps.item())
    net = copy.deepcopy(predictor).requires_grad_(True)
    T.M.bind(bank.rows[0,0].clone(), net.parameters())
    rate = 7.5e-6 if arm in ("Quarter","QuarterLong","Reduced") else 3.e-5
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0., fused=True, capturable=True)
    offset = 0
    for p in net.parameters():
        end = offset + p.numel()
        opt.state[p] = dict(step=bank.steps[0].clone(), exp_avg=bank.rows[0,1,offset:end].clone().view_as(p),
                            exp_avg_sq=bank.rows[0,2,offset:end].clone().view_as(p))
        offset = end
    if arm in MEMORY:
        slow = trainer.slow.clone()
    frames = torch.from_numpy(first).cuda()
    for j in range(32):
        batch = frames[None,j:j+32]
        got = trainer.step(batch)[2:4]
        z = codec.codes(batch[:,:24])
        nxt = z[:,-1:] + net.ahead_block(z)
        code = (nxt-codec.codes(batch[:,24:])).square().mean()
        pixel = (codec.paint(nxt)-batch[:,24:].float()/255).square().mean()
        expected = torch.stack((code,pixel))
        torch.testing.assert_close(got, expected.detach(), atol=0, rtol=0)
        expected.sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            if arm in MEMORY:
                candidate = T.M.flat(net.parameters()).double()
                slow = torch.add(slow, candidate-slow, alpha=1-2**(-1/3000))
                fast = (candidate-slow)*2**(-1/1000)
                T.M.bind((slow+fast).float(), net.parameters())
                torch.testing.assert_close(trainer.slow, slow, atol=0, rtol=0)
            torch.testing.assert_close(bank.rows[0,0], T.M.flat(net.parameters()), atol=0, rtol=0)
            for k,key in enumerate(("exp_avg","exp_avg_sq"),1):
                ref = T.M.flat(opt.state[p][key] for p in net.parameters())
                torch.testing.assert_close(bank.rows[0,k], ref, atol=0, rtol=0)
            if bank.steps.item() != prior+j+1 or (trainer.capture is not None) != (j >= 5):
                raise ValueError("Step or graph capture mismatch")
    print("Matched 32 independent updates including weights, moments, losses and clocks",arm)


def slow_only(out, saves):
    folder = out/"LongSlow"
    folder.mkdir(parents=True, exist_ok=False)
    info = dict(arm="LongSlow", tests=["A","Discs"], saves=saves, inference_only=True,
                base_sha256=shared_vision.SHA256, seed=1, mode="Pixels")
    for t in saves:
        slow = torch.load(out/"Long"/f"slow_{t}.pt", map_location="cpu", weights_only=True)
        if slow.dtype != torch.float64 or slow.shape != (2699200,) or not slow.isfinite().all():
            raise ValueError("Invalid slow weights")
        with (folder/f"{t}.pt").open("xb") as f:
            torch.save(dict(mode="Pixels",seed=1,base_sha256=shared_vision.SHA256,tick=t,updates=0,
                            input_sha256=hashlib.sha256().hexdigest(),weights=slow.float(),
                            moments=torch.zeros((2,slow.numel()))),f)
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")


def train(out, arm, vision, tape, discs, consolidate, parity):
    plan, saves = schedule(arm)
    if not plan:
        if parity:
            raise ValueError("Inference only")
        return slow_only(out,saves)
    tape = data.discs(tape) if arm == "DualReplay" else None
    codec, predictor, trainer = T.setup("Pixels", vision, None, memory=arm in MEMORY)
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    source = restore(arm, trainer, discs, consolidate)
    if parity:
        parity_check(arm,codec,predictor,trainer,data.frames(*plan[0],tape))
        check_base(codec,visual)
        return
    bank = trainer.bank
    prior = int(bank.steps.item())
    folder = out/arm
    folder.mkdir(parents=True, exist_ok=False)
    tests = ["A","D","Discs"] if arm in NEW else ["A","Discs"]
    info = dict(arm=arm, seed=1, mode="Pixels", base_sha256=shared_vision.SHA256, prior_updates=prior,
                initial_sha256=hashlib.sha256(bank.rows[0,0].cpu().numpy()).hexdigest(),
                saves=saves, tests=tests, lr=learning_rate(arm), model=codec.cfg, device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda, source=source, reset=False,
                frames_sha256=data.TAPE_HASH if tape is not None else None, memory=T.MEMORY if arm in MEMORY else None)
    (folder/"info.json").write_text(json.dumps(info, indent=2)+"\n")
    starts = (np.arange(len(plan))[:,None]*500 + np.arange(469)).ravel()
    hashes = np.empty((len(plan),32), np.uint8)
    losses = bank.rows.new_empty((len(starts),2))
    digest = hashlib.sha256()

    def save(tick):
        check_base(codec, visual)
        if any(group["lr"] != info["lr"] for group in bank.opt.param_groups):
            raise ValueError("Learning rate mismatch")
        if arm in MEMORY:
            # Long starts with the actual residual. Only a new split starts at zero.
            if arm == "Long" and tick == 0:
                with (folder/"slow_0.pt").open("xb") as stream:
                    torch.save(trainer.slow.cpu(),stream)
            else:
                T.save_slow(folder,tick,bank.rows[0,0],trainer.slow)
        if trainer.count != tick//500*469 or bank.steps.item() != prior + trainer.count:
            raise ValueError("Unexpected optimizer clock")
        if not torch.isfinite(bank.rows).all() or not torch.isfinite(losses[:trainer.count]).all():
            raise ValueError("Non-finite updates")
        with (folder/f"{tick}.pt").open("xb") as stream:
            torch.save(dict(mode="Pixels", seed=1, base_sha256=shared_vision.SHA256, tick=tick,
                            updates=prior+trainer.count, input_sha256=digest.hexdigest(),
                            weights=bank.rows[0,0].cpu(), moments=bank.rows[0,1:].cpu()),stream)

    save(0)
    start = time.monotonic()
    for i,(rule,index) in enumerate(plan):
        x = data.frames(rule,index,tape)
        if x.shape != (500,64,64) or x.dtype != np.uint8:
            raise ValueError("Invalid episode")
        hashes[i] = np.frombuffer(hashlib.sha256(x).digest(), np.uint8)
        digest.update(x)
        batch = torch.from_numpy(x).cuda()
        for j in range(469):
            row = trainer.step(batch[None,j:j+32])
            losses[i*469+j].copy_(row[2:4])
        tick = 500*(i+1)
        if tick in saves:
            save(tick)
        if tick%10000 == 0 or tick in saves:
            torch.cuda.synchronize()
            print(arm, tick, trainer.count, round(time.monotonic()-start,2), "seconds",flush=True)
    np.savez(folder/"training.npz", starts=starts, losses=losses.cpu().numpy(), sha256=hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","discs"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--tape", type=Path)
    p.add_argument("--consolidate", type=Path)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--parity",action="store_true")
    args = p.parse_args()
    if args.arm == "DualReplay" and args.tape is None:
        p.error("DualReplay requires --tape")
    if args.arm == "Long" and args.consolidate is None:
        p.error("Long requires --consolidate")
    parent.check_grids()
    data.check_grids()
    torch.use_deterministic_algorithms(True)
    if args.arm == "LongSlow":
        train(**vars(args))
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            train(**vars(args))
