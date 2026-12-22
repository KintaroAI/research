"""Tasks 00268–271 and 00274. Rehearse known observations and adapt slow transfer."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import balance_train as B
from correction_model import check_base
import cross_data as data
import shared_vision
import shift_train as T
import trace_train as parent

PRACTICE = ("Practice", "Gentle", "Split")
ADAPTIVE = ("SurpriseD", "SurpriseA")
ARMS = (*PRACTICE, "SmallReplay", "HalfReplay", *ADAPTIVE, "Visits", "VisitSlow")
MEMORY = ("Split", *ADAPTIVE, "Visits")
LIVE_HASH = "1511ea4e3bbe7a77bbe1deaa378718d650a070ad243706a15a7b2eec8b8781c7"
SLOW_HASH = "3be7bf5d593a6fbcbc43039d371f077e301e57fb3f310e5665486ed817b2b3aa"
TRACE_HASH = "e174de79f1fee916db98c17c9180d3ae78ee9fe421ffe21cf0db03cfba746336"
GATE = dict(initial=0.014344052387163046, short=32, long=4096, low=0.25, high=4.)
OLD_A = (2*np.random.default_rng(268).choice(960,12,replace=False)).tolist()


def schedule(arm):
    if arm in PRACTICE or arm == "SurpriseD":
        return B.schedule("Dual")
    if arm == "SurpriseA":
        return parent.schedule("Live")
    if arm == "SmallReplay":
        return parent.schedule("Replay")
    if arm == "HalfReplay":
        # Keep the first episode of each vm-00257 pair. Stop before visit 25.
        full = schedule("SmallReplay")[0] + schedule("Visits")[0]
        plan, saves = [], [0]
        for start in range(0, len(full), 82):
            plan.extend(full[start:start+80])
            saves.append(len(plan)*500)
            if start+82 < len(full):
                plan.append(full[start+80])
        return plan, saves
    if arm == "VisitSlow":
        return [], [0,163000,368000,573000,778000,779000]
    if arm != "Visits":
        raise ValueError("Unknown arm")
    used = {i for rule,i in parent.schedule("Replay")[0] if rule == "Discs"}
    ids = np.random.default_rng(271).choice(sorted(set(range(960))-used),38,replace=False).tolist()
    plan, saves = [], [0]
    for i in range(19):
        plan.extend(("A",2400+i*80+j) for j in range(80))
        saves.append(len(plan)*500)
        plan.extend(("Discs",j) for j in ids[2*i:2*i+2])
    return plan, [*saves,len(plan)*500]


def updates(arm, tick):
    if tick%500:
        raise ValueError("Only complete episodes can be saved")
    n = tick//500*469
    return n+(n+15)//16 if arm in PRACTICE else n


def learning_rate(arm):
    return 7.5e-6 if arm in ("Gentle","SmallReplay","HalfReplay") else 3.e-5


def initial_baseline(discs):
    path = discs/"Run"/"training.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=TRACE_HASH:
        raise ValueError("Wrong previous training trace")
    with np.load(path,allow_pickle=False) as trace:
        value = trace["losses"][1880*469:1920*469].astype(np.float64).sum(1).mean()
    if value != GATE["initial"]:
        raise ValueError("Wrong baseline")
    return float(value)


@torch.no_grad()
def adapt(live,slow,gate,terms):
    """All operations remain on device during graph replay. No episode labels."""
    b,p,m = gate.unbind()
    error = terms.double().sum()
    z = (error/(b+1.e-12)-1.).clamp(0.,1.)
    p.lerp_(z,1.-2**(-1/GATE["short"]))
    b.lerp_(error,1.-2**(-1/GATE["long"]))
    m.copy_(GATE["low"]+(GATE["high"]-GATE["low"])*p)
    candidate = live.double()
    slow.lerp_(candidate,m*(1.-2**(-1/3000)))
    live.copy_(candidate.lerp_(slow,1.-2**(-1/1000)))


class AdaptiveTrainer(T.MemoryTrainer):
    def __init__(self,codec,predictor,base):
        super().__init__(codec,predictor)
        self.gate_state = self.slow.new_tensor([base,0.,GATE["low"]])

    def update(self):
        losses = T.M.Trainer.update(self)
        adapt(self.bank.rows[0,0],self.slow,self.gate_state,losses[2:4])
        return losses


def continued(folder):
    for name,expected in (("246000",LIVE_HASH),("slow_246000",SLOW_HASH)):
        if hashlib.sha256((folder/f"{name}.pt").read_bytes()).hexdigest()!=expected:
            raise ValueError("Wrong vm-00251 source")
    state = T.checkpoint(folder,246000,"Pixels")
    slow = torch.load(folder/"slow_246000.pt",map_location="cpu",weights_only=True)
    if slow.shape!=state["weights"].shape or slow.dtype!=torch.float64 or not slow.isfinite().all():
        raise ValueError("Invalid slow state")
    return state,slow,dict(experiment=251,tick=246000,sha256=LIVE_HASH,slow_sha256=SLOW_HASH)


def restore(arm,trainer,discs,dual_replay):
    if arm == "Visits":
        state,slow,source = continued(dual_replay/"DualReplay")
    else:
        state,source = parent.original(discs,960000)
        slow = state["weights"]
    if state["updates"]!=(1131228 if arm=="Visits" else 900480):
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


def windows(batch,episode,old,stride=16):
    """An old window and a new window are separate optimizer steps."""
    for j in range(469):
        pos = (episode%stride)*469+j
        if old is not None and pos%stride==0:
            yield old[None,pos//stride:pos//stride+32]
        yield batch[None,j:j+32]


def parity_check(arm,codec,predictor,trainer,first,*,stride=16,rate=None):
    """Replay the first 32 actual updates against per-tensor AdamW, including capture."""
    bank = trainer.bank
    prior = int(bank.steps.item())
    net = copy.deepcopy(predictor).requires_grad_(True)
    T.M.bind(bank.rows[0,0].clone(), net.parameters())
    if rate is None:
        rate = 7.5e-6 if arm in ("Gentle","SmallReplay","HalfReplay") else 3.e-5
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0., fused=True, capturable=True)
    offset = 0
    for param in net.parameters():
        end = offset + param.numel()
        opt.state[param] = dict(step=bank.steps[0].clone(), exp_avg=bank.rows[0,1,offset:end].clone().view_as(param),
                                exp_avg_sq=bank.rows[0,2,offset:end].clone().view_as(param))
        offset = end
    if arm in MEMORY:
        slow = trainer.slow.clone()
    b,p = GATE["initial"],0.
    old = torch.from_numpy(data.frames("A",108,None)).cuda() if arm in PRACTICE else None
    frames = torch.from_numpy(first).cuda()
    period = stride+1
    for j in range(32):
        k = j-j//period-1 if old is not None else j
        batch = old[None,j//period:j//period+32] if old is not None and j%period==0 else frames[None,k:k+32]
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
                mult = 1.
                if arm in ADAPTIVE:
                    e = float(code)+float(pixel)
                    surprise = min(1.,max(0.,e/(b+1e-12)-1))
                    p += (surprise-p)*(1-2**(-1/32))
                    b += (e-b)*(1-2**(-1/4096))
                    target = trainer.gate_state.new_tensor([b,p,.25+3.75*p])
                    torch.testing.assert_close(trainer.gate_state,target,atol=1.e-12,rtol=0)
                    mult = trainer.gate_state[2].item()
                candidate = T.M.flat(net.parameters()).double()
                slow = torch.add(slow,candidate-slow,alpha=(1-2**(-1/3000))*mult)
                fast = (candidate-slow)*2**(-1/1000)
                T.M.bind((slow+fast).float(),net.parameters())
                torch.testing.assert_close(trainer.slow,slow,atol=1.e-15,rtol=0)
            torch.testing.assert_close(bank.rows[0,0],T.M.flat(net.parameters()),atol=0,rtol=0)
            for h,key in enumerate(("exp_avg","exp_avg_sq"),1):
                ref = T.M.flat(opt.state[x][key] for x in net.parameters())
                torch.testing.assert_close(bank.rows[0,h],ref,atol=0,rtol=0)
            if bank.steps.item()!=prior+j+1 or (trainer.capture is not None)!=(j>=5):
                raise ValueError("Step or graph capture mismatch")
    print("Matched 32 independent updates including weights, moments, losses and clocks",arm)


def slow_only(out,saves):
    folder = out/"VisitSlow"
    folder.mkdir(parents=True,exist_ok=False)
    info = dict(arm="VisitSlow",tests=["A","Discs"],saves=saves,inference_only=True,
                base_sha256=shared_vision.SHA256,seed=1,mode="Pixels")
    for t in saves:
        slow = torch.load(out/"Visits"/f"slow_{t}.pt",map_location="cpu",weights_only=True)
        if slow.dtype!=torch.float64 or slow.shape!=(2699200,) or not slow.isfinite().all():
            raise ValueError("Invalid slow weights")
        with (folder/f"{t}.pt").open("xb") as f:
            torch.save(dict(mode="Pixels",seed=1,base_sha256=shared_vision.SHA256,tick=t,updates=0,
                            input_sha256=hashlib.sha256().hexdigest(),weights=slow.float(),
                            moments=torch.zeros((2,slow.numel()))),f)
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")


def train(out,arm,vision,tape,discs,dual_replay,parity):
    plan,saves = schedule(arm)
    if not plan:
        if parity:
            raise ValueError("Inference only")
        return slow_only(out,saves)
    tape = data.discs(tape) if arm in ("SmallReplay","HalfReplay","Visits") else None
    if arm in ADAPTIVE:
        codec,predictor = T.initial(vision,"cuda")
        trainer = AdaptiveTrainer(codec,predictor,initial_baseline(discs))
    else:
        codec,predictor,trainer = T.setup("Pixels",vision,None,memory=arm in MEMORY)
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    source = restore(arm,trainer,discs,dual_replay)
    if parity:
        parity_check(arm,codec,predictor,trainer,data.frames(*plan[0],tape))
        check_base(codec,visual)
        return
    bank = trainer.bank
    prior = int(bank.steps.item())
    folder = out/arm
    folder.mkdir(parents=True,exist_ok=False)
    tests = ["A","D","Discs"] if arm in PRACTICE or arm=="SurpriseD" else ["A","Discs"]
    info = dict(arm=arm,seed=1,mode="Pixels",base_sha256=shared_vision.SHA256,prior_updates=prior,
                initial_sha256=hashlib.sha256(bank.rows[0,0].cpu().numpy()).hexdigest(),
                saves=saves,tests=tests,lr=learning_rate(arm),model=codec.cfg,device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),cuda=torch.version.cuda,source=source,reset=False,
                frames_sha256=data.TAPE_HASH if tape is not None else None,memory=T.MEMORY if arm in MEMORY else None)
    if arm in ADAPTIVE:
        info["adaptive"] = GATE
    if arm in PRACTICE:
        info["replay_ids"] = OLD_A
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    starts = (np.arange(len(plan))[:,None]*500 + np.arange(469)).ravel()
    hashes = np.empty((len(plan),32),np.uint8)
    losses = bank.rows.new_empty((updates(arm,saves[-1]),2))
    if arm in ADAPTIVE:
        gates = trainer.gate_state.new_empty((len(losses),3))
    if arm in PRACTICE:
        replay_hash = np.empty((12,32),np.uint8)
    digest = hashlib.sha256()

    def save(tick):
        check_base(codec,visual)
        if any(group["lr"]!=info["lr"] for group in bank.opt.param_groups):
            raise ValueError("Learning rate mismatch")
        if arm in MEMORY:
            if arm=="Visits" and tick==0:
                with (folder/"slow_0.pt").open("xb") as stream:
                    torch.save(trainer.slow.cpu(),stream)
            else:
                T.save_slow(folder,tick,bank.rows[0,0],trainer.slow)
        if trainer.count!=updates(arm,tick) or bank.steps.item()!=prior+trainer.count:
            raise ValueError("Unexpected optimizer clock")
        if not torch.isfinite(bank.rows).all() or not torch.isfinite(losses[:trainer.count]).all():
            raise ValueError("Non-finite updates")
        with (folder/f"{tick}.pt").open("xb") as stream:
            torch.save(dict(mode="Pixels",seed=1,base_sha256=shared_vision.SHA256,tick=tick,
                            updates=prior+trainer.count,input_sha256=digest.hexdigest(),
                            weights=bank.rows[0,0].cpu(),moments=bank.rows[0,1:].cpu()),stream)

    save(0)
    start = time.monotonic()
    old = None
    for i,(rule,index) in enumerate(plan):
        x = data.frames(rule,index,tape)
        if x.shape!=(500,64,64) or x.dtype!=np.uint8:
            raise ValueError("Invalid episode")
        hashes[i] = np.frombuffer(hashlib.sha256(x).digest(),np.uint8)
        digest.update(x)
        batch = torch.from_numpy(x).cuda()
        if arm in PRACTICE and i%16==0:
            y = data.frames("A",OLD_A[i//16],None)
            replay_hash[i//16] = np.frombuffer(hashlib.sha256(y).digest(),np.uint8)
            old = torch.from_numpy(y).cuda()
        for block in windows(batch,i,old):
            row = trainer.step(block)
            losses[trainer.count-1].copy_(row[2:4])
            if arm in ADAPTIVE:
                gates[trainer.count-1].copy_(trainer.gate_state)
        tick = 500*(i+1)
        if tick in saves:
            save(tick)
        if tick%10000==0 or tick in saves:
            torch.cuda.synchronize()
            print(arm,tick,trainer.count,round(time.monotonic()-start,2),"seconds",flush=True)
    extra = {}
    if arm in PRACTICE:
        extra["replay_sha256"] = replay_hash
    if arm in ADAPTIVE:
        extra["gate"] = gates.cpu().numpy()
    np.savez(folder/"training.npz",starts=starts,losses=losses.cpu().numpy(),sha256=hashes,**extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","tape","discs"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--dual-replay",type=Path)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--parity",action="store_true")
    args=p.parse_args()
    if args.arm=="Visits" and args.dual_replay is None:
        p.error("Visits requires --dual-replay")
    parent.check_grids()
    data.check_grids()
    torch.use_deterministic_algorithms(True)
    if args.arm=="VisitSlow":
        train(**vars(args))
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            train(**vars(args))
