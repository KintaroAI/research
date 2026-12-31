"""F591. Learn a shared soft prefix, keeping both sources isolated."""
from pathlib import Path
import hashlib
import json
import math
import sys
import time

import numpy as np
import torch
from torch import nn

import memory_boxes as boxes
import memory_metrics as mm
from memory_reader import Reader, START, END, save, load, store_results
from memory_fetch import digest
from memory_eight import Eight
from memory_audit import by_order

SPEC = Path(__file__).resolve().parents[1] / "tasks/00579-memory-bridge.json"
SEED = 591
BATCH = 32
TICKS = (0, 128, 512, 1024, 1536)
WIDTH = 2048


def checksum(net):
    h = hashlib.sha256()
    for p in net.parameters():
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Bridge(nn.Module):
    """One message in, four virtual positions out. No question inputs."""
    def __init__(self, rms):
        super().__init__()
        self.rms = rms
        self.prefix = nn.Sequential(nn.Flatten(), nn.LayerNorm(512), nn.Linear(512,512),
                                    nn.GELU(), nn.LayerNorm(512), nn.Linear(512,4*WIDTH))

    def forward(self, records):
        v = self.prefix(records).reshape(-1,4,WIDTH)
        return (nn.functional.rms_norm(v, (WIDTH,))*self.rms).bfloat16()


class Interface:
    def __init__(self, reader):
        self.reader = reader
        def embedding(strings):
            return reader.embed(reader.tokens(strings))
        self.begin = embedding([START])
        self.sep = embedding(["\n"])
        self.questions = {
            "joint": embedding([boxes.question(o, False)+END for o in boxes.OBJECTS]),
            "left": embedding([f"What color is the box with the {o}? Reply with just the color."+END
                               for o in boxes.OBJECTS]),
            "right": embedding([f"Who has the {c} box? Reply with just the person's name."+END
                                for c in boxes.COLORS])}
        self.colors = [reader.single(c.title()) for c in boxes.COLORS]
        self.rms = reader.embed.weight[:2048].float().square().mean().sqrt().item()
        assert self.begin.shape[-1] == WIDTH

    def build(self, first, second, task, question):
        n = len(question)
        parts = [self.begin.expand(n, -1, -1)]
        for record in (first,second):
            if record is not None:
                parts.extend([record, self.sep.expand(n, -1, -1)])
        parts.append(self.questions[task][question])
        return torch.cat(parts, 1)


class Bank:
    """Write each unique string once. No join or question in the encoder."""
    def __init__(self, io, writer, split, recheck=False):
        self.rows = rows = list(boxes.rows(split, "inverse", 4096 if split=="train" else None))
        self.messages, self.refs, self.exact = {}, {}, {}
        for key in ("left", "right"):
            texts = sorted({r[key] for r in rows})
            index = {t:i for i,t in enumerate(texts)}
            z, correct = writer.encode(texts, check=split!="train")
            assert torch.isfinite(z).all()
            if recheck:
                back, _ = writer.encode(texts[::-1], check=False)
                assert torch.equal(z, back.flip(0))
            self.exact[key] = [sum(correct), len(correct)]
            self.messages[key] = z.cuda()
            self.refs[key] = torch.tensor([index[r[key]] for r in rows], device="cuda")
        def indices(f):
            return torch.tensor([f(r) for r in rows], device="cuda")
        self.obj = indices(lambda r: boxes.OBJECTS.index(r["query"]))
        self.color = indices(lambda r: boxes.COLORS.index(r["colors"][r["a"]^r["q"]]))
        self.gold = indices(lambda r: io.reader.ids[r["names"][r["gold"]]])
        self.color_gold = torch.tensor(io.colors, device="cuda")[self.color]
        self.pair = torch.tensor([[io.reader.ids[n] for n in r["names"]] for r in rows], device="cuda")
        self.colors = torch.tensor([[io.reader.single(c.title()) for c in r["colors"]]
                                    for r in rows], device="cuda")
        print("bank", split, "unique messages assessed", self.exact)

    def __len__(self):
        return len(self.rows)

    def assemble(self, bridge, io, idx, kind, arm="learned"):
        def part(key):
            rows = idx
            bit = 2 if key=="left" else 1
            name = "a" if bit==2 else "b"
            if arm == "erase_"+name:
                rows = idx & ~bit
            if arm == "swap_"+name:
                rows = idx ^ bit
            return bridge(self.messages[key][self.refs[key][rows]])
        a = part("left") if kind != "right" else None
        b = part("right") if kind != "left" else None
        question = self.color if kind == "right" else self.obj
        y = self.color_gold if kind == "left" else self.gold
        return io.build(a, b, kind, question[idx]), y[idx]


def new_adapter(io):
    torch.manual_seed(SEED)
    m = Bridge(io.rms).cuda()
    return m, torch.optim.AdamW(m.parameters(), lr=.0003, fused=True)


def update(model, opt, io, bank, which, idx):
    model.train()
    opt.zero_grad(set_to_none=True)
    inputs, target = bank.assemble(model, io, idx, which)
    loss = nn.functional.cross_entropy(io.reader.logits(inputs), target)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.detach().item(), norm.item()


@torch.no_grad()
def evaluate(model, io, bank, task, arm="learned", record=False):
    model.eval()
    free = forced = 0
    for idx in torch.arange(len(bank), device="cuda").split(64):
        x, y = bank.assemble(model, io, idx, task, arm)
        logits = io.reader.logits(x)
        free += int((logits.argmax(-1)==y).sum())
        candidates = (bank.colors if task=="left" else bank.pair)[idx]
        assert (candidates == y[:, None]).sum().item() == len(idx)
        choices = logits.gather(1, candidates)
        forced += int((choices[candidates==y[:,None]]>choices[candidates!=y[:,None]]).sum())
        if record:
            assert task == "joint"
            start = idx[0].item()
            io.reader.annotate(bank.rows[start:start+len(idx)],arm,logits,x.shape[1])
    return dict(forced=forced, free=free, count=len(bank), positions=x.shape[1])


def metadata(model, io, writer):
    assert not any(p.requires_grad or p.grad is not None for net in (io.reader.net,writer.model)
                   for p in net.parameters())
    assert not io.reader.net.training and not writer.model.training
    return dict(rms=io.rms, adapter_params=sum(p.numel() for p in model.parameters()),
                writer=writer.hashes, **io.reader.info)


def preflight(io, writer, out, arm):
    rows = list(boxes.rows("pilot", "inverse"))
    ref = io.reader.text(rows, "full", False, check_path=True)
    assert ref["rows"] >= .85*len(rows) and ref["groups"] >= 16
    pilot = Bank(io, writer, "pilot", True)
    for good,n in pilot.exact.values():
        assert good >= .99*n
    m,opt = new_adapter(io)
    before = checksum(m)
    losses = []
    for i, kind in enumerate(["joint"] if arm=="joint" else ["left", "right"]):
        values = update(m,opt,io,pilot,kind,torch.arange(BATCH,device="cuda"))
        assert min(values)>0 and all(map(math.isfinite,values))
        losses.append(values)
    assert before != checksum(m)
    # Reinitialize rather than retaining any pilot updates.
    assert checksum(new_adapter(io)[0]) == before
    assert mm.fixtures(rows[:8]) == 5
    report = dict(arm=arm, before=before, exact=pilot.exact, changed=checksum(m), losses=losses,
                  spec_sha256=digest(SPEC), text=ref, **metadata(m,io,writer))
    save(out / "probe.json", report)
    print("setup",report)


def combine(out):
    a,b = [load(out/arm/"probe.json") for arm in ("joint","single")]
    for k in ("before","writer","spec_sha256","revision"):
        assert a[k] == b[k]
    assert a["spec_sha256"] == digest(SPEC) and a["gpu"] != b["gpu"]
    obs = []
    def add(group, count, value=0, metric="errors"):
        obs.append(dict(group=group,count=count,value=value,metric=metric))
    for role in ("left","right"):
        records = [record["exact"][role] for record in (a,b)]
        add(role,min(n for _,n in records),min(hit/n for hit,n in records),"exact")
    for k,n in (("frozen",2),("interface",128),("one-update",2),("independent",124),("criteria",5)):
        add(k,n)
    save(out/"preflight.json",dict(observations=obs, spec_sha256=digest(SPEC),
                                   probes=[a,b]))
    print("Combined setup checks",obs)


def train(io, writer, out, arm):
    setup = load(out/"probe.json")
    assert load(out.parent/"preflight.json")["spec_sha256"] == setup["spec_sha256"] == digest(SPEC)
    bank = Bank(io, writer, "train")
    pilot = Bank(io, writer, "pilot")
    m,opt = new_adapter(io)
    assert checksum(m)==setup["before"] and setup["gpu"]==io.reader.info["gpu"]
    assert not (out/"weights.pt").exists()
    draw = torch.Generator().manual_seed(SEED)
    log = {}
    started = time.perf_counter()
    losses = []
    for tick in range(TICKS[-1]+1):
        if tick:
            kind = "joint" if arm=="joint" else ("left" if tick%2 else "right")
            idx = torch.randint(len(bank),(BATCH,),generator=draw).cuda()
            loss,norm = update(m,opt,io,bank,kind,idx)
            losses.append(loss)
            if tick%64==0 or tick==1:
                print(tick, "loss", np.mean(losses[-64:]), "norm", norm, "seconds",time.perf_counter()-started)
        if tick in TICKS:
            row = {t:evaluate(m,io,pilot,t) for t in ("joint","left","right")}
            row["seconds"] = time.perf_counter()-started
            row["loss"] = np.mean(losses[-64:]).item() if tick else None
            log[tick] = row
            print("pilot", tick, row)
            save(out/f"progress-{tick}.json",row)
            if tick==1024:
                def poor(k):
                    x=log[k]
                    trained=x["joint"]["forced"] if arm=="joint" else (x["left"]["forced"]+x["right"]["forced"])/2
                    return max(trained,x["joint"]["forced"])<.55*len(pilot)
                if poor(512) and poor(1024):
                    print("Futility stop")
                    break
    report = dict(ticks=tick, batch=BATCH, loss=losses, probes=log, seconds=time.perf_counter()-started,
                  peak_bytes=torch.cuda.max_memory_allocated(), **metadata(m,io,writer))
    torch.save(m.state_dict(),out/"weights.pt")
    report["checkpoint"] = digest(out/"weights.pt")
    save(out/"fit.json",report)


def score(io,writer,out,arm,verify):
    fit = load(out/"fit.json")
    assert digest(out/"weights.pt")==fit["checkpoint"]
    m,_ = new_adapter(io)
    m.rms = fit["rms"]
    m.load_state_dict(torch.load(out/"weights.pt", map_location="cuda", weights_only=True))
    panel = Bank(io,writer,"test",True)
    timing,results = {},{}
    for condition in ("learned","erase_a","erase_b","swap_a","swap_b"):
        start = time.perf_counter()
        evaluate(m,io,panel,"joint",condition,True)
        timing[condition] = time.perf_counter()-start
        s = mm.scores(panel.rows,condition)
        s["order"] = by_order(panel.rows,condition)
        results[condition] = s
        print(condition, s)
    for k in ("erase_a","erase_b"):
        assert results[k]["groups"] == 0
        results[k]["gain"] = mm.delta(panel.rows,"learned",k)
    results["exact"]=panel.exact
    from memory_endpoint import details
    observations = {}
    for t in ("left","right"):
        for text in (False,True):
            name = t+("_text" if text else "")
            results[name], observations[name] = details(m,io,panel,t,text)
            print(name,results[name])
    if verify:
        assert observations == load(out/"components.json")
    else:
        save(out/"components.json",observations)
    timing.update(peak_bytes=torch.cuda.max_memory_allocated(),**metadata(m,io,writer))
    store_results(out,panel.rows,dict(inverse=results),timing,verify)


if __name__ == "__main__":
    stage, model, folder, data, arm = sys.argv[1:]
    assert arm in ("joint","single")
    out = Path(folder)/arm
    out.mkdir(exist_ok=True,parents=True)
    if stage=="combine":
        combine(Path(folder))
    else:
        io = Interface(Reader(model))
        writer = Eight(data,"cuda")
        if stage=="pilot":
            preflight(io,writer,out,arm)
        elif stage=="train":
            train(io,writer,out,arm)
        elif stage in ("score","verify"):
            score(io,writer,out,arm,stage=="verify")
        else:
            raise ValueError(stage)
