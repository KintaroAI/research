"""F592. Four lexical embedding targets per independent root."""
from pathlib import Path
import sys
import json
import time

import torch
from torch import nn
from torch.nn import functional as F

import memory_boxes as boxes
import memory_metrics as mm
from memory_reader import Reader, START, END, save, load, store_results
from memory_fetch import digest
from memory_eight import Eight
from memory_bridge import Bank, Interface, new_adapter, checksum, metadata
from memory_audit import by_order

SPEC = Path(__file__).resolve().parents[1] / "tasks/00580-memory-ground.json"
STEPS = [0,128,512,1024,2048,4096]
ROLES = ("left","right")


class Compact:
    """Punctuation is constant. Only evaluation and supervision use the dictionary."""
    def __init__(self, io):
        self.io = io
        r = io.reader
        self.letters = {}
        for role, words in zip(ROLES, (boxes.OBJECTS,boxes.PEOPLE)):
            for k in (0,1,2,3):
                opts = boxes.COLORS if k%2==0 else words
                self.letters[role,k] = r.tokens([("" if k==0 else " ")+w for w in opts]).flatten()
                assert len(self.letters[role,k]) == len(opts)
        self.punc = r.tokens([":",".",":",".\n"]).flatten()
        assert len(self.punc)==4

    def target(self, rows, role):
        # Used for reporting and to generate training targets only.
        records = [boxes.facts(r,r["a"],r["b"],"compact")[ROLES.index(role)]+"\n" for r in rows]
        ids = self.io.reader.tokens(records)
        assert ids.shape[1]==8 and torch.all(ids[:,1::2] == self.punc)
        return ids[:,::2]

    def snap(self, y, role):
        chosen = []
        for k in range(4):
            ids = self.letters[role,k]
            vectors = self.io.reader.embed(ids).float()
            closest = (F.normalize(y[:,k].float())@F.normalize(vectors).T).argmax(1)
            chosen.append(ids[closest])
        return torch.stack(chosen,1)

    def render(self, y, punctuation=True):
        if not punctuation:
            return torch.cat([y,self.io.sep.expand(len(y),-1,-1)],1)
        sep = self.io.reader.embed(self.punc)[None].expand(len(y),-1,-1)
        return torch.stack([y,sep],2).flatten(1,2)

    def input(self, l, r, obj, punctuation=True):
        return torch.cat([self.io.begin.expand(len(l),-1,-1), self.render(l,punctuation),
                          self.render(r,punctuation), self.io.questions["joint"][obj]],1)


def content(m, roots):
    # Same dimensions and initialization as F591. Keep FP32 for regression.
    z = m.prefix(roots).reshape(-1,4,2048)
    return F.rms_norm(z,(2048,))*m.rms


def fit_step(m,opt,compact,bank,targets,rng):
    opt.zero_grad(set_to_none=True)
    idx = torch.randint(2*len(bank),(128,),generator=rng)
    role = (idx >= len(bank)).cuda()
    idx = (idx % len(bank)).cuda()
    roots = torch.where(role[:,None,None],bank.messages["right"][bank.refs["right"][idx]],
                        bank.messages["left"][bank.refs["left"][idx]])
    gold = torch.where(role[:,None],targets["right"][idx],targets["left"][idx])
    loss = F.mse_loss(content(m,roots),compact.io.reader.embed(gold).float()) / m.rms**2
    loss.backward()
    norm = nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()), float(norm)


@torch.no_grad()
def lexical(m,compact,bank,targets):
    scores = {}
    for role in ROLES:
        ref = bank.refs[role]
        pred = content(m,bank.messages[role]).bfloat16()[ref]
        ids = compact.snap(pred,role)
        gold = targets[role]
        correct = ids==gold
        cosine = F.cosine_similarity(pred.float(),compact.io.reader.embed(gold).float(),-1)
        scores[role] = dict(cosine=cosine.mean().item(), accuracy=correct.float().mean().item(),
                            hit=correct.sum().item(), records=correct.all(1).sum().item(),
                            n=len(ref), slots=correct.sum(0).tolist())
    return scores


def pilot(io,writer,compact,out,parent):
    pilot = Bank(io,writer,"pilot",True)
    targets = {k:compact.target(pilot.rows,k) for k in ROLES}
    r = io.reader
    ref = r.tokens([START+boxes.prompt(row,False,"compact")+END for row in pilot.rows])
    full = compact.input(*(r.embed(targets[k]) for k in ROLES),pilot.obj)
    assert torch.equal(full,r.embed(ref))
    trial = r.text(pilot.rows,"compact",False,True)
    source = load(parent/"results.json")["inverse"]["compact"]
    assert source["groups"]>=64 and source["rows"]>=.85*1024
    m,opt = new_adapter(io)
    start = checksum(m)
    for k in ROLES:
        z = pilot.messages[k]
        assert torch.equal(content(m,z).detach(),content(m,z.flip(0)).detach().flip(0))
    cost,norm = fit_step(m,opt,compact,pilot,targets,torch.Generator().manual_seed(591))
    assert 0<norm<float("inf") and 0<cost<float("inf") and checksum(m)!=start
    for words in (boxes.OBJECTS,boxes.PEOPLE):
        assert not set(boxes.partition(words,"train")) & set(boxes.partition(words,"test"))
    obs = []
    def add(group,count,value=0,metric="errors"):
        obs.append(dict(group=group,count=count,value=value,metric=metric))
    for role,(hit,n) in pilot.exact.items():
        add(role,n,hit/n,"exact")
    add("interface",len(ref))
    add("compact",128,source["groups"],"groups")
    add("one-update",1)
    add("independent",sum(p[1] for p in pilot.exact.values()))
    add("criteria",mm.fixtures(pilot.rows[:8]))
    save(out/"preflight.json",dict(observations=obs,spec_sha256=digest(SPEC),before=start,loss=cost,
                                   norm=norm,control=trial, **metadata(m,io,writer)))
    print(obs)


def fit(io,writer,compact,out):
    setup=load(out/"preflight.json")
    assert setup["spec_sha256"]==digest(SPEC) and setup["gpu"]==io.reader.info["gpu"]
    bank = Bank(io,writer,"train")
    pilot = Bank(io,writer,"pilot")
    targets = {k:compact.target(bank.rows,k) for k in ROLES}
    held = {k:compact.target(pilot.rows,k) for k in ROLES}
    m,opt = new_adapter(io)
    assert checksum(m)==setup["before"] and not (out/"weights.pt").exists()
    rng=torch.Generator().manual_seed(591)
    log,losses={},[]
    start=time.perf_counter()
    for t in range(STEPS[-1]+1):
        if t:
            loss,_ = fit_step(m,opt,compact,bank,targets,rng)
            losses.append(loss)
        if t in STEPS:
            log[t]=lexical(m,compact,pilot,held)
            print(t,log[t],losses[-1:],time.perf_counter()-start)
            if t==2048 and all(sum(log[k][r]["accuracy"] for r in ROLES)<1 for k in (1024,2048)):
                break
    seconds = time.perf_counter()-start
    torch.save(m.state_dict(),out/"weights.pt")
    save(out/"fit.json",dict(steps=t,trajectory=log,loss=losses,seconds=seconds,
         checkpoint=digest(out/"weights.pt"),peak_bytes=torch.cuda.max_memory_allocated(),**metadata(m,io,writer)))


@torch.no_grad()
def infer(compact,bank,vectors,arm,punctuation=True):
    reader = compact.io.reader
    start = time.perf_counter()
    for idx in torch.arange(len(bank),device="cuda").split(64):
        def use(role):
            name,bit = ("a",2) if role=="left" else ("b",1)
            take = idx
            if arm=="swap_"+name:
                take = idx ^ bit
            if arm=="erase_"+name:
                take = idx & ~bit
            return vectors[role][take]
        x=compact.input(use("left"),use("right"),bank.obj[idx],punctuation)
        outputs = reader.logits(x)
        offset = int(idx[0])
        reader.annotate(bank.rows[offset:offset+len(idx)],arm,outputs,x.shape[1])
    cost = time.perf_counter()-start
    stats = mm.scores(bank.rows,arm)
    stats["order"]=by_order(bank.rows,arm)
    print(arm,stats)
    return stats,cost


def restore(io,out):
    trained = load(out/"fit.json")
    assert trained["checkpoint"]==digest(out/"weights.pt")
    m,_ = new_adapter(io)
    m.rms=trained["rms"]
    m.load_state_dict(torch.load(out/"weights.pt",map_location="cuda",weights_only=True))
    return m.eval()


@torch.no_grad()
def score(io,writer,compact,out,parent,verify):
    from memory_geometry import geometry
    m = restore(io,out)
    bank = Bank(io,writer,"test",True)
    timing = {}
    v = {k:content(m,bank.messages[k]).bfloat16()[bank.refs[k]] for k in ROLES}
    stats = dict(exact=bank.exact)
    for arm in ("learned","erase_a","erase_b","swap_a","swap_b","plain"):
        stats[arm],timing[arm]=infer(compact,bank,v,arm,arm!="plain")
    ids = {k:compact.snap(v[k],k) for k in ROLES}
    targets = {k:compact.target(bank.rows,k) for k in ROLES}
    stats["lexical"]=lexical(m,compact,bank,targets)
    for arm,source in (("snap",ids),("compact",targets)):
        frozen = {k:io.reader.embed(source[k]) for k in ROLES}
        stats[arm],timing[arm]=infer(compact,bank,frozen,arm)
    for arm in ("erase_a","erase_b","compact","snap","plain"):
        stats[arm]["gain"]=mm.delta(bank.rows,"learned",arm)
    assert all(r["arms"]["compact"]==s["arms"]["compact"] for r,s in zip(
        bank.rows,[json.loads(x) for x in (parent/"rows.jsonl").read_text().splitlines()][1024:],strict=True))
    stats["geometry"],raw=geometry(bank.rows,writer,lambda x:content(m,x).bfloat16())
    reports = {"geometry.json":raw, "slots.json":{k:dict(actual=ids[k].tolist(),target=targets[k].tolist()) for k in ROLES}}
    for name,records in reports.items():
        if verify:
            assert records==load(out/name)
        else:
            save(out/name,records)
    timing.update(peak_bytes=torch.cuda.max_memory_allocated(),**metadata(m,io,writer))
    print("Lexical",stats["lexical"])
    store_results(out,bank.rows,dict(inverse=stats),timing,verify)


if __name__=="__main__":
    stage,model,folder,data=sys.argv[1:]
    out=Path(folder)
    parent=Path(data)/"exp_00590/001_reader"
    out.mkdir(parents=True,exist_ok=True)
    io=Interface(Reader(model))
    compact=Compact(io)
    writer=Eight(data,"cuda")
    if stage=="pilot":
        pilot(io,writer,compact,out,parent)
    elif stage=="run":
        fit(io,writer,compact,out)
        score(io,writer,compact,out,parent,False)
    elif stage=="verify":
        score(io,writer,compact,out,parent,True)
    else:
        raise ValueError(stage)
