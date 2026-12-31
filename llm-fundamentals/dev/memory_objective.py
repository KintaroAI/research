"""F594. Can frozen-reader supervision teach two local attention scores?"""
from pathlib import Path
import time
import sys
import json
import math

import torch
from torch.nn import functional as F

import memory_metrics as mm
import memory_boxes as boxes
from memory_fetch import digest
from memory_reader import Reader, START, END, save, load
from memory_bridge import Interface, checksum
from memory_ground import Compact
from memory_transfer import Panel, render
from memory_pool import Vocabulary, initialize, split

SPEC=Path(__file__).resolve().parents[1]/"tasks/00582-memory-objective.json"
ARMS=("label","teacher","lexical")
FORMS=("base","verb_ab","direct_ab")
STEPS=(0,64,256,512,1024,2048)


def extra(row):
    return row["left"].replace(" is in "," sits in "),row["right"].replace(" is with "," went to ")


class Events:
    def __init__(self,rows,form,io):
        self.form=form
        facts=[extra(r) if form=="fresh" else render(r,form) for r in rows]
        self.texts=[s for pair in facts for s in pair]
        self.v=Vocabulary(io.reader,self.texts)
        x=self.v.encode(self.texts)
        self.ids=x.view(len(rows),2,2,-1)
        self.questions=torch.tensor([boxes.OBJECTS.index(r["query"]) for r in rows],device="cuda")

    def prepare_targets(self,rows):
        # Available for diagnostics and the lexical control alone.
        truth=[]
        for r in rows:
            a,b=r["a"],r["b"]
            pair=[]
            for side,role,swap in (("order_a","objects",a),("order_b","names",b)):
                idx = (r[side],1-r[side])
                pair.append([[self.v.lookup[r["colors"][k]], self.v.lookup[r[role][k^swap]]] for k in idx])
            truth.append(pair)
        return torch.tensor(truth,device="cuda")

    def selected(self,m,idx,hard=False):
        words = self.ids[idx].flatten(0,1)
        vecs,_ = self.v.select(m,words,hard)
        return vecs.reshape(-1,2,4,2048)

    def oracle(self,rows):
        gold=self.prepare_targets(rows)
        return torch.cat([self.v.oracle(x,g).bfloat16() for x,g in zip(
            self.ids.flatten(0,1).split(256),gold.flatten(0,1).split(256))]).view(-1,2,4,2048)

    @torch.no_grad()
    def attention(self,m,rows):
        truth = self.prepare_targets(rows)
        return {name:self.v.report(m,self.ids[:,i],truth[:,i]) for i,name in enumerate(("left","right"))}

    def context(self,compact,vecs,idx):
        a,b=vecs.bfloat16().unbind(1)
        return compact.input(a,b,self.questions[idx])


@torch.no_grad()
def teacher(reader,rows):
    """A distribution from the intact English reader. No access to candidates or labels."""
    prompts=[START+boxes.prompt(row,False,"full")+END for row in rows]
    ids=reader.tokens(prompts)
    tokens,weights,masses=[],[],[]
    for i,x in enumerate(ids.split(64)):
        y=reader.logits(reader.embed(x))
        best,code=y.topk(32,-1)
        w=best.softmax(-1)
        mass=y.softmax(-1).gather(1,code).sum(1)
        if i==0:
            torch.testing.assert_close(y.gather(1,code),best)
            assert torch.all(y.max(-1).values==best[:,0]) and torch.isfinite(w).all()
            torch.testing.assert_close(w.sum(-1),torch.ones_like(w[:,0]))
        if i%128==0:
            print("teacher",i,len(ids)//64,mass.mean().item())
        tokens.append(code)
        weights.append(w)
        masses.append(mass)
    return torch.cat(tokens),torch.cat(weights),torch.cat(masses)


def supervision(arm,reader,e,rows):
    if arm=="lexical":
        return e.oracle(rows)
    if arm=="teacher":
        return teacher(reader,rows)
    assert arm=="label"
    return torch.tensor([reader.ids[r["names"][r["gold"]]] for r in rows],device="cuda")


def learn(m,opt,e,compact,kind,idx,y):
    opt.zero_grad(set_to_none=True)
    features=e.selected(m,idx)
    if kind=="lexical":
        loss=F.mse_loss(features,y[idx].float()) / compact.io.rms**2
    else:
        x=e.context(compact,features,idx)
        logits=compact.io.reader.logits(x)
        if kind=="teacher":
            words,p,_=y
            loss=-(logits.log_softmax(-1).gather(1,words[idx])*p[idx]).sum(-1).mean()
        else:
            loss=F.cross_entropy(logits,y[idx])
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()),float(norm)


def pilot(compact,out,arm):
    reader=compact.io.reader
    panel=Panel(reader,"pilot")
    rows=panel.rows
    m,opt=initialize()
    start=checksum(m)
    for form in (*FORMS,"fresh"):
        e=Events(rows,form,compact.io)
        oracle=e.oracle(rows)
        assert torch.equal(e.context(compact,oracle,slice(None)),panel.literal("forward",False,"compact"))
        # Compare the exact same event against a different partner and question.
        chosen=e.selected(m,slice(None))
        for i,flip in ((0,5),(1,6)):
            assert torch.equal(chosen[:,i],chosen[torch.arange(len(rows))^flip,i])
    e=Events(rows,"base",compact.io)
    stats=panel.forecast(e.context(compact,e.oracle(rows),slice(None)),"forward","compact")
    gold=e.prepare_targets(rows)
    assert not torch.equal(gold,gold.flip(-1))
    altered=gold.clone()
    altered[0,0,0,0]=9999
    try:
        e.v.oracle(e.ids.flatten(0,1),altered.flatten(0,1))
    except ValueError:
        pass
    else:
        raise AssertionError("missing word accepted")
    assert mm.fixtures(rows[:8])==5
    idx=torch.arange(32,device="cuda")
    y=supervision(arm,reader,e,rows)
    loss,norm=learn(m,opt,e,compact,arm,idx,y)
    assert 0<loss<math.inf and 0<norm<math.inf and start!=checksum(m)
    assert all(p.grad is None and not p.requires_grad for p in reader.net.parameters())
    info=dict(before=start,loss=loss,norm=norm,stats=stats,spec_sha256=digest(SPEC),
              changed=checksum(m),params=sum(p.numel() for p in m.parameters()),**reader.info)
    if arm=="teacher":
        info["mass"]=y[2].mean().item()
        fresh=Panel(reader,"pilot")
        fresh.rows=list(boxes.rows("pilot","inverse",seed=594))
        probe=Events(fresh.rows,"fresh",compact.io)
        assert torch.equal(probe.context(compact,probe.oracle(fresh.rows),slice(None)),
                           fresh.literal("forward",False,"compact"))
        info["fresh_text"]=fresh.forecast(literal_fresh(fresh),"forward","fresh")
        info["fresh_compact"]=fresh.forecast(fresh.literal("forward",False,"compact"),"forward","fresh_compact")
    print(info)
    save(out/"pilot.json",info)


def literal_fresh(panel):
    reader=panel.reader
    prompts=[START+"\n".join(extra(r))+"\n"+boxes.question(r["query"],False)+END for r in panel.rows]
    return reader.embed(reader.tokens(prompts))


def combine(folder):
    info={k:load(folder/k/"pilot.json") for k in ARMS}
    assert len({v["before"] for v in info.values()})==1
    assert all(v["spec_sha256"]==digest(SPEC) for v in info.values())
    assert info["teacher"]["mass"]>0 and info["teacher"]["gpu"]==info["lexical"]["gpu"]
    obs=[]
    def add(group,count,value=0,metric="errors"):
        obs.append(dict(group=group,count=count,value=value,metric=metric))
    for name,n in (("oracle",768),("independent",256),("frozen",3),("teacher",32),("roles",5)):
        add(name,n)
    add("compact",256,min(v["stats"]["rows"] for v in info.values())/256,"accuracy")
    add("compact",32,min(v["stats"]["groups"] for v in info.values()),"complete")
    print(obs)
    save(folder/"preflight.json",dict(observations=obs,spec_sha256=digest(SPEC),probes=info))


@torch.no_grad()
def progress(compact,e,panel,m):
    inputs=e.context(compact,e.selected(m,slice(None)),slice(None))
    out=panel.forecast(inputs,"forward","pilot")
    out["slots"]=e.attention(m,panel.rows)
    return out


def train(compact,out,arm):
    setup=load(out.parent/"preflight.json")
    reader=compact.io.reader
    assert setup["spec_sha256"]==digest(SPEC)
    panel=Panel(reader,"pilot")
    probe=Events(panel.rows,"base",compact.io)
    m,opt=initialize()
    assert checksum(m)==setup["probes"][arm]["before"]
    assert reader.info["gpu"]==setup["probes"][arm]["gpu"]
    assert not (out/"weights.pt").exists()
    rows=list(boxes.rows("train","inverse",4096))
    prep=time.perf_counter()
    e=Events(rows,"base",compact.io)
    y=supervision(arm,reader,e,rows)
    torch.cuda.synchronize()
    prep=time.perf_counter()-prep
    mass=y[2].mean().item() if arm=="teacher" else None
    print("prepared",prep,"mass",mass)
    rng=torch.Generator().manual_seed(594)
    start=time.perf_counter()
    log,losses={},[]
    for t in range(STEPS[-1]+1):
        if t:
            idx=torch.randint(len(rows),(32,),generator=rng).cuda()
            loss,norm=learn(m,opt,e,compact,arm,idx,y)
            losses.append(loss)
            if t%128==0 or t==1:
                print("step",t,sum(losses[-64:])/len(losses[-64:]),"norm",norm,time.perf_counter()-start)
        if t in STEPS:
            item=progress(compact,probe,panel,m)
            item["sec"]=time.perf_counter()-start
            rate=sum(sum(c["expected"]) for c in item["slots"].values())/4
            item["role_accuracy"]=rate
            log[t]=item
            print("pilot step",t,"roles",rate, item["sec"])
            save(out/f"progress-{t}.json",item)
            if t==1024 and all(log[j]["rows"]<.55*256 and log[j]["role_accuracy"]<.5 for j in (512,1024)):
                break
    seconds=time.perf_counter()-start
    assert all(p.grad is None and not p.requires_grad for p in reader.net.parameters())
    torch.save(m.state_dict(),out/"weights.pt")
    save(out/"fit.json",dict(steps=t,arm=arm,prepared_seconds=prep,seconds=seconds,mass=mass,
                            checkpoints=log,loss=losses,peak_bytes=torch.cuda.max_memory_allocated(),
                            checkpoint=digest(out/"weights.pt"),**reader.info))


if __name__=="__main__":
    stage,model,folder,data,arm=sys.argv[1:]
    assert arm in ARMS
    out=Path(folder)/arm
    out.mkdir(exist_ok=True,parents=True)
    if stage=="combine":
        combine(Path(folder))
    else:
        compact=Compact(Interface(Reader(model)))
        if stage=="pilot":
            pilot(compact,out,arm)
        elif stage=="train":
            train(compact,out,arm)
        elif stage in ("score","verify"):
            from memory_objective_eval import score
            score(compact,Path(folder),Path(data),stage=="verify")
        else:
            raise ValueError(stage)
