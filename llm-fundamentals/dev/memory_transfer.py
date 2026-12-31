"""F593. Change the question or the record wording. No training."""
from pathlib import Path
import json
import sys
import time

import torch

import memory_boxes as boxes
import memory_metrics as mm
from memory_audit import by_order
from memory_reader import Reader, START, END, save, load
from memory_fetch import digest
from memory_eight import Eight
from memory_bridge import Interface
from memory_ground import Compact, restore, content, ROLES

SPEC = Path(__file__).resolve().parents[1] / "tasks/00581-memory-transfer.json"
CHECKPOINT = "523cb499a75b1d937db54b8874d17693f7735c0229a2f36beb89ff24c67ac16c"
CHANGES = ("base","verb_a","verb_b","verb_ab","direct_a","direct_b","direct_ab")


def phrase(text):
    return text.replace(" is in "," lies in ").replace(" is with "," belongs to ")


def reverse(name, hint):
    if hint:
        return f"Look up {name}'s box and find its contents. What object does {name} have?"
    return f"What object does {name} have in the box?"


def suffix(row, direction, hint):
    if direction=="forward":
        return boxes.question(row["query"],False)+END
    return reverse(row["names"][row["q"]],hint)+END+"The object is the"


def render(r,change):
    if change=="base":
        return r["left"],r["right"]
    if change=="compact":
        return boxes.facts(r,r["a"],r["b"],"compact")
    form,types = change.split("_")
    orig = [r["left"],r["right"]]
    fresh = list(map(phrase,orig)) if form=="verb" else boxes.facts(r,r["a"],r["b"],"direct")
    return tuple(new if k in types else old for k,old,new in zip("ab",orig,fresh))


def scores(rows,arm,direction):
    if direction=="reverse":
        rows=[dict(r,names=[" "+o for o in r["objects"]]) for r in rows]
    result = mm.scores(rows,arm)
    return result


class Panel:
    def __init__(self,reader,split,seed=590):
        self.reader = reader
        self.rows = list(boxes.rows(split,"inverse",seed=seed))
        self.choices = {
            "forward":torch.tensor([[reader.single(n) for n in r["names"]] for r in self.rows],device="cuda"),
            "reverse":torch.tensor([[reader.single(" "+n) for n in r["objects"]] for r in self.rows],device="cuda")}

    def literal(self,direction,hint,form):
        strings = []
        for r in self.rows:
            a,b = render(r,form)
            strings.append(START+a+"\n"+b+"\n"+suffix(r,direction,hint))
        return self.reader.embed(self.reader.tokens(strings))

    def embedded(self,compact,vectors,direction,hint,hold=None):
        v = []
        for k in ROLES:
            y=vectors[k]
            if k == hold:
                y=y[torch.arange(len(y),device="cuda") & ~(2 if k=="left" else 1)]
            v.append(compact.render(y))
        end = self.reader.embed(self.reader.tokens([suffix(r,direction,hint) for r in self.rows]))
        return torch.cat([compact.io.begin.expand(len(end),-1,-1),*v,end],1)

    def forecast(self,x,direction,arm):
        result = []
        for part in x.split(64):
            logits = self.reader.logits(part)
            opts = self.choices[direction][len(result):len(result)+len(part)]
            # The source options must follow the current panel, including a new scene seed.
            sample = self.rows[len(result):len(result)+len(part)]
            labels = [r["names"] if direction=="forward" else [" "+o for o in r["objects"]] for r in sample]
            assert [[self.reader.tokenizer.decode([i]) for i in pair] for pair in opts.tolist()] == labels
            pairs = logits.gather(1,opts).tolist()
            top=logits.argmax(-1).tolist()
            for choices,word in zip(pairs,top):
                result.append(dict(logits=choices, top=self.reader.tokenizer.decode([word]),
                                   positions=x.shape[1]))
        for r,record in zip(self.rows,result,strict=True):
            r.setdefault("arms",{})[arm]=record
        s = scores(self.rows,arm,direction)
        s["order"]=by_order(self.rows,arm)
        print(arm,"rows",s["rows"],"whole",s["groups"],"opposite",s["order"]["opposite"][2],
              "unrestricted",s["unrestricted"])
        return s


def write_unique(writer,adapter,compact,rows):
    outputs,info,details = {},{},[]
    for form in ("base","direct_ab","verb_ab"):
        outputs[form],info[form] = {},{}
        for k,role in enumerate(ROLES):
            items = [render(r,form)[k] for r in rows]
            texts = sorted(set(items))
            index = {t:j for j,t in enumerate(texts)}
            inverse = [index[t] for t in items]
            z,exact = writer.encode(texts,check=True)
            soft = content(adapter,z.cuda()).bfloat16()
            outputs[form][role] = soft[inverse]
            # These diagnostics do not feed back into any reader call.
            slots = compact.snap(soft,role)
            truth = compact.target(rows,role)
            match = (slots[inverse]==truth)
            info[form][role]=dict(n=len(texts),exact=sum(exact),slot_hits=match.sum(0).tolist(),
                                  records=int(match.all(1).sum()),visits=len(rows))
            for j,t in enumerate(texts):
                details.append(dict(text=t,role=role,form=form,exact=exact[j],
                                    prediction=slots[j].tolist(),gold=truth[inverse.index(j)].tolist()))
    for change in CHANGES[1:]:
        if change.endswith("_ab"):
            continue
        form,side=change.split("_")
        outputs[change]={k:outputs[form+"_ab" if side==s else "base"][k] for k,s in zip(ROLES,"ab")}
    return outputs,info,details


def pilot(reader,writer,m,compact,out):
    panel = Panel(reader,"pilot")
    v,info,_ = write_unique(writer,m,compact,panel.rows)
    print("writer",info)
    obs=[]
    def add(group,count,value=0,metric="errors"):
        obs.append(dict(group=group,count=count,value=value,metric=metric))
    for k in ROLES:
        cell=info["base"][k]
        add(k,cell["n"],cell["exact"]/cell["n"],"exact")
    known=compact.input(v["base"]["left"],v["base"]["right"],
                        torch.tensor([boxes.OBJECTS.index(r["query"]) for r in panel.rows],device="cuda"))
    assert torch.equal(known,panel.embedded(compact,v["base"],"forward",False))
    add("recovered",len(known))
    candidates=[]
    for h in (False,True):
        pair = [panel.forecast(panel.literal("reverse",h,f),"reverse",f"{h}_{f}")
                for f in ("base","compact")]
        candidates.append(pair)
    def quality(h):
        return (min(s["groups"] for s in candidates[h]),sum(s["rows"] for s in candidates[h]),-h)
    h = bool(max(range(2),key=quality))
    add("inverse",256,max(s["rows"] for s in candidates[h])/256,"accuracy")
    damaged = [panel.forecast(panel.embedded(compact,v["base"],"reverse",h,k),"reverse",k)
               for k in ROLES]
    add("erase",64,sum(s["groups"] for s in damaged))
    add("scores",mm.fixtures(panel.rows[:8]))
    save(out/"preflight.json",dict(spec_sha256=digest(SPEC),observations=obs,writer=info,
                                   hint=h,prompts=candidates,**reader.info))
    print("setup",obs,h)


@torch.no_grad()
def main(stage,model,out,data):
    parent=data/"exp_00592/001_ground"
    assert digest(parent/"weights.pt")==CHECKPOINT
    reader=Reader(model)
    io=Interface(reader)
    compact=Compact(io)
    m=restore(io,parent)
    writer=Eight(data,"cuda")
    if stage=="pilot":
        pilot(reader,writer,m,compact,out)
    else:
        run(reader,writer,m,compact,out,parent,stage=="verify")


def run(reader,writer,m,compact,out,parent,verify):
    from memory_alignment import alignment
    setup=load(out/"preflight.json")
    assert setup["spec_sha256"]==digest(SPEC)
    before=time.perf_counter()
    panel=Panel(reader,"test")
    v,info,details=write_unique(writer,m,compact,panel.rows)
    report = {}
    for d in ("forward","reverse"):
        h=setup["hint"]
        for form in (CHANGES if d=="forward" else ("base",)):
            full = f"{d}.{form}.text"
            soft = f"{d}.{form}.soft"
            report[full]=panel.forecast(panel.literal(d,h,form),d,full)
            report[soft]=panel.forecast(panel.embedded(compact,v[form],d,h),d,soft)
            report[soft]["gap"]=mm.delta(panel.rows,soft,full)
        tag=f"{d}.compact"
        report[tag]=panel.forecast(panel.literal(d,h,"compact"),d,tag)
        for hold in ROLES:
            tag=f"{d}.fix_{hold}"
            report[tag]=panel.forecast(panel.embedded(compact,v["base"],d,h,hold),d,tag)
            report[tag]["gain"]=mm.delta(panel.rows,f"{d}.base.soft",tag)
    original=[json.loads(x) for x in (parent/"rows.jsonl").read_text().splitlines()]
    assert all(a["arms"]["forward.base.soft"]==b["arms"]["learned"]
               for a,b in zip(panel.rows,original,strict=True))
    geo,raw=alignment(panel.rows,writer,lambda x:content(m,x).bfloat16())
    payload={"alignment.json":raw,"lexical.json":details,"rows.json":panel.rows,
             "results.json":dict(arms=report,writer=info,alignment=geo)}
    for f,value in payload.items():
        if verify:
            assert load(out/f)==json.loads(json.dumps(value,allow_nan=False)), f
        else:
            save(out/f,value)
    elapsed=time.perf_counter()-before
    if not verify:
        save(out/"timing.json",dict(seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),**reader.info))
    print("Verified" if verify else "Wrote",len(report),"conditions",elapsed,"seconds")


if __name__=="__main__":
    stage,model,folder,data=sys.argv[1:]
    assert stage in ("pilot","run","verify")
    out=Path(folder)
    out.mkdir(exist_ok=True,parents=True)
    main(stage,model,out,Path(data))
