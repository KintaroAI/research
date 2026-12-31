"""F595. Reuse a stored conclusion after new evidence, without revisiting its sources."""
import json
from pathlib import Path
import sys
import time

import torch

import memory_cities as mc
from memory_conclusion import Join,write,checksum
from memory_reader import Reader,START,END,BATCH,save,load
from memory_fetch import digest

SPEC=Path(__file__).resolve().parents[1]/"tasks/00583-memory-reuse.json"
STYLES=("compact","english")


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


class Prompts:
    def __init__(self,join,old,rows):
        self.join=join
        self.r=join.reader
        self.records=old
        self.rows=rows
        self.city_ids=torch.tensor([[self.r.single(c) for c in row["cities"]] for row in rows],device="cuda")
        self.refs=torch.tensor([row["ref"] for row in rows],device="cuda")
        self.observation=join.embed([r["text"]+"\n" for r in rows])

    def questions(self,hint):
        self.tail=self.join.embed([mc.location(r["query"],hint)+END for r in self.rows])

    def raw(self):
        return self.join.embed([x["left"]+"\n"+x["right"]+"\n" for x in self.records])

    def compact(self,a,b):
        return torch.cat((self.join.compact.render(a),self.join.compact.render(b)),1)

    def forecast(self,arm,representation,check=None):
        """For the conclusion arms the only historical data read are the stored pairs."""
        for i in range(0,len(self.rows),BATCH):
            group=self.rows[i:i+BATCH]
            n=len(group)
            ix=torch.arange(i,i+n,device="cuda")
            select=ix & ~{"hold_a":4,"hold_b":2}.get(arm,0)
            c=ix & ~1 if arm=="hold_c" else ix
            inputs=torch.cat((self.join.io.begin.expand(n,-1,-1),representation[self.refs[select]],
                              self.observation[c],self.tail[ix]),1)
            if check is not None:
                style,hint=check
                text=[START+mc.oracle_text(self.records[x["ref"]],style)+x["text"]+"\n"
                      +mc.location(x["query"],hint)+END for x in group]
                assert torch.equal(inputs,self.join.embed(text))
            logits=self.r.logits(inputs)
            pairs=logits.gather(1,self.city_ids[ix]).tolist()
            tops=self.r.tokenizer.batch_decode(logits.argmax(-1)[:,None].tolist())
            for row,pair,top in zip(group,pairs,tops,strict=True):
                row.setdefault("arms",{})[arm]=dict(logits=pair,top=top,positions=inputs.shape[1])
        s=mc.scores(self.rows,arm)
        print(arm,s)
        return s


def components(join,old,rows,a,b,stored,style):
    """Probe each premise separately with the actual writer and the same frozen reader."""
    def single(context,prompt,answers):
        x=torch.cat([join.io.begin.expand(len(context),-1,-1),context,join.embed([p+END for p in prompt])],1)
        ids=torch.tensor([[join.reader.single(v) for v in pair] for pair in answers],device="cuda")
        ys=torch.cat([join.reader.logits(u).gather(1,t) for u,t in zip(x.split(BATCH),ids.split(BATCH),strict=True)])
        return [int((ys[:,0]>ys[:,1]).sum()),len(x)]
    roles={}
    def query(inputs,fn):
        questions,targets=zip(*(fn(r,k) for r in old for k in range(2)))
        return single(inputs.repeat_interleave(2,0),questions,targets)
    def pair(r,key,k):
        return [r[key][k],r[key][1-k]]
    roles["A_box"]=query(join.compact.render(a),lambda r,k:(
        f"What color is the box with the {r['objects'][k]}? Reply with just the color.",
        [x.title() for x in pair(r,"colors",k^r["a"])]))
    roles["A"]=query(join.compact.render(a),lambda r,k:(
        f"Which color is paired with the {r['objects'][k]}? Reply with just the color.",
        [x.title() for x in pair(r,"colors",k^r["a"])]))
    roles["B"]=query(join.compact.render(b),lambda r,k:(
        f"Who has the {r['colors'][k]} box? Reply with just the person's name.",
        pair(r,"names",k^r["b"])))
    for arm,slots in stored.items():
        context=join.render(slots,style)
        roles["T" if arm=="oracle" else arm]=query(context,lambda r,k:(
            f"Who has the {r['objects'][k]}? Reply with just the person's name.",
            pair(r,"names",k^r["a"]^r["b"])))
    cases=[(x,k) for x in rows if x["q"]==x["a"]==x["b"]==x["ob"]==0 for k in range(2)]
    roles["C"]=single(join.embed([r["text"]+"\n" for r,k in cases]),
                      [f"Where is {old[r['ref']]['names'][k]}? Reply with just the city name." for r,k in cases],
                      [pair(r,"cities",k^r["c"]) for r,k in cases])
    print("one hop",roles)
    return roles


def early(join,split,data):
    old=list(mc.old_cases(split))
    start=clock()
    a,b=write(old,join.reader,data)
    timing=dict(lexical=clock()-start)
    start=clock()
    stored,details,sweep=join.sweep(old,a,b)
    timing["sweep"]=clock()-start
    print("Owner sweep",sweep)
    start=clock()
    extra,match=join.controls(old,a,b)
    timing["controls"]=clock()-start
    stored.update(extra)
    for i,r in enumerate(old):
        r["match"]=match[i].tolist()
        r["sweep"]=details[2*i:2*i+2]
    return old,a,b,stored,sweep,timing


def held(prompts,stored,style):
    base=prompts.join.render(stored["soft"],style)
    rows=prompts.rows
    results={}
    for tag,bit in (("hold_a",4),("hold_b",2),("hold_c",1)):
        v=prompts.forecast(tag,base)
        assert not v["groups"] and v["rows"]<=len(rows)//2
        assert all(r["arms"][tag]==rows[i&~bit]["arms"]["soft"] for i,r in enumerate(rows))
        results[tag]=v
    return results


def pilot(join,out,data):
    old,a,b,stored,sweep,timing=early(join,"pilot",data)
    for role,slot in zip(("left","right"),(a,b)):
        bit=1 if role=="left" else 2
        assert torch.equal(slot,slot[torch.arange(len(slot))^bit])
    soft,hard,*_=join.conclude(a,b)
    assert torch.equal(soft,stored["soft"]) and torch.equal(hard,stored["hard"])
    rows=list(mc.later("pilot",old))
    mc.verify_order(rows)
    p=Prompts(join,old,rows)
    styles={}
    for style in STYLES:
        for hint in (False,True):
            p.questions(hint)
            arm=style+str(int(hint))
            styles[arm]=p.forecast(arm,join.render(stored["oracle"],style),check=(style,hint))
    choice=max(styles,key=lambda k:(styles[k]["groups"],styles[k]["rows"]))
    style,hint=choice[:-1],bool(int(choice[-1]))
    print("Chosen",style,hint)
    p.questions(hint)
    p.forecast("soft",join.render(stored["soft"],style))
    holds=held(p,stored,style)
    roles=components(join,old,rows,a,b,{"oracle":stored["oracle"]},style)
    observations=[]
    def add(group,n,value=0,metric="errors"):
        observations.append(dict(group=group,count=n,value=value,metric=metric))
    add("pairing",len(old)//8)
    add("identity",len(rows)*4)
    add("isolation",len(old))
    for arm,(wins,n) in roles.items():
        if arm!="A_box":
            add(arm,n,wins/n,"accuracy")
    add("AB",sweep["n"],sweep["accuracy"],"accuracy")
    add("TC",len(rows),styles[choice]["rows"]/len(rows),"accuracy")
    add("TC",len(rows)//16,styles[choice]["groups"]*16/len(rows),"complete")
    add("held",3*len(rows)//16)
    add("fixtures",mc.fixtures())
    setup=dict(observations=observations,spec_sha256=digest(SPEC),styles=styles,roles=roles,
               style=style,hint=hint,held=holds,sweep=sweep,**join.reader.info)
    save(out/"preflight.json",setup)
    print("Pilot",observations)


def evaluate(join,out,data,verify):
    pre=load(out/"preflight.json")
    assert pre["spec_sha256"]==digest(SPEC) and pre["gpu"]==join.reader.info["gpu"]
    style,hint=pre["style"],pre["hint"]
    t0=clock()
    old,a,b,stored,sweep,timing=early(join,"test",data)
    path=out/"summary.pt"
    if not verify:
        assert not path.exists()
        torch.save(stored["soft"].cpu(),path)
    # Require the exact same bytes on the independent run. Read that archived
    # representation on both passes, with no generated text or key-value cache.
    stored["soft"]=torch.load(path,map_location="cuda",weights_only=True)
    assert checksum(stored["soft"])==sweep["soft_hash"]
    rows=list(mc.later("test",old))
    mc.verify_order(rows)
    p=Prompts(join,old,rows)
    p.questions(hint)
    arms={}
    for tag in mc.ARMS[:7]:
        start=clock()
        if tag=="english":
            base=p.raw()
        elif tag=="compact":
            base=p.compact(a,b)
        else:
            base=join.render(stored[tag],style)
        arms[tag]=p.forecast(tag,base,check=(style,hint) if tag=="oracle" else None)
        timing[tag]=clock()-start
    arms.update(held(p,stored,style))
    assert checksum(stored["soft"])==sweep["soft_hash"]
    roles=components(join,old,rows,a,b,stored,style)
    results=dict(arms=arms,sweep=sweep,roles=roles,gains=mc.gains(rows),style=style,hint=hint)
    timing.update(seconds=clock()-t0,peak_bytes=torch.cuda.max_memory_allocated(),**join.reader.info)
    for name,values in (("old",old),("rows",rows),("results",results)):
        dest=out/(name+".json")
        if verify:
            assert load(dest)==values,name
        else:
            save(dest,values)
    if not verify:
        save(out/"time.json",timing)
    print("Verified" if verify else "Recorded",len(rows),"rows",sweep["soft_hash"],timing)


@torch.no_grad()
def main(stage,model,folder,data):
    out=Path(folder)
    out.mkdir(exist_ok=True,parents=True)
    join=Join(Reader(model))
    if stage=="pilot":
        pilot(join,out,Path(data))
    else:
        assert stage in ("run","verify")
        evaluate(join,out,Path(data),stage=="verify")


if __name__=="__main__":
    main(*sys.argv[1:])
