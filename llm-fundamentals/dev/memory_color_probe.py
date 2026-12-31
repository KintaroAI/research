"""Diagnose the F595 pilot premise A. This never opens a test scene."""
from collections import Counter
from pathlib import Path
import sys
import torch

from memory_reader import Reader,END,save
from memory_cities import old_cases
from memory_conclusion import Join,write


@torch.no_grad()
def check(model,data,out):
    join=Join(Reader(model))
    old=list(old_cases("pilot"))
    a,_=write(old,join.reader,Path(data))
    words=[r["objects"][k] for r in old for k in range(2)]
    pairs=[[r["colors"][k^r["a"]^j] for j in range(2)] for r in old for k in range(2)]
    inputs=torch.cat([join.io.begin.expand(len(words),-1,-1),join.compact.render(a).repeat_interleave(2,0),
                      join.embed([f"What color is the box with the {w}? Reply with just the color."+END
                                  for w in words])],1)
    y=torch.cat([join.reader.logits(x) for x in inputs.split(64)])
    top=join.reader.tokenizer.batch_decode(y.argmax(-1)[:,None].tolist())
    def scores(f):
        ids=torch.tensor([[join.reader.single(f(c)) for c in p] for p in pairs],device="cuda")
        return y.gather(1,ids)
    up=scores(str.title)
    low=scores(str.lower)
    res=[]
    for i,(w,p,t,u,l) in enumerate(zip(words,pairs,top,up.tolist(),low.tolist())):
        res.append(dict(item=w,source=old[i//2]["left"],colors=p,title=u,lower=l,top=t))
    print("top",Counter(top),"top exact ignoring case",sum(t.lower()==p[0] for t,p in zip(top,pairs)))
    for v in [up,low,torch.logaddexp(up,low)]:
        print("hits,ties",int((v[:,0]>v[:,1]).sum()),int((v[:,0]==v[:,1]).sum()))
    save(Path(out)/"color-check.json",res)


if __name__=="__main__":
    check(*sys.argv[1:])
