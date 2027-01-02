"""F641. Decode and double-check the word stream before any owner queries."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from memory_reader import Reader

from .audit import require, save
from .campaign import verify
from .drift_cases import CELLS
from .drift_path import project, record
from .drift_run import projection_data
from .lexical_gate import lexicon, select
from .model import digest
from .read_cases import CONST, POSITIONS
from .read_fit import load_adapter
from .read_path import configure
from .vocab_gate import SIZE, bank, kinds, sources


def restore(ids):
    words = torch.empty((len(ids),8),dtype=torch.long,device=ids.device)
    for pos,c in CONST.items():
        words[:,pos] = c
    words[:,POSITIONS] = ids
    return words


def verify_scores(reader,slots,indices,leading,near):
    """Independent pass uses input IDs 0..151642, FP64 unit lengths and a different tiling."""
    x = slots.reshape(-1,2048)
    best = indices.reshape(-1,2)
    scores = leading.reshape(-1,2)
    gaps = near.reshape(-1)
    close = torch.zeros(len(x),dtype=torch.bool,device=x.device)
    x64 = x.double()
    xunit = (x64 / x64.square().sum(1,keepdim=True).sqrt()).float()
    maxima = torch.full((len(x),2),-torch.inf,device=x.device)
    winners = torch.zeros_like(best)
    raw = reader.embed.weight[:SIZE]
    for start in range(0,SIZE,4096):
        w = raw[start:start+4096].double()
        wu = (w / w.square().sum(1,keepdim=True).sqrt()).float()
        s = torch.mm(wu,xunit.T)
        values,locs = torch.topk(s,k=2,dim=0)
        pool = torch.cat((maxima,values.T),1)
        tokens = torch.cat((winners,locs.T+start),1)
        maxima,rank = pool.topk(2,dim=1)
        winners = tokens.gather(1,rank)
    require(torch.isfinite(maxima).all().item(),"secondary ranking")
    difference = (maxima-scores).abs().max().item()
    require(difference<2.e-6,"score disagreement")
    disputed = winners[:,0]!=best[:,0]
    close |= disputed | (gaps>0) | (maxima[:,0]-maxima[:,1]<=1.e-5)
    # A near tie never silently changes the deployed ID. Recompute the whole
    # vocabulary in float64, rejecting the experiment if the winner differs.
    checked = 0
    for i in close.nonzero().ravel().tolist():
        query = x64[i]/x64[i].norm()
        parts = []
        for block in raw.split(4096):
            b = block.double()
            parts.append((b@query)/b.norm(dim=1))
        full = torch.cat(parts)
        require(full.argmax().item()==best[i,0].item(),"unstable winning ID")
        checked += 1
    return dict(slots=len(x),comparisons=len(x)*SIZE,disagreements=int(disputed.sum().item()),
                near=int((gaps>0).sum().item()),float64_checks=checked,extra_scores=SIZE*checked,
                min_gap=float((scores[:,0]-scores[:,1]).min().item()),max_error=difference,
                runner_up_changes=int((winners[:,1]!=best[:,1]).sum().item()))


@torch.no_grad()
def run(prior,codes,books,incoming,moments,lexical,qwen,out,spec):
    configure()
    proof = verify(out,spec)
    require(not (out/"words.npz").exists(),"fresh archive")
    info = sources(prior,codes,books,incoming,moments,lexical)
    reader = Reader(qwen)
    require(reader.info==info==proof["reader"],"reader changed")
    v = bank(reader,qwen)
    require(v.info==proof["vocabulary"],"bank changed")
    model = load_adapter(moments/"Full","cuda")
    table,train,union = projection_data(prior,incoming)
    tables = lexicon(union,reader)
    labels,words,details = {},{},{}
    with np.load(lexical/"words.npz",allow_pickle=False) as previous:
        for cell in CELLS:
            for kind in kinds(cell):
                name = cell+"_"+kind
                x = record(prior,incoming,cell,"test",kind=="Byte")
                _,slots = project(reader,model,table,train,x)
                pool = select(slots,tables,pool=True)
                torch.cuda.synchronize()
                start = perf_counter()
                ids,values,near = v.search(slots)
                torch.cuda.synchronize()
                elapsed = perf_counter()-start
                chosen = restore(ids[:,:,0])
                swap = chosen.clone()
                swap[:,[0,6]] = chosen[:,[0,6]].roll(-192,0)
                for label,tensor in (("Slots",slots),("Pool",pool),("Open",chosen),("Swap",swap)):
                    words[name+label] = tensor.cpu().numpy()
                if cell in ("old","new"):
                    require(np.array_equal(words[name+"Slots"],previous[name+"Full_slots"]) and
                            np.array_equal(words[name+"Pool"],previous[name+"PoolFull"]),"F638 words")
                for label,tensor in (("ids",ids),("scores",values),("near",near)):
                    details[name+"_"+label] = tensor.cpu().numpy()
                start = perf_counter()
                info = verify_scores(reader,slots,ids,values,near)
                require(info["disagreements"]==0,"two independent passes disagree")
                info.update(search_seconds=elapsed,verify_seconds=perf_counter()-start)
                labels[name] = info
                print(name,info,flush=True)
    np.savez(out/"words.npz",**words)
    np.savez(out/"rankings.npz",**details)
    files = {f:digest(out/f) for f in ("words.npz","rankings.npz")}
    save(out/"roundtrip.json",dict(files=files,labels=labels,vocabulary=SIZE,
                                   peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
