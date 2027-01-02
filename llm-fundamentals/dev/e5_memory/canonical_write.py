"""F644. Archive class-decoded words after a second exhaustive float64 ranking."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from memory_reader import Reader

from .audit import require, save
from .campaign import verify
from .canonical import ATOL
from .canonical_gate import CLASSES, SIZE, bank, sources
from .drift_cases import CELLS
from .drift_path import project, record
from .drift_run import projection_data
from .lexical_gate import lexicon, select
from .model import digest
from .read_fit import load_adapter
from .read_path import configure
from .vocab_gate import kinds
from .vocab_write import restore

TILE = 2048


@torch.no_grad()
def verify_scores(reader,representatives,slots,indices,leading,near,*,tile=TILE):
    """Read raw embedding rows in class tiles. Normalize after each dot product."""
    x = slots.reshape(-1,slots.shape[-1]).double()
    best = indices.reshape(-1,2)
    scores = leading.reshape(-1,2)
    require(scores.dtype==torch.float64 and best.dtype==torch.long and
            indices.shape==leading.shape==(*slots.shape[:-1],2) and near.shape==slots.shape[:-1]
            and (best[:,0]!=best[:,1]).all().item() and len(representatives)>=2 and tile>0,
            "invalid ranking")
    qnorm = x.square().sum(1).sqrt()
    maxima = torch.full_like(scores,-torch.inf)
    winners = torch.full_like(best,-1)
    checked = 0
    # Tile the vocabulary axis, transposing the deployed multiplication. With
    # 1,920 queries the largest intermediate score matrix is 30 MiB.
    for tokens in representatives.split(tile):
        w = reader.embed.weight.index_select(0,tokens).double()
        norm = w.square().sum(1).sqrt()
        cosine = torch.mm(w,x.T)
        cosine.div_(norm[:,None]).div_(qnorm[None,:])
        checked += cosine.numel()
        values,locs = cosine.topk(min(2,len(tokens)),dim=0)
        pool = torch.cat((maxima,values.T),1)
        ids = torch.cat((winners,tokens[locs.T]),1)
        maxima,rank = pool.topk(2,dim=1)
        winners = ids.gather(1,rank)
        del cosine,w
    require(checked==len(x)*len(representatives) and torch.isfinite(maxima).all().item(),
            "incomplete class verification")
    info = dict(slots=len(x),comparisons=len(x)*len(representatives),
                verify_comparisons=checked,float64_checks=len(x),extra_scores=checked,
                disagreements=int((winners[:,0]!=best[:,0]).sum().item()),
                near=int((near!=0).sum().item()),
                min_gap=float((scores[:,0]-scores[:,1]).min().item()),
                verify_min_gap=float((maxima[:,0]-maxima[:,1]).min().item()),
                max_error=float((maxima-scores).abs().max().item()),
                runner_up_changes=int((winners[:,1]!=best[:,1]).sum().item()))
    # Only a unique winner is deployed. A tie for second may change the ID
    # returned by topk, so compare both scores and report runner-up changes.
    require(info["disagreements"]==info["near"]==0 and info["max_error"]<=ATOL and
            info["min_gap"]>ATOL and info["verify_min_gap"]>ATOL,
            ("uncertified class winner",info))
    return info


@torch.no_grad()
def run(prior,codes,books,incoming,moments,lexical,aliases,qwen,out,spec):
    configure()
    proof = verify(out,spec)
    archives = ("words.npz","rankings.npz")
    require(not any((out/f).exists() for f in (*archives,"roundtrip.json")),"fresh archive")
    info = sources(prior,codes,books,incoming,moments,lexical,aliases)
    reader = Reader(qwen)
    require(reader.info==info==proof["reader"],"reader changed")
    v = bank(reader,qwen,aliases)
    require(v.info==proof["class_info"] and len(v.canonical)==SIZE and len(v.ids)==CLASSES
            and v.table.dtype==torch.float64 and not torch.backends.cuda.matmul.allow_tf32,
            "class bank changed")
    ordinary = torch.arange(SIZE,device=v.canonical.device)
    representatives = ordinary[v.canonical==ordinary]
    require(torch.equal(representatives,v.ids),"class representatives")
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
                require(slots.shape==(384,5,2048) and slots.dtype==torch.float32,"Full slots")
                pool = select(slots,tables,pool=True)
                torch.cuda.synchronize()
                start = perf_counter()
                ids,values,near = v.search(slots)
                torch.cuda.synchronize()
                elapsed = perf_counter()-start
                start = perf_counter()
                metrics = verify_scores(reader,representatives,slots,ids,values,near)
                torch.cuda.synchronize()
                metrics.update(search_seconds=elapsed,verify_seconds=perf_counter()-start)
                labels[name] = metrics
                print(name,metrics,flush=True)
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
    totals = {k:sum(label[k] for label in labels.values()) for k in
              ("slots","comparisons","verify_comparisons","search_seconds","verify_seconds")}
    require(totals["slots"]==11520 and
            totals["comparisons"]==totals["verify_comparisons"]==11520*CLASSES,
            "full search coverage")
    for file,data in zip(archives,(words,details),strict=True):
        with (out/file).open("xb") as stream:
            np.savez(stream,**data)
    files = {f:digest(out/f) for f in archives}
    save(out/"roundtrip.json",dict(files=files,labels=labels,vocabulary=CLASSES,ordinary=SIZE,
                                   atol=ATOL,verify_tile=TILE,peak_bytes=torch.cuda.max_memory_allocated(),
                                   total_comparisons=totals["comparisons"]+totals["verify_comparisons"],
                                   **totals))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
