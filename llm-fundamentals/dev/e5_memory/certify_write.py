"""F647. Repeat F644's two exhaustive rankings and certify close choices exactly."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from memory_reader import Reader

from .audit import require, save
from .campaign import verify
from .canonical import ATOL
from .canonical_gate import CLASSES, SIZE
from .certify import certify
from .certify_gate import bank, sources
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
def verify_scores(reader,v,slots,indices,leading,near,*,tile=TILE):
    """Read raw embedding rows in class tiles. Normalize after each dot product."""
    representatives = v.ids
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
    gap = scores[:,0]-scores[:,1]
    other = maxima[:,0]-maxima[:,1]
    flagged = (gap<=ATOL) | (other<=ATOL)
    require(near.dtype==torch.long and (near>=0).all().item() and (gap>=0).all().item() and
            torch.equal(near.reshape(-1)>0,gap<=ATOL),"near-class counts")
    info = dict(slots=len(x),comparisons=len(x)*len(representatives),
                verify_comparisons=checked,float64_checks=len(x),extra_scores=checked,
                disagreements=int((winners[:,0]!=best[:,0]).sum().item()),
                near=int((near!=0).sum().item()),
                verify_near=int((other<=ATOL).sum().item()),
                min_gap=float(gap.min().item()),verify_min_gap=float(other.min().item()),
                max_error=float((maxima-scores).abs().max().item()),
                runner_up_changes=int((winners[:,1]!=best[:,1]).sum().item()))
    # Keep both F644 agreement tests, even on flagged slots. A close call may
    # only validate the original winner, never substitute a different ID.
    require(info["disagreements"]==0 and info["max_error"]<=ATOL,
            ("inconsistent class winner",info))
    indices_to_check = flagged.nonzero().flatten().tolist()
    report = certify(v,reader.embed.weight,slots,indices,leading,near,
                     force=(other<=ATOL).reshape(near.shape))
    require(report["slots"]==len(x) and report["flagged"]==len(indices_to_check) and
            [c["index"] for c in report["cases"]]==indices_to_check,"certificate coverage")
    for case in report["cases"]:
        i = case["index"]
        case["independent_ids"] = winners[i].tolist()
        case["independent_scores"] = maxima[i].tolist()
        require(case["winner"]==case["independent_ids"][0] and
                set(case["independent_ids"])<=set(case["ids"]) and
                case["near"]==near.reshape(-1)[i].item(),(i,"uncertified class winner"))
    info["near_certificates"] = report
    info["extra_scores"] += report["extra_scores"]+report["exact_scores"]
    return info


@torch.no_grad()
def run(prior,codes,books,incoming,moments,lexical,aliases,previous,qwen,out,spec):
    configure()
    proof = verify(out,spec)
    archives = ("words.npz","rankings.npz")
    require(not any((out/f).exists() for f in (*archives,"roundtrip.json")),"fresh archive")
    info = sources(prior,codes,books,incoming,moments,lexical,aliases,previous)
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
    with np.load(lexical/"words.npz",allow_pickle=False) as baseline:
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
                metrics = verify_scores(reader,v,slots,ids,values,near)
                torch.cuda.synchronize()
                metrics.update(search_seconds=elapsed,verify_seconds=perf_counter()-start)
                labels[name] = metrics
                print(name,{k:v for k,v in metrics.items() if k!="near_certificates"},
                      "certified",metrics["near_certificates"]["flagged"],flush=True)
                chosen = restore(ids[:,:,0])
                swap = chosen.clone()
                swap[:,[0,6]] = chosen[:,[0,6]].roll(-192,0)
                for label,tensor in (("Slots",slots),("Pool",pool),("Open",chosen),("Swap",swap)):
                    words[name+label] = tensor.cpu().numpy()
                if cell in ("old","new"):
                    require(np.array_equal(words[name+"Slots"],baseline[name+"Full_slots"]) and
                            np.array_equal(words[name+"Pool"],baseline[name+"PoolFull"]),"F638 words")
                for label,tensor in (("ids",ids),("scores",values),("near",near)):
                    details[name+"_"+label] = tensor.cpu().numpy()
    totals = {k:sum(label[k] for label in labels.values()) for k in
              ("slots","comparisons","verify_comparisons","search_seconds","verify_seconds")}
    for k in ("extra_scores","exact_scores"):
        totals[k] = sum(label["near_certificates"][k] for label in labels.values())
    totals["total_comparisons"] = sum(totals[k] for k in
                                      ("comparisons","verify_comparisons","extra_scores","exact_scores"))
    require(totals["slots"]==11520 and
            totals["comparisons"]==totals["verify_comparisons"]==11520*CLASSES,
            "full search coverage")
    for file,data in zip(archives,(words,details),strict=True):
        with (out/file).open("xb") as stream:
            np.savez(stream,**data)
    files = {f:digest(out/f) for f in archives}
    save(out/"roundtrip.json",dict(files=files,labels=labels,vocabulary=CLASSES,ordinary=SIZE,
                                   atol=ATOL,verify_tile=TILE,peak_bytes=torch.cuda.max_memory_allocated(),
                                   **totals))


if __name__=="__main__":
    if len(sys.argv)!=12:
        sys.exit("usage: python -m e5_memory.certify_write PRIOR CODES BOOKS INCOMING "
                 "MOMENTS LEXICAL ALIASES PREVIOUS QWEN OUT SPEC")
    run(*map(Path,sys.argv[1:]))
