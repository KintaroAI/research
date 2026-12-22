"""Task 00354. Match D and F on their last board and measure both on changed cells."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import cede_eval as C
from circuit_eval import inventory
import cross_data
from folio_eval import archive,decode
import nearby_inputs as I
from priming_audit import require
from shift_scores import GLYPHS
from stream_live import save
from trace_train import original


def nearby_queries(codec):
    histories = I.exam()["history"].reshape(896,24,16)
    chunks = []
    for pages in np.split(histories,14):
        x = torch.from_numpy(cross_data.render(pages)).cuda()
        masked = x.clone()
        masked[:,16:] = 0
        prefix = codec.codes(masked)[:,:4].contiguous()
        masked[:,:16] = 0
        masked[:,16:] = x[:,16:]
        target = codec.codes(masked)[:,4:]
        whole = codec.codes(x)
        require(torch.equal(torch.cat((prefix,target),1),whole),"Evidence crossed split")
        chunks.append((prefix,target,x[:,16:],whole))
    return chunks


@torch.inference_mode()
def forecasts(out,vision,frozen,ids,unique):
    folder = out/"forecasts"
    folder.mkdir(exist_ok=True)
    torch.use_deterministic_algorithms(True)
    codec,net = C.initial(vision,"cuda")
    np.testing.assert_array_equal(ids,C.vectors.indices("Vectors",net),strict=True)
    cases = {w:C.base.inputs(codec,w) for w in C.base.WORLDS}
    extra = {"D":C.letters.extra_inputs(codec),"Discs":C.veto.court_inputs(codec)}
    nearby = {"D":nearby_queries(codec)}
    for i,(name,values) in enumerate(unique.items(),1):
        weights = C.reconstruct(frozen,ids,values)
        data = C.base.candidate(codec,net,weights,cases)
        for k,v in C.base.candidate(codec,net,weights,extra).items():
            w,field = k.split("_")
            data[{"D":"E","Discs":"Breakout"}[w]+"_"+field] = v
        data.update({"F"+k[1:]:v for k,v in C.base.candidate(codec,net,weights,nearby).items()})
        save(folder/f"{name}.npz",data)
        print("Saved predictor",i,"of",len(unique),name,flush=True)


def unpack(f):
    data = C.unpack(f)
    loss,pixels,sample = (f["F_"+field] for field in ("loss","pixels","sample"))
    require(loss.shape==(896,2) and np.isfinite(loss).all() and (loss>=0).all(),"Wrong F evidence")
    np.testing.assert_array_equal(pixels[list(C.base.SAMPLES["D"])],sample[:,6],strict=True)
    cells = np.broadcast_to(np.arange(16),(7,128,16))
    answers = decode(pixels.reshape(7,128,64,64),cells)[0].reshape(896,16)
    data["F"] = loss.sum(1),answers
    return data


def conflict(d,f,truth):
    change = truth["D"]!=truth["F"]
    require(change.shape==(896,16) and (change.sum(1)==3).all(),"Unexpected rule difference")
    old,new = d==truth["D"],f==truth["F"]
    both = int((old & new & change).sum())
    return dict(F=100*float(new.mean()),D_conflict=100*float(old[change].mean()),
                F_conflict=100*float(new[change].mean()),DF=100*both/int(change.sum()),
                D_common=100*float(old[~change].mean())),both


def table(slots,key,truth,copy):
    rows = C.table(slots,key,truth,copy)
    choice = {"Key":key,"Auto":{w:np.stack([s[w][0] for s in slots]).argmin(0) for w in ("D","F")}}
    for i,name in enumerate(C.veto.methods(len(slots))):
        choice[name] = {w:np.full(896,i) for w in ("D","F")}
    answers = {w:np.stack([s[w][1] for s in slots]) for w in ("D","F")}
    for method,ids in choice.items():
        d,f = (answers[w][ids[w],np.arange(896)] for w in ("D","F"))
        scores,both = conflict(d,f,truth)
        rows[method]["DF"] = both
        rows[method]["pct"].update(scores)
        rows[method]["choice"]["F"] = np.bincount(ids["F"],minlength=len(slots)).tolist()
    return rows


def evaluate(out,vision,discs,letter,ticks,workers):
    folder = out/"Cede"
    state,_ = original(discs,960000)
    frozen = state["weights"].numpy()
    ids,unique,records = inventory(folder,ticks,frozen)
    with np.load(folder/"selection.npz") as f:
        routes = dict(zip(ticks,f["F_route"],strict=True))
    forecasts(out,vision,frozen,ids,unique)
    truth = C.letters.targets()
    truth["F"] = GLYPHS[I.exam()["future"][:,:,6]].reshape(896,16)
    C.cross_discs.cases()
    copy = C.court.measure(C.court.visible()[:,-1])
    def read(name):
        with np.load(out/"forecasts"/f"{name}.npz") as f:
            return unpack(f)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cache = dict(zip(unique,pool.map(read,unique),strict=True))
    for (report,t),(names,q) in records.items():
        rows = table([cache[n] for n in names],dict(q,F=routes[t]),truth,copy)
        archive(folder/f"{report}score_{t}.json",rows,False)
        print(report or "visible",t,rows["Key"]["pct"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","letter"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--ticks",type=int,nargs="+",required=True)
    evaluate(**vars(p.parse_args()))
