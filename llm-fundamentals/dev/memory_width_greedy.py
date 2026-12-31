"""F600 follow-up. Can a greedy route recover what the initial scores already rank?"""
import sys
from pathlib import Path
import json
import numpy as np
import torch

from memory_reader import Reader,load,save
from memory_fingerprints import selector
from memory_panels import panels,WIDTHS,truth,winner
from memory_alternatives import hops,probability,represent,decode_names,ready
from memory_route import Values,prompts


def choose(p,r):
    first = winner(p)
    if first is None:
        return None
    return winner(r[first])


def fixtures():
    for k in WIDTHS:
        query = torch.eye(k)[:,:,None].repeat(1,1,2)
        matrix = torch.eye(k)[None,:,:,None,None].repeat(k,1,1,2,2)
        for bad in (False,True):
            z = matrix.roll(int(bad),2)
            p,r,y = probability((query,z),torch.full((6,),.1))
            assert all((choose(path,second)==i)==(not bad)
                       for i,(path,second) in enumerate(zip(p.tolist(),r.tolist(),strict=True)))
        assert choose([1.]*k,[]) is None
        assert choose([1.]+[0.]*(k-1),[[.5]*k]*k) is None


def outcome(p,r,y,words):
    greedy = choose(p,r)
    marginal = winner(y)
    return dict(p=p,r=r,y=y,words=words,greedy=words[greedy] if greedy is not None else None,
                marginal=words[marginal] if marginal is not None else None)


@torch.no_grad()
def predict(reader,m,rows,k,positive):
    a,b,hard = represent(reader,Values(reader,m),rows,k)
    names = [x for x in decode_names(reader,b) for _ in range(k)]
    stats = ready(rows,names)
    rotated = b.clone()
    rotated[:,::2] = b[:,::2].roll(1,1)
    output = [dict() for _ in rows]
    for start in range(0,len(rows),256):
        batch = rows[start:start+256]
        ix = torch.arange(start,start+len(batch),device=a.device)//k
        q = prompts(reader,batch)
        for mode,bank in (("ids",hard),("soft",b),("damaged",rotated)):
            z = hops(a[ix],bank[ix],q)
            for label,w in (("initial",[.1]*6),("sharp",[10.]*6),("fit",positive)):
                if mode=="damaged" and label!="initial":
                    continue
                p,r,y = probability(z,torch.tensor(w,device=q.device))
                for i,(path,cond,final) in enumerate(zip(p.tolist(),r.tolist(),y.tolist(),strict=True),start):
                    choices = [name for _,name in rows[i]["y"]] if mode=="ids" else names[i]
                    output[i][mode+"_"+label] = outcome(path,cond,final,choices)
    return output,stats


def summary(rows,out,k):
    answers = [truth(row)[-1] for row in rows]
    results,by = {},{}
    for arm in out[0]:
        for method in ("marginal","greedy"):
            key = arm+"_"+method
            ok = np.array([r[arm][method]==answer for r,answer in zip(out,answers,strict=True)])
            by[key] = ok
            results[key] = dict(correct=int(ok.sum()),groups=int(ok.reshape(-1,4*k).all(1).sum()))
    for mode in ("ids","soft"):
        base = by[mode+"_fit_marginal"]
        for name in ("initial_greedy","sharp_marginal"):
            key = mode+"_"+name
            ok = by[key]
            diff = (ok.astype(float)-base).reshape(-1,4*k).mean(1)
            draws = np.random.default_rng(6000).choice(diff,(5000,len(diff))).mean(1)
            results[key].update(won=int((ok & ~base).sum()),lost=int((base & ~ok).sum()),
                                gain=[float(diff.mean()),*np.quantile(draws,(.025,.975)).tolist()])
    return results


def replay(rows,archive,out):
    for r,old,pred in zip(rows,archive,out,strict=True):
        assert dict(r,arms=old["arms"])==old
        for k,key in (("ids_initial","initial_positive"),("ids_fit","positive"),("soft_fit","soft_positive")):
            x,y = old["arms"][key],pred[k]
            assert x["p"]==y["p"] and x["y"]==y["y"] and x["words"]==y["words"]
            assert x["r"]==y["r"][truth(r)[0]] and x["answer"]==y["marginal"]


def audit(rows,out,k,report):
    """Recompute both decisions from all stored paths on CPU."""
    for arm in out[0]:
        records = [entry[arm] for entry in out]
        p,m,y = (np.array([d[t] for d in records]) for t in ("p","r","y"))
        assert np.allclose((p[:,None,:] @ m)[:,0],y,rtol=0,atol=1e-6)
        assert np.allclose(p.sum(1),1) and np.allclose(m.sum(-1),1)
        take = np.arange(len(p))
        path = m[take,p.argmax(1)]
        for name,values in (("greedy",path),("marginal",y)):
            gold = []
            for i,row in enumerate(rows):
                color = (row["q"]+k-row["a"])%k
                target = row["names"][(color+row["b"])%k]
                tie = (values[i]==max(values[i])).sum()!=1
                if name=="greedy":
                    tie |= (p[i]==max(p[i])).sum()!=1
                expected = None if tie else records[i]["words"][int(values[i].argmax())]
                assert records[i][name]==expected
                gold.append(target==expected)
            counts = report[arm+"_"+name]
            assert sum(gold)==counts["correct"]
            assert np.array(gold).reshape(-1,4*k).all(1).sum()==counts["groups"]


def main(stage,model,folder,data):
    out = Path(folder)
    root = out/"greedy"
    root.mkdir(exist_ok=True)
    pilot = stage=="pilot"
    assert stage in ("pilot","run","verify")
    fixtures()
    reader = Reader(model)
    m = selector(data)
    w = load(out/"coefficients.json")["positive"]
    if not pilot:
        assert load(root/"pilot.json")["passed"] is True
    results = {}
    for tag in ("known","new"):
        results[tag] = {}
        for k in WIDTHS:
            rows = list(panels(k,tag=="new",pilot))
            predictions,stats = predict(reader,m,rows,k,w)
            report = summary(rows,predictions,k)
            results[tag][str(k)] = report
            n = len(rows)
            assert stats["reference"]==n and stats["position"]==0
            audit(rows,predictions,k,report)
            if not pilot:
                name = f"{tag}-{k}.json"
                replay(rows,load(out/name),predictions)
                if stage=="verify":
                    assert load(root/name)==predictions
                else:
                    with (root/name).open("x") as f:
                        json.dump(predictions,f,allow_nan=False,separators=(",",":"))
            print(tag,k,n,{arm:v["correct"] for arm,v in report.items()})
            if pilot and tag=="known":
                for key in ("ids","soft"):
                    correct = report[key+"_initial_greedy"]["correct"]
                    assert correct>=n*.95 and correct-report["damaged_initial_greedy"]["correct"]>=n*.50
    if pilot:
        save(root/"pilot.json",dict(results=results,passed=True))
    elif stage=="verify":
        assert load(root/"results.json")==results
    else:
        save(root/"results.json",results)
    print("Finished",stage,"with independent path counts")


if __name__=="__main__":
    main(*sys.argv[1:])
