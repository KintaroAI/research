"""F653. Independently check the saved actor words, Qwen outputs and decisions.

The numeric selection audit precedes this check. Verify saved choices against
F651 by literal ID, and repeated input prompts by exact F647 embedding class.
"""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from memory_fetch import FILES, REV
from . import drift_audit as drift
from .actors_audit import CERT
from .audit import load, require, save
from .bridge_audit import verify_request, verify_top
from .campaign import verify
from .graph_audit import digest
from .identity_audit import ACTORS, OTHER, KINDS, CONTROLS, N, truth_table
from .read_audit import archive, requests


METHODS = ("Open","Small")
IDENTITY = "5a370b79a4c43c5f8e0e4618681dcddb02b64079a54d3004bf54d5ccb55eab2f"


def manifests(cert,identity,qwen,out,proof):
    require(digest(cert/"audit.json")==CERT and digest(identity/"audit.json")==proof["identity_sha256"]==IDENTITY,
            "F647 and F651 audit pins")
    for root in (cert,identity):
        for f,h in load(root/"audit.json")["files"].items():
            require(digest(root/f)==h,(root,f,"pinned evidence"))
    reader = load(identity/"qualification.json")["reader"]
    require(reader==load(cert/"qualification.json")["reader"]==proof["reader"] and reader["revision"]==REV
            and all(digest(qwen/f)==FILES[f] for f in ("config.json","tokenizer.json")), "Qwen identity")
    selected = load(out/"selection.json")
    require(proof["classes"]==selected["classes"]==load(cert/"audit.json")["class_info"] and
            digest(out/"canonical.npy")==digest(cert/"canonical.npy"),"frozen input classes")
    files = selected["files"]
    require({"inputs.npz","ranks.npz","qualification.json","folded.npz","folded.json"}<=files.keys(),
            "selection coverage")
    for f,h in files.items():
        require(digest(out/f)==h, (f,"changed selection"))
    files.update(proof["files"])
    files.update({f:digest(out/f) for f in ("selection.json","test.json")})
    return files


def vocabulary(cert,identity):
    classes = np.load(cert/"canonical.npy",allow_pickle=False)
    with np.load(identity/"pool.npz",allow_pickle=False) as data:
        ids = data["ids"]
    require(classes.shape==(151643,) and classes.dtype==np.int64 and classes.min()>=0 and
            (classes<=np.arange(len(classes))).all() and np.array_equal(classes[classes],classes) and
            len(np.unique(classes))==149773, "exact input classes")
    require(ids.shape==(81,) and ids.dtype==np.int64 and (np.diff(ids)>0).all() and
            0<=ids[0]<ids[-1]<len(classes) and len(np.unique(classes[ids]))==81,"fixed vocabulary")
    return classes,ids


def words(ids,baseline,truth,canon,pool):
    require(ids.shape==(N,8) and ids.dtype==np.int64 and 0<=ids.min() and ids.max()<len(canon)
            and np.array_equal(ids[:,OTHER],baseline[:,OTHER]),"source tokens or nonactor changes")
    actors = ids[:,ACTORS]
    exact = actors==truth[:,ACTORS]
    reference = baseline[:,ACTORS]
    before,after = (reference==truth[:,ACTORS]).all(1),exact.all(1)
    diff = actors!=reference
    _,counts = np.unique(ids,axis=0,return_counts=True)
    return dict(first=int(exact[:,0].sum()),second=int(exact[:,1].sum()),actors=int(after.sum()),
                wrong_order=int((actors==truth[np.arange(N)^2][:,ACTORS]).all(1).sum()),
                exact=int((ids==truth).all(1).sum()),distinct=len(counts),
                collisions=int((counts*(counts-1)//2).sum()),outside=int((~np.isin(actors,pool)).sum()),
                changed_slots=int(diff.sum()),changed_by_slot=diff.sum(0).tolist(),
                changed_events=np.flatnonzero(diff.any(1)).tolist(),
                changed_vectors=int((canon[actors]!=canon[reference]).sum()),
                gained=np.flatnonzero(after&~before).tolist(),lost=np.flatnonzero(before&~after).tolist())


def banks(cell,truth,old,data,canon,pool):
    keys = {"Text":canon[truth]}
    details = {}
    for kind in KINDS[cell]:
        base = old[cell+"_"+kind+"Pool"]
        for method in ("Pool",*METHODS):
            name = kind+method
            ids = base if method=="Pool" else data[cell+"_"+name]
            details[name] = words(ids,base,truth,canon,pool)
            keys[name] = canon[ids]
            if method=="Open":
                require(np.array_equal(keys[name][:,ACTORS],ids[:,ACTORS]),(cell,name,"representatives"))
            else:
                require(details[name]["outside"]==0,(cell,name,"token outside 81-word pool"))
    return keys,details


def check_rows(cell,rows,base,schedule,truth,keys,tok,vocab,shared):
    refs = {k+m:k+"Pool" for k in KINDS[cell] for m in METHODS}
    paths = {a+c:(a,b+c,c or "Soft") for a,b in refs.items() for c in CONTROLS}
    paths["Text"] = "Text","Text","Text"
    start,end = "<|im_start|>user\n","<|im_end|>\n<|im_start|>assistant\n"
    def encode(text):
        return tok.encode(text,add_special_tokens=False).ids
    head,decoded,seen = encode(start),{},set()
    require(len(rows)==len(base)==1024,(cell,"requests"))
    for i,(r,b,spec) in enumerate(zip(rows,base,schedule,strict=True)):
        coords,event,suffix,gold,addr = spec
        event = drift.transform(event,cell)
        if cell in ("names","new"):
            gold = drift.RENAME[gold]
        verify_request(r,(coords,event,suffix,gold,addr),(cell,i))
        require(r.keys()==b.keys() and all(r[k]==v for k,v in b.items() if k not in ("top","pred"))
                and r["pred"].keys()==r["top"].keys()==paths.keys(), (cell,i,"unchanged schedule"))
        ptr = addr["Soft"]
        context = head+truth[ptr].tolist()+encode(suffix+end)
        require(len(context)==32 and context==encode(start+event+"\n"+suffix+end)
                and addr["Reverse"]==ptr^2 and rows[i^1]["address"]["Soft"]==ptr
                and rows[i^1]["gold"]==rows[i^4]["gold"]!=gold, (cell,i,"owner and token boundaries"))
        seen.add((ptr,suffix))
        for name,(arm,prior,control) in paths.items():
            pred,top = r["pred"][name],r["top"][name]
            best = verify_top(top,pred,(cell,i,name))
            require(max(top[0])<vocab and all(type(v) is float and float(np.float32(v))==v for v in top[1]),
                    (cell,i,name,"output domain"))
            if pred is not None:
                if best not in decoded:
                    decoded[best] = tok.decode([best],skip_special_tokens=False)
                require(pred==decoded[best], (cell,i,name,"decoded winner"))
            # Compare lookup controls at the substituted address, still using the original question.
            for row,label,bank in ((b,prior,refs.get(arm,"Text")),(r,name,arm)):
                key = keys[bank][addr[control]].tobytes(),suffix
                value = row["pred"][label],row["top"][label]
                require(shared.setdefault(key,value)==value,(cell,i,name,"identical prompt, changed logits"))
    require(len(seen)==2*N,(cell,"unique coverage"))
    return refs,paths


def bootstrap(panels):
    pairs = sorted(set(panels))
    require(len(panels)==128 and len(pairs)==24,"original pair clusters")
    draws = np.random.default_rng(653).multinomial(24,[1/24]*24,20000)
    def tally(ids):
        return np.bincount([pairs.index(panels[i]) for i in ids],minlength=24)
    denom = draws@tally(range(128))
    def contrast(a,b,saved):
        plus,minus = a-b,b-a
        ci = np.percentile((draws@(tally(plus)-tally(minus)))/denom,[2.5,97.5])
        point = (len(plus)-len(minus))/128
        diff = saved["diff"]
        require(saved["gained"]==len(plus) and saved["lost"]==len(minus) and
                saved["retained"]==len(a&b) and diff["articles"]==24 and diff["point"]==point and
                len(diff["ci95"])==2 and np.allclose(diff["ci95"],ci,atol=1.e-12,rtol=0),
                "paired panel contrast")
        return dict(gained=len(plus),lost=len(minus),retained=len(a&b),
                    diff=dict(articles=24,point=point,ci95=ci.tolist()))
    return contrast


def changed(rows,base,name,ref):
    reports = {}
    for control in CONTROLS:
        a,b = name+control,ref+control
        top,pred,win,loss = [],[],[],[]
        for i,(r,p) in enumerate(zip(rows,base,strict=True)):
            if r["top"][a]!=p["top"][b]:
                top.append(i)
            if r["pred"][a]!=p["pred"][b]:
                pred.append(i)
                if r["pred"][a]==r["gold"]:
                    win.append(i)
                if p["pred"][b]==r["gold"]:
                    loss.append(i)
        reports[control or "direct"] = dict(changed_tops=top,changed_predictions=pred,gained=win,lost=loss)
    return reports


def review(cell,trial,base,words,refs,paths,contrast):
    require(trial["scores"].keys()==paths.keys() and trial["timing"].keys()==trial["contrasts"].keys()
            ==refs.keys(),(cell,"score coverage"))
    scores,solved = {},{}
    for name in sorted(paths):
        scores[name],solved[name] = drift.measures(trial["rows"],name,trial["scores"][name])
        require(scores[name]["distinct_panels"]==96 and scores[name]["distinct_prompts"]==768,
                (cell,name,"unique panel coverage"))
    for kind in KINDS[cell]:
        old = kind+"Pool"
        scores[old],solved[old] = drift.measures(base["rows"],old,base["scores"][old])
    effects,changes = {},{}
    for name,ref in refs.items():
        timing = trial["timing"][name]
        require(timing["positions"]==32 and 0<timing["seconds"]<np.inf, (cell,name,"readout coverage"))
        effects[name] = contrast(solved[name],solved[ref],trial["contrasts"][name])
        changes[name] = changed(trial["rows"],base["rows"],name,ref)
        changes[name].update(gained_panels=sorted(solved[name]-solved[ref]),
                             lost_panels=sorted(solved[ref]-solved[name]))
    return dict(scores=scores,words=words,contrasts=effects,changes=changes,
                successful_panels={k:sorted(v) for k,v in solved.items()})


def totals(cells,method):
    data = dict(slots=0,requests=0,changed_slots=0,changed_vectors=0,changed_events=0,
                changed_tops=0,changed_predictions=0,fixed_tops=0,unrelated_tops=0,
                gained_actors=0,lost_actors=0,gained_rows=0,lost_rows=0,gained_panels=0,lost_panels=0)
    for cell,kinds in KINDS.items():
        for kind in kinds:
            name = kind+method
            words,changes = (cells[cell][k][name] for k in ("words","changes"))
            data["slots"] += 2*N
            data["requests"] += cells[cell]["scores"][name]["n"]
            for k in ("changed_slots","changed_vectors"):
                data[k] += words[k]
            data["changed_events"] += len(words["changed_events"])
            for k in ("changed_tops","changed_predictions"):
                data[k] += len(changes["direct"][k])
            for k in ("Fixed","Unrelated"):
                data[k.lower()+"_tops"] += len(changes[k]["changed_tops"])
            for k in ("gained","lost"):
                data[k+"_actors"] += len(words[k])
                data[k+"_rows"] += len(changes["direct"][k])
                data[k+"_panels"] += len(changes[k+"_panels"])
    require(data["slots"]==4608 and data["requests"]==6144,(method,"overall coverage"))
    return data


def run(prior,incoming,cert,identity,qwen,out,spec):
    proof = verify(out,spec)
    files = manifests(cert,identity,qwen,out,proof)
    tok = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    vocab = load(qwen/"config.json")["vocab_size"]
    canon,pool = vocabulary(cert,identity)
    panels,events = archive(False)
    contrast = bootstrap(panels)
    previous = load(identity/"test.json")["cells"]
    doc = load(out/"test.json")
    selected = load(out/"selection.json")["banks"]
    shared,cells = {},{}
    with (np.load(identity/"words.npz",allow_pickle=False) as old,
          np.load(out/"inputs.npz",allow_pickle=False) as data,
          np.load(out/"ranks.npz",allow_pickle=False) as ranks):
        groups = {c+"_"+k for c,kinds in KINDS.items() for k in kinds}
        expected = {g+m for g in groups for m in METHODS}
        require(set(data.files)==expected and len(data.files)==12 and selected.keys()==groups
                and doc["cells"].keys()==previous.keys()==KINDS.keys(),"cell and input coverage")
        for c in KINDS:
            trial,base = doc["cells"][c],previous[c]
            truth = truth_table(c,prior,incoming,events,tok)
            keys,details = banks(c,truth,old,data,canon,pool)
            for k in KINDS[c]:
                bank = c+"_"+k
                winners = ranks[bank+"IDs"]
                require(winners.dtype==np.int64 and winners.shape==(N,2,2) and
                        np.array_equal(winners[:,:,0],data[bank+"Open"][:,ACTORS]) and
                        selected[bank]["changed"]=={m:details[k+m]["changed_slots"] for m in METHODS},
                        (bank,"saved choices and changed counts"))
            schedule = requests("owner",False,panels,events)
            refs,paths = check_rows(c,trial["rows"],base["rows"],schedule,truth,keys,tok,vocab,shared)
            cells[c] = review(c,trial,base,details,refs,paths,contrast)
    counts = {m:totals(cells,m) for m in METHODS}
    passed = {m:r["changed_slots"]==r["changed_tops"]==r["changed_predictions"]==0
              for m,r in counts.items()}
    require(doc["passed"]==passed,("decisions",passed))
    save(out/"audit.json",dict(files=files,cells=cells,passed=passed,totals=counts,
                               unique_prompts_including_pool=len(shared),seed=653,draws=20000))
    print("F653 checked actor IDs, top twos, controls, panels and changes",passed,counts)


if __name__=="__main__":
    if len(sys.argv)!=8:
        sys.exit("usage: python -m e5_memory.folded_audit PRIOR INCOMING CERT IDENTITY QWEN OUT SPEC")
    run(*map(Path,sys.argv[1:]))
