"""F650. CPU audit of fixed input interventions and saved ownership decisions.

Regenerate the F627 schedule. Check every bank from source strings, compare
identical token prompts to each other and F647, and resample original pairs.
The gate performs the separate frozen Qwen replay.
"""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from memory_fetch import FILES, REV
from . import drift_audit as drift
from .audit import load, require, save
from .bridge_audit import verify_request, verify_top
from .campaign import verify
from .graph_audit import digest
from .read_audit import archive, requests


CELLS = ("old","names","verbs","new")
SLOTS = {"Open":(), "Text":range(8), "Actors":(0,6), "First":(0,), "Second":(6,),
         "Verb":(1,), "Prep":(5,), "Direction":(1,5), "Both":(0,1,5,6),
         "Reverse":(0,6), "Disjoint":(0,6), "Flip":(0,1,5,6)}
CONTROLS = ("","Fixed","Unrelated")
PATHS = {a+c:(a,c or "Soft") for a in SLOTS for c in CONTROLS}
PRIMARY = ("Open","Direction","Reverse","Disjoint","Flip")
SIGN = {"gave":1,"handed":1,"received":-1,"took":-1}
GROUPS = ("neither","first","second","both")
N = 384
CERT = "e3e30b708c339f175ff8fd4bcb9d01bcfc4d18c1461cd668ada03037c0494aed"
ROLES = "c34de89d57555a7f1a7b0b7b8bbda9bad7deace05352c9a5f601d4bd8cbbfa4e"


def donors(sentences):
    # Identify actors across spaced and unspaced positions by reading the source strings.
    words = [s[:-1].split() for s in sentences]
    pairs = [{w[0],w[6]} for w in words]
    result = {a:[] for a in ("Reverse","Flip","Disjoint")}
    for i,w in enumerate(words):
        rev, = [j for j,v in enumerate(words) if v[1:6]==w[1:6] and v[0]==w[6] and v[6]==w[0]]
        flip, = [j for j,v in enumerate(words) if (v[0],v[3],v[6])==(w[0],w[3],w[6])
                 and v[1]!=w[1] and v[5]!=w[5]]
        candidates = [j for j,v in enumerate(words) if v[1]==w[1] and pairs[i].isdisjoint(pairs[j])]
        require(rev==i^2 and flip==i^1 and candidates, (i,"missing counterfactual"))
        result["Reverse"].append(rev)
        result["Flip"].append(flip)
        result["Disjoint"].append(min(candidates,key=lambda j:(j-i)%N))
    return result


def validate_banks(sentences,truth,opened,banks):
    source = donors(sentences)
    require(truth.shape==opened.shape==(N,8) and truth.dtype==opened.dtype==np.int64 and
            set(banks)==set(SLOTS),"eight-token input")
    for arm,cols in SLOTS.items():
        got = banks[arm]
        expected = opened.copy()
        replacement = truth[source[arm]] if arm in source else truth
        if cols:
            expected[:,cols] = replacement[:,cols]
        require(got.dtype==np.int64 and np.array_equal(got,expected) and
                0<=got.min() and got.max()<151643 and np.all(got[:,[2,4,7]]==[279,3745,624]),
                (arm,"bank identity"))


def inputs(cell,prior,incoming,events,tokenizer,words,bundle):
    root,stem = (prior,"test") if cell=="old" else (incoming,cell+"_test")
    by_address = {i:drift.transform(s,cell) for s,i in events.values()}
    texts = [by_address[i] for i in range(N)]
    ids = np.load(root/(stem+"_ids.npy"),allow_pickle=False)
    require(load(root/(stem+"_events.json"))==texts and len(set(texts))==N and
            np.array_equal(ids,[tokenizer.encode(s+"\n",add_special_tokens=False).ids for s in texts]),
            (cell,"event addresses and token IDs"))
    banks = {a:bundle[cell+"_"+a] for a in SLOTS}
    opened = words[cell+"_RawOpen"]
    validate_banks(texts,ids,opened,banks)
    swap = opened.copy()
    swap[:,[0,6]] = np.roll(opened[:,[0,6]],N//2,axis=0)
    require(np.array_equal(swap,words[cell+"_RawSwap"]) and
            np.array_equal(opened,words[cell+"_RawPool"]),(cell,"F647 swapped and pooled inputs"))
    return banks,swap


def mapping(banks,tokenizer):
    def word(t):
        return tokenizer.decode([int(t)],skip_special_tokens=False).strip()
    truth,opened = banks["Text"],banks["Open"]
    wanted = [SIGN[word(t)] for t in truth[:,1]]
    details = {}
    for arm,x in banks.items():
        signs = [SIGN.get(word(t),0) for t in x[:,1]]
        prep = [{"to":1,"from":-1}.get(word(t),0) for t in x[:,5]]
        errors = (x[:,0]!=truth[:,0]).astype(int)+2*(x[:,6]!=truth[:,6])
        groups = {g:int((errors==i).sum()) for i,g in enumerate(GROUPS)}
        counts = Counter(row.tobytes() for row in x)
        changes = Counter((word(a),word(b)) for a,b in zip(truth[:,1],x[:,1]) if a!=b)
        details[arm] = dict(slot_correct=(x==truth).sum(0).tolist(),exact=int((x==truth).all(1).sum()),
            edited_rows=int((x!=opened).any(1).sum()),edited_slots=(x!=opened).sum(0).tolist(),
            errors=groups,actors=groups["neither"],direction=sum(a==b for a,b in zip(wanted,signs)),
            inconsistent=sum(a==0 or a!=b for a,b in zip(prep,signs)),invalid=signs.count(0)+prep.count(0),
            preposition=int((x[:,5]==truth[:,5]).sum()),verb=int((x[:,1]==truth[:,1]).sum()),
            verbs=[[a,b,k] for (a,b),k in sorted(changes.items())],distinct=len(counts),
            collisions=sum(n*(n-1)//2 for n in counts.values()))
    return details


def check_rows(cell,rows,base,schedule,banks,swap,tok,vocab,shared):
    def encode(text):
        return tok.encode(text,add_special_tokens=False).ids
    start,end = "<|im_start|>user\n","<|im_end|>\n<|im_start|>assistant\n"
    head,decoded,seen = encode(start),{},set()
    require(len(rows)==len(base)==1024, (cell,"requests"))
    for i,(r,b,spec) in enumerate(zip(rows,base,schedule,strict=True)):
        coords,event,suffix,gold,addr = spec
        event = drift.transform(event,cell)
        if cell in ("names","new"):
            gold = drift.RENAME[gold]
        verify_request(r,(coords,event,suffix,gold,addr),(cell,i))
        require(r.keys()==b.keys() and all(r[k]==v for k,v in b.items() if k not in ("top","pred"))
                and r["pred"].keys()==r["top"].keys()==PATHS.keys(),(cell,i,"frozen prompt"))
        pointer = addr["Soft"]
        pieces = head+banks["Text"][pointer].tolist()+encode(suffix+end)
        require(pieces==encode(start+event+"\n"+suffix+end) and len(pieces)==32 and
                addr["Reverse"]==pointer^2 and rows[i^1]["address"]["Soft"]==pointer and
                rows[i^1]["gold"]==rows[i^2]["gold"]==rows[i^4]["gold"]!=gold,
                (cell,i,"token boundaries and opposite owner"))
        seen.add((pointer,suffix))
        # Seed the consistency test with every archived prompt that may recur.
        for model,matrix in (("Text",banks["Text"]),("RawOpen",banks["Open"]),("RawSwap",swap)):
            key = matrix[pointer].tobytes(),suffix
            value = b["pred"][model],b["top"][model]
            require(shared.setdefault(key,value)==value,(cell,i,"F647 logit replay"))
        for name,(arm,control) in PATHS.items():
            pred,top = value = r["pred"][name],r["top"][name]
            win = verify_top(top,pred,(cell,i,name))
            require(max(top[0])<vocab and all(type(v) is float and np.float32(v)==v for v in top[1]),
                    (cell,i,name,"output domain"))
            if pred is not None:
                if win not in decoded:
                    decoded[win] = tok.decode([win],skip_special_tokens=False)
                require(pred==decoded[win],(cell,i,name,"decoded token"))
            key = banks[arm][addr[control]].tobytes(),suffix
            require(shared.setdefault(key,value)==value,(cell,i,name,"same token prompt"))
            if name=="Text" or arm=="Open":
                label = "Text" if name=="Text" else "Raw"+name
                require(value==(b["pred"][label],b["top"][label]), (cell,i,name,"F647 replay"))
    require(len(seen)==2*N,(cell,"event and role coverage"))


def strata(rows,banks):
    words,truth = banks["Open"],banks["Text"]
    masks = {k:[] for k in (*GROUPS,"all","wrong")}
    for i,r in enumerate(rows):
        j = r["address"]["Soft"]
        bad = int(words[j,0]!=truth[j,0])+2*int(words[j,6]!=truth[j,6])
        masks[GROUPS[bad]].append(i)
        masks["all"].append(i)
        if bad:
            masks["wrong"].append(i)
    def counts(ids):
        c = Counter(rows[i]["order"] for i in ids)
        return [c[0],c[1]]
    result = dict(counts={},opposite={})
    for group,indices in masks.items():
        result["counts"][group] = counts(indices)
        result[group] = {a:counts(i for i in indices if rows[i]["pred"][a]==rows[i]["gold"])
                         for a in SLOTS}
    for a in SLOTS:
        result["opposite"][a] = sum(r["pred"][a]==rows[i^1]["gold"] for i,r in enumerate(rows))
    return result


def bootstrap(panels):
    pairs = sorted(set(panels))
    require(len(panels)==128 and len(pairs)==24, "original pair clusters")
    draws = np.random.default_rng(641).multinomial(24,[1/24]*24,20000)
    def tally(ids):
        return np.bincount([pairs.index(panels[i]) for i in ids],minlength=24)
    n = draws@tally(range(128))
    def contrast(after,before,saved):
        gained,lost = after-before,before-after
        estimates = (draws@(tally(gained)-tally(lost)))/n
        bounds = np.percentile(estimates,[2.5,97.5])
        point = (len(gained)-len(lost))/128
        require(saved["gained"]==len(gained) and saved["lost"]==len(lost) and
                saved["retained"]==len(after&before) and saved["diff"]["point"]==point and
                saved["diff"]["articles"]==24 and len(saved["diff"]["ci95"])==2 and
                np.allclose(saved["diff"]["ci95"],bounds,rtol=0,atol=1.e-12),"paired panel changes")
        return dict(gained=len(gained),lost=len(lost),retained=len(after&before),
                    diff=dict(articles=24,point=point,ci95=bounds.tolist()))
    return contrast


def review(cell,trial,banks,base,proof,roles,tok,contrast):
    fields = {"actors","direction","preposition","verb","inconsistent","exact","collisions"}
    require(trial["scores"].keys()==PATHS.keys() and trial["contrasts"].keys()==set(SLOTS)-{"Actors"}
            and trial["timing"].keys()==trial["words"].keys()==SLOTS.keys(),(cell,"coverage"))
    details = mapping(banks,tok)
    for a,item in details.items():
        require(trial["words"][a]=={k:item[k] for k in fields} and
                trial["timing"][a]["positions"]==32 and 0<trial["timing"][a]["seconds"]<np.inf,
                (cell,a,"word and prompt counts"))
    require(proof["words"][cell]==trial["words"]["Open"], (cell,"unchanged original errors"))
    replay = proof["replay"][cell]
    for arm,old in (("Open","RawOpen"),("Swap","RawSwap"),("Text","Text")):
        for c in CONTROLS:
            if arm!="Text" or not c:
                require(replay[arm+c]==base["scores"][old+c], (cell,arm,c,"reference"))
            if arm!="Swap":
                require(trial["scores"][arm+c]==replay[arm+c], (cell,arm,c,"replay"))
    by_order = strata(trial["rows"],banks)
    require(trial["strata"]==by_order,(cell,"position errors or opposite owners"))
    coverage = {key:dict(questions=sum(by_order["counts"][group]),
                         correct=sum(by_order[group]["Open"]))
                for key,group in (("same","neither"),("changed","wrong"))}
    require(roles==dict(coverage=coverage,pool_changes=0,
                        **{k:details["Open"][k] for k in ("actors","direction","verbs")}),
            (cell,"F647 role counts"))
    scores,panels = {},{}
    for name in PATHS:
        scores[name],panels[name] = drift.measures(trial["rows"],name,trial["scores"][name])
        require(scores[name]["distinct_prompts"]==768 and scores[name]["distinct_panels"]==96,
                (cell,name,"unique panel denominator"))
        if name in SLOTS:
            require(scores[name]["order"]==by_order["all"][name] and
                    scores[name]["against_reversed"]==by_order["opposite"][name],
                    (cell,name,"owners"))
    pairs = {a:contrast(panels["Actors"],panels[a],saved)
             for a,saved in trial["contrasts"].items()}
    wrong = by_order["wrong"]
    passed = (len(panels["Actors"])*2>=len(panels["Text"]) and
              min(pairs[a]["diff"]["ci95"][0] for a in PRIMARY)>0 and
              all(wrong["Actors"][j]>wrong["Open"][j] for j in range(2)))
    require(trial["passed"] is passed,(cell,"decision"))
    return dict(words=details,scores=scores,contrasts=pairs,strata=by_order,passed=passed,
                successful_panels={k:sorted(v) for k,v in panels.items()})


def run(prior,incoming,cert,qwen,out,spec):
    proof = verify(out,spec)
    require(digest(cert/"audit.json")==proof["cert_sha256"]==CERT and
            digest(cert/"roles.json")==proof["roles_sha256"]==ROLES and
            proof["reader"]==load(cert/"qualification.json")["reader"] and
            proof["reader"]["revision"]==REV and proof["files"]["banks.npz"]==digest(out/"banks.npz"),
            "pinned reader, word banks and F647 evidence")
    for f,h in load(cert/"audit.json")["files"].items():
        require(digest(cert/f)==h,("changed F647 input",f))
    require(all(digest(qwen/f)==FILES[f] for f in ("config.json","tokenizer.json")),"tokenizer files")
    tok = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    vocab = load(qwen/"config.json")["vocab_size"]
    panels,events = archive(False)
    contrast = bootstrap(panels)
    roles = load(cert/"roles.json")
    previous = load(cert/"test.json")["cells"]
    doc = load(out/"test.json")
    shared,cells = {},{}
    with np.load(cert/"words.npz",allow_pickle=False) as words, np.load(out/"banks.npz",allow_pickle=False) as bundle:
        expected = {cell+"_"+a for cell in CELLS for a in SLOTS}
        require(set(bundle.files)==expected and len(bundle.files)==48 and
                doc["cells"].keys()==previous.keys()==set(CELLS),"full coverage")
        for cell in CELLS:
            banks,swap = inputs(cell,prior,incoming,events,tok,words,bundle)
            trial,base = doc["cells"][cell],previous[cell]
            schedule = requests("owner",False,panels,events)
            check_rows(cell,trial["rows"],base["rows"],schedule,banks,swap,tok,vocab,shared)
            cells[cell] = review(cell,trial,banks,base,proof,roles[cell+"_Raw"],tok,contrast)
    decisions = {c:r["passed"] for c,r in cells.items()}
    primary = cells["names"]
    require(doc["passed"] is decisions["names"] and
            primary["words"]["Open"]["errors"]==dict(neither=215,first=120,second=7,both=42) and
            sum(primary["strata"]["counts"]["wrong"])==460 and
            sum(primary["strata"]["wrong"]["Open"])==172 and
            [cells[c]["scores"]["Open"]["panels"] for c in CELLS]==[119,11,99,84],
            "original errors and primary decision")
    files = {f:digest(out/f) for f in ("qualification.json","banks.npz","test.json")}
    save(out/"audit.json",dict(files=files,cells=cells,decisions=decisions,passed=decisions["names"],
                               prompt_keys_including_swap=len(shared),seed=641,draws=20000))
    print("F650 checked frozen banks, saved top twos, address controls and paired decisions",decisions)


if __name__=="__main__":
    if len(sys.argv)!=7:
        sys.exit("usage: python -m e5_memory.actors_audit PRIOR INCOMING CERT QWEN OUT SPEC")
    run(*map(Path,sys.argv[1:]))
