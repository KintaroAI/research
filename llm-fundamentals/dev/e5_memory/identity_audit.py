"""F651 CPU audit of actor treatments, saved Qwen decisions and panel contrasts.

The solver and nearest-token selection have separate checks before reading.
Reconstruct each expected prompt from the frozen banks and F627 schedule.
"""
from collections import Counter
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
from .read_audit import archive, qualify, requests


KINDS = dict(old=("Raw","Byte"),names=("Raw",),verbs=("Raw",),new=("Raw","Byte"))
DISCRETE = ("Pool","Deranged","Reversed","Swap")
METHODS = (*DISCRETE,"Soft")
CONTROLS = ("","Fixed","Unrelated")
ACTORS,OTHER = [0,6],[1,2,3,4,5,7]
N = 384


def manifests(out,proof):
    files = {}
    for doc,expected in ((proof,{"old.json","moment.npy"}),
                         (load(out/"fit.json"),{"Aligned.npy","Deranged.npy","permutation.npy"}),
                         (load(out/"selection.json"),{"words.npz","fit.json","fit_audit.json","qualification.json"})):
        require(expected<=doc["files"].keys(),("missing files",expected))
        for name,h in doc["files"].items():
            require(digest(out/name)==h,("file changed",name))
            files[name] = h
    selected = load(out/"selection.json")
    gaps = selected["gaps"]
    require(gaps.keys()=={c+"_"+k+m for c,kinds in KINDS.items() for k in kinds
                          for m in ("Pool","Deranged","Reversed")}
            and all(0<g<np.inf for g in gaps.values()) and selected["comparisons"]==18*384*2*81
            and proof["pool_sha256"]==selected["pool_sha256"]==digest(out/"pool.npz"),
            "selection coverage and pool")
    files.update({f:digest(out/f) for f in ("selection.json","pool.npz","test.json")})
    return files


def bf16(values):
    """Convert finite binary32 inputs by rounding the low 16 bits to nearest, ties even."""
    require(values.dtype==np.float32 and np.isfinite(values).all(),"invalid input embeddings")
    bits = values.view(np.uint32)
    rounded = ((bits+0x7fff+((bits>>16)&1))>>16).astype(np.uint16)
    require(((rounded&0x7f80)!=0x7f80).all(),"BF16 overflow")
    return rounded


def vocabulary(prior,incoming,out):
    # Retrospective check of the two frozen lexical tables. No fit takes place here.
    vectors = {}
    for root in (prior,incoming):
        pins = load(root/"qualification.json")["files"]
        require(all(digest(root/k)==pins[k] for k in ("train_ids.npy","table.npy")),"lexical table")
        ids = np.unique(np.load(root/"train_ids.npy",allow_pickle=False))
        x = np.load(root/"table.npy",allow_pickle=False)
        require(x.shape==(len(ids),2048) and ids.dtype==np.int64 and ids.min()>=0 and ids.max()<151643,
                "token domain")
        for t,row in zip(ids,bf16(x),strict=True):
            b = row.tobytes()
            require(vectors.setdefault(int(t),b)==b,"shared input embedding changed")
    require(len(vectors)==len(set(vectors.values()))==81,"distinct training vocabulary")
    with np.load(out/"pool.npz",allow_pickle=False) as pool:
        ids,x = pool["ids"],pool["table"]
        require(ids.dtype==np.int64 and ids.tolist()==sorted(vectors) and x.shape==(81,2048) and
                [r.tobytes() for r in bf16(x)]==[vectors[t] for t in ids], "selection vocabulary")
    return vectors


def keys(ids,table,slots=None):
    """Identify equivalent 8-position inputs before appending the role prompt."""
    require(ids.dtype==np.int64 and ids.shape==(N,8) and set(ids.ravel())<=table.keys()
            and np.all(ids[:,[2,4,7]]==[279,3745,624]),"token bank")
    if slots is None:
        actors = [(table[a],table[b]) for a,b in ids[:,ACTORS]]
    else:
        require(slots.shape==(N,2,2048),"actor slots")
        actors = [(a.tobytes(),b.tobytes()) for a,b in bf16(slots)]
    return [(row.tobytes(),*pair) for row,pair in zip(ids[:,OTHER],actors,strict=True)]


def mapping(ids,truth,prior,pool):
    actors = ids[:,ACTORS]
    hit = actors==truth[:,ACTORS]
    wrong = (actors==truth[np.arange(N)^2][:,ACTORS]).all(1)
    counts = Counter(row.tobytes() for row in ids)
    mismatch = (actors!=pool[:,ACTORS]).sum(1)
    return dict(first=int(hit[:,0].sum()),second=int(hit[:,1].sum()),actors=int(hit.all(1).sum()),
                wrong_order=int(wrong.sum()),exact=int((ids==truth).all(1).sum()),
                changed_from_prior=int((actors!=prior[:,ACTORS]).any(1).sum()),
                changed_from_pool=int((mismatch>0).sum()),
                changed_names=np.bincount(mismatch,minlength=3).tolist(),
                distinct=len(counts),collisions=sum(n*(n-1)//2 for n in counts.values()))


def banks(cell,truth,old,current,table):
    prompts,details = {"Text":keys(truth,table)},{}
    for kind in KINDS[cell]:
        prefix = cell+"_"+kind
        prior = old[prefix+"Pool"]
        pool = current[prefix+"Pool"]
        for method in ("Prior",*DISCRETE):
            name = kind+method
            value = prior if method=="Prior" else pool if method=="Pool" else current[prefix+method]
            prompts[name] = keys(value,table)
            require(np.array_equal(value[:,OTHER],prior[:,OTHER]), (cell,name,"nonactor positions"))
            if method=="Swap":
                require(np.array_equal(np.roll(pool[:,ACTORS],N//2,axis=0),value[:,ACTORS]),
                        (cell,name,"half rotation"))
            details[name] = mapping(value,truth,prior,pool)
        prompts[kind+"Soft"] = keys(pool,table,current[prefix+"Soft"])
    return prompts,details


def truth_table(cell,prior,incoming,events,tok):
    folder,stem = (prior,"test") if cell=="old" else (incoming,cell+"_test")
    strings = {i:drift.transform(text,cell) for text,i in events.values()}
    ordered = [strings[i] for i in range(N)]
    truth = np.load(folder/(stem+"_ids.npy"),allow_pickle=False)
    require(ordered==load(folder/(stem+"_events.json")) and len(set(ordered))==N and
            np.array_equal(truth,[tok.encode(s+"\n",add_special_tokens=False).ids for s in ordered]),
            (cell,"true event identities"))
    return truth


def check_rows(cell,rows,base,schedule,truth,prompts,tok,vocab,shared):
    refs = {"Text","Empty","ReverseText",*(k+"0" for k in KINDS[cell])}
    arms = [k+m for k in KINDS[cell] for m in METHODS]
    paths = {a+c:(a,c or "Soft") for a in arms for c in CONTROLS}
    start,end = "<|im_start|>user\n","<|im_end|>\n<|im_start|>assistant\n"
    def encode(text):
        return tok.encode(text,add_special_tokens=False).ids
    head,decoded,seen = encode(start),{},set()
    require(len(rows)==len(base)==1024,(cell,"coverage"))
    for i,(r,b,spec) in enumerate(zip(rows,base,schedule,strict=True)):
        coords,event,suffix,gold,addr = spec
        event = drift.transform(event,cell)
        if cell in ("names","new"):
            gold = drift.RENAME[gold]
        verify_request(r,(coords,event,suffix,gold,addr),(cell,i))
        require(r.keys()==b.keys() and all(r[k]==v for k,v in b.items() if k not in ("top","pred"))
                and r["pred"].keys()==r["top"].keys()==refs|paths.keys(), (cell,i,"unchanged questions"))
        ptr = addr["Soft"]
        context = head+truth[ptr].tolist()+encode(suffix+end)
        require(len(context)==32 and context==encode(start+event+"\n"+suffix+end)
                and addr["Reverse"]==ptr^2 and rows[i^1]["address"]["Soft"]==ptr
                and rows[i^1]["gold"]==rows[i^4]["gold"]!=gold, (cell,i,"owner addresses"))
        seen.add((ptr,suffix))
        for model,arm in [("Text","Text"),*((k+"Pool",k+"Prior") for k in KINDS[cell])]:
            key = prompts[arm][ptr],suffix
            value = b["pred"][model],b["top"][model]
            require(shared.setdefault(key,value)==value,(cell,i,"F647 input consistency"))
        for name,pred in r["pred"].items():
            top = r["top"][name]
            win = verify_top(top,pred,(cell,i,name))
            require(max(top[0])<vocab and all(type(v) is float and float(np.float32(v))==v for v in top[1]),
                    (cell,i,name,"top two"))
            if pred is not None:
                if win not in decoded:
                    decoded[win] = tok.decode([win],skip_special_tokens=False)
                require(pred==decoded[win], (cell,i,name,"decoded winner"))
            value = pred,top
            if name in refs:
                require(value==(b["pred"][name],b["top"][name]), (cell,i,name,"frozen controls"))
                if name=="ReverseText":
                    require(all(r[k][name]==rows[i^4][k]["Text"] for k in ("pred","top")),
                            (cell,i,"reverse prompt"))
            else:
                arm,pointer = paths[name]
                key = prompts[arm][addr[pointer]],suffix
                require(shared.setdefault(key,value)==value,(cell,i,name,"identical prompt"))
    require(len(seen)==2*N,(cell,"distinct requests"))
    return arms,refs|paths.keys()


def bootstrap(panels):
    # Use the original pairs, including for renamed cells. Repeated panels
    # in one cluster always enter a draw together and carry their full weight.
    names = sorted(set(panels))
    require(len(names)==24 and len(panels)==128,"cluster coverage")
    counts = np.random.default_rng(651).multinomial(24,[1/24]*24,size=20000)
    def tally(ids):
        return np.bincount([names.index(panels[i]) for i in ids],minlength=24)
    denominator = counts@tally(range(128))
    def contrast(a,b,reported):
        plus,minus = a-b,b-a
        ci = np.percentile((counts@(tally(plus)-tally(minus)))/denominator,[2.5,97.5])
        point = (len(plus)-len(minus))/128
        d = reported["diff"]
        require(reported["gained"]==len(plus) and reported["lost"]==len(minus)
                and reported["retained"]==len(a&b) and d["articles"]==24 and d["point"]==point
                and len(d["ci95"])==2 and np.allclose(d["ci95"],ci,atol=1.e-12,rtol=0),
                "paired panel counts or bounds")
        return dict(gained=len(plus),lost=len(minus),retained=len(a&b),
                    diff=dict(articles=24,point=point,ci95=ci.tolist()))
    return contrast


def review(cell,trial,base,arms,paths,details,contrast):
    require(trial["scores"].keys()==paths and trial["timing"].keys()==trial["pairs"].keys()==set(arms)
            and trial["extra"].keys()=={k+"Pool" for k in KINDS[cell]} and
            trial["actors"]=={k:v["actors"] for k,v in details.items()}, (cell,"methods and actors"))
    scores,solved = {},{}
    for name in sorted(paths):
        scores[name],solved[name] = drift.measures(trial["rows"],name,trial["scores"][name])
        require(scores[name]["distinct_panels"]==96 and scores[name]["distinct_prompts"]==768,
                (cell,name,"unique coverage"))
    require(all(qualify(scores,1024,128,"owner").values()),(cell,"original controls"))
    pairs,extra = {},{}
    for a in arms:
        time = trial["timing"][a]
        observed = trial["pairs"][a]
        wanted = {"Text","Raw0",a+"Fixed",a+"Unrelated"}
        if a.startswith("Byte"):
            wanted.add("Byte0")
        require(time["positions"]==32 and 0<time["seconds"]<np.inf and observed.keys()==wanted,
                (cell,a,"comparators or sequence length"))
        pairs[a] = {k:contrast(solved[a],solved[k],v) for k,v in observed.items()}
    for k in KINDS[cell]:
        a = k+"Pool"
        reference,previous = drift.measures(base["rows"],a,base["scores"][a])
        scores[k+"Prior"],solved[k+"Prior"] = reference,previous
        controls = {m.lower():solved[k+m] for m in METHODS if m!="Pool"}
        controls["prior"] = previous
        observed = trial["extra"][a]
        require(observed.keys()==controls.keys(), (cell,a,"actor controls"))
        extra[a] = {c:contrast(solved[a],mask,observed[c]) for c,mask in controls.items()}
    return dict(scores=scores,words=details,pairs=pairs,extra=extra,
                successful_panels={a:sorted(s) for a,s in solved.items()})


def decisions(cells):
    def hits(cell,arm):
        return set(cells[cell]["successful_panels"][arm])
    def superior(cell,*comparators):
        trial = cells[cell]
        tests = dict(trial["pairs"]["RawPool"],**trial["extra"]["RawPool"])
        return min(tests[c]["diff"]["ci95"][0] for c in comparators)>0
    def transfer(cell,negative):
        return (10*cells[cell]["scores"]["RawPool"]["rows"]>=7*1024 and
                2*len(hits(cell,"RawPool")&hits(cell,"Text"))>=len(hits(cell,"Text")) and
                superior(cell,"RawPoolFixed","RawPoolUnrelated",negative))
    old = hits("old","Raw0")
    byte0,byte = hits("old","Byte0"),hits("old","BytePool")
    require((len(old),len(byte0))==(118,116),"F627/F635 references")
    decision = dict(acquired=transfer("new","Raw0") and len(hits("new","RawPool"))-len(hits("new","Raw0"))>=16,
                    retained=len(old&hits("old","RawPool"))>=107,
                    byte_pass=len(old&byte)>=107 and 10*len(byte&byte0)>=9*len(byte0))
    crossed = {cell:transfer(cell,"swap") for cell in ("names","verbs")}
    words = cells["names"]["words"]
    require([words["RawPrior"][k] for k in ("first","second","actors")]==[222,335,215] and
            [len(hits(c,"RawPrior")) for c in KINDS]==[119,11,99,84],"F647 denominators")
    passed = (crossed["names"] and words["RawPool"]["actors"]>words["RawPrior"]["actors"]
              and superior("names","prior","deranged","reversed"))
    return dict(decision=decision,composition=crossed,passed=passed)


def run(prior,incoming,cert,qwen,out,spec):
    proof = verify(out,spec)
    files = manifests(out,proof)
    require(digest(cert/"audit.json")==proof["cert_sha256"]==CERT and
            proof["reader"]==load(cert/"qualification.json")["reader"] and
            proof["reader"]["revision"]==REV,"Qwen and F647 identity")
    for name,h in load(cert/"audit.json")["files"].items():
        require(digest(cert/name)==h,("changed F647 file",name))
    require(all(digest(qwen/f)==FILES[f] for f in ("config.json","tokenizer.json")),"tokenizer files")
    tok = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    vocab = load(qwen/"config.json")["vocab_size"]
    table = vocabulary(prior,incoming,out)
    panels,events = archive(False)
    contrast = bootstrap(panels)
    previous = load(cert/"test.json")["cells"]
    doc = load(out/"test.json")
    shared,cells = {},{}
    with np.load(cert/"words.npz",allow_pickle=False) as old, np.load(out/"words.npz",allow_pickle=False) as data:
        expected = {c+"_"+k+m for c,kinds in KINDS.items() for k in kinds for m in METHODS}
        require(set(data.files)==expected and len(data.files)==30 and
                doc["cells"].keys()==previous.keys()==KINDS.keys(),"cell and input coverage")
        for c in KINDS:
            trial,base = doc["cells"][c],previous[c]
            truth = truth_table(c,prior,incoming,events,tok)
            prompts,details = banks(c,truth,old,data,table)
            schedule = requests("owner",False,panels,events)
            arms,paths = check_rows(c,trial["rows"],base["rows"],schedule,truth,prompts,tok,vocab,shared)
            cells[c] = review(c,trial,base,arms,paths,details,contrast)
    result = decisions(cells)
    require(all(doc[k]==v for k,v in result.items()),("independent decisions",result))
    save(out/"audit.json",dict(files=files,cells=cells,seed=651,draws=20000,
                               unique_prompts_including_prior=len(shared),**result))
    print("F651 verified actor banks, saved top two, original controls and paired contrasts",result)


if __name__=="__main__":
    if len(sys.argv)!=7:
        sys.exit("usage: python -m e5_memory.identity_audit PRIOR INCOMING CERT QWEN OUT SPEC")
    run(*map(Path,sys.argv[1:]))
