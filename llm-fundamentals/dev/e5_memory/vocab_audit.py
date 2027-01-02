"""F641 CPU audit of the fixed projection, word archives and owner decisions.

The separate roundtrip certifies Open's exhaustive cosine ranking. Here we
independently verify its domain, inputs, cost, intervention and readout.
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from memory_fetch import FILES, REV
from . import codes_audit as codec
from . import drift_audit as drift
from . import lexical_audit as lexical
from . import moments_audit as paired
from .audit import load, require, save
from .bridge_audit import verify_request, verify_top
from .campaign import verify
from .graph_audit import digest
from .read_audit import archive, requests, qualify


F638 = "0f31021de0de0e7565f854d49100c2df2f15902e5e50f3a0fa875e74c93b633f"
F636 = "7da0844f4fd31b60fb2d20d87e6c174207842ebbefb25f12036fa603502b1f38"
CELLS = {"old":("Raw","Byte"), "new":("Raw","Byte"), "names":("Raw",), "verbs":("Raw",)}
WORDS = ("Pool","Open","Swap")
LABELS = ("Pool","Open")
CONTROLS = ("","Fixed","Unrelated")
V = 151643
RECORDS = 384
ACTORS = [0,6]
SLOTS = [0,1,3,5,6]


def sources(prior,codes,books,incoming,moments,previous,qwen,proof):
    require(digest(previous/"audit.json")==proof["lexical"]==F638, "F638 reference")
    require(digest(incoming/"audit.json")==F636, "F636 audit")
    for root,files in ((previous,load(previous/"audit.json")["files"]),(prior,drift.PRIOR)):
        require(all(digest(root/f)==h for f,h in files.items()), (root,"pinned evidence"))
    ref = load(previous/"qualification.json")
    require(proof["reader"]==ref["reader"] and proof["reader"]["revision"]==REV, "frozen reader")
    # Also checks F634/F635 sources, F636 test, F637 audit and adapter files.
    soft,original = lexical.sources(prior,codes,books,incoming,moments,qwen,ref)
    for root in (prior,incoming):
        pinned = load(root/"qualification.json")
        require(all(digest(root/f)==h for f,h in pinned["files"].items()), (root,"record archive"))
    require(all(digest(qwen/f)==FILES[f] for f in ("vocab.json","config.json","tokenizer.json")),
            "Qwen vocabulary files")
    tokenizer = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    ids = sorted(tokenizer.get_vocab(with_added_tokens=False).values())
    bank = proof["vocabulary"]
    require(ids==list(range(V)) and bank["size"]==V and bank["width"]==2048 and
            not bank["excluded_base_ids"] and set(ids).isdisjoint(bank["special_ids"]) and
            bank["ids_sha256"]==sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest() and
            bank["table_bytes"]==4*V*2048 and bank["id_bytes"]==8*V, "ordinary Qwen token domain")
    return tokenizer,original,soft,load(previous/"test.json")["cells"]


def roundtrip(out):
    proof = load(out/"roundtrip.json")
    require(proof["files"]["words.npz"]==digest(out/"words.npz") and proof["vocabulary"]==V,
            "roundtrip word inputs")
    paths = {cell+"_"+k for cell in CELLS for k in CELLS[cell]}
    require(proof["labels"].keys()==paths, "roundtrip coverage")
    calls = 0
    for name,values in proof["labels"].items():
        require(values["slots"]==RECORDS*len(SLOTS) and values["comparisons"]==1920*V and
                values["disagreements"]==0, (name,"exhaustive check"))
        calls += values["comparisons"]
    return calls


def inputs(prior,incoming,cell,events,tokenizer):
    root,stem = (prior,"test") if cell=="old" else (incoming,cell+"_test")
    original = dict((i,e) for e,i in events.values())
    sentences = [drift.transform(original[i],cell) for i in range(RECORDS)]
    require(sentences==load(root/(stem+"_events.json")) and len(set(sentences))==RECORDS,
            (cell,"split and event addresses"))
    ids = lexical.array(root/(stem+"_ids.npy"))
    tokens = [tokenizer.encode(s+"\n",add_special_tokens=False).ids for s in sentences]
    require(ids.shape==(RECORDS,8) and ids.dtype==np.int64 and np.array_equal(ids,tokens),
            (cell,"source tokenization"))
    x = lexical.array(root/(stem+".npy"))
    codec.units(x,(RECORDS,768),cell)
    records = {"Raw":x}
    if "Byte" in CELLS[cell]:
        payload = codec.archive(incoming/(cell+"_byte.npz"))
        codec.payload("Byte",payload,x,(None,)*4)
        records["Byte"] = codec.decode(payload,{})[0]
    return ids,records


def intervention(opened, swapped):
    other = (np.arange(RECORDS)+192)%RECORDS
    expected = opened.copy()
    expected[:,ACTORS] = opened[other][:,ACTORS]
    require(np.array_equal(expected,swapped), "half-rotation of just the two actor slots")
    changed = (opened[:,ACTORS]!=swapped[:,ACTORS]).sum(1)
    return dict(unchanged=int((changed==0).sum()),one=int((changed==1).sum()),
                both=int((changed==2).sum()),changed=int((changed!=0).sum()))


def mapping(value, target, pool):
    require(value.dtype==np.int64 and value.shape==(RECORDS,8) and
            ((0<=value)&(value<V)).all() and np.all(value[:,[2,4,7]]==[279,3745,624]),
            "ordinary IDs and template")
    hit = value[:,SLOTS]==target[:,SLOTS]
    outside = ~np.isin(value[:,SLOTS],pool)
    _,counts = np.unique(value,axis=0,return_counts=True)
    return dict(n=RECORDS, correct=hit.sum(0).tolist(), exact=int(hit.all(1).sum()),
                outside=int(outside.sum()), outside_by_slot=outside.sum(0).tolist(),
                outside_records=int(outside.any(1).sum()), distinct=len(counts),
                collision_pairs=int((counts*(counts-1)//2).sum()))


def words(prior,incoming,moments,previous,out,events,tokenizer):
    state = torch.load(moments/"Full"/"adapter.pt",map_location="cpu",weights_only=True)
    wanted = {c+"_"+k+label for c in CELLS for k in CELLS[c] for label in (*WORDS,"Slots")}
    training = np.concatenate([lexical.array(root/"train_ids.npy") for root in (prior,incoming)])
    pool = np.unique(training)
    report,choices = {},{}
    with (np.load(previous/"words.npz",allow_pickle=False) as old,
          np.load(out/"words.npz",allow_pickle=False) as bundle):
        require(len(pool)==81 and np.array_equal(training,old["train_ids"]), "one training pool")
        require(set(bundle.files)==wanted and len(bundle.files)==len(wanted), "word archive fields")
        table = lexical.unit(old["table"])
        for cell,kinds in CELLS.items():
            truth,x = inputs(prior,incoming,cell,events,tokenizer)
            require(np.isin(truth,pool).all(), (cell,"unseen word"))
            choices[cell] = {"Text":truth}
            for kind in kinds:
                path = cell+"_"+kind
                slots = bundle[path+"Slots"]
                error = lexical.project(state,x[kind],slots)
                picks = {label:bundle[path+label] for label in WORDS}
                result = report[path] = {label:mapping(v,truth,pool) for label,v in picks.items()}
                result["swap"] = intervention(picks["Open"],picks["Swap"])
                result["max_slot_relative_error"] = error
                result["pool_cosine"] = lexical.choose(slots,picks["Pool"],(pool,None,table),True)
                if cell in ("old","new"):
                    require(np.array_equal(slots,old[path+"Full_slots"]) and
                            np.array_equal(picks["Pool"],old[path+"PoolFull"]), (path,"F638 replay"))
                choices[cell].update({kind+label:v for label,v in picks.items()})
    return choices,report


def address_map(kinds):
    refs = ("Text","Empty","ReverseText","Raw0")
    if "Byte" in kinds:
        refs += ("Byte0",)
    arms = tuple(k+label for k in kinds for label in ("Soft",*WORDS))
    paths = {a:(a,"Soft") for a in refs}
    paths.update(Text=("Text","Text"),Empty=("Empty","Empty"),ReverseText=("Text","ReverseText"))
    for arm in arms:
        for control in CONTROLS:
            paths[arm+control] = arm,control or "Soft"
    return refs,arms,paths


def check_previous(row,base,refs,i,cell,soft,discrete):
    require(row.keys()==base.keys() and all(row[k]==v for k,v in base.items()
            if k not in ("top","pred")),(cell,i,"frozen prompt"))
    for field in ("pred","top"):
        require(all(row[field][k]==base[field][k] for k in refs), (cell,i,field,"F636"))
        if cell in ("old","new"):
            for k in CELLS[cell]:
                for c in CONTROLS:
                    require(row[field][k+"Soft"+c]==soft[cell]["rows"][i][field][k+"Full"+c],
                            (cell,k,c,i,"F637"))
                    require(row[field][k+"Pool"+c]==discrete[cell]["rows"][i][field][k+"PoolFull"+c],
                            (cell,k,c,i,"F638"))


def answer_checks(cell,rows,source,soft,discrete,expected,tokens,tokenizer,shared):
    refs,arms,paths = address_map(CELLS[cell])
    seen,decoded = {},{}
    require(len(rows)==len(source)==1024, (cell,"row count"))
    for i,(row,base,request) in enumerate(zip(rows,source,expected,strict=True)):
        coords,event,suffix,gold,address = request
        if cell in ("names","new"):
            gold = drift.RENAME[gold]
        verify_request(row,(coords,drift.transform(event,cell),suffix,gold,address),(cell,i))
        require(row["pred"].keys()==row["top"].keys()==paths.keys(), (cell,i,"arm coverage"))
        check_previous(row,base,refs,i,cell,soft,discrete)
        require(rows[i^4]["gold"]!=gold and
                all(row[f]["ReverseText"]==rows[i^4][f]["Text"] for f in ("top","pred")),
                (cell,i,"reversed prompt"))
        for name,(arm,control) in paths.items():
            pred,top = value = row["pred"][name],row["top"][name]
            winner = verify_top(top,pred,(cell,i,name))
            if pred is not None:
                if winner not in decoded:
                    decoded[winner] = tokenizer.decode([winner],skip_special_tokens=False)
                require(decoded[winner]==pred, (cell,i,name,"token winner"))
            pointer = address[control]
            key = arm,pointer,suffix
            require(seen.setdefault(key,value)==value, (cell,i,name,"address substitution"))
            if arm in tokens:
                # Byte fragments can share a textual rendering but have different token IDs.
                key = tokens[arm][pointer].tobytes(),suffix
                require(shared.setdefault(key,value)==value, (cell,i,name,"identical token prompt"))
    for arm in ("Text",*arms):
        require(sum(k[0]==arm for k in seen)==768, (cell,arm,"distinct selection coverage"))
    return arms,paths


def recount(cell,doc,arms,paths,weights):
    require(doc["scores"].keys()==paths.keys(), (cell,"score coverage"))
    scores,solved = {},{}
    for name,saved in doc["scores"].items():
        scores[name],solved[name] = drift.measures(doc["rows"],name,saved)
    require(all(qualify(scores,1024,128,"owner").values()), (cell,"reader qualification"))
    paired.compare(doc,solved,weights,arms)
    require(all("retained" in v for arm in arms for v in doc["pairs"][arm].values()),
            (cell,"paired successes"))
    extra = doc["extra"]
    require(extra.keys()=={k+label for k in CELLS[cell] for label in LABELS}, (cell,"comparisons"))
    for kind in CELLS[cell]:
        for label in LABELS:
            arm = kind+label
            require(extra[arm].keys()=={"soft","swap"}, (cell,arm,"comparators"))
            for field,ref in (("soft","Soft"),("swap","Swap")):
                pair = extra[arm][field]
                require("retained" in pair,(cell,arm,ref,"intersection"))
                paired.contrast(solved[arm],solved[kind+ref],pair,weights)
    return scores,solved


def swapped(rows,words,kind):
    a,b = kind+"Open",kind+"Swap"
    difference = (words[a][:,ACTORS]!=words[b][:,ACTORS]).sum(1)
    report = {}
    for j in range(3):
        group = [r for r in rows if difference[r["address"]["Soft"]]==j]
        report[str(j)] = dict(rows=len(group), answers_changed=sum(r["pred"][a]!=r["pred"][b] for r in group),
                              open_correct=sum(r["pred"][a]==r["gold"] for r in group),
                              swap_correct=sum(r["pred"][b]==r["gold"] for r in group))
    require(not report["0"]["answers_changed"], (kind,"changed answer without changed IDs"))
    return report


def composition(data,label,scores,complete):
    result = {}
    arm = "Raw"+label
    for cell in ("names","verbs"):
        test = data["cells"][cell]
        fixed = test["pairs"][arm][arm+"Fixed"]
        wrong = test["pairs"][arm][arm+"Unrelated"]
        swap = test["extra"][arm]["swap"]
        solved = complete[cell]
        result[cell] = (10*scores[cell][arm]["rows"]>=7*1024 and
                        2*len(solved["Text"] & solved[arm])>=len(solved["Text"]) and
                        all(v["diff"]["ci95"][0]>0 for v in (fixed,wrong,swap)))
    require(data["composition"][label]==result, (label,"composition",result))
    return result


@torch.no_grad()
def run(prior,codes,books,incoming,moments,previous,qwen,out,spec):
    torch.set_num_threads(1)
    proof = verify(out,spec)
    tokenizer,reference,soft,discrete = sources(prior,codes,books,incoming,moments,previous,qwen,proof)
    comparisons = roundtrip(out)
    panels,events = archive(False)
    choices,mapping = words(prior,incoming,moments,previous,out,events,tokenizer)
    doc = load(out/"test.json")
    require(doc["cells"].keys()==CELLS.keys() and
            doc["decision"].keys()==doc["composition"].keys()==set(LABELS),"outcome coverage")
    weights = paired.resamples(641)
    scores,complete,shared = {},{},{}
    for cell,kinds in CELLS.items():
        trial = doc["cells"][cell]
        schedule = requests("owner",False,panels,events)
        arms,paths = answer_checks(cell,trial["rows"],reference[cell]["rows"],soft,discrete,
                                   schedule,choices[cell],tokenizer,shared)
        scores[cell],complete[cell] = recount(cell,trial,arms,paths,weights)
        for kind in kinds:
            mapping[cell+"_"+kind]["swap_by_changed_actors"] = swapped(trial["rows"],choices[cell],kind)
    decisions = {k:lexical.decide(doc,k,scores,complete) for k in LABELS}
    crossed = {k:composition(doc,k,scores,complete) for k in LABELS}
    files = {k:digest(out/k) for k in ("qualification.json","roundtrip.json","words.npz","test.json")}
    ids = {cell:{arm:sorted(values) for arm,values in sets.items()} for cell,sets in complete.items()}
    save(out/"audit.json",dict(files=files,decisions=decisions,composition=crossed,scores=scores,
                              mapping=mapping,successful_panels=ids,unique_token_prompts=len(shared),
                              vocabulary=V,roundtrip_comparisons=comparisons,seed=641,draws=20000))
    print("F641 verified projection, intervention, frozen references, decisions and composition",
          decisions,crossed)


if __name__=="__main__":
    if len(sys.argv)!=10:
        sys.exit("usage: python -m e5_memory.vocab_audit PRIOR CODES BOOKS INCOMING MOMENTS LEXICAL QWEN OUT SPEC")
    run(*map(Path,sys.argv[1:]))
