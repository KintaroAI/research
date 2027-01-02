"""F656. Write mixed-cast E5 records and frozen token banks before generating questions.

The deployed readouts see only archived parameters, the common lexical table
and a matrix of E5 records. Only the diagnostic controls use other addresses
or original actor IDs. Qwen inference belongs to the subsequent reader stage.
"""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from tokenizers import Tokenizer

from memory_fetch import FILES as QWEN_FILES, REV as QWEN
from . import folded as fold, mixed_cases as cases
from .audit import load, require, save
from .drift_cases import grammar as original_owners
from .encode import Encoder, P
from .identity_select import predict, select as actors
from .lexical_gate import select as prior_words
from .model import digest, REV as E5
from .moments import hidden
from .read_fit import load_adapter, POSITIONS
from .read_path import configure

PINS = dict(prior="be964abdd9922d35f46b7b70a18c6158383d141dbc66f68c6136d0861e9a85e9",
            incoming="7da0844f4fd31b60fb2d20d87e6c174207842ebbefb25f12036fa603502b1f38",
            moments="feacd997718f93963fac30f75da9965f9f1d0a866b6c79d9f2a2397e087235bd",
            cert="e3e30b708c339f175ff8fd4bcb9d01bcfc4d18c1461cd668ada03037c0494aed",
            identity="5a370b79a4c43c5f8e0e4618681dcddb02b64079a54d3004bf54d5ccb55eab2f",
            folded="5af7ed388d5870bebfab9e0c74f8b05491143cabd24fe1cccfcd2aa374da81eb")
# F627 and F636 do not include all upstream input hashes in audit.json.
QUAL = dict(prior="2680ee5044da753f2bc53269f95ba61527947fb0131588cb5f922548ba3a3e75",
            incoming="52a2614574ae805b5d0bbbef1a7ba3e4f1b278bed100c2d8423e30be570cd5b1")
FILES = ("events.json","x.npy","words.npz")
BANKS = ("Text","Prior","Aligned","Deranged","Reversed","Swap","OracleNames","Small")
ACTORS,OTHER = [0,6],[1,2,3,4,5,7]
CHECKS = dict(records=4096,disjoint=256,vocabulary=81,previous=384,prior=215,aligned=355,
              permuted=8192,distinct=4096)


def sources(prior,incoming,moments,cert,identity,folded):
    """Verify the archived evidence and relevant external links before any model call."""
    folders = dict(prior=prior,incoming=incoming,moments=moments,cert=cert,identity=identity,folded=folded)
    proofs = {}
    for name,folder in folders.items():
        require(digest(folder/"audit.json")==PINS[name],(name,"audit"))
        hashes = {} if name=="prior" else load(folder/"audit.json")["files"]
        require(digest(folder/"qualification.json")==(
            QUAL[name] if name in QUAL else hashes["qualification.json"]),(name,"qualification"))
        proofs[name] = load(folder/"qualification.json")
        if name in QUAL:
            hashes.update(proofs[name]["files"])
        for f,h in hashes.items():
            require(digest(folder/f)==h,(name,f,"file changed"))
    reader = proofs["prior"]["reader"]
    require(reader["revision"]==QWEN and all(p["reader"]==reader for p in proofs.values()) and
            proofs["prior"]["archive"]["revision"]==E5,"reader or encoder revision")
    require(digest(prior/"adapter.pt")==proofs["identity"]["prior_sha256"]==
            proofs["moments"]["prior_sha256"]==proofs["incoming"]["prior_sha256"] and
            digest(prior/"fit.json")=="915dbcc343db1c4dfc12e0217b5e0ad9ce95c4807e9470e2df2eaedebdef4faa",
            "F627 adapter")
    require(proofs["identity"]["cert_sha256"]==PINS["cert"] and
            proofs["identity"]["signals"]["names_Raw"]==digest(incoming/"names_test.npy") and
            proofs["folded"]["identity_sha256"]==PINS["identity"] and
            load(folded/"audit.json")["passed"]==dict(Open=True,Small=True) and
            load(identity/"audit.json")["passed"] is True,"F651/F653 references")
    return dict(reader=reader,pins=PINS)


def verify(out,spec):
    """Check the frozen writer manifest even before the Qwen preflight is complete."""
    doc = load(out/"bank.json")
    require(doc["spec_sha256"]==digest(spec) and doc["pins"]==PINS and doc["checks"]==CHECKS
            and doc["reader"]["revision"]==QWEN and doc["encoder"]["revision"]==E5 and
            doc["files"]=={f:digest(out/f) for f in FILES},"changed mixed bank")
    return doc


def disjoint(prior,incoming,events):
    pairs = {frozenset(cases.grammar(t)) for t in events}
    require(len(set(events))==len(events)==cases.N and
            pairs=={frozenset((a,b)) for a in cases.OLD for b in cases.NEW},"crossed grid")
    for folder,stems in ((prior,["train","pilot","test"]),
                         (incoming,["train"]+[c+"_"+s for c in ("names","verbs","new")
                                             for s in ("pilot","test")])):
        for stem in stems:
            old = load(folder/(stem+"_events.json"))
            n = 2688 if stem=="train" else 60 if stem.endswith("pilot") else 384
            seen = {frozenset(original_owners(t)) for t in old}
            require(len(set(old))==len(old)==n and pairs.isdisjoint(seen),(stem,"pair overlap"))
    return len(pairs)


def event_ids(tokenizer,events):
    text = [s+"\n" for s in events]
    ids = np.array([tokenizer.encode(s,add_special_tokens=False).ids for s in text],np.int64)
    require(ids.shape==(len(events),8) and (ids[:,[2,4,7]]==[279,3745,624]).all()
            and all(tokenizer.decode(row.tolist(),skip_special_tokens=False)==s
                    for row,s in zip(ids,text,strict=True)),"eight-token events")
    return ids


def vocabulary(prior,incoming,identity,qwen):
    require(digest(qwen/"tokenizer.json")==QWEN_FILES["tokenizer.json"],"Qwen tokenizer")
    tokenizer = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    with np.load(identity/"pool.npz",allow_pickle=False) as f:
        ids,table = f["ids"],f["table"]
    fold.vocabulary(ids)
    require(table.dtype==np.float32 and table.shape==(81,2048) and
            np.isfinite(table).all() and len(np.unique(table,axis=0))==81,"Qwen table")
    support = []
    for folder,people in ((prior,cases.OLD),(incoming,cases.NEW)):
        train = np.load(folder/"train_ids.npy",allow_pickle=False)
        words = load(folder/"train_events.json")
        require(train.dtype==np.int64 and train.shape==(2688,8) and
                np.array_equal(train,event_ids(tokenizer,words)) and
                all({s.split()[j].removesuffix(".") for s in words}==set(people) for j in ACTORS),
                "training name or position coverage")
        used = np.unique(train)
        where = np.searchsorted(ids,used)
        require((where<len(ids)).all() and np.array_equal(ids[where],used) and
                np.array_equal(table[where],np.load(folder/"table.npy",allow_pickle=False)),
                "training embeddings")
        support.append(train)
    union = np.concatenate(support)
    require(np.array_equal(np.unique(union),ids),"81-token union")
    tokens = {str(t):tokenizer.decode([int(t)],skip_special_tokens=False) for t in ids}
    for j,space in ((0,""),(6," ")):
        require({tokens[str(t)] for t in np.unique(union[:,j])}==
                {space+person for person in cases.OLD+cases.NEW},"actor spacing or training support")
    return tokenizer,ids,table,union,tokens


def encode(encoder,events):
    parts = []
    for event in events:
        part, = encoder.split(event,P)[1]
        require(part==encoder.tok.encode(P+event),"E5 passage boundary")
        parts.append(part)
    x = np.concatenate([encoder.batch(parts[i:i+128]) for i in range(0,len(parts),128)])
    require(x.shape==(len(events),768) and x.dtype==np.float32 and np.isfinite(x).all()
            and np.allclose(np.linalg.norm(x,axis=1),1,rtol=0,atol=1.e-5),"raw E5 bank")
    return x,sum(map(len,parts))


def archive(e5,incoming,events):
    start = perf_counter()
    encoder = Encoder(e5)
    earlier = load(incoming/"names_test_events.json")
    previous,n = encode(encoder,earlier)
    expected = np.load(incoming/"names_test.npy",allow_pickle=False)
    require(previous.shape==expected.shape==(384,768) and expected.dtype==np.float32 and
            previous.tobytes()==expected.tobytes(),"F636 names E5 replay")
    x,length = encode(encoder,events)
    count = len(np.unique(x,axis=0))
    min_reverse = float(np.linalg.norm(x-x[np.arange(len(x))^2],axis=1).min())
    require(count==cases.N and min_reverse>0,"collapsed E5 row or reversal")
    report = dict(revision=E5,previous=len(previous),previous_positions=n,positions=length,
                  distinct=count,minimum_reverse=min_reverse,bytes=x.nbytes,seconds=perf_counter()-start)
    return previous,x,report


def check_prior(slots,chosen,ids,table):
    """Independently check the GPU's five FP32 winners with CPU FP64 cosine."""
    x = slots.reshape(-1,table.shape[1])
    wanted = chosen[:,POSITIONS].reshape(-1)
    vocab = table.astype(np.float64)
    norms = np.linalg.norm(vocab,axis=1)
    gap = np.inf
    for start in range(0,len(x),1024):
        batch = x[start:start+1024].astype(np.float64)
        score = (batch@vocab.T)/np.outer(np.linalg.norm(batch,axis=1),norms)
        first = np.argsort(-score,axis=1,kind="stable")[:,:2]
        top = np.take_along_axis(score,first,axis=1)
        require(np.isfinite(score).all() and np.array_equal(ids[first[:,0]],wanted[start:start+len(batch)]),
                "Prior cosine verification")
        gap = min(gap,float((top[:,0]-top[:,1]).min()))
    require(gap>0,"Prior cosine tie")
    return gap


def replace(words,pair):
    result = words.copy()
    result[:,ACTORS] = pair
    return result


def deploy(x,original,full,weights,scale,ids,table):
    """No event text, labels, row coordinates, counterfactual inputs or questions."""
    device = full.mean.device
    tables = {-1:(torch.as_tensor(table,device=device),torch.as_tensor(ids,device=device))}
    slots = full(torch.as_tensor(x,device=device))
    prior = prior_words(slots,tables,pool=True).cpu().numpy()
    slots = slots.cpu().numpy()
    gap = check_prior(slots,prior,ids,table)
    h = hidden(original,x)
    vectors = predict(h,x,scale,weights)
    pair,margin = actors(vectors,ids,table)
    require(margin>0,"Aligned cosine tie")
    return prior,replace(prior,pair),slots,h,vectors,dict(Prior=gap,Aligned=margin)


def replay(incoming,cert,identity,tokenizer,x,args):
    prior,aligned,slots,_,vectors,_ = deploy(x,*args)
    truth = event_ids(tokenizer,load(incoming/"names_test_events.json"))
    require(np.array_equal(truth,np.load(incoming/"names_test_ids.npy",allow_pickle=False)),
            "previous event IDs")
    with np.load(cert/"words.npz",allow_pickle=False) as old, np.load(identity/"words.npz",allow_pickle=False) as new:
        require(np.array_equal(prior,old["names_RawPool"]) and np.array_equal(slots,old["names_RawSlots"])
                and np.array_equal(aligned,new["names_RawPool"]) and np.array_equal(vectors,new["names_RawSoft"]),
                "F647 and F651 projections")
    counts = [int((words[:,ACTORS]==truth[:,ACTORS]).all(1).sum()) for words in (prior,aligned)]
    require(counts==[215,355],"ordered names replay")
    return dict(previous=len(x),prior=counts[0],aligned=counts[1])


def compact(path,z,weights,ids,table,aligned):
    """F653 compact scoring on the new row count, with the same independent bound."""
    packed,index = fold.archive(path)
    q = fold.unit(table)
    require(np.array_equal(ids,index) and np.array_equal(packed,fold.combine(weights,q).astype(np.float32)),
            "F653 fixed-bank coefficients")
    scores = (z@packed.astype(np.float64)).reshape(len(z),2,len(ids))
    chosen,runner,gap = fold.top(scores,ids)
    stats = fold.diagnostics(z,weights,q,ids,packed)
    diff = chosen!=aligned[:,ACTORS]
    require(stats["within_bound"]==stats["comparisons"]==scores.size and stats["slots"]==chosen.size
            and stats["minimum_margin"]==float(gap.min()),"compact scoring ledger")
    changes = [dict(address=int(i),position=ACTORS[j],aligned=int(aligned[i,ACTORS[j]]),
                    small=int(chosen[i,j]),runner=int(runner[i,j]),margin=float(gap[i,j]))
               for i,j in zip(*np.nonzero(diff))]
    stats.update(changed=len(changes),changed_events=int(diff.any(1).sum()),changes=changes)
    return replace(aligned,chosen),stats


def alternatives(x,prior,aligned,h,weights,damage,scale,ids,table):
    banks,gaps = {},{}
    order = np.arange(len(x))
    for name,extra,w in (("Deranged",x,damage),("Reversed",x[order^2],weights)):
        pair,gap = actors(predict(h,extra,scale,w),ids,table)
        require(gap>0,(name,"cosine tie"))
        banks[name] = replace(prior,pair)
        gaps[name] = gap
    donor = order^cases.DISJOINT
    banks["Swap"] = replace(prior,aligned[donor][:,ACTORS])
    return banks,gaps


def predict_banks(inputs,tokenizer,previous,x,ids,table):
    prior,incoming,moments,cert,identity,folded = inputs
    scale = load(identity/"fit.json")["scale"]
    weights = np.load(identity/"Aligned.npy",allow_pickle=False)
    damage = np.load(identity/"Deranged.npy",allow_pickle=False)
    original,full = load_adapter(prior,"cpu"),load_adapter(moments/"Full","cuda")
    args = original,full,weights,scale,ids,table
    checks = replay(incoming,cert,identity,tokenizer,previous,args)
    print("F647 and F651 replay",checks,flush=True)
    raw,aligned,_,h,_,gaps = deploy(x,*args)
    # A single cycle moves every row. Re-run both readouts without supplying
    # any of the pilot, event, order or label metadata to either.
    order = np.random.default_rng(656).permutation(len(x))
    p = np.empty_like(order)
    p[order] = np.roll(order,-1)
    a,b = deploy(x[p],*args)[:2]
    require(np.array_equal(a,raw[p]) and np.array_equal(b,aligned[p]),"row permutation")
    checks["permuted"] = len(a)+len(b)
    z = np.column_stack((h[:,:-1],scale*x.astype(np.float64),h[:,-1]))
    small,summary = compact(folded/"folded.npz",z,weights,ids,table,aligned)
    controls,extra = alternatives(x,raw,aligned,h,weights,damage,scale,ids,table)
    return dict(Prior=raw,Aligned=aligned,Small=small,**controls),checks,summary,{**gaps,**extra}


def add_text(banks,words,tokenizer,ids,union):
    """Attach oracle choices separately after both deployed banks are fixed."""
    text = event_ids(tokenizer,words)
    require(all(np.isin(column,support).all() for column,support in zip(text.T,union.T,strict=True)),
            "unknown event token or position")
    donor = np.arange(len(text))^cases.DISJOINT
    require(not (text[:,ACTORS]==text[donor][:,ACTORS]).any() and
            np.array_equal(text[:,OTHER],text[donor][:,OTHER]),"Swap donor")
    banks["OracleNames"] = replace(banks["Prior"],text[:,ACTORS])
    banks["Text"] = text
    require(set(banks)==set(BANKS),"word bank coverage")
    for label,bank in banks.items():
        require(bank.dtype==np.int64 and bank.shape==(cases.N,8) and np.isin(bank,ids).all() and
                (label=="Text" or np.array_equal(bank[:,OTHER],banks["Prior"][:,OTHER])),
                (label,"bank layout, vocabulary or nonactor changes"))
    return {name:int((banks[name][:,ACTORS]==banks["Aligned"][:,ACTORS]).all(1).sum())
            for name in ("Deranged","Reversed","Swap")}


@torch.no_grad()
def run(prior,incoming,moments,cert,identity,folded,qwen,e5,out,spec):
    configure()
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"fresh writer output")
    start = perf_counter()
    inputs = prior,incoming,moments,cert,identity,folded
    proof = sources(*inputs)
    words = cases.events()
    pairs = disjoint(prior,incoming,words)
    tokenizer,ids,table,union,tokens = vocabulary(prior,incoming,identity,qwen)
    previous,x,encoder = archive(e5,incoming,words)
    print("E5",encoder,flush=True)
    save(out/"events.json",words)
    np.save(out/"x.npy",x,allow_pickle=False)
    stored = np.load(out/"x.npy",allow_pickle=False)
    require(np.array_equal(x,stored) and load(out/"events.json")==words,"event reload")
    then = perf_counter()
    banks,checks,summary,gaps = predict_banks(inputs,tokenizer,previous,stored,ids,table)
    selection = perf_counter()-then
    same = add_text(banks,words,tokenizer,ids,union)
    checks.update(records=len(x),disjoint=pairs,vocabulary=len(ids),distinct=encoder["distinct"])
    require(checks==CHECKS and sources(*inputs)==proof,"writer admission or changed sources")
    np.savez(out/"words.npz",**banks)
    with np.load(out/"words.npz",allow_pickle=False) as saved:
        require(set(saved.files)==set(banks) and all(np.array_equal(saved[k],v) for k,v in banks.items()),
                "token bank reload")
    report = dict(**proof,spec_sha256=digest(spec),files={f:digest(out/f) for f in FILES},
                  checks=checks,encoder=encoder,tokens=tokens,compact=summary,min_gaps=gaps,
                  same_actors=same,selection_seconds=selection,seconds=perf_counter()-start,
                  peak_bytes=torch.cuda.max_memory_allocated())
    save(out/"bank.json",report)
    require(verify(out,spec)==report,"writer report reload")
    print("F656 frozen banks",checks,"compact changes",summary["changed"],"minimum gaps",gaps,flush=True)


if __name__=="__main__":
    if len(sys.argv)!=11:
        sys.exit("usage: python -m e5_memory.mixed_bank PRIOR INCOMING MOMENTS CERT IDENTITY FOLDED QWEN E5 OUT SPEC")
    run(*map(Path,sys.argv[1:]))
