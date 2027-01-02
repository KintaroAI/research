"""F662. Select local records using frozen writer outputs or continuous vectors."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from .audit import require,load,save
from .campaign import Setup, verify
from .cue_index import READERS, SELECTORS, archives, gold, lookup, parse, rank
from .model import digest

MIXED = "5aa301d9f5e3a964b3999f4db9ad34525933935f52028214041066ec96fa2664"


def source(mixed):
    require(digest(mixed/"audit.json")==MIXED,"F656 pin")
    report = load(mixed/"audit.json")
    require(report["passed"] and all(digest(mixed/f)==h for f,h in report["files"].items()),
            "F656 artifacts")
    return report


def decode(mixed):
    table = load(mixed/"bank.json")["tokens"]
    with np.load(mixed/"words.npz",allow_pickle=False) as bank:
        return {k:["".join(table[str(t)] for t in ids).rstrip("\n") for ids in bank[k]] for k in READERS}


def gate(qwen,e5,mixed,out,spec):
    from .encode import Encoder,Q
    from .mixed_bank import encode
    from .read_path import configure
    from .mixed_cases import events
    start = perf_counter()
    configure()
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"fresh output")
    test = Setup(out,spec)
    report = source(mixed)
    data = archives()
    texts = decode(mixed)["Text"]
    rows = load(mixed/"test.json")["rows"]
    require(texts==events()==load(mixed/"events.json") and len(rows)==8192,"events")
    for k,n in dict(Text=8160,Aligned=8095,Prior=7478,ReverseText=25).items():
        require(sum(r["pred"][k]==r["gold"] for r in rows)==report["scores"][k]["rows"]==n,k)
        test.passed("previous",k,len(rows))
    counts = [Counter() for _ in range(128)]
    qs = data["questions"]
    require(len(qs)==len(set(qs))==128 and sorted(sum(data["pools"],[]))==list(range(4096)),
            "partition")
    checks = set()
    for part in data["pools"]:
        local = [texts[i] for i in part]
        truth = gold(texts,part,qs)
        want = [[i] for i,_,_,_ in truth]
        require(lookup(local,qs,"Text")==want and lookup(local[::-1],qs,"Text")==
                [[63-i] for i,_,_,_ in truth],"unique oracle and permutation")
        require(all(len(m)==1 and m!=w for m,w in zip(lookup(local,qs,"Reverse"),want,strict=True)),
                "damaged index")
        for policy in ("NoColor","NoRole"):
            require(all(len(m)==2 and w[0] in m for m,w in
                        zip(lookup(local,qs,policy),want,strict=True)),policy)
        partners = {}
        for j,(_,a,r,answer) in enumerate(truth):
            known,_,role = parse(qs[j])
            require(role==r and known!=answer and rows[2*a+r]["gold"]==answer,"cue role")
            checks.add((a,r))
            counts[j][answer] += 1
            partners.setdefault(known,set()).add(answer)
        require(len(partners)==32 and all(len(v)==4 for v in partners.values()),"partner variation")
    require(len(checks)==8192 and all(len(c)==16 and set(c.values())=={4} for c in counts),
            "answer leakage or missing cases")
    test.passed("controls","positive",len(checks))
    test.passed("controls","displaced",len(checks))
    test.passed("controls","balanced",len(counts))
    test.passed("panel","archives",len(data["pools"]))
    test.passed("panel","queries",len(qs))
    enc = Encoder(e5)
    vectors,positions = encode(enc,texts)
    require(np.array_equal(vectors,np.load(mixed/"x.npy",allow_pickle=False)),"E5 replay")
    parts = []
    for q in qs:
        part, = enc.split(q,Q)[1]
        require(part==enc.tok.encode(Q+q),"query framing")
        parts.append(part)
    x = enc.batch(parts)
    require(x.shape==(128,768) and x.dtype==np.float32 and np.isfinite(x).all()
            and np.allclose(np.linalg.norm(x,axis=1),1.,rtol=0,atol=1.e-5) and
            len({v.tobytes()for v in x})==128,"cue vectors")
    test.passed("panel","passages",len(vectors))
    save(out/"archive.json",data)
    np.save(out/"queries.npy",x,allow_pickle=False)
    test.finish(["archive.json","queries.npy"],source=MIXED,passage_positions=positions,
                cue_positions=sum(map(len,parts)),padded_positions=128*max(map(len,parts)),
                seconds=perf_counter()-start)


def run(qwen,e5,mixed,out,spec):
    valid = verify(out,spec)
    require(not (out/"ranks.json").exists(),"fresh choices")
    source(mixed)
    raw = load(out/"archive.json")
    qs = raw["questions"]
    vectors = np.load(mixed/"x.npy",allow_pickle=False)
    x = np.load(out/"queries.npy",allow_pickle=False)
    items = decode(mixed)
    predictions = {k:[] for k in SELECTORS}
    start = perf_counter()
    for part in raw["pools"]:
        result = rank(vectors[part],{k:[v[i] for i in part] for k,v in items.items()},qs,x)
        for k in SELECTORS:
            predictions[k].append(result[k])
    files = dict(valid["files"],**{"qualification.json":digest(out/"qualification.json")})
    save(out/"ranks.json",dict(files=files,rankings=predictions,seconds=perf_counter()-start))


if __name__=="__main__":
    {"check":gate,"rank":run}[sys.argv[1]](*map(Path,sys.argv[2:]))
