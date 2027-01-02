"""F643. CPU check of the saved training targets, eligibility and owner pilots.

Rescore only the two reported training logits from each stored last state.
A failed admission is auditable without weights or test predictions.
"""
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch

from memory_fetch import FILES, REV
from .audit import load, require, save
from .bridge_audit import verify_request, verify_top
from .campaign import verify
from .drift_audit import PRIOR
from .graph_audit import digest
from .prefix_audit import partitions
from .read_audit import TEXT, archive, qualify, recount, requests


F630 = {"fit.json":"eadeab255045eb85161fe2c2bc0789990548d864f9dfb2d5ae1391694dd7b122",
        "test.json":"4940f575e49cbc19b85813e0e822efa3ef0da0ebd32f2dd8eddbd5525c21247f",
        "audit.json":"697448ea6894562ce21b9fe9fca71b3d5ac50a8f42b7ef888f3759038ba4b28f"}
F627 = {**PRIOR,"pilot.json":"0894325bbcd8cf1ce8b2e781724a667082685103acec7b62cb1182f5287c23b0"}
START,END = "<|im_start|>user\n","<|im_end|>\n<|im_start|>assistant\n"
REPLY = " Reply with just the person's name."
QUESTIONS = {
    "primary": ("Who had the box before the transfer?", "Who had the box after the transfer?"),
    "secondary": ("Who owned the box at the start?", "Who owned the box at the end?"),
    "training": ("Who gave the box?", "Who received the box?"),
}
N, BATCH = 2688, 32
ATOL = .002  # extra absolute logit allowance beyond the BF16 rounding interval


def hashed(root,names):
    return {k:digest(root/k) for k in names}


def sources(qwen,prior,prefix,out,spec,proof):
    config = load(spec)
    require(config["id"]=="memory-reader" and digest(spec.with_suffix(".md"))==config["plan_sha256"]
            and proof["spec_sha256"]==digest(spec), "study contract")
    require(hashed(prefix,F630)==F630 and hashed(prior,F627)==F627, "F627 and F630 pins")
    original = load(prior/"qualification.json")
    old = load(prefix/"fit.json")
    require(proof["reader"]==original["reader"]==old["reader"] and
            proof["reader"]["revision"]==REV and proof["prefix"]==F630["fit.json"], "versions")
    require(hashed(prior,original["files"])==original["files"] and
            digest(prior/"adapter.pt")==load(prior/"fit.json")["sha256"] and
            proof["train"]==old["train"]==hashed(prior,("train.npy","train_ids.npy","table.npy")),
            "input archive")
    known = load(prefix/"audit.json")["sha256"]
    require(digest(prefix/"scale.npy")==known["scale"] and
            digest(prefix/"intact.pt")==known["intact"]==old["intact"]["sha256"], "F630 baseline")
    require(proof["files"]==hashed(out,("teacher.npy","teacher.json","pilot.json")), "gate hashes")
    for name in ("tokenizer.json","config.json","model.safetensors.index.json"):
        require(digest(qwen/name)==FILES[name], (name,"reader"))
    return old


def encode(tokenizer,text):
    return tokenizer.encode(text,add_special_tokens=False).ids


def template(tokenizer):
    head = encode(tokenizer,START)
    tails = {k:[encode(tokenizer,s+REPLY+END) for s in forms] for k,forms in QUESTIONS.items()}
    require(len(head)==3 and len({tuple(v) for p in tails.values() for v in p})==6 and
            all(len(a)==len(b) for a,b in tails.values()), "question IDs or lengths")
    return head,tails


def prompts(prior,tokenizer,head,tails):
    events = load(prior/"train_events.json")
    ids = np.load(prior/"train_ids.npy",allow_pickle=False)
    gold = np.empty((N,2),dtype=np.int64)
    prompts_hash = sha256()
    for i,text in enumerate(events):
        data = ids[i].tolist()
        require(encode(tokenizer,text+"\n")==data, (i,"event IDs"))
        parts = text[:-1].split()
        owners = (parts[0],parts[6]) if parts[5]=="to" else (parts[6],parts[0])
        for role,question in enumerate(QUESTIONS["training"]):
            sequence = head+data+tails["training"][role]
            require(sequence==encode(tokenizer,START+text+"\n"+question+REPLY+END), (i,role,"teacher"))
            prompts_hash.update(np.asarray(sequence,dtype="<i8").tobytes())
            token, = encode(tokenizer,owners[role])
            gold[i,role] = token
    reverse = np.arange(N)^2
    require(np.array_equal(gold[reverse],gold[:,::-1]) and
            np.array_equal(gold[np.arange(N),np.arange(N)%2],ids[:,0]), "training ownership")
    return gold,prompts_hash.hexdigest()


def winners(log,shape,vocab):
    ids,score = np.asarray(log["ids"]),np.asarray(log["values"],dtype=np.float64)
    require(ids.shape==score.shape==(*shape,2) and ids.dtype.kind in "iu" and
            ids.min()>=0 and ids.max()<vocab and (ids[...,0]!=ids[...,1]).all() and
            np.isfinite(score).all() and (score[...,0]>=score[...,1]).all(),"teacher top two")
    return np.where(score[...,0]>score[...,1],ids[...,0],-1),ids,score


def rounding(exact,stored):
    """Measure distance from each saved BF16 bin, including asymmetry at powers of two."""
    stored = np.asarray(stored,dtype=np.float64)
    y = torch.from_numpy(stored).to(torch.bfloat16)
    require(np.array_equal(y.float().numpy(),stored),"output was not BF16")
    side = torch.from_numpy(np.where(exact>stored,np.inf,-np.inf)).to(torch.bfloat16)
    adjacent = torch.nextafter(y,side).double().numpy()
    half_step = .5*np.abs(adjacent-stored)
    error = np.abs(exact-stored)
    excess = np.maximum(error-half_step,0.)
    nearest = torch.from_numpy(exact).to(torch.bfloat16).double().numpy()
    mismatch = np.argwhere(nearest!=stored)
    report = dict(logits=int(exact.size),extra_atol=ATOL,rounding="half step toward float64 dot",
                  max_absolute_error=float(error.max()),max_excess=float(excess.max()),
                  outside_tolerance=int((excess>ATOL).sum()),rounded_differences=len(mismatch),
                  differences=[dict(index=list(map(int,j)),saved=float(stored[tuple(j)]),
                                    exact=float(exact[tuple(j)]),rounded=float(nearest[tuple(j)]))
                               for j in mismatch])
    require(not report["outside_tolerance"], ("cached teacher logits",report))
    return report


def rescore(qwen,cache,ids,scores,config):
    """Use the frozen output rows for both logged choices, never a new ranking."""
    paths = load(qwen/"model.safetensors.index.json")["weight_map"]
    key = "lm_head.weight"
    if key not in paths:
        require(config["tie_word_embeddings"],"no output head")
        key = "model.embed_tokens.weight"
    shard = qwen/paths[key]
    require(digest(shard)==FILES[shard.name],"unverified output weights")
    used = np.unique(ids)
    with safe_open(str(shard),framework="pt",device="cpu") as source:
        head = source.get_slice(key)
        require(tuple(head.get_shape())==(config["vocab_size"],2048),"output dimensions")
        selected = torch.cat([head[int(i):int(i)+1] for i in used]).bfloat16().float().numpy()
    x = torch.from_numpy(cache).view(torch.bfloat16).float().numpy()
    exact = np.empty_like(scores)
    for lo in range(0,len(ids),64):
        ix = slice(lo,lo+64)
        w = selected[np.searchsorted(used,ids[ix])]
        exact[ix] = np.einsum("ijd,ijkd->ijk",x[ix],w,dtype=np.float64,optimize=False)
    return dict(rounding(exact,scores),weight=key,distinct_output_rows=len(used),shard=shard.name)


def train_counts(hit):
    # Training archive is grouped by cast and color, then ordered by actor, verb and question.
    successes = hit.reshape(-1,2,2,2)
    return dict(rows=int(hit.sum()),role=hit.sum(0).tolist(),
                verb=[int(hit[v::2].sum()) for v in (0,1)],
                reversal_pairs=int((successes[:,0]&successes[:,1]).sum()),
                panels=int(successes.all((1,2,3)).sum()))


def teacher(qwen,out,proof,gold,tail,config):
    meta = load(out/"teacher.json")
    payload = out/"teacher.npy"
    cache = np.load(payload,allow_pickle=False)
    require(cache.dtype==np.uint16 and cache.shape==(N,2,2048) and
            not np.any((cache&0x7f80)==0x7f80) and np.all((cache&0x7fff).any(2)), "BF16 states")
    require(meta["suffix_ids"]==proof["suffix_ids"]==tail and meta["n"]==2*N and
            meta["panels"]==N//4 and meta["bytes"]==cache.nbytes==21*1024**2 and
            meta["file_bytes"]==payload.stat().st_size, "teacher layout")
    length = 11+len(tail[0])
    require(meta["positions"]==2*N*length and meta["extra_positions"]==4*BATCH*length+2*(length-8)
            and 0<meta["seconds"]<math.inf, "teacher positions")
    vocab = config["vocab_size"]
    text,ids,scores = winners(meta["top"]["Text"],(N,2),vocab)
    empty,_,_ = winners(meta["top"]["Empty"],(2,),vocab)
    logits = rescore(qwen,cache,ids,scores,config)
    marks = {k:train_counts(pred==gold) for k,pred in
             (("Text",text),("Empty",empty),("ReverseText",text[np.arange(N)^2]))}
    require(marks==meta["scores"], "teacher answer recount")
    checks = meta["checks"]
    require(len(checks)==2 and all(abs(c["perfect"])<1.e-5 and c["invariant"] is True and
                                   math.isfinite(c["reversed"]) for c in checks),"KL checks")
    gates = qualify(marks,2*N,N//4,"owner")
    gates["loss"] = all(c["reversed"]>0 for c in checks)
    require(all(gates.values()) is meta["passed"], "teacher verdict")
    report = dict(scores=marks,checks=checks,gates=gates,passed=meta["passed"],logits=logits,
                  ties=int((text<0).sum()),positions=meta["positions"],extra_positions=meta["extra_positions"])
    return report,text==gold


def check_probe(info,teacher_hit,length):
    # Eight casts with the first color, keeping both orders adjacent for each verb.
    indices = 32*np.arange(8)[:,None]+[0,2,1,3]
    hit = teacher_hit[indices].reshape(8,2,2,2)
    cells = hit.sum((0,2)).T
    require(info["steps"]==128 and info["positions"]==132*BATCH*(length+8)
            and 0<info["first_gradient"]<math.inf and 0<info["seconds"]<math.inf,"probe work")
    bounds = {}
    for when in ("initial","terminal"):
        report = info[when]
        matches = np.asarray(report["cells"])
        require(matches.shape==(2,2) and matches.dtype.kind in "iu" and
                0<=matches.min()<=matches.max()<=16 and matches.sum()==report["matches"] and
                -1.e-5<report["loss"]<math.inf and
                max(0,report["matches"]-56)<=report["panels"]<=matches.min()//2,
                (when,"probe grid"))
        # Where the teacher was correct, its untied match is an exact answer.
        lo = int(np.maximum(0,cells+matches-16).sum())
        hi = int(64-np.abs(cells-matches).sum())
        require(lo<=report["rows"]<=hi,(when,"impossible owner count",lo,hi))
        bounds[when] = [lo,hi]
    end = info["terminal"]
    gates = dict(loss=end["loss"]<info["initial"]["loss"],matches=end["matches"]>=48,
                 cells=min(map(min,end["cells"]))>=9,panels=end["panels"]>=1)
    require(all(gates.values()) is info["passed"],"probe admission")
    return dict(info,gates=gates,teacher_by_role_verb=cells.tolist(),owner_bounds=bounds)


def inspect(rows,form,panels,events,ids,tokenizer,head,tail,vocab):
    require(len(rows)==8*len(panels)==128 and ids.shape==(60,8),
            (form,"coverage"))
    seen,decoded = {},{}
    schedule = requests("owner",True,panels,events)
    for i,(row,request) in enumerate(zip(rows,schedule,strict=True)):
        coords,event,_,gold,address = request
        role = coords[3]
        suffix = QUESTIONS[form][role]+REPLY
        verify_request(row,(coords,event,suffix,gold,address),(form,i))
        prompt = head+ids[address["Text"]].tolist()+tail[role]
        require(prompt==encode(tokenizer,START+event+"\n"+suffix+END) and
                len(encode(tokenizer,gold))==1,(form,i,"prompt IDs"))
        require(row["pred"].keys()==row["top"].keys()==set(TEXT),(form,i,"arms"))
        for arm in TEXT:
            top,pred = row["top"][arm],row["pred"][arm]
            winner = verify_top(top,pred,(form,i,arm))
            require(max(top[0])<vocab,(form,i,arm,"vocabulary"))
            if pred is not None:
                if winner not in decoded:
                    decoded[winner] = tokenizer.decode([winner],skip_special_tokens=False)
                require(pred==decoded[winner],(form,i,arm,"unrestricted decision"))
            family = "Text" if arm=="ReverseText" else arm
            key = family,address[arm],suffix
            require(seen.setdefault(key,(top,pred))==(top,pred),(form,i,arm,"same input"))
    require(len(seen)==122,(form,"distinct pilot requests"))


def outcome(section,form,panels,events,ids,tokenizer,head,tails,vocab):
    rows = section["rows"]
    inspect(rows,form,panels,events,ids,tokenizer,head,tails[form],vocab)
    require(section["scores"].keys()==section["timing"].keys()==set(TEXT),(form,"arm reports"))
    scores = {}
    for arm in TEXT:
        counts,_ = recount(rows,arm,8)
        expected = {k:v for k,v in counts.items() if k not in ("order","against_reversed")}
        require(section["scores"][arm]==expected,(form,arm,"scores"))
        counts["ties"] = sum(row["pred"][arm] is None for row in rows)
        scores[arm] = counts
        length = len(head)+len(tails[form][0])+(0 if arm=="Empty" else 8)
        timing = section["timing"][arm]
        require(timing["positions"]==length and 0<timing["seconds"]<math.inf,
                (form,arm,"read length"))
    gates = qualify(scores,len(rows),len(panels),"owner")
    admitted = all(gates.values())
    require(section["qualified"] is admitted and section["passed"] is None and
            section["pairs"]=={},(form,"text qualification"))
    return dict(scores=scores,gates=gates,qualified=admitted)


def admission(proof,splits,pilot,target,probe):
    expected = {("scores","cases"):(1,4),("archive","prior"):(1,1),
                ("text","train"):(int(target["passed"]),2*N),
                ("loss","roles"):(int(target["gates"]["loss"]),2)}
    for split,counts in splits.items():
        expected["archive",split] = (1,counts["pairs"])
    for arm in ("text","empty","soft"):
        expected["reference",arm] = (1,1024)
    for form in ("primary","training"):
        expected["text",form] = (int(pilot[form]["qualified"]),128)
    require(proof["forms"]==[k for k in QUESTIONS if pilot[k]["qualified"]],
            "pilot exclusions")
    base_passed = all(ok for ok,_ in expected.values())
    require(base_passed==(probe is not None),"probe eligibility")
    if probe is not None:
        expected["probe","rows"] = (int(probe["passed"]),64)
    observed = {(r["metric"],r["group"]):(r["value"],r["count"]) for r in proof["observations"]}
    require(len(observed)==len(proof["observations"]) and observed==expected and
            proof["peak_bytes"]>0,"gate observations")
    return all(ok for ok,_ in expected.values())

def run(qwen,prior,prefix,out,spec):
    proof = load(out/"qualification.json")
    sources(qwen,prior,prefix,out,spec,proof)
    splits,_,_ = partitions(prior)
    config = load(qwen/"config.json")
    tokenizer = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    head,tails = template(tokenizer)
    gold,prompt_hash = prompts(prior,tokenizer,head,tails)
    target,hits = teacher(qwen,out,proof,gold,tails["training"],config)
    panels,events = archive(True)
    ids = np.load(prior/"pilot_ids.npy",allow_pickle=False)
    recorded = load(out/"pilot.json")
    require(recorded.keys()==QUESTIONS.keys(),"pilot coverage")
    pilot = {k:outcome(recorded[k],k,panels,events,ids,tokenizer,head,tails,config["vocab_size"])
             for k in QUESTIONS}
    original = load(prior/"pilot.json")["owner"]["rows"]
    for i,(new,old) in enumerate(zip(recorded["primary"]["rows"],original,strict=True)):
        require(all(new[k]==old[k] for k in ("top","pred","address")),(i,"primary pilot replay"))
    probe = proof["probe"]
    if probe is not None:
        probe = check_probe(probe,hits,len(tails["training"][0]))
    qualified = admission(proof,splits,pilot,target,probe)
    if qualified:
        verify(out,spec)
    absent = ("fit.json","intact.pt","damaged.pt","test.json","replay.json")
    require(not any((out/f).exists() for f in absent),"preflight audit only")
    hashes = dict(proof["files"],qualification=digest(out/"qualification.json"),
                  spec=digest(spec),plan=digest(spec.with_suffix(".md")),prompt_ids=prompt_hash)
    report = dict(sha256=hashes,splits=splits,teacher=target,pilot=pilot,probe=probe,
                  qualified=qualified,passed=None,preflight_only=True)
    save(out/"audit.json",report)
    print("F643 preflight verified",qualified,"teacher logits",target["logits"]["logits"],
          "probe matches",probe["terminal"]["matches"] if probe else None)
    return report


if __name__=="__main__":
    if len(sys.argv)!=6:
        sys.exit("usage: python -m e5_memory.continue_audit QWEN PRIOR PREFIX OUT SPEC")
    run(*map(Path,sys.argv[1:]))
