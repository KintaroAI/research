"""F664. Independent CPU check of partner allocation and frozen reader choices.

Training uses F627 pair IDs. The evaluation archive uses a separate compact
index. Convert only through the complete event string, keeping both roles
on the same event for the nearest-neighbor control.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path
import sys

import numpy as np
import torch

from . import held_audit as held
from .acquire_audit import checkpoint, initial, state_hash
from .audit import load, require, save
from .campaign import verify
from .colors_audit import read, schedule as previous_schedule
from .continue_audit import hashed
from .graph_audit import digest


BASE,CANDIDATE = "Varied1024","Partner1024"
N = held.N
REFERENCE = "9bcbc5fa01b54fb845f2b6f7e631e7945e130739e9feebe0bd97dfe91f66fc03"
STREAM = "b0f3c894a7a09882addc7f85d8dd1b87f06e8eaf8f431480499f7f7c9e27f235"
CYCLES = "623ff7d4b4e493ac6d3b0ac8090d16994db5bb77e195f552ca9591f1ddb5821b"


def options(bank,degree):
    """Eliminate names in fixed degree order, then sort legal sets by F627 IDs."""
    order = sorted(degree,key=lambda n:(-degree[n],n))
    index = {frozenset(names):i for i,names in bank.items()}
    def enumerate_sets(pos,left,chosen):
        if pos==len(order):
            yield tuple(sorted(chosen))
            return
        x = order[pos]
        neighbors = [y for y in order[pos+1:] if left[y] and frozenset((x,y)) in index]
        for picked in combinations(neighbors,left[x]):
            remaining = left.copy()
            for y in picked:
                remaining[y] -= 1
            ids = tuple(index[frozenset((x,y))] for y in picked)
            yield from enumerate_sets(pos+1,remaining,chosen+ids)
    candidates = sorted(enumerate_sets(0,degree,()))
    require(len(candidates)==len(set(candidates))==1527 and
            set().union(*(set(g) for g in candidates))==set(bank),"degree-constrained search space")
    return candidates


def rotation(cycles,bank,degree):
    """Independently implement lexicographic selection without a weighted penalty."""
    choices = options(bank,degree)
    require(cycles.dtype==np.int64 and cycles.shape==(128,8) and
            cycles[0].tolist()==list(range(8)),"first cycle or layout")
    count = Counter()
    rng = np.random.default_rng(664)
    cumulative = []
    for t,row in enumerate(cycles):
        if t:
            def priority(indices):
                return sum(i in count for i in indices),sum(count[i] for i in indices),indices
            best = min(choices,key=priority)
            require(np.array_equal(row,rng.permutation(best)),(t,"partner choice or slot assignment"))
        require(len(set(row))==8 and Counter(n for i in row for n in bank[i])==degree,
                (t,"actor incidence or repeated pair"))
        count.update(row.tolist())
        cumulative.append(len(count))
    require(set(count)==set(bank) and sum(count.values())==1024,"missing partner")
    return len(choices),[count[i] for i in range(84)],cumulative


def exposure(stream,bank,degree):
    """Check who appears in each displayed position on every step and every cycle."""
    index = {name:i for i,name in enumerate(sorted(degree))}
    people = np.full((84,2),-1,dtype=np.int64)
    for edge,(a,b) in bank.items():
        people[edge] = index[a],index[b]
    event,question = stream.transpose(2,0,1)
    p,c,o,v = event//32,event//4%8,event//2%2,event%2
    n = len(index)
    expected = np.asarray([degree[name] for name in sorted(degree)])
    for pos in (0,1):
        actor = people[p,o^pos]
        require(actor.min()>=0 and c.max()<4,"outside training bank")
        ticks = np.arange(1024)[:,None]
        rows = np.bincount((ticks*n+actor).flatten(),minlength=1024*n).reshape(1024,n)
        require(np.all(rows==expected*2),(pos,"individual exposure per step"))
        code = (((ticks//8*n+actor)*4+c)*2+v)*2+question
        per_cycle = np.bincount(code.ravel(),minlength=128*n*16).reshape(128,n,4,2,2)
        require(np.all(per_cycle==expected[None,:,None,None,None]),
                (pos,"actor by cycle, color, verb and query"))
    return {name:dict(per_step_per_position=2*d,per_cell=128*d,occurrences=4096*d)
            for name,d in sorted(degree.items())}


def schedule(pairs,cycles,stream,old):
    bank = {p["index"]:p["names"] for p in pairs if p["split"]=="train"}
    degree = Counter(n for p in pairs[:8] for n in p["names"])
    require(len(bank)==45 and len(degree)==12,"active people or pair bank")
    total,counts,coverage = rotation(cycles,bank,degree)
    reference = previous_schedule(old)
    require(stream.dtype==np.int64 and stream.shape==old.shape and
            np.array_equal(stream[:8],old[:8]) and np.array_equal(stream[:,:,1],old[:,:,1]) and
            np.array_equal(stream[:,:,0]%32,old[:,:,0]%32),"F648 order, verb, color or role")
    ids,role = stream.transpose(2,0,1)
    pair = (ids//32).reshape(128,8,8,4)
    require(np.all(pair==cycles[:,None,:,None]),"pair changed inside cycle")
    times = np.bincount((2*ids+role).ravel(),minlength=84*64).reshape(84,8,4,2)
    require(np.all(times[:,:4]==np.array(counts)[:,None,None,None]) and
            not times[:,4:].any(),"exposure beyond training colors")
    actors = exposure(stream,bank,degree)
    require(actors==exposure(old,bank,degree),"unequal individual exposure")
    audit = dict(options=total,cycles=len(cycles),pairs=len(bank),actors=len(degree),
                 requests=int(times.sum()),distinct=int(np.count_nonzero(times)),
                 exposures=counts,actor_degree=dict(degree))
    doses = [counts[p["index"]] if p["split"]=="train" else 0 for p in pairs]
    require(sum(doses)==1024 and sum(d>0 for d in doses)==45 and
            audit["requests"]==reference["requests"]==32768 and audit["distinct"]==1440,
            "schedule totals")
    return dict(**audit,doses=doses,coverage=coverage,individual=actors,
                dose_histogram={str(k):v for k,v in sorted(Counter(doses).items())},baseline=reference)


def nearest(held_dir,prior,grid,streams):
    strings = grid["events"]
    key = {s:i for i,s in enumerate(strings)}
    train = load(prior/"train_events.json")
    x = np.load(held_dir/"x.npy",allow_pickle=False)
    original = np.load(held_dir/"nearest.npy",allow_pickle=False)
    saved = np.load(prior/"train.npy",allow_pickle=False)
    require(x.dtype==np.float32 and x.shape==(N,768) and len(key)==N and
            saved.dtype==np.float32 and saved.shape==(2688,768),"frozen E5 inputs")
    records,controls = {},{}
    for model,data in streams.items():
        seen = np.unique(data[:,:,0])
        eligible = np.asarray([key[train[i]] for i in seen],dtype=np.int64)
        require(np.all(eligible[1:]>eligible[:-1]) and len(eligible)==(128 if model==BASE else 720)
                and (eligible<45*32).all() and x[eligible].tobytes()==saved[seen].tobytes(),
                (model,"projection and teacher IDs"))
        scores = np.einsum("ij,kj->ik",x,x[eligible],dtype=np.float64,optimize=False)
        target = records[model] = eligible[np.argmax(scores,axis=1)]
        require(np.array_equal(target[eligible],eligible) and
                (model!=BASE or np.array_equal(target,original[1])),(model,"nearest lookup"))
        ties = ((scores==scores.max(axis=1,keepdims=True)).sum(1)>1).sum()
        controls[model] = dict(events=len(eligible),distinct=int(np.unique(target).size),
                               ties=int(ties),ids=target.tolist(),dots=int(scores.size))
    return records,controls


def alternatives(pred,nearest,gold):
    index = np.arange(N)
    guesses = dict(pred,ReverseText=pred["Text"][index^2])
    for a in (BASE,CANDIDATE):
        guesses[a+"Nearest"] = pred["Text"][nearest[a]]
        guesses[a+"Reverse"] = pred[a][index^2]
        guesses[a+"Fixed"] = pred[a][index&~2]
        guesses[a+"OneVerb"] = pred[a][index&~1]
        guesses[a+"OneRole"] = pred[a][:,[0,0]]
        for suffix in ("Fixed","OneVerb","OneRole"):
            require(((guesses[a+suffix]==gold).reshape(-1,8).sum(1)<=4).all(),
                    (a,suffix,"shortcut exceeds ceiling"))
        chosen = nearest[a][45*32:]
        if np.array_equal(pred["Text"][chosen],gold[chosen]):
            require(((gold[chosen]==gold[45*32:]).sum(1)<=1).all(),(a,"outside pair was trained"))
    return guesses


def report(indices,colors,masks,pairs,names):
    subset = np.asarray([(p,c) for p in indices for c in colors])
    scores = {a:held.measure(m,subset) for a,m in masks.items()}
    targets = dict(Varied=BASE)
    targets.update({suffix:CANDIDATE+suffix for suffix in
                    ("Nearest","Fixed","OneRole","Reverse","OneVerb")})
    contrasts = {key:held.comparison(scores[CANDIDATE],scores[a]) for key,a in targets.items()}
    omitted = {}
    for name in names:
        def without(a):
            return sum(name not in pairs[p]["names"] for p,c in scores[a]["solved"])
        omitted[name] = without(CANDIDATE)-without(BASE)
    return dict(n=len(subset),requests=len(subset)*8,scores=scores,comparisons=contrasts,
                leave_one_name_out=omitted)


def per_actor(indices,masks,pairs,ids,gold,names):
    result = {}
    truth = gold.reshape(66,8,2,2,2)
    for name in names:
        choices = [p for p in indices if name in pairs[p]["names"]]
        selected = truth[choices,4:]==ids[name]
        require(selected.sum()==len(choices)*16,"actor denominator")
        counts = {}
        for a in ("Text",BASE,CANDIDATE,BASE+"Nearest",CANDIDATE+"Nearest"):
            data = masks[a]
            stats = {k:int(v[choices,4:][selected].sum()) for k,v in data.items()}
            stats["panels"] = int(data["rows"][choices,4:].all((2,3,4)).sum())
            counts[a] = stats
        result[name] = dict(pairs=choices,requests=int(selected.sum()),n=4*len(choices),scores=counts)
    return result


def decision(group):
    require(group["n"]==84 and group["requests"]==672 and
            len(group["leave_one_name_out"])==12,"primary denominator")
    scores = group["scores"][CANDIDATE]
    pairs = {p for p,c in scores["solved"]}
    colors = {c for p,c in scores["solved"]}
    tests = dict(answers=scores["rows"]>336,panels=scores["panels"]>=4,pairs=len(pairs)>=3,
                 colors=len(colors)>=2,every_name=min(group["leave_one_name_out"].values())>0)
    for key in ("Nearest","OneRole","Fixed"):
        tests[key.lower()] = group["comparisons"][key]["net"]>0
    return dict(**tests,passed=all(tests.values()))


def evaluate(pred,gold,nearest,ids,pairs,doses):
    # Keep F660's original eight associations as a fixed error category in
    # both arms. Changing this definition would make its counts incomparable.
    masks,prior = held.errors(alternatives(pred,nearest,gold),gold,ids,pairs)
    strata = held.pools(pairs)
    for n in sorted(set(doses)):
        strata[f"dose_{n}"] = [p for p,d in enumerate(doses) if d==n]
    colors = dict(all=range(8),training=range(4),unused=range(4,8))
    colors.update({color:[i] for i,color in enumerate(held.COLORS)})
    groups = {k:{c:report(indices,seq,masks,pairs,prior) for c,seq in colors.items()}
              for k,indices in strata.items()}
    actors = {k:per_actor(strata[k],masks,pairs,ids,gold,prior)
              for k in ("original","unused","new","outside")}
    outcome = decision(groups["outside"]["unused"])
    return dict(groups=groups,actors=actors,associations=prior,decision=outcome,passed=outcome["passed"])


def capture(path,layouts,vocab):
    observed = held.load_tops(path,layouts,vocab)
    choices = {k:np.where(v[:,:,0]>v[:,:,1],ids[:,:,0],-1) for k,(ids,v) in observed.items()}
    return observed,choices


def predictions(out,held_dir,varied,gold,vocab,baseline):
    """Require the original batch scores in the same 512 positions of each full run."""
    direct,pred = capture(held_dir/"baseline.npz",
                          dict(Text=N,Empty=N,**{a:256 for a in held.MODELS}),vocab)
    old,control = capture(held_dir/"test.npz",{a:N for a in held.MODELS},vocab)
    trained,trial = capture(out/"test.npz",{CANDIDATE:N},vocab)
    pred = dict(Text=pred["Text"],Empty=pred["Empty"],Varied1024=control[BASE],**trial)
    require(np.array_equal(pred["Text"][:256],gold[:256]) and
            all(np.array_equal(v[:256],w) for v,w in zip(old[BASE],direct[BASE],strict=True)),
            "F660 baseline replay")
    checks = {}
    for name,folder,log in ((BASE,varied,old),(CANDIDATE,out,trained)):
        summary = load(folder/"step1024.json")
        check = read(summary,1024,gold,pred["Text"],vocab,baseline)
        checks[name] = check
        for item in summary["colors"]:
            ix = item["archive"]
            for key,data in zip(("ids","values"),log[name],strict=True):
                require(np.array_equal(data[ix],item["top"][key]),(name,key,"practiced rows"))
    return pred,checks


def sources(prior,prefix,teacher,varied,held_dir,gate):
    require(hashed(prior,held.F627)==held.F627 and hashed(prefix,held.F630)==held.F630 and
            hashed(teacher,held.TEACHER)==held.TEACHER and
            digest(varied/"audit.json")==gate["varied_sha256"]==held.PINS["varied"] and
            digest(held_dir/"audit.json")==gate["held_sha256"]==REFERENCE,"archive pins")
    old = load(held_dir/"audit.json")
    control = load(varied/"audit.json")
    proof = load(teacher/"qualification.json")
    for folder,manifest in ((varied,control),(held_dir,old),(teacher,proof)):
        require(hashed(folder,manifest["files"])==manifest["files"],(folder,"changed source files"))
    require(hashed(prior,proof["train"])==proof["train"]==old["prior"]["train"]==gate["train"] and
            gate["teacher"]==held.TEACHER==old["prior"]["teacher"] and
            gate["reader"]==old["reader"]==proof["reader"] and
            control["states"]["final"]==old["states"][BASE] and
            gate["initial_hash"]==control["states"]["initial"] and
            load(held_dir/"grid.json")==held.cases(),"reader, archive, teacher or initialization")
    return old,control,proof


def manifests(out,gate):
    checks = ("schedule.npy","cycles.npy","start.json","proof.json")
    results = (*checks,"qualification.json","step1024.json","test.npz","final.pt")
    run,replay,proof = (load(out/k) for k in ("run.json","replay.json","proof.json"))
    files = hashed(out,(*results,"run.json","replay.json"))
    require(gate["files"]=={f:files[f] for f in checks} and
            run["files"]=={f:files[f] for f in results} and
            replay["run_sha256"]==files["run.json"] and replay["identical"] is True and
            replay["tensors"]==proof["tensors"]==19 and run["frozen"] is True and
            run["reader"]==gate["reader"],"qualified inputs, checkpoint or replay")
    return run,replay,proof,files


def states(prior,varied,out,gate,run,replay,proof):
    init = initial(prior)
    states = dict(initial=state_hash(init),first=proof["first_hash"],
                  Varied1024=state_hash(checkpoint(varied/"final.pt",1024,init)),
                  Partner1024=state_hash(checkpoint(out/"final.pt",1024,init)))
    previous = load(varied/"run.json")
    require(len(set(states.values()))==4 and states["initial"]==previous["initial_hash"]==
            run["initial_hash"]==proof["initial_hash"]==gate["initial_hash"] and
            states["first"]==gate["first_hash"]==run["first_hash"] and
            states[BASE]==previous["final_hash"]==proof["reference_hash"] and
            states[CANDIDATE]==run["final_hash"]==replay["final_hash"] and
            load(out/"start.json")==load(varied/"start.json"),"trained state or initial predictions")
    probe = proof["probe"]
    require(probe==gate["probe"] and proof["reference_gradient"]==previous["blocks"][0]["first_gradient"]
            and abs(probe["first_gradient"]-proof["reference_gradient"])<1.e-5 and
            probe["first_gradient"]==run["blocks"][0]["first_gradient"] and
            proof["teacher"]==2880 and proof["outside"]==1344,"first update or teacher coverage")
    for block,(start,end) in zip((probe,*run["blocks"]),((0,1),(0,1),(1,1024)),strict=True):
        require(block["start"]==start and block["end"]==end and
                block["positions"]==(end-start)*832 and 0<block["seconds"]<math.inf and
                0<block["first_gradient"]<math.inf,"block work")
    require(min(proof["seconds"],run["seconds"],proof["peak_bytes"],run["peak_bytes"])>0,
            "duration or memory peak")
    return states


def costs(proof,run,control):
    positions = sum(b["positions"] for b in run["blocks"])
    require(positions==control["training_positions"]==851968,"matched training budget")
    return dict(training_positions=positions,training_requests=32768,probe_positions=proof["probe"]["positions"],
                teacher_checks=proof["teacher"],testing_requests=4224,testing_positions=4224*26,
                original_checks=512,replayed_requests=4224+512,
                seconds=dict(check=proof["seconds"],train_and_test=run["seconds"],
                             train=sum(b["seconds"] for b in run["blocks"])),
                peak_bytes=dict(check=proof["peak_bytes"],train_and_test=run["peak_bytes"]))


def recount(groups,held_dir,old,recheck):
    held.eligibility(groups,load(held_dir/"qualification.json"))
    for k,sections in old["groups"].items():
        for c,ref in sections.items():
            now = groups[k][c]
            require(now["n"]==ref["n"] and now["requests"]==ref["requests"] and
                    all(score==ref["scores"][a] for a,score in now["scores"].items()
                        if a in ref["scores"]),(k,c,"F660 baseline changed"))
    for arm in (BASE,CANDIDATE):
        for c,record in zip(held.COLORS,recheck[arm]["colors"],strict=True):
            now = groups["original"][c]["scores"][arm]
            require(record["solved"]==[p for p,col in now["solved"]] and
                    all(now[k]==record["scores"][k] for k in
                        ("rows","cells","panels","ties","role_pairs","reversal_pairs")),
                    (c,arm,"original panel count or orientation"))
    outside = groups["outside"]["all"]["scores"]
    require(outside["Text"]["rows"]==1344 and outside["ReverseText"]["rows"]==
            outside["Empty"]["rows"]==0,"outside text controls")


def run(qwen,prior,prefix,teacher,varied,held_dir,out,spec):
    torch.set_num_threads(1)
    gate = verify(out,spec)
    old,control,teacher_gate = sources(prior,prefix,teacher,varied,held_dir,gate)
    log,replay,proof,files = manifests(out,gate)
    hashes = states(prior,varied,out,gate,log,replay,proof)
    grid = held.cases()
    cycles = np.load(out/"cycles.npy",allow_pickle=False)
    streams = {name:np.load(root/"schedule.npy",allow_pickle=False)
               for name,root in ((BASE,varied),(CANDIDATE,out))}
    plan = schedule(grid["pairs"],cycles,streams[CANDIDATE],streams[BASE])
    require(sha256(cycles.tobytes()).hexdigest()==CYCLES and
            sha256(streams[CANDIDATE].tobytes()).hexdigest()==STREAM and
            all(plan[k]==v for k,v in gate["schedule"].items()) and
            control["schedule"]==plan["baseline"],"admitted schedule or F648 exposure")
    gold,ids,vocab = held.prompts(qwen,grid,held_dir)
    lookup,controls = nearest(held_dir,prior,grid,streams)
    pred,checks = predictions(out,held_dir,varied,gold,vocab,teacher_gate["probe"]["initial"]["loss"])
    report = evaluate(pred,gold,lookup,ids,grid["pairs"],plan["doses"])
    recount(report["groups"],held_dir,old,checks)
    require(hashed(out,files)==files,"capture drift")
    result = dict(files=files,spec_sha256=digest(spec),held_sha256=REFERENCE,
                  varied_sha256=gate["varied_sha256"],reader=log["reader"],pairs=grid["pairs"],
                  colors=grid["colors"],states=hashes,cost=costs(proof,log,control),schedule=plan,
                  controls=controls,original=checks,**report)
    save(out/"audit.json",result)
    primary = report["groups"]["outside"]["unused"]
    for model in (BASE,CANDIDATE):
        stats = primary["scores"][model]
        print("F664 verified",model,stats["rows"],"/ 672 answers",stats["panels"],"/ 84 panels",flush=True)
    print(report["decision"],flush=True)
    return result


if __name__=="__main__":
    if len(sys.argv)!=9:
        sys.exit("usage: python -m e5_memory.partner_audit QWEN PRIOR PREFIX TEACHER VARIED HELD OUT SPEC")
    run(*map(Path,sys.argv[1:]))
