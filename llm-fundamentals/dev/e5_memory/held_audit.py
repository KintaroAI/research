"""F660. Recount all frozen decisions on the complete grid of familiar names.

Each panel contains two actor orders, two verbs and two questions. Variation
is across this finite set. Many panels share the same names and all share
one trained model in each condition.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path
import random
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from memory_fetch import FILES, REV
from . import model
from .audit import load, require, save
from .campaign import verify
from .continue_audit import (END, F627, F630, QUESTIONS, REPLY, START, encode, hashed, template)
from .graph_audit import digest
from .persist_audit import PINS, schedules

STEPS = ("1024","2048")
MODELS = tuple(a+s for s in STEPS for a in ("Red","Varied"))
PEOPLE = "Alice Bob Tom Jane Jack Kate Sam Ben Amy Max Tim John Rose Emma Grace Mark".split()
COLORS = "red blue green yellow white black orange pink".split()
N = 2112
TEACHER = {"audit.json":"4177cd28d7d3a0d4cf968e0c62cad0b329eaf01becc9088c78295cafa2284160",
           "qualification.json":"1be896fa707f109f8c35ce485308f9b2b253ebb95b775347ccca95ea285c3e6b",
           "stride.json":"74934ccc315886129fe172bca92eebc237f7a8fcf86e5bba31b3ad4a8521c069"}
PERSIST = "543bcb9cd5d43ee66921e54f83d7da467849c9c2c3c5518f457a9e8aa0c343a9"


def cases():
    """Reconstruct F627 pair order, preserving each index inside its partition."""
    pairs = list(combinations(PEOPLE,2))
    random.Random(590+ord(PEOPLE[0][0])).shuffle(pairs)
    names = Counter(n for p in pairs[:8] for n in p)
    require(len(names)==12 and Counter(names.values())=={1:9,2:2,3:1},"practiced names")
    rows,events = [],[]
    for group,family in (("train",pairs[:84]),("pilot",pairs[84:96]),("test",pairs[96:])):
        for i,pair in enumerate(family):
            if not set(pair)<=names.keys():
                continue
            pool = "outside" if group!="train" else ("original" if i<8 else "unused")
            rows.append(dict(names=list(pair),split=group,index=i,pool=pool))
            for color in COLORS:
                for x,y in (pair,pair[::-1]):
                    events.extend((f"{x} gave the {color} box to {y}.",
                                   f"{x} received the {color} box from {y}."))
    require(len(rows)==len({frozenset(r["names"]) for r in rows})==66 and
            len(events)==len(set(events))==N,"pair or event coverage")
    questions = [q+REPLY for q in QUESTIONS["training"]]
    return dict(pairs=rows,colors=COLORS,events=events,questions=questions)


def pools(pairs):
    counts = Counter(n for p in pairs[:8] for n in p["names"])
    groups = defaultdict(list)
    for p,row in enumerate(pairs):
        groups["all"].append(p)
        groups[row["pool"]].append(p)
        if row["pool"]!="original":
            groups["new"].append(p)
            repeated = sum(counts[n]>1 for n in row["names"])
            groups[f"repeat{repeated}"].append(p)
        if row["pool"]=="outside":
            groups[row["split"]].append(p)
    require({k:len(v) for k,v in groups.items()}==dict(all=66,original=8,new=58,unused=37,
            outside=21,pilot=9,test=12,repeat0=35,repeat1=20,repeat2=3),"pair strata")
    return dict(groups)


def prompts(qwen,grid,out):
    """Recover labels from the two grammatical roles and unspaced token IDs."""
    for k in ("tokenizer.json","config.json","model.safetensors.index.json"):
        require(digest(qwen/k)==FILES[k],(k,"reader identity"))
    tokenizer = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    head,tails = template(tokenizer)
    suffix = tails["training"]
    ids = {}
    for name in PEOPLE:
        token, = encode(tokenizer,name)
        require(tokenizer.decode([token])==name,(name,"answer token"))
        ids[name] = token
    require(len(set(ids.values()))==len(PEOPLE),"ambiguous IDs")
    gold = np.load(out/"gold.npy",allow_pickle=False)
    require(gold.dtype==np.int64 and gold.shape==(N,2),"gold layout")
    for i,text in enumerate(grid["events"]):
        data = encode(tokenizer,text+"\n")
        person,verb,_,_,_,_,other = text[:-1].split()
        owner = [person,other] if verb=="gave" else [other,person]
        require(len(data)==8 and ids[person]==data[0] and
                gold[i].tolist()==[ids[n] for n in owner],(i,"event or role"))
        for r,question in enumerate(grid["questions"]):
            whole = encode(tokenizer,START+text+"\n"+question+END)
            require(whole==head+data+suffix[r] and len(whole)==29,(i,r,"prompt layout"))
    require(np.array_equal(gold[np.arange(N)^2],gold[:,::-1]) and
            np.array_equal(gold[np.arange(N)^1],gold[:,::-1]),"actor or verb swap")
    return gold,ids,load(qwen/"config.json")["vocab_size"]


def vectors(prior,out,grid):
    """Audit the copied rows and the exhaustive nearest actually updated event."""
    x = np.load(out/"x.npy",allow_pickle=False)
    nearest = np.load(out/"nearest.npy",allow_pickle=False)
    require(x.dtype==np.float32 and x.shape==(N,768) and np.isfinite(x).all() and
            np.max(np.abs(np.linalg.norm(x.astype(np.float64),axis=1)-1))<1.e-5 and
            np.unique(x,axis=0).shape==x.shape,"E5 geometry")
    require(nearest.dtype==np.int64 and nearest.shape==(2,N),"nearest layout")
    events = load(prior/"train_events.json")
    saved = np.load(prior/"train.npy",allow_pickle=False)
    require(len(events)==len(set(events))==2688 and saved.dtype==np.float32 and
            saved.shape==(2688,768),"F627 training bank")
    lookup = {event:i for i,event in enumerate(events)}
    seen = 0
    for j,text in enumerate(grid["events"]):
        index = lookup.get(text)
        pair = grid["pairs"][j//32]
        if pair["pool"]=="outside":
            require(index is None,(j,"training overlap"))
        else:
            require(index==pair["index"]*32+j%32 and
                    x[j].tobytes()==saved[index].tobytes(),(j,"normalization input changed"))
            seen += 1
    require(seen==45*32,"normalization count")
    report = {}
    for i,name in enumerate(("Red","Varied")):
        active = np.flatnonzero(np.arange(256)//4%8<(1 if i==0 else 4))
        sims = np.einsum("id,jd->ij",x,x[active],dtype=np.float64,optimize=False)
        best = active[sims.argmax(1)]
        require(np.array_equal(nearest[i],best) and np.array_equal(best[active],active),
                (name,"shared nearest address or tie order"))
        ties = int(((sims==sims.max(axis=1,keepdims=True)).sum(1)>1).sum())
        report[name] = dict(events=len(active),ties=ties,self_hits=len(active),
                            new_neighbors=int(np.unique(best[256:]).size))
    return nearest,report


def load_tops(path,batches,vocab):
    """Archive order is event, question, unrestricted top-two token."""
    result = {}
    with np.load(path,allow_pickle=False) as f:
        require(sorted(f.files)==sorted(a+b for a in batches for b in ("Ids","Values")),
                (path.name,"arms"))
        for name,n in batches.items():
            ids,val = f[name+"Ids"],f[name+"Values"]
            require(ids.dtype==np.int64 and val.dtype==np.float32 and
                    ids.shape==val.shape==(n,2,2) and ids.min()>=0 and ids.max()<vocab and
                    (ids[:,:,0]!=ids[:,:,1]).all() and np.isfinite(val).all() and
                    (val[:,:,0]>=val[:,:,1]).all() and not (val.view(np.uint32)&65535).any(),
                    (path.name,name,"invalid IDs, order or BF16 logits"))
            if name=="Empty":
                require((ids==ids[:1]).all() and (val==val[:1]).all(),"empty prompt drift")
            result[name] = ids,val
    return result


def predictions(out,folders,vocab):
    before = load_tops(out/"baseline.npz",dict(Text=N,Empty=N,**{a:256 for a in MODELS}),vocab)
    after = load_tops(out/"test.npz",{a:N for a in MODELS},vocab)
    replay = {}
    for a in MODELS:
        step = int(a[-4:])
        ref = load(folders[a]/f"step{step}.json")
        require(ref["step"]==step and len(ref["colors"])==8,(a,"saved checkpoint"))
        for c,item in enumerate(ref["colors"]):
            ix = [p*32+c*4+j for p in range(8) for j in (0,2,1,3)]
            require(item["archive"]==ix,(a,"archived batch order"))
            for i,key in enumerate(("ids","values")):
                old = np.asarray(item["top"][key])
                require(np.array_equal(before[a][i][ix],old) and np.array_equal(after[a][i][ix],old),
                        (a,c,key,"first 256 events differ from previous captures"))
        replay[a] = 512
    pred = {a:np.where(v[:,:,0]>v[:,:,1],ids[:,:,0],-1) for a,(ids,v) in {**before,**after}.items()}
    return pred,replay


def controls(pred,gold,nearest):
    j = np.arange(N)
    guesses = dict(pred,ReverseText=pred["Text"][j^2])
    require(np.array_equal(pred["Text"][:256],gold[:256]),"original Text decisions")
    for i,train in enumerate(("Red","Varied")):
        other = guesses[train+"Nearest"] = pred["Text"][nearest[i]]
        require(((other[256:]==gold[256:]).sum(1)<=1).all(),"new pair in neighbor archive")
    for a in MODELS:
        guesses[a+"Reverse"] = pred[a][j^2]
        guesses[a+"Fixed"] = pred[a][j&~2]
        guesses[a+"OneRole"] = pred[a][:,[0,0]]
        guesses[a+"OneVerb"] = pred[a][j&~1]
        for suffix in ("Fixed","OneRole","OneVerb"):
            require(((guesses[a+suffix]==gold).reshape(-1,8).sum(1)<=4).all(),
                    (a,suffix,"shortcut exceeded ceiling"))
    return guesses


def errors(guesses,gold,ids,pairs):
    """Separate naming the other actor from importing a former partner.

    The two partner sets can overlap. Count their union once and exclude both
    current actors before attributing a partner error.
    """
    prior = defaultdict(set)
    for p in pairs[:8]:
        x,y = p["names"]
        prior[x].add(y)
        prior[y].add(x)
    alternatives = []
    for i,names in enumerate(pairs):
        x,y = names["names"]
        alternatives.append([ids[n] for n in sorted((prior[x]|prior[y])-{x,y})])
    result = {}
    for name,guess in guesses.items():
        hit = guess==gold
        wrong = guess==gold[:,::-1]
        tie = guess==-1
        former = np.empty_like(hit)
        for p,choices in enumerate(alternatives):
            sl = slice(p*32,p*32+32)
            former[sl] = np.isin(guess[sl],choices)
        other = ~(hit|wrong|former|tie)
        require((hit.astype(int)+wrong+former+tie+other==1).all(),(name,"error classes"))
        result[name] = {k:v.reshape(66,8,2,2,2) for k,v in
                        dict(rows=hit,wrong_actor=wrong,partner=former,ties=tie,unrelated=other).items()}
    return result,{k:sorted(v) for k,v in sorted(prior.items())}


def measure(masks,panels):
    p,c = panels.T
    hit = masks["rows"][p,c]  # panel, order, verb, role
    won = hit.all((1,2,3))
    counts = {k:int(v[p,c].sum()) for k,v in masks.items()}
    require(sum(counts.values())==hit.size,"incomplete error attribution")
    return dict(**counts,panels=int(won.sum()),solved=panels[won].tolist(),
                role=hit.sum((0,1,2)).tolist(),verb=hit.sum((0,1,3)).tolist(),
                order=hit.sum((0,2,3)).tolist(),cells=hit.sum((0,1)).T.tolist(),
                reversal_pairs=int(hit.all(1).sum()),verb_pairs=int(hit.all(2).sum()),
                role_pairs=int(hit.all(3).sum()))


def comparison(after,before):
    new,old = (set(map(tuple,entry["solved"])) for entry in (after,before))
    gains = new-old
    return dict(gained=[list(x) for x in sorted(gains)],lost=[list(x) for x in sorted(old-new)],
                common=[list(x) for x in sorted(new&old)],net=len(new)-len(old),
                answer_delta=after["rows"]-before["rows"],pairs=sorted({p for p,c in gains}),
                colors=sorted({c for p,c in gains}))


def group(indices,colors,masks,pairs,names):
    panels = np.array([(p,c) for p in indices for c in colors],dtype=np.int64)
    scores = {a:measure(m,panels) for a,m in masks.items()}
    contrasts,omitted = {},{}
    for t in STEPS:
        arm = "Varied"+t
        controls = dict(Red="Red"+t,Nearest="VariedNearest")
        controls.update({k:arm+k for k in ("Fixed","Reverse","OneRole","OneVerb")})
        contrasts[t] = {k:comparison(scores[arm],scores[b]) for k,b in controls.items()}
        red = contrasts[t]["Red"]
        omitted[t] = {}
        for name in names:
            def without(rows):
                return sum(name not in pairs[p]["names"] for p,c in rows)
            omitted[t][name] = without(red["gained"])-without(red["lost"])
    between = {a:comparison(scores[a+"2048"],scores[a+"1024"]) for a in ("Red","Varied")}
    return dict(n=len(panels),requests=8*len(panels),scores=scores,comparisons=contrasts,
                leave_one_name_out=omitted,between=between)


def eligibility(groups,gate):
    """Match the upstream teacher checks independently before interpreting students."""
    for k in ("new","outside","unused"):
        group = groups[k]["all"]
        n = group["requests"]
        logs = {a:{i:group["scores"][a][i] for i in
                   ("rows","role","verb","reversal_pairs","panels")}
                for a in ("Text","Empty","ReverseText")}
        text,blank = logs["Text"],logs["Empty"]
        require(logs==gate["text"][k] and text["rows"]>=.85*n and
                min(text["role"]+text["verb"])>=.75*n/2 and text["reversal_pairs"]>=.70*n/2
                and text["panels"]>=n/16 and blank["rows"]<=n/2 and blank["panels"]==0,
                (k,"teacher qualification"))


def decide(groups,step):
    primary = groups["new"]["unused"]
    held = groups["outside"]["unused"]
    require(primary["n"]==232 and held["n"]==84 and
            primary["requests"]==1856 and held["requests"]==672,"decision denominators")
    tests = primary["comparisons"][step]
    transfer = held["comparisons"][step]["Red"]
    omitted = primary["leave_one_name_out"][step]
    require(len(omitted)==12,"missing leave-one-name-out group")
    flags = dict(answers=primary["scores"]["Varied"+step]["rows"]>928,
                 beats_red=tests["Red"]["answer_delta"]>0,
                 net_panels=tests["Red"]["net"]>=29,
                 fixed=tests["Fixed"]["net"]>0,nearest=tests["Nearest"]["net"]>0,
                 outside_net=transfer["net"]>=4,
                 gain_pairs=len(transfer["pairs"])>=3,gain_colors=len(transfer["colors"])>=2,
                 every_name=min(omitted.values())>0)
    return dict(**flags,passed=all(flags.values()))


def named(pools,pairs,prior,ids,gold,masks):
    """Per actor on unused colors, separating being the answer from being present."""
    result = {}
    by_panel = gold.reshape(66,8,2,2,2)
    for key in ("new","unused","outside","original"):
        result[key] = {}
        for name,partners in prior.items():
            selected = [p for p in pools[key] if name in pairs[p]["names"]]
            truth = by_panel[selected,4:]==ids[name]
            require(truth.sum()==len(selected)*16,"per-actor denominator")
            stats = {}
            for a in ("Text","RedNearest","VariedNearest",*MODELS):
                masks_a = masks[a]
                counts = {k:int(v[selected,4:][truth].sum()) for k,v in masks_a.items()}
                counts["panels"] = int(masks_a["rows"][selected,4:].all((2,3,4)).sum())
                stats[a] = counts
            result[key][name] = dict(training_partners=partners,pairs=selected,n=4*len(selected),
                                     requests=int(truth.sum()),scores=stats)
    return result


def evaluate(pred,gold,nearest,ids,pairs):
    strata = pools(pairs)
    guesses = controls(pred,gold,nearest)
    masks,prior = errors(guesses,gold,ids,pairs)
    colors = dict(all=range(8),training=range(4),unused=range(4,8))
    colors.update({name:[i] for i,name in enumerate(COLORS)})
    groups = {k:{name:group(indices,seq,masks,pairs,prior) for name,seq in colors.items()}
              for k,indices in strata.items()}
    steps = {t:decide(groups,t) for t in STEPS}
    decision = steps["2048"]
    return dict(groups=groups,steps=steps,decision=decision,passed=decision["passed"],
                actors=named(strata,pairs,prior,ids,gold,masks))


def normalization(prior):
    bank,ids,table = [np.load(prior/k,allow_pickle=False) for k in
                      ("train.npy","train_ids.npy","table.npy")]
    require(bank.shape==(2688,768) and ids.shape==(2688,8) and
            table.shape==(np.unique(ids).size,2048),"normalization layout")
    energy = np.square(table,dtype=np.float64).mean(1)
    rms = np.sqrt(energy[np.searchsorted(np.unique(ids),ids)].mean())
    values = dict(mean=bank.mean(0,dtype=np.float64),std=bank.std(0,dtype=np.float64),rms=rms)
    return dict(train_events=2688,pairs=84,colors=8,
                hashes={k:sha256(np.asarray(v,np.float32).tobytes()).hexdigest() for k,v in values.items()})


def sources(e5,prior,prefix,teacher,red,varied,persist,bank,grid):
    model.check(e5)
    require(hashed(prior,F627)==F627 and hashed(prefix,F630)==F630 and
            hashed(teacher,TEACHER)==TEACHER,"F627, F630 or F643 source change")
    proof = load(teacher/"qualification.json")
    original = load(prior/"qualification.json")
    pins = dict(train=proof["train"],teacher=TEACHER,**PINS,persist=PERSIST)
    require(pins==bank["prior"] and hashed(prior,proof["train"])==proof["train"] and
            hashed(prior,original["files"])==original["files"] and
            proof["reader"]==original["reader"]==bank["reader"] and
            original["archive"]["revision"]==bank["revision"]==model.REV and
            bank["reader"]["revision"]==REV and bank["normalization"]==normalization(prior),
            "reader, writer, normalization or archive")
    for name,folder in (("red",red),("varied",varied),("persist",persist)):
        require(digest(folder/"audit.json")==pins[name],(name,"trajectory digest"))
        report = load(folder/"audit.json")
        require(hashed(folder,report["files"])==report["files"],(name,"trajectory files"))
    old = load(persist/"audit.json")
    require(old["pairs"]==[p["names"] for p in grid["pairs"][:8]] and old["colors"]==COLORS and
            old["schedules"]==schedules(*(np.load(k,allow_pickle=False) for k in
                                    (persist/"red.npy",persist/"varied.npy",varied/"schedule.npy"))),
            "training identities or updates")
    folders = dict(Red1024=red,Varied1024=varied,Red2048=persist/"red",Varied2048=persist/"varied")
    states = {}
    for a,folder in folders.items():
        state = torch.load(folder/"final.pt",map_location="cpu",weights_only=True)["model"]
        h = sha256()
        for k,v in sorted(state.items()):
            require(v.dtype==torch.float32 and torch.isfinite(v).all().item(),(a,k,"checkpoint"))
            data = v.contiguous().numpy().tobytes()
            if k in ("mean","std","rms"):
                require(sha256(data).hexdigest()==bank["normalization"]["hashes"][k],
                        (a,k,"scaling changed"))
            h.update(data)
        states[a] = h.hexdigest()
        phase = "initial" if a.endswith("1024") else "final"
        require(states[a]==old["states"][a[:-4].lower()][phase],(a,"state mismatch"))
    require(len(set(states.values()))==4 and states==bank["states"],"checkpoint identities")
    return folders,old


def manifest(out,spec,gate,grid,prior):
    bank = load(out/"bank.json")
    run = load(out/"run.json")
    names = ["grid.json","x.npy","nearest.npy","bank.json","gold.npy","baseline.npz",
             "test.npz","qualification.json"]
    files = hashed(out,names)
    require(bank["spec_sha256"]==digest(spec) and bank["files"]=={k:files[k] for k in names[:3]} and
            gate["files"]=={k:files[k] for k in names[:6]} and run["files"]==files and
            run["reader"]==gate["reader"]==bank["reader"],"frozen artifacts")
    require(load(out/"grid.json")==grid and bank["questions"]==grid["questions"] and
            bank["positions"]==(2688+672)*12 and bank["nearest_dots"]==N*(32+128) and
            bank["fixtures"]==dict(pairs=66,events=2112,requests=4224,batches=66,controls=4) and
            bank["counts"]==dict(actors=12,original=8,new=58,unused=37,outside=21,pilot=9,test=12,
                                 events=N,requests=2*N,train_replay=2688,red=32,varied=128),
            "pair census or cost")
    overlap = {k:len(set(load(prior/(k+"_events.json")))&set(grid["events"][45*32:]))
               for k in ("pilot","test")}
    require(bank["prior_event_overlap"]==overlap,"prior outside-event exposure")
    require(set(run["time"])==set(MODELS) and
            all(0<v<math.inf for v in (*run["time"].values(),bank["seconds"],gate["seconds"])) and
            run["peak"]>0 and bank["peak_bytes"]>0,"time or allocation")
    files["run.json"] = digest(out/"run.json")
    return bank,run,files


def previous(groups,old):
    for a in MODELS:
        anchor, = [r for r in old["history"] if r["step"]==int(a[-4:])]
        records = anchor[a[:-4].lower()]["colors"]
        for color,record in zip(COLORS,records,strict=True):
            scores = groups["original"][color]["scores"]
            capture = scores[a]
            recount = {k:capture[k] for k in ("rows","cells","panels","role_pairs",
                                               "reversal_pairs","ties")}
            recount.update(matches=capture["rows"],collapsed_panels=scores[a+"Fixed"]["panels"])
            require(recount==record["scores"] and
                    record["solved"]==[p for p,c in capture["solved"]],(a,color,"F654 recount"))


def run(qwen,e5,prior,prefix,teacher,red,varied,persist,out,spec):
    torch.set_num_threads(1)
    gate = verify(out,spec)
    grid = cases()
    bank,log,files = manifest(out,spec,gate,grid,prior)
    folders,old = sources(e5,prior,prefix,teacher,red,varied,persist,bank,grid)
    gold,ids,vocab = prompts(qwen,grid,out)
    nearest,checks = vectors(prior,out,grid)
    pred,replay = predictions(out,folders,vocab)
    results = evaluate(pred,gold,nearest,ids,grid["pairs"])
    eligibility(results["groups"],gate)
    previous(results["groups"],old)
    require(hashed(out,files)==files,"capture drift")
    positions = dict(encoder=bank["positions"],student=4*N*2*26,text=N*2*29,
                     embedded_check=N*2*29,empty=2*21,replay=4*512*26)
    cost = dict(positions=positions,requests=dict(text=N*2,student=4*N*2,empty=2,replay=4*512,
                                                    embedded_check=N*2),
                seconds=dict(bank=bank["seconds"],admission=gate["seconds"],test=log["time"]),
                peak_bytes=dict(bank=bank["peak_bytes"],test=log["peak"]),
                nearest_dots=bank["nearest_dots"],
                bytes={f:(out/f).stat().st_size for f in files})
    report = dict(files=files,spec_sha256=digest(spec),reader=log["reader"],prior=bank["prior"],
                  pairs=grid["pairs"],colors=COLORS,states=bank["states"],cost=cost,
                  prior_event_overlap=bank["prior_event_overlap"],controls=checks,replay=replay,**results)
    save(out/"audit.json",report)
    primary = results["groups"]["new"]["unused"]
    print("F660 verified",primary["n"],"panels",flush=True)
    for a in MODELS:
        entry = primary["scores"][a]
        print(a,entry["rows"],"answers",entry["panels"],"panels",flush=True)
    print(report["decision"],flush=True)
    return report


if __name__=="__main__":
    if len(sys.argv)!=11:
        sys.exit("usage: python -m e5_memory.held_audit QWEN E5 PRIOR PREFIX TEACHER RED VARIED PERSIST OUT SPEC")
    run(*map(Path,sys.argv[1:]))
