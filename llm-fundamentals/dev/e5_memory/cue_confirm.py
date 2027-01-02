"""F665. Select among four frozen candidates using only the known participant.

The gate writes separate input files for the primary check and the controls.
Ranking consumes no target labels. Rejoin F656 answers at the selected address
only after hashing the choices. All reader output is archived, with no model run.
"""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
import unittest

import numpy as np

from . import cue_audit, cue_index, cue_score, cue_search, mixed_cases
from .audit import load, require, save
from .bridge_audit import verify_top
from .campaign import Setup, verify
from .graph_audit import digest


PIN = "2f6b3a4a639c083bfe18236a0b7a0cee812aacb548e25b50a07ff769fc9336eb"
SEED,DRAWS = 665,20000
PRIMARY = ("Confirm","StrictRole","LastMatch","Shift","Pos2","Pos3","Pos4")
OTHER = ("WrongRole","PriorRole","TextRole","Rule4","Rule4Local")
REQUIRED = ("E5","Pos2","Pos3","Pos4","WrongRole","Shift")
ARMS = (*PRIMARY,*OTHER)
READERS = cue_index.READERS


def select(name,candidates,known):
    """The only input to Confirm is a name and four (local ID, known-role winner) pairs."""
    require(len(known)==len(candidates)==len(set(candidates))==4,"four distinct candidates")
    matches = [i for i,v in enumerate(known) if v==name]
    first = matches[0] if matches else 0
    return dict(Confirm=[candidates[first]],StrictRole=[candidates[first]] if matches else [],
                LastMatch=[candidates[matches[-1] if matches else 0]],
                Shift=[candidates[(first+2)%4 if matches else 0]],
                Pos2=[candidates[1]],Pos3=[candidates[2]],Pos4=[candidates[3]])


def controls(name,candidates,other):
    result = {}
    for arm in ("WrongRole","PriorRole","TextRole"):
        result[arm] = select(name,candidates,other[arm])["Confirm"]
    rule = other["rule"]
    result["Rule4"] = [i for i in candidates if i in rule][:1]
    result["Rule4Local"] = [i for i in rule if i in candidates][:1]
    return result


def fixtures():
    ids = [18,7,54,3]
    names = ["Bob","Alice",None,"Alice"]
    trial = select("Alice",ids,names)
    require(trial["Confirm"]==trial["StrictRole"]==[7] and trial["LastMatch"]==[3],
            "first or last of two matches")
    require(trial["Shift"]==[3] and [trial[k][0] for k in ("Pos2","Pos3","Pos4")]==ids[1:],
            "matched shift and position")
    require(select("Bob",ids,names)["Shift"]==[54],"first-position trigger")
    empty = select("Tom",ids,names)
    require(empty["Confirm"]==empty["LastMatch"]==empty["Shift"]==[18] and
            not empty["StrictRole"],"fallback or abstention")
    tie = select("Alice",ids,[None,None,"Alice",None])
    require(tie["Confirm"]==[54] and tie["Shift"]==[18],"tie or wrapping shift")
    other = dict(WrongRole=names[::-1],PriorRole=names,TextRole=[None]*4,rule=[3,18])
    require(controls("Alice",ids,other)==dict(WrongRole=[18],PriorRole=[7],TextRole=[18],
            Rule4=[18],Rule4Local=[3]),"wrong role or grammar tie")
    return 6


class Confirmation(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(fixtures(),6)

    def test_roles(self):
        def known_role(s):
            return 1-cue_index.parse(s)[2]
        self.assertEqual(known_role("Who gave the red box to Sarah?"),1)
        self.assertEqual(known_role("Who received the white box from Alice?"),0)


def sources(mixed,cues):
    previous = cue_search.source(mixed)
    require(digest(cues/"audit.json")==PIN,"F662 audit")
    old = load(cues/"audit.json")
    require(old["passed"] and old["mixed_sha256"]==cue_search.MIXED and
            all(digest(cues/k)==v for k,v in old["files"].items()),"F662 artifacts")
    return previous,old


def responses(mixed,rows,previous):
    """Bind the archived role prompts to F656 token IDs without parsing any transcription."""
    mixed_cases.validate(rows)
    with np.load(mixed/"words.npz",allow_pickle=False) as z:
        tokens = {a:z[a] for a in READERS}
    seen = {}
    for i,row in enumerate(rows):
        address,r = divmod(i,2)
        expected = "Who had the box {} the transfer? Reply with just the person's name."
        require(row["role"]==r and row["address"]["Soft"]==row["address"]["Text"]==address and
                row["suffix"]==expected.format(("before","after")[r]),(i,"source address or suffix"))
        for a in READERS:
            answer,top = row["pred"][a],row["top"][a]
            verify_top(top,answer,(i,a))
            key = (tokens[a][address].tobytes(),row["suffix"])
            require(seen.setdefault(key,(answer,top))==(answer,top),(i,a,"same prompt changed"))
    for a in READERS:
        require(sum(r["pred"][a]==r["gold"] for r in rows)==previous["scores"][a]["rows"],
                (a,"F656 answer counts"))
    return len(seen)


def expose(raw,rows,rankings):
    """Strip identities and labels. The archived E5 order supplies the only color signal."""
    primary,other = [],[]
    for p,pool in enumerate(raw["pools"]):
        visible,controls = [],[]
        for j,text in enumerate(raw["questions"]):
            who,_,asked = cue_index.parse(text)
            top = rankings["E5"][p][j]
            require(len(set(top))==len(top)==4 and all(type(i) is int and 0<=i<64 for i in top),
                    (p,j,"invalid address"))
            def read(reader,role):
                return [rows[2*pool[i]+role]["pred"][reader] for i in top]
            visible.append([who,top,read("Aligned",1-asked)])
            controls.append(dict(WrongRole=read("Aligned",asked),PriorRole=read("Prior",1-asked),
                                 TextRole=read("Text",1-asked),rule=rankings["Aligned"][p][j]))
        primary.append(visible)
        other.append(controls)
    return primary,other


def check(mixed,cues,out,spec):
    start = perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"fresh confirmation folder")
    setup = Setup(out,spec)
    previous,old = sources(mixed,cues)
    raw = load(cues/"archive.json")
    ranks = load(cues/"ranks.json")["rankings"]
    rows = load(mixed/"test.json")["rows"]
    events = load(mixed/"events.json")
    require(raw==cue_index.archives() and events==mixed_cases.events() and
            set(ranks)==set(cue_index.SELECTORS),"pool schedule or event order")
    prompts = responses(mixed,rows,previous)
    x = cue_audit.vectors(mixed/"x.npy",4096)
    q = cue_audit.vectors(cues/"queries.npy",128).astype(float)
    for p,pool in enumerate(raw["pools"]):
        dots = np.einsum("qd,id->qi",q,x[pool].astype(float))
        top = np.argsort(-dots,axis=1,kind="stable")[:,:4]
        require(top.tolist()==ranks["E5"][p],(p,"F662 shortlist"))
    score,panels = cue_score.evaluate(raw,rows,events,ranks)
    require(score==old["scores"] and cue_score.paired(panels)==old["effects"],"F662 scores")
    original = dict(first=score["E5"]["address"],top4=score["E5"]["at4"],
                    **{a:int(panels[a].sum()) for a in ("E5","Aligned","Text")})
    require(original==dict(first=4357,top4=8189,E5=1,Aligned=418,Text=442),"reference controls")
    primary,other = expose(raw,rows,ranks)
    for k,n in dict(archives=len(primary),cues=len(q),requests=len(rows),candidates=len(rows)*4).items():
        setup.passed("frozen",k,n)
    for k,n in original.items():
        setup.passed("original",k,n)
    setup.passed("fixtures","cases",fixtures())
    save(out/"known.json",primary)
    save(out/"controls.json",other)
    setup.finish(("known.json","controls.json"),mixed=cue_search.MIXED,cues=PIN,
                 prompts=prompts,seconds=perf_counter()-start)


def admission(out,spec):
    proof = verify(out,spec)
    require(proof["mixed"]==cue_search.MIXED and proof["cues"]==PIN and
            set(proof["files"])=={"known.json","controls.json"},"admitted archive")
    return dict(proof["files"],**{"qualification.json":digest(out/"qualification.json")})


def rank(mixed,cues,out,spec):
    files = admission(out,spec)
    require(not (out/"ranks.json").exists(),"fresh choices")
    start = perf_counter()
    primary = load(out/"known.json")
    choices = {a:[] for a in ARMS}
    # Compute every primary choice before loading the separate control data.
    for batch in primary:
        rows = [select(*record) for record in batch]
        for a in PRIMARY:
            choices[a].append([r[a] for r in rows])
    elapsed = perf_counter()-start
    for batch,other in zip(primary,load(out/"controls.json"),strict=True):
        rows = [controls(name,ids,info) for (name,ids,_),info in zip(batch,other,strict=True)]
        for a in OTHER:
            choices[a].append([r[a] for r in rows])
    require(all(len(v)==64 and all(len(row)==128 for row in v) for v in choices.values()) and
            all(digest(out/f)==v for f,v in files.items()),"choice coverage or changed inputs")
    save(out/"ranks.json",dict(files=files,rankings=choices,primary_seconds=elapsed,
                              seconds=perf_counter()-start))


def evaluate(raw,rows,events,original,choices):
    """Reuse the F662 scorer without changing its selector list or reference checks."""
    scores,masks = cue_score.evaluate(raw,rows,events,original)
    slots = [k for k in cue_index.SELECTORS if k not in ("E5","Text")]
    for i in range(0,len(ARMS),len(slots)):
        aliases = dict(zip(slots,ARMS[i:i+len(slots)]))
        predictions = dict(original)
        predictions.update({k:choices[a] for k,a in aliases.items()})
        scored,joint = cue_score.evaluate(raw,rows,events,predictions)
        for k,a in aliases.items():
            scores[a],masks[a] = scored[k],joint[k]
    return scores,masks


def paired(panels,seed=SEED):
    """F662 paired resampling with a new seed and Confirm as the reference."""
    rng = np.random.default_rng(seed)
    def draw():
        ids = rng.integers(0,16,(DRAWS,16))
        return np.eye(16,dtype=int)[ids].sum(axis=1)
    left,right = draw(),draw()
    weights = (left[:,:,None]*right[:,None,:]).reshape(DRAWS,256)
    result = {}
    for key,mask in panels.items():
        if key=="Confirm":
            continue
        delta = panels["Confirm"].astype(int)-mask
        samples = weights@delta.reshape(2,256).sum(0)
        result[key] = dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                           net=int(delta.sum()),ci95_pp=np.quantile(samples*100/512,[.025,.975]).tolist())
    return result


def frozen(out,spec):
    files = admission(out,spec)
    ranks = load(out/"ranks.json")
    require(ranks["files"]==files and set(ranks["rankings"])==set(ARMS),"choice inputs")
    files["ranks.json"] = digest(out/"ranks.json")
    return files,ranks["rankings"]


def score(mixed,cues,out,spec):
    files,choices = frozen(out,spec)
    _,old = sources(mixed,cues)
    require(not (out/"summary.json").exists(),"fresh scores")
    scores,masks = evaluate(load(cues/"archive.json"),load(mixed/"test.json")["rows"],
                            load(mixed/"events.json"),load(cues/"ranks.json")["rankings"],choices)
    require(all(scores[k]==v for k,v in old["scores"].items()),"reference changed")
    effects = paired(masks)
    decision = dict(material=effects["E5"]["net"]>=52,
                    positive=all(effects[k]["ci95_pp"][0]>0 for k in REQUIRED))
    require(all(digest(out/k)==v for k,v in files.items()),"edited choices")
    save(out/"summary.json",dict(files=files,scores=scores,effects=effects,decision=decision,
                                 close=int(masks["Confirm"].sum())>=377,
                                 passed=all(decision.values()),seed=SEED,draws=DRAWS))
    print("F665 grounded joint",{k:int(v.sum()) for k,v in masks.items()},decision)


def contrasts(details):
    """Independent recount from membership, preserving the two colors of each actor pair."""
    rng = np.random.default_rng(SEED)
    def frequency():
        return np.eye(16,dtype=np.int16)[rng.integers(0,16,(DRAWS,16))].sum(1)
    a,b = frequency(),frequency()
    ids = {k:set(v["readers"]["Aligned"]["solved"]) for k,v in details.items()}
    selected = ids.pop("Confirm")
    changes,effects = {},{}
    for arm,ref in ids.items():
        net = np.zeros((16,16),np.int64)
        gained,lost = selected-ref,ref-selected
        changes[arm] = dict(gained=sorted(gained),lost=sorted(lost),common=sorted(selected&ref))
        for i in gained|lost:
            net[i//16%16,i%16] += 1 if i in gained else -1
        samples = np.einsum("bi,ij,bj->b",a,net,b)
        effects[arm] = dict(gained=len(gained),lost=len(lost),net=int(net.sum()),
                            ci95_pp=np.quantile(samples*100/512,[.025,.975]).tolist())
    return effects,changes


class Contrasts(unittest.TestCase):
    def test_draws(self):
        masks = {k:np.arange(512)%n==0 for n,k in enumerate(("Confirm","E5","WrongRole"),2)}
        details = {k:dict(readers=dict(Aligned=dict(solved=np.flatnonzero(m).tolist())))
                   for k,m in masks.items()}
        self.assertEqual(contrasts(details)[0],paired(masks))
        alias = dict(masks)
        alias["Aligned"] = alias.pop("Confirm")
        self.assertEqual(paired(masks,seed=cue_index.SEED),cue_score.paired(alias))


def verify_choices(order,keys,predictions,records,original,ranks,visible,controls,tokens):
    """Reconstruct matches on the original archive, before consulting the target."""
    count,by_position,reasons = Counter(),Counter(),Counter()
    checks,final = [],[]
    possible,covered = set(),set()
    corrections,regressions = 0,0
    require(all(len(v)==64 and all(len(b)==128 for b in v) for v in
                (*ranks.values(),visible,controls)),"rank dimensions")
    for p,pool in enumerate(order.tolist()):
        for j,(name,color,r) in enumerate(keys):
            ids = original["E5"][p][j]
            watch = [2*pool[i]+1-r for i in ids]
            checks.extend(watch)
            who = [predictions["Aligned"][k] for k in watch]
            other = dict(WrongRole=[predictions["Aligned"][k^1] for k in watch],
                         PriorRole=[predictions["Prior"][k] for k in watch],
                         TextRole=[predictions["Text"][k] for k in watch],
                         rule=original["Aligned"][p][j])
            require(visible[p][j]==[name,ids,who] and controls[p][j]==other,(p,j,"exposure"))
            matches = who.count(name)
            count[str(matches)] += 1
            position = who.index(name) if matches else 0
            by_position[str(position+1)] += 1
            chosen = ids[position]
            intersection = set(ids)&set(other["rule"])
            expected = dict(Confirm=[chosen],LastMatch=[ids[-1-who[::-1].index(name)]] if matches else ids[:1],
                            StrictRole=[chosen] if matches else [],Shift=[ids[(position+2)%4]] if matches else ids[:1],
                            Pos2=ids[1:2],Pos3=ids[2:3],Pos4=ids[3:],
                            Rule4=sorted(intersection,key=ids.index)[:1],Rule4Local=sorted(intersection)[:1])
            for k in ("WrongRole","PriorRole","TextRole"):
                expected[k] = [ids[other[k].index(name)]] if name in other[k] else ids[:1]
            for k,v in expected.items():
                actual = ranks[k][p][j]
                require(actual==v and all(type(i) is int for i in actual),(p,j,k,"choice"))
            final.append(2*pool[chosen]+r)
            target, = original["Text"][p][j]
            source = pool[target]
            event = records["Text"][source]
            require(cue_audit.cue(event,r)==(name,color,r),(p,j,"oracle"))
            row = 2*source+r
            right = predictions["Aligned"][row]==event[1][r]
            corrections += int(chosen==target!=ids[0])
            regressions += int(ids[0]==target!=chosen)
            if target in ids:
                covered.add(row)
                if right:
                    possible.add(row)
            if target not in ids:
                reasons["absent"] += 1
            elif chosen!=target:
                reasons["earlier_match" if who[ids.index(target)]==name else "known_miss"] += 1
            elif not right:
                reasons["reader_error"] += 1
            else:
                reasons["grounded"] += 1
    def usage(xs):
        prompts = {(tokens[i//2].tobytes(),i%2) for i in set(xs)}
        return dict(logical=len(xs),requests=len(set(xs)),prompts=len(prompts))
    require(len(covered)==8189 and len(checks)==32768 and len(final)==sum(reasons.values())==8192,
            "shortlist or lookup totals")
    work = dict(e5_dots=64*len(final),checks=usage(checks),final=usage(final),combined=usage(checks+final))
    diag = dict(matches=dict(count),positions=dict(by_position),corrections=corrections,
                regressions=regressions,reasons=dict(reasons),
                coverage=dict(rows=len(covered),**cue_audit.counts(covered)),
                ceiling=dict(rows=len(possible),**cue_audit.counts(possible)))
    return work,diag


def audit(mixed,cues,out,spec):
    require(not (out/"audit.json").exists(),"fresh audit")
    files,ranks = frozen(out,spec)
    summary = load(out/"summary.json")
    require(summary["files"]==files and (summary["seed"],summary["draws"])==(SEED,DRAWS),
            "scoring inputs")
    files["summary.json"] = digest(out/"summary.json")
    _,old = sources(mixed,cues)
    order = cue_audit.archives()
    records = {"Text":[cue_audit.parse(t) for t in load(mixed/"events.json")]}
    keys = sorted(cue_audit.balance(order,records["Text"]),key=cue_audit.question)
    require(load(cues/"archive.json")==dict(pools=order.tolist(),questions=list(map(cue_audit.question,keys))),
            "archive or cue alignment")
    rows = load(mixed/"test.json")["rows"]
    predictions = {a:[r["pred"][a] for r in rows] for a in READERS}
    with np.load(mixed/"words.npz",allow_pickle=False) as z:
        tokens = z["Aligned"]
    work,diag = verify_choices(order,keys,predictions,records,load(cues/"ranks.json")["rankings"],
                               ranks,load(out/"known.json"),load(out/"controls.json"),tokens)
    scores,details = dict(old["scores"]),dict(old["details"])
    # First specifies an unindexed selector with at most one returned record.
    for arm in ARMS:
        scores[arm],details[arm] = cue_audit.select("First",order,keys,records,predictions,ranks[arm])
        for a in READERS:
            require(set(details[arm]["readers"][a]["solved"])<=set(details["Text"]["readers"][a]["solved"]),
                    (a,arm,"impossible panel"))
        require(set(details[arm]["readers"]["Aligned"]["solved"])<=set(diag["ceiling"]["solved"]),
                (arm,"outside four candidates"))
    result = scores["Confirm"]
    require(result["address"]==scores["E5"]["address"]+diag["corrections"]-diag["regressions"]
            and result["readers"]["Aligned"]["grounded"]==diag["reasons"].get("grounded",0),
            "correction count or error accounting")
    effects,changes = contrasts(details)
    solved = result["readers"]["Aligned"]["joint"]
    decision = dict(material=solved>=52+scores["E5"]["readers"]["Aligned"]["joint"],
                    positive=min(effects[k]["ci95_pp"][0] for k in REQUIRED)>0)
    verified = dict(scores=scores,effects=effects,decision=decision,passed=all(decision.values()),
                    close=solved>=377)
    for k,v in verified.items():
        require(summary[k]==v,(k,"independent recount"))
    require(all(digest(out/f)==h for f,h in files.items()),"changed confirmation artifacts")
    save(out/"audit.json",dict(files=files,mixed_sha256=cue_search.MIXED,cues_sha256=PIN,
         details=details,changes=changes,work=work,diagnostics=diag,
         seed=SEED,draws=DRAWS,**verified))
    print("F665 verified all choices, source addresses, reader scores and paired effects",decision)


if __name__=="__main__":
    actions = dict(check=check,rank=rank,score=score,audit=audit)
    if len(sys.argv)!=6 or sys.argv[1] not in actions:
        sys.exit("usage: python -m e5_memory.cue_confirm check|rank|score|audit MIXED CUES OUT SPEC")
    actions[sys.argv[1]](*map(Path,sys.argv[2:]))
