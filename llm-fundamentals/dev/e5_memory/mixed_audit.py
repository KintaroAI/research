"""F656 CPU recount of two-cast ownership, interventions and paired panels.

Use the frozen token banks and saved unrestricted top two. Recover each owner
from the preposition, independent of the production address and scoring code.
"""
from collections import Counter
from itertools import product
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from memory_boxes import PEOPLE as OLD
from memory_fetch import FILES, REV
from .audit import load, require, save
from .bridge_audit import verify_request, verify_top
from .campaign import verify
from .drift_audit import ACTORS as NEW
from .graph_audit import digest
from .identity_audit import vocabulary
from .model import FILES as E5


N = 4096
SEED, DRAWS = 656, 20000
ACTORS = [0,6]
OTHER = [1,2,3,4,5,7]
DIRECT = ("Text","Empty","ReverseText")
METHODS = ("Prior","Aligned","Deranged","Reversed","Swap","OracleNames")
PATHS = {m+s:(m,s or "Soft") for m in METHODS for s in ("","Fixed","Unrelated")}
ARMS = (*DIRECT,*PATHS)
COMPARATORS = ("Prior","Deranged","Reversed","Swap","AlignedFixed","AlignedUnrelated")
VERBS = {"gave":"to","received":"from","handed":"to","took":"from"}


def archive(prior,incoming,events):
    """Both positions are individually familiar. Each mixed pair is unseen."""
    pairs = set()
    for folder,cast,groups in ((prior,OLD,("",)),(incoming,NEW,("names_","verbs_","new_"))):
        files = ["train_events.json",*(g+s+"_events.json" for g in groups for s in ("pilot","test"))]
        for name in files:
            examples = load(folder/name)
            actors = [s.removesuffix(".").split()[::6] for s in examples]
            if name=="train_events.json":
                require(len(examples)==2688 and all(set(col)==set(cast) for col in zip(*actors,strict=True)),
                        (folder,"actor coverage in training"))
            pairs.update(map(frozenset,actors))
    expected = {frozenset((a,b)) for a,b in product(OLD,NEW)}
    observed = {frozenset(s.removesuffix(".").split()[::6]) for s in events}
    require(observed==expected and len(expected)==256 and not expected&pairs,"mixed pair novelty")


def lexicon(banks,table,events,tok,bank):
    ordinary = {str(k):tok.decode([k],skip_special_tokens=False) for k in table}
    require(bank["tokens"]==ordinary and len(table)==81,"word table")
    require(banks.keys()=={"Text","Small",*METHODS},"bank coverage")
    truth = banks["Text"]
    for a,ids in banks.items():
        require(ids.shape==(N,8) and ids.dtype==np.int64 and set(ids.ravel())<=table.keys() and
                np.all(ids[:,[2,4,7]]==[279,3745,624]),(a,"ordinary IDs or constant positions"))
        if a!="Text":
            require(np.array_equal(ids[:,OTHER],banks["Prior"][:,OTHER]),(a,"action changed"))
    require(len(events)==len(set(events))==N and
            np.array_equal(truth,[tok.encode(s+"\n",add_special_tokens=False).ids for s in events]),
            "true sentences")
    require(np.array_equal(banks["OracleNames"][:,ACTORS],truth[:,ACTORS]) and
            np.array_equal(banks["Swap"][:,ACTORS],banks["Aligned"][np.arange(N)^544][:,ACTORS]),
            "actor interventions")
    changed = np.argwhere(banks["Small"][:,ACTORS]!=banks["Aligned"][:,ACTORS])
    compact = bank["compact"]
    require(compact["slots"]==2*N and compact["changed"]==len(changed) and
            compact["changed_events"]==len(set(changed[:,0])) and
            compact["comparisons"]==compact["within_bound"]==2*N*81,"folded changes")
    for (i,j),row in zip(changed,compact["changes"],strict=True):
        p = ACTORS[j]
        require((row["address"],row["position"],row["aligned"],row["small"])==
                (i,p,banks["Aligned"][i,p],banks["Small"][i,p]) and
                row["runner"] in table and row["runner"]!=row["small"] and 0<=row["margin"]<np.inf,
                (i,p,"folded diagnostic"))
    require(bank["min_gaps"].keys()=={"Prior","Aligned","Deranged","Reversed"} and
            all(0<x<np.inf for x in bank["min_gaps"].values()),"token selection margins")
    return {int(k):v.strip() for k,v in ordinary.items()}


def words(ids,truth,tokens):
    verb,prep = ([tokens[t] for t in ids[:,j]] for j in (1,5))
    direction = [VERBS.get(w) for w in verb]
    actual = [tokens[t] for t in truth[:,5]]
    matches = ids==truth
    counts = Counter(row.tobytes() for row in ids)
    report = dict(actors=int(matches[:,ACTORS].all(1).sum()),
                  direction=sum(d==s for d,s in zip(direction,actual,strict=True)),
                  preposition=int(matches[:,5].sum()),verb=int(matches[:,1].sum()),
                  inconsistent=sum(d!=s for d,s in zip(direction,prep,strict=True)),
                  exact=int(matches.all(1).sum()),collisions=sum(k*(k-1)//2 for k in counts.values()))
    for key,pos in (("first",0),("second",6)):
        correct = truth[matches[:,pos],pos]
        report[key] = [sum(tokens[t] in cast for t in correct) for cast in (OLD,NEW)]
    return report


def identity_changes(banks,tokens):
    report = {}
    for arm,ids in banks.items():
        both = ids[:,ACTORS]
        item = report[arm] = dict(
            exact_actor_order_reversed=int((both==banks["Text"][np.arange(N)^2][:,ACTORS]).all(1).sum()),
            repeated_name=sum(tokens[a]==tokens[b] and tokens[a] in OLD+NEW for a,b in both),
            distinct_events=len({row.tobytes() for row in ids}),
            color=int((ids[:,3]==banks["Text"][:,3]).sum()))
        for ref in ("Aligned","Prior"):
            different = (both!=banks[ref][:,ACTORS]).sum(1)
            item[ref] = np.bincount(different,minlength=3).tolist()
    return report


def collisions(banks,rows,counts):
    """Count identical eight-token inputs before appending either question.

    The two role prompts are distinct and repeated for every event. Addresses
    here name the source requests, including those mapped to a donor.
    """
    data,indices,report = {},{},{}
    for a in ARMS:
        name,source = ("Text",a) if a in DIRECT else PATHS[a]
        ids = [r["address"][source] for r in rows[::2]]
        data[a] = [b"" if i is None else banks[name][i].tobytes() for i in ids]
        first = indices[a] = {}
        examples = []
        for i,key in enumerate(data[a]):
            j = first.setdefault(key,i)
            if j!=i and len(examples)<5:
                examples.append([j,i])
        frequency = Counter(data[a])
        require(counts[a]==2*len(frequency),(a,"distinct inputs by role"))
        report[a] = dict(distinct=len(frequency),pairs=sum(k*(k-1)//2 for k in frequency.values()),
                         largest=max(frequency.values()),examples=examples,overlap={})
    for a,b in product(ARMS,repeat=2):
        if a==b:
            continue
        common = indices[a].keys()&indices[b].keys()
        first = min(common,key=indices[a].get) if common else None
        report[a]["overlap"][b] = dict(
            shared=len(common),same_address=sum(x==y for x,y in zip(data[a],data[b],strict=True)),
            example=None if first is None else [indices[a][first],indices[b][first]])
    return report


def requests(events):
    index = {v:i for i,v in enumerate(events)}
    for i,s in enumerate(events):
        left,verb,the,color,box,prep,right = s.removesuffix(".").split()
        order = int(left in NEW)
        direction = int(prep=="from")
        first,second = (left,right) if not order else (right,left)
        family = int(verb in ("handed","took"))
        require(s.endswith(".") and the=="the" and box=="box" and prep==VERBS[verb] and
                (first,second,color,family,order,direction)==
                (OLD[i//64%16],NEW[i//4%16],("red","white")[i//1024%2],i//2048,i//2%2,i%2),
                (i,"event order"))
        middle = f" {verb} the {color} box {prep} "
        donor = OLD[(OLD.index(first)+8)%16],NEW[(NEW.index(second)+8)%16]
        opposite = index[right+middle+left+"."]
        fixed = index[first+middle+second+"."]
        unrelated = index[donor[order]+middle+donor[1-order]+"."]
        require((opposite,fixed,unrelated)==(i^2,i&~2,i^544),(i,"addresses"))
        addresses = dict(Text=i,Empty=None,ReverseText=opposite,Soft=i,Reverse=opposite,
                         Fixed=fixed,Unrelated=unrelated,Constant=0,Nearest=i)
        owners = (left,right) if prep=="to" else (right,left)
        for role,when in enumerate(("before","after")):
            suffix = f"Who had the box {when} the transfer? Reply with just the person's name."
            yield (i//4,order,direction,role,0,0),s,suffix,owners[role],addresses


def prompts(rows,base,banks,events,tok,vocab):
    require(len(rows)==len(base)==2*N and
            Counter(r["gold"] for r in rows)==Counter(dict.fromkeys(OLD+NEW,256)),"actor balance")
    start,end = "<|im_start|>user\n","<|im_end|>\n<|im_start|>assistant\n"
    def encode(s):
        return tok.encode(s,add_special_tokens=False).ids
    head = encode(start)
    require(all(len(encode(w))==1 for w in OLD+NEW),"single-token answers")
    payloads = {a:[row.tobytes() for row in ids] for a,ids in banks.items()}
    unique = {a:set() for a in ARMS}
    shared,strings = {},{}
    for j,(row,prior,spec) in enumerate(zip(rows,base,requests(events),strict=True)):
        verify_request(row,spec,j)
        _,event,suffix,_,addr = spec
        full = encode(start+event+"\n"+suffix+end)
        require(len(full)==32 and len(head)+len(encode(suffix+end))==24 and
                full==head+banks["Text"][j//2].tolist()+encode(suffix+end),(j,"token seam"))
        require(prior.keys()==row.keys() and
                all(row[k]==prior[k] for k in row if k not in ("pred","top")) and
                all(prior[k].keys()==set(DIRECT) and row[k].keys()==set(ARMS) and
                    all(row[k][a]==prior[k][a] for a in DIRECT) and
                    row[k]["ReverseText"]==rows[j^4][k]["Text"] for k in ("pred","top")),
                (j,"frozen rows or opposite-order answers"))
        for arm in ARMS:
            bank,source = ("Text",arm) if arm in DIRECT else PATHS[arm]
            index = addr[source]
            key = (None if index is None else payloads[bank][index],suffix)
            value = pred,top = row["pred"][arm],row["top"][arm]
            winner = verify_top(top,pred,(j,arm))
            require(max(top[0])<vocab and all(type(x) is float and float(np.float32(x))==x
                    for x in top[1]),(j,arm,"vocabulary or logit precision"))
            if pred is not None:
                if winner not in strings:
                    strings[winner] = tok.decode([winner],skip_special_tokens=False)
                require(pred==strings[winner],(j,arm,"winner"))
            unique[arm].add(key)
            require(shared.setdefault(key,value)==value,(j,arm,"duplicate prompt drift"))
    counts = {k:len(v) for k,v in unique.items()}
    require(counts["Text"]==counts["ReverseText"]==8192 and counts["Empty"]==2,"prompt counts")
    return counts,len(shared)


def measures(rows,arm):
    """All source requests differ. Distinct actual model prompts are counted separately."""
    ok = [r["pred"][arm]==r["gold"] for r in rows]
    panels = {i for i in range(len(rows)//8) if all(ok[8*i:8*i+8])}
    hits = [r for r,won in zip(rows,ok,strict=True) if won]
    result = dict(n=len(rows),rows=len(hits),panels=len(panels),
                  role=[sum(r["role"]==v for r in hits) for v in (0,1)],
                  verb=[sum(r["verb"]==v for r in hits) for v in (0,1)],
                  reversal_pairs=sum(ok[j] and ok[j+4] for j in range(len(ok)) if not j&4),
                  distinct_panels=len(rows)//8,distinct_complete=len(panels),
                  distinct_prompts=len(rows),distinct_rows=len(hits),
                  by_cast=[sum(r["gold"] in cast for r in hits) for cast in (OLD,NEW)],
                  ties=sum(r["pred"][arm] is None for r in rows))
    return result,panels


def scores(rows):
    reports,solved,retained = {},{},{}
    for a in ARMS:
        item,complete = measures(rows,a)
        family = [measures(rows[i:i+N],a) for i in (0,N)]
        joint = family[0][1]&family[1][1]
        require(len(complete)==sum(len(ids) for _,ids in family),(a,"family panels"))
        solved[a] = [ids for _,ids in family]+[joint]
        retained[a] = [sorted(t&x) for t,x in zip(solved["Text"],solved[a],strict=True)]
        pairs = {p for p in joint if p<256 and p+256 in joint}
        reports[a] = dict(item,families=[s for s,_ in family],joint=len(joint),
                          both_colors=len(pairs),solved=sorted(joint),retained=list(map(len,retained[a])))
    return reports,solved,retained


def admission(text,qualification,results,timing):
    require(text["qualified"] is True and text["eligibility"]==qualification["eligibility"] and
            text["eligibility"]["joint"]==results["Text"]["joint"]>=256,"text eligibility")
    for a in DIRECT:
        require(all(results[a][k]==v for k,v in text["scores"][a].items()) and
                timing[a]==text["timing"][a],(a,"text baseline"))
    for j,key in enumerate(("original","incoming")):
        stats = {a:results[a]["families"][j] for a in DIRECT}
        t,e = stats["Text"],stats["Empty"]
        require(20*t["rows"]>=17*N and 8*min(t["role"]+t["verb"]+t["by_cast"])>=3*N and
                20*t["reversal_pairs"]>=7*N and t["panels"]>=256 and
                2*e["rows"]<=N and e["panels"]==0 and
                text["eligibility"][key]==dict(scores=stats,reverse=True,empty=True,passed=True),
                (key,"text gate"))
    require(timing.keys()=={*DIRECT,*METHODS} and all(
            0<item["seconds"]<np.inf and item["positions"]==(24 if k=="Empty" else 32)
            for k,item in timing.items()),"reader coverage or timing")


def contrasts(solved):
    """Resample old and incoming actors independently, always with both colors."""
    rng = np.random.default_rng(SEED)
    left,right = (rng.multinomial(16,[1/16]*16,DRAWS) for _ in range(2))
    aligned = solved["Aligned"][2]
    result = {}
    for arm in (*COMPARATORS,"Text","OracleNames"):
        ref = solved[arm][2]
        table = np.zeros((16,16),np.int64)
        item = result[arm] = {}
        for k,ids,sign in (("gained",aligned-ref,1),("lost",ref-aligned,-1),("retained",aligned&ref,0)):
            item[k],item[k+"_ids"] = len(ids),sorted(ids)
            for p in ids:
                table[p//16%16,p%16] += sign
        samples = np.einsum("ik,ij,kj->i",left,right,table)/512
        item["diff"] = dict(point=int(table.sum())/512,ci95=np.percentile(samples,[2.5,97.5]).tolist())
    return result


def actors(rows,solved):
    result = {a:{} for a in ARMS}
    for name in OLD+NEW:
        ids = [j for j,r in enumerate(rows) if r["gold"]==name]
        panels = {(j//8)%512 for j in ids}
        require(len(ids)==256 and len(panels)==32,(name,"actor denominator"))
        for a in ARMS:
            hits = [j for j in ids if rows[j]["pred"][a]==name]
            result[a][name] = dict(n=len(ids),correct=len(hits),panels=len(panels),
                                   joint=len(solved[a][2]&panels),
                                   family_correct=[sum(j//N==k for j in hits) for k in (0,1)],
                                   role_correct=[sum(rows[j]["role"]==k for j in hits) for k in (0,1)])
    return result


def substitutions(rows):
    """Change one actor at a time. Ties never count as correct answers or flips."""
    grid = np.arange(len(rows)).reshape(2,2,16,16,2,2,2)
    # Each grid axis is family, color, old, new, order, direction, then role.
    left,right = np.triu_indices(16,k=1)
    gold = np.array([r["gold"] for r in rows],dtype=object)
    result = {a:{} for a in ARMS}
    for axis,cast in ((2,"old"),(3,"new")):
        i,j = (np.take(grid,p,axis=axis).ravel() for p in (left,right))
        change = gold[i]!=gold[j]
        require(change.sum()==(~change).sum()==30720 and
                np.all((j-i)%8==0),(cast,"actor substitutions"))
        for arm in ARMS:
            pred = np.array([r["pred"][arm] for r in rows],dtype=object)
            both = (pred[i]==gold[i])&(pred[j]==gold[j])
            ties = np.array([v is None for v in pred])
            blocked = ties[i]|ties[j]
            flips = (pred[i]!=pred[j])&~blocked
            require(np.all(~both|(flips==change)),(cast,arm,"pair scoring"))
            result[arm][cast] = {
                k:dict(n=int(mask.sum()),both_correct=int((mask&both).sum()),
                       prediction_changes=int((mask&flips).sum()),ties=int((mask&blocked).sum()))
                for k,mask in (("changed",change),("same",~change))}
    return result


def verdict(results,words,effects):
    current,text = results["Aligned"],results["Text"]
    target = [x["panels"] for x in text["families"]]+[text["joint"]]
    transfer = (min(s["rows"] for s in current["families"])>=.7*N and
                all(2*r>=t for r,t in zip(current["retained"],target,strict=True)))
    improved = (words["Aligned"]["actors"]>words["Prior"]["actors"] and
                min(effects[k]["diff"]["ci95"][0] for k in COMPARATORS)>0)
    return dict(transfer=transfer,improved=improved,passed=transfer and improved)


def run(prior,incoming,moments,cert,identity,folded,qwen,e5,out,spec):
    from . import mixed_bank
    proof = verify(out,spec)
    bank = mixed_bank.verify(out,spec)
    info = mixed_bank.sources(prior,incoming,moments,cert,identity,folded)
    require(all(info[k]==bank[k]==proof[k] for k in ("reader","pins")) and
            proof["reader"]["revision"]==REV and proof["checks"]==bank["checks"] and
            set(proof["files"])=={"bank.json","events.json","words.npz","x.npy","text.json"} and
            all(proof["replay"][a]["rows"]==1024 for a in ("Prior","Aligned")),"qualified sources")
    require(all(digest(qwen/k)==FILES[k] for k in ("tokenizer.json","config.json")) and
            all(digest(e5/k)==h for k,h in E5.items()),"Qwen tokenizer or E5 drift")
    tok = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    vocab = load(qwen/"config.json")["vocab_size"]
    table = vocabulary(prior,incoming,identity)
    events = load(out/"events.json")
    archive(prior,incoming,events)
    x = np.load(out/"x.npy",allow_pickle=False)
    require(x.shape==(N,768) and x.dtype==np.float32 and x.nbytes==12582912 and
            np.all(np.abs(np.linalg.norm(x.astype(float),axis=1)-1)<1.e-5) and
            len({r.tobytes() for r in x})==N,"written records")
    with np.load(out/"words.npz",allow_pickle=False) as data:
        banks = dict(data)
    tokens = lexicon(banks,table,events,tok,bank)
    mapping = {a:words(b,banks["Text"],tokens) for a,b in banks.items()}
    changed = identity_changes(banks,tokens)
    require(bank["same_actors"]=={k:changed[k]["Aligned"][0] for k in ("Deranged","Reversed","Swap")},
            "unchanged interventions")
    text,test = load(out/"text.json"),load(out/"test.json")
    rows = test["rows"]
    counts,distinct = prompts(rows,text["rows"],banks,events,tok,vocab)
    results,solved,retained = scores(rows)
    admission(text,proof,results,test["timing"])
    effects = contrasts(solved)
    decision = verdict(results,mapping,effects)
    for k,v in (("prompts",counts),("words",mapping),("scores",results),("effects",effects),
                ("decision",decision),("passed",decision["passed"]),("seed",SEED),("draws",DRAWS)):
        require(test[k]==v,(k,"independent recount"))
    files = dict(proof["files"])
    files.update({k:digest(out/k) for k in ("qualification.json","test.json")})
    save(out/"audit.json",dict(files=files,seed=SEED,draws=DRAWS,decision=decision,passed=decision["passed"],
                               scores=results,effects=effects,words=mapping,prompts=counts,distinct_prompts=distinct,
                               solved_ids={k:list(map(sorted,v)) for k,v in solved.items()},retained_ids=retained,
                               actors=actors(rows,solved),substitutions=substitutions(rows),
                               collisions=collisions(banks,rows,counts),identity_changes=changed))
    print("F656 verified mixed actors, prompts, top two, paired panels and substitutions",decision)


if __name__=="__main__":
    if len(sys.argv)!=11:
        sys.exit("usage: python -m e5_memory.mixed_audit PRIOR INCOMING MOMENTS CERT IDENTITY FOLDED QWEN E5 OUT SPEC")
    run(*map(Path,sys.argv[1:]))
