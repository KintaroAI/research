"""F662. Reconstruct local archives, cue rankings and paired ownership outcomes on CPU.

Read only frozen inputs and prediction files. Recover the archive design by
solving for the second actor given the first, the color and the direction.
In particular, neither retrieval nor owner scoring needs a learned model here.
"""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from memory_fetch import FILES as QWEN
from . import mixed_audit as prior
from .audit import load, require, save
from .campaign import verify
from .graph_audit import digest
from .model import FILES as E5


SEED,DRAWS = 662,20000
N,COUNT = 4096,8192
CAST = prior.OLD+prior.NEW
COLORS = ("red","white")


def archives():
    """Invert the group equation. The random complementary verb is independent of order."""
    rng = np.random.default_rng(SEED)
    bits = rng.integers(0,2,(2,16,16,2,2))
    pools = []
    for family,version,g in product(range(2),range(2),range(16)):
        ids = []
        for i,c,d in product(range(16),range(2),range(2)):
            j = (i+g+2*c+d)%16
            verb = int(bits[family,i,j,c,d])^version
            ids.append(2048*family+1024*c+64*i+4*j+2*(d^verb)+verb)
        ids.sort()
        rng.shuffle(ids)
        pools.append(ids)
    order = np.array(pools,np.int64)
    require(order.shape==(64,64) and np.array_equal(np.sort(order.ravel()),np.arange(N)),
            "archive partition")
    return order


def parse(text):
    """A strict space-delimited grammar over decoded words. Repeated names are legal."""
    line = text.rstrip("\n")
    if not line.endswith("."):
        return None
    parts = line[:-1].split(" ")
    if len(parts)!=7:
        return None
    x,verb,the,color,box,prep,y = parts
    if (x not in CAST or y not in CAST or the!="the" or box!="box" or
            color not in COLORS or prior.VERBS.get(verb)!=prep):
        return None
    return color,((x,y) if prep=="to" else (y,x))


def question(key):
    name,color,role = key
    verb,prep = (("gave","to"),("received","from"))[role]
    return f"Who {verb} the {color} box {prep} {name}?"


def cue(event,role):
    color,people = event
    return people[1-role],color,role


def balance(order,truth):
    """Every cue has 16 equiprobable answers and exactly one address per archive."""
    counts = defaultdict(Counter)
    keys = set(product(CAST,COLORS,range(2)))
    for pool in order:
        where = {}
        partners = defaultdict(set)
        for address in pool:
            event = truth[address]
            for role in range(2):
                key = cue(event,role)
                answer = event[1][role]
                require(key not in where and key[0]!=answer,"ambiguous text key")
                where[key] = address
                partners[key[0]].add(answer)
                counts[key][answer] += 1
        require(where.keys()==keys and len(partners)==32 and
                all(len(v)==4 for v in partners.values()),"archive cue coverage")
        for (who,color,r),address in where.items():
            require(where[who,color,1-r]!=address and
                    where[who,COLORS[1-COLORS.index(color)],r]!=address,
                    "role or color change without address change")
    require(len(counts)==128 and all(len(v)==16 and set(v.values())=={4}
            for v in counts.values()),"cue-only ambiguity")
    return counts


MIXED = "5aa301d9f5e3a964b3999f4db9ad34525933935f52028214041066ec96fa2664"
READERS = ("Aligned","Prior","Text")
CONTROLS = ("E5","Prior","NoRole","NoColor","Reverse")
SELECTORS = ("Aligned",*CONTROLS,"Text","First")


def manifest(out,spec):
    gate = verify(out,spec)
    require({"archive.json","queries.npy"}<=gate["files"].keys(),"missing qualified inputs")
    files = dict(gate["files"])
    files["qualification.json"] = digest(out/"qualification.json")
    ranks = load(out/"ranks.json")
    require(ranks["files"]==files and ranks["rankings"].keys()==set(SELECTORS),"ranking inputs")
    files["ranks.json"] = digest(out/"ranks.json")
    summary = load(out/"summary.json")
    require(summary["files"]==files and summary["seed"]==SEED and summary["draws"]==DRAWS,
            "scoring inputs")
    files["summary.json"] = digest(out/"summary.json")
    return files,ranks["rankings"],summary


def vectors(path,n):
    x = np.load(path,allow_pickle=False)
    require(x.shape==(n,768) and x.dtype==np.float32 and
            np.all(np.abs(np.linalg.norm(x.astype(float),axis=1)-1)<1.e-5) and
            len({row.tobytes() for row in x})==n,(path,"vector bank"))
    return x


def frozen(qwen,e5,mixed):
    """Recheck F656's unrestricted winners, including tied logits and role prompts."""
    require(digest(mixed/"audit.json")==MIXED,"F656 pin")
    old = load(mixed/"audit.json")
    require(old["passed"] and all(digest(mixed/f)==v for f,v in old["files"].items()),
            "changed F656 inputs")
    require(all(digest(qwen/f)==QWEN[f] for f in ("tokenizer.json","config.json"))
            and all(digest(e5/f)==v for f,v in E5.items()),"changed tokenizer or encoder")
    tok = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    events = load(mixed/"events.json")
    bank = load(mixed/"bank.json")
    with np.load(mixed/"words.npz",allow_pickle=False) as z:
        words = dict(z)
    table = {int(k):s for k,s in bank["tokens"].items()}
    prior.lexicon(words,table,events,tok,bank)
    rows = load(mixed/"test.json")["rows"]
    prior.prompts(rows,load(mixed/"text.json")["rows"],words,events,tok,
                  load(qwen/"config.json")["vocab_size"])
    reports = {}
    for arm,n,joint in (("Text",8160,483),("Aligned",8095,442),("Prior",7478,213),
                        ("Reversed",2082,0),("ReverseText",None,None)):
        won = {i for i,r in enumerate(rows) if r["pred"][arm]==r["gold"]}
        total = counts(won)
        base = old["scores"][arm]
        require(total["panels"]==base["panels"] and total["joint"]==base["joint"]
                and total["solved"]==base["solved"] and len(won)==base["rows"] and
                (n is None or (len(won),total["joint"])==(n,joint)),(arm,"F656 baseline"))
        reports[arm] = dict(correct=len(won),**total)
    records = {arm:[parse("".join(table[t] for t in ids)) for ids in words[arm]] for arm in READERS}
    require(records["Text"]==list(map(parse,events)) and None not in records["Text"] and
            all(row["gold"]==records["Text"][i//2][1][i%2] for i,row in enumerate(rows)),
            "text grammar or gold role")
    predictions = {a:[r["pred"][a] for r in rows] for a in READERS}
    return records,predictions,reports,vectors(mixed/"x.npy",N)


def counts(hits):
    """A joint panel is the same pair and color solved in both wording families."""
    family = Counter(j//8 for j in hits)
    full = {i for i,n in family.items() if n==8}
    solved = [i for i in range(512) if i in full and i+512 in full]
    return dict(panels=len(full),joint=len(solved),solved=solved)


def schedule(out,e5,truth):
    order = archives()
    choices = balance(order,truth)
    archive = load(out/"archive.json")
    keys = sorted(choices,key=question)
    texts = [question(k) for k in keys]
    require(archive["pools"]==order.tolist() and archive["questions"]==texts and
            len(set(texts))==128,"shuffled membership or cue text")
    tok = Tokenizer.from_file(str(e5/"tokenizer.json"))
    parts = [tok.encode("query: "+s).ids for s in texts]
    prefix = tok.encode("query: ",add_special_tokens=False).ids
    require(len(set(map(tuple,parts)))==128 and all(ids==[tok.token_to_id("[CLS]")]+prefix+
            tok.encode(s,add_special_tokens=False).ids+[tok.token_to_id("[SEP]")]
            for ids,s in zip(parts,texts,strict=True)),"E5 input prefix")
    return order,keys,vectors(out/"queries.npy",128)


def matches(event,key,arm):
    """An independent scan of decoded events. Each address can be offered at most once."""
    if event is None:
        return False
    name,color,role = key
    stored,owners = event
    if arm!="NoColor" and stored!=color:
        return False
    if arm=="NoRole":
        return name in owners
    known = role if arm=="Reverse" else 1-role
    return owners[known]==name


def replay(order,keys,records,x,queries,ranks):
    """Verify the entire posting, not just its first local address."""
    require(all(isinstance(rows,list) and len(rows)==64 and all(
            isinstance(row,list) and len(row)==128 and all(isinstance(ids,list) and
            all(type(i) is int and 0<=i<64 for i in ids) for ids in row) for row in rows)
            for rows in ranks.values()),"missing or invalid local rankings")
    qs = queries.astype(float)
    margins = []
    for p,pool in enumerate(order):
        sims = np.einsum("qd,kd->qk",qs,x[pool].astype(float))
        by_score = np.argsort(-sims,axis=1,kind="stable")
        best = np.take_along_axis(sims,by_score[:,:5],axis=1)
        margins.extend((best[:,3]-best[:,4]).tolist())
        require(by_score[:,:4].tolist()==ranks["E5"][p] and ranks["First"][p]==[[0]]*128,
                (p,"exhaustive top four or first address"))
        for arm in ("Aligned","Prior","Text","Reverse","NoRole","NoColor"):
            data = records[arm if arm in READERS else "Aligned"]
            local = [data[i] for i in pool]
            for j,key in enumerate(keys):
                valid = [i for i,event in enumerate(local) if matches(event,key,arm)]
                require(valid==ranks[arm][p][j],(p,j,arm,"posting order or contents"))
                if arm=="Text":
                    require(len(valid)==1 and not matches(local[valid[0]],key,"Reverse"),
                            (p,j,"true or reversed key"))
    return dict(comparisons=64*COUNT,cutoff_ties=margins.count(0.),minimum_gap=min(margins))


def select(arm,order,keys,records,predictions,ranks):
    """Walk F656 source requests. Use the query role at the chosen address even on misses."""
    lookup = {k:i for i,k in enumerate(keys)}
    located,seen,hit = set(),set(),{r:set() for r in READERS}
    exposed = set()
    tied = Counter()
    sizes = Counter()
    postings = {}
    indexed = arm not in ("E5","First")
    for p,pool in enumerate(order.tolist()):
        for local,source in enumerate(pool):
            event = records["Text"][source]
            for role in (0,1):
                row = 2*source+role
                key = cue(event,role)
                j = lookup[key]
                choices = ranks[p][j]
                seen.add((p,j))
                sizes[len(choices)] += 1
                if indexed:
                    who,color,r = key
                    stamp = (p,who,None if arm=="NoColor" else color,None if arm=="NoRole" else r)
                    require(postings.setdefault(stamp,choices)==choices,(arm,"inconsistent key"))
                if local in choices[:4]:
                    exposed.add(row)
                if not choices:
                    continue
                pos = 2*pool[choices[0]]+role
                if pos==row:
                    located.add(row)
                for reader in READERS:
                    guess = predictions[reader][pos]
                    if guess is None:
                        tied[reader] += 1
                    elif guess==event[1][role]:
                        hit[reader].add(row)
    require(len(seen)==COUNT and located<=exposed,(arm,"question coverage"))
    score = dict(address=len(located),at4=len(exposed),empty=sizes[0],
                 ambiguous=COUNT-sizes[0]-sizes[1] if indexed else 0,
                 visited=64*COUNT if arm=="E5" else sum(k*n for k,n in sizes.items()),readers={})
    info = dict(address=counts(located),returned={str(k):v for k,v in sorted(sizes.items())},
                readers={})
    if indexed:
        data = records[arm if arm in READERS else "Aligned"]
        info["index"] = dict(keys=len(postings),nonempty=sum(bool(v) for v in postings.values()),
                             ambiguous=sum(len(v)>1 for v in postings.values()),
                             postings=sum(map(len,postings.values())),malformed=data.count(None),
                             repeated=sum(v is not None and v[1][0]==v[1][1] for v in data))
    for reader in READERS:
        answered = hit[reader]
        grounded = located&answered
        full = counts(grounded)
        score["readers"][reader] = dict(correct=len(answered),grounded=len(grounded),
                                        panels=full["panels"],joint=full["joint"])
        info["readers"][reader] = dict(solved=full["solved"],answer_only=counts(answered),
                                       wrong_address_correct=len(answered-located),
                                       right_address_wrong=len(located-answered),ties=tied[reader])
    return score,info


def contrasts(details):
    """Same actor draws for every contrast. Count each color of a sampled pair once."""
    rng = np.random.default_rng(SEED)
    def frequencies():
        ids = rng.integers(0,16,(DRAWS,16))
        return np.eye(16,dtype=np.int16)[ids].sum(1)
    left,right = frequencies(),frequencies()
    solved = {a:set(v["readers"]["Aligned"]["solved"]) for a,v in details.items()}
    primary = solved["Aligned"]
    effects = {}
    for arm,ref in solved.items():
        if arm=="Aligned":
            continue
        gain,loss = primary-ref,ref-primary
        net = np.zeros((16,16),np.int64)
        for i in gain|loss:
            net[(i//16)%16,i%16] += 1 if i in gain else -1
        samples = np.einsum("bi,ij,bj->b",left,net,right)
        effects[arm] = dict(gained=len(gain),lost=len(loss),net=int(net.sum()),
                            ci95_pp=np.quantile(samples*100/512,[.025,.975]).tolist())
    return effects


def evaluate(order,keys,records,predictions,ranks,original):
    scores,details = {},{}
    for arm in SELECTORS:
        scores[arm],details[arm] = select(arm,order,keys,records,predictions,ranks[arm])
        for r in READERS:
            require(set(details[arm]["readers"][r]["solved"])<=set(original[r]["solved"]),
                    (arm,r,"grounded panels must be correct at the supplied address"))
    require(scores["Text"]["address"]==COUNT and scores["First"]["address"]==128 and
            all(details["Text"]["readers"][r]["solved"]==original[r]["solved"] and
                scores["Text"]["readers"][r]["correct"]==original[r]["correct"]
                for r in READERS),"supplied address or first-row control")
    effects = contrasts(details)
    decision = dict(retained=scores["Aligned"]["readers"]["Aligned"]["joint"]>=398,
                    positive=all(effects[a]["ci95_pp"][0]>0 for a in CONTROLS))
    return dict(scores=scores,effects=effects,decision=decision,passed=all(decision.values())),details


def run(qwen,e5,mixed,out,spec):
    files,ranks,summary = manifest(out,spec)
    records,predictions,original,x = frozen(qwen,e5,mixed)
    order,keys,q = schedule(out,e5,records["Text"])
    scan = replay(order,keys,records,x,q,ranks)
    result,details = evaluate(order,keys,records,predictions,ranks,original)
    for k,item in result.items():
        require(summary[k]==item,(k,"independent recount"))
    require(all(digest(out/f)==v for f,v in files.items()),"changed cue evidence")
    save(out/"audit.json",dict(files=files,mixed_sha256=MIXED,seed=SEED,draws=DRAWS,
         original=original,details=details,scan=scan,**result))
    print("F662 verified 8,192 requests, 64 archives and all paired effects",result["decision"])


if __name__=="__main__":
    if len(sys.argv)!=6:
        sys.exit("usage: python -m e5_memory.cue_audit QWEN E5 MIXED OUT SPEC")
    run(*map(Path,sys.argv[1:]))
