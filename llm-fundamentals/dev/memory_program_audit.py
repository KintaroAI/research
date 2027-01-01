"""Independent F606 CPU audit. Treat logits and token widths as observations.
Reconstruct proofs by scanning original F603 facts. Use the independent F604
tree only for visit counts. A separate GPU replay checks actual model outputs.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import sys

from memory_choices_audit import depths

TARGETS = [a+"-"+b for a in ("initial","middle","current") for b in ("name","city")]
ARMS = ("examples","definitions","oracle","literal")
LABELS = ({"First":"initial","Middle":"middle","Last":"current"}, {"Name":"name","City":"city"})
# Hash the reconstructed templates in order, before inserting item strings.
PILOT = "185e7a6627883e6a6ebb5f3385a0e0c3957493602c0640d5e9de76048f0b5159"
MAIN = "bc8efbaf6018f9328728b8e25227e305eb63830196e3f5f0a9fd35ca6d12e6b3"
JOURNALS = {"pilot":"2c6c5ca6c328eb0074dd7004472642dd5ad385d7babeef84bdb32a567eff4d2a",
            "run":"3ce56aa73a82382c8038f5295ef0f99fc760419814e238f0ee3532356170158a"}
CASES = {"pilot":"fefe59e2e6f499207fa25dab8345e5d1a02e4465445a0b82136ccf75148a941d",
         "run":"b73243448be9ea52b15103c57cecf4e60c4aab43f381e9a678fc6ce4f48741b0"}


def lines(path):
    return [json.loads(r) for r in path.read_text().splitlines()]


def literal(text):
    words = set(re.findall(r"\w+",text.lower()))
    middle = words.intersection({"between","intermediate","middle","temporarily"}) or any(
        k in text.lower() for k in ("after first","after the first","before second","before the second","then gave"))
    middle = middle or bool(re.search("(got|received).*first", text.lower()))
    initial = words.intersection({"first","start","beginning","earliest","original","originally","initial","initially"})
    initial = initial or bool(re.search("before (both|any)", text.lower()))
    when = "middle" if middle else "initial" if initial else "current"
    return when + ("-city" if words.intersection({"city","town","where","location","visiting"}) else "-name")


def classify(r):
    expected = {"literal":[literal(r["text"])]*2,"oracle":[r["target"]]*2}
    for arm in ("definitions","examples"):
        parts = []
        assert len(r["model"][arm])==4
        for log,labels in zip(r["model"][arm],LABELS*2):
            scores = log["scores"]
            assert len(scores)==len(labels) and all(math.isfinite(x) for x in scores)
            assert type(log["width"]) is int and log["width"]>0 and isinstance(log["raw"],str)
            winners = [k for k,v in zip(labels,scores) if v==max(scores)]
            best = winners[0] if len(winners)==1 else None
            assert log["word"]==best
            if log["raw"] in labels:
                assert log["raw"] == best
            parts.append(labels.get(best))
        expected[arm] = ["-".join(pair) if all(pair) else None for pair in (parts[:2],parts[2:])]
    assert expected == r["decisions"]
    return expected


def programs(rows,items,n):
    assert len(rows)==n*6*len(items)==len({r["text"] for r in rows})
    templates = {t:[] for t in TARGETS}
    lookup, language, wins = {}, defaultdict(Counter), Counter()
    for i,r in enumerate(rows):
        t, w, item = TARGETS[i//(n*len(items))],i//len(items)%n,items[i%len(items)]
        assert (r["target"],r["wording"],r["item"])==(t,w,item)
        if item==items[0]:
            templates[t].append(re.sub(r"\b"+re.escape(item)+r"\b","{item}",r["text"]))
        assert templates[t][w].format(item=item)==r["text"]
        choices = classify(r)
        for arm,(a,b) in choices.items():
            pick = a if a==b else None
            lookup[arm,t,w,item]=pick
            good = pick==t
            wins[arm,t,w]+=good
            for key in (arm,arm+"-"+t):
                language[key].update(n=1, robust=good, normal=a==t, reverse=b==t,
                    time=all(p and p.split("-")[0]==t.split("-")[0] for p in (a,b)),
                    property=all(p and p.split("-")[1]==t.split("-")[1] for p in (a,b)),
                    change=a!=b, tie=None in (a,b))
    assert len(set(sum(templates.values(),[])))==6*n
    if n==2:
        assert sha256(json.dumps(templates,sort_keys=True).encode()).hexdigest()==PILOT
    else:
        bank=Path(__file__).with_name("memory_paraphrases.json").read_bytes()
        assert sha256(bank).hexdigest()==MAIN and json.loads(bank)==templates
    for (arm,t,_),count in wins.items():
        for key in (arm,arm+"-"+t):
            language[key].update(templates=1,perfect=count==len(items))
    diffs = [[wins["examples",t,w]-wins["definitions",t,w] for w in range(n)] for t in TARGETS]
    rng=random.Random(6060)
    draws=sorted(sum(sum(rng.choices(d,k=n)) for d in diffs) for _ in range(5000))
    return lookup,language,[x/len(rows) for x in (sum(map(sum,diffs)),draws[124],draws[-125])]


def trace(book,count,item,case,program,truth=False):
    """Directly read the preceding 12 or 16 events. For truth use sentence order."""
    day,at=book[0][2][0],book[15 if case=="conflict" else 11][1]
    steps,proof=[],[]
    visits=0

    def get(*key):
        nonlocal visits
        visits += count([day,*key],at)
        facts=[]
        for _,s,k,payload,text,_,_ in book:
            if s>at or k!=[day,*key] or (case=="missing" and key[0]=="transfer" and key[-1]=="2"):
                continue
            if truth:
                words=text[:-1].split()
                if key[0]=="transfer":
                    payload=[words[0],words[-1]][::1 if words[-2]=="to" else -1]
                elif key[0]=="contains":
                    payload=[words[1]]
                else:
                    payload=[words[-1]]
            facts.append((s,payload))
        conflict=key[0]=="transfer" and len(facts)>1 and facts[-1][1]!=facts[-2][1]
        steps.append([list(key),"conflict" if conflict else "ok" if facts else "missing"])
        proof.extend(s for s,_ in facts[-2 if conflict else -1:])
        if not facts or conflict:
            raise LookupError(steps[-1][1]+"-"+key[0])
        return facts[-1][1]

    when,what=program.split("-")
    try:
        color,=get("contains",item)
        pair=get("transfer",color,"2" if when=="current" else "1")
        value=pair[0 if when=="initial" else 1]
        if not value:
            raise LookupError("unreadable-role")
        if when=="middle" and get("transfer",color,"2")[0]!=value:
            raise LookupError("disagreement")
        if what=="city":
            value,=get("visit",value)
        status="ok"
    except LookupError as err:
        value,status=None,str(err)
    return dict(steps=steps, proof=proof, answer=value, status=status, visits=visits)


def histories(journal,paths):
    count=depths(journal)
    index={(p["activity"],p["item"],p["condition"]):p for p in paths}
    assert len(index)==len(paths)==len(journal)//16*6
    reference={}
    for offset in range(0,len(journal),16):
        block=journal[offset:offset+16]
        for fact in block[10:12]:
            day,kind,item=fact[2]
            assert day==f"day-{offset//16+1}" and kind=="contains"
            for condition in ("valid","missing","conflict"):
                key=day,item,condition
                p=index[key]
                assert p["at"]==offset+(16 if condition=="conflict" else 12)
                assert p["paths"]=={t:trace(block,count,item,condition,t) for t in TARGETS}
                required={"valid":TARGETS,"missing":TARGETS[4:],"conflict":TARGETS[:2]}[condition]
                for target in required:
                    gold=trace(block,count,item,condition,target,True)
                    assert gold["status"]==("ok" if condition=="valid" else condition+"-transfer")
                    reference[key,target]=gold
    return index,reference


def recount(index,reference,lookup,n):
    cells=defaultdict(Counter)
    empty=dict(steps=[],answer=None,status="none",visits=0)
    for (key,t),gold in reference.items():
        _,item,condition=key
        for arm in ARMS:
            for w in range(n):
                chosen=lookup[arm,t,w,item]
                actual=index[key]["paths"].get(chosen,empty)
                answered=actual["answer"]==gold["answer"] if condition=="valid" else actual["status"]==gold["status"]
                strict=chosen==t and actual==gold
                for cell in (arm+"-"+condition,arm+"-"+condition+"-"+t):
                    cells[cell].update(n=1,strict=strict,answered=answered,lucky=answered and not strict,
                        abstain=actual["answer"] is None,wrong_program=chosen!=t,record_error=chosen==t and not strict,
                        calls=len(actual["steps"]),visits=actual["visits"])
    return cells


def audit(src,out,n):
    assert sha256((src/"journal.jsonl").read_bytes()).hexdigest()==JOURNALS[src.name]
    assert sha256((src/"rows.jsonl").read_bytes()).hexdigest()==CASES[src.name]
    journal=lines(src/"journal.jsonl")
    rows,paths=lines(out/"rows.jsonl"),lines(out/"paths.jsonl")
    items=sorted({key[-1] for _,_,key,*_ in journal if key[1]=="contains"})
    lookup,language,delta=programs(rows,items,n)
    index,reference=histories(journal,paths)
    for case in lines(src/"rows.jsonl"):
        for question in case["questions"]:
            key=case["activity"],question["item"],"valid"
            assert index[key]["at"]==case["at"]
            target="initial-city" if question["ask"]=="city" else question["ask"]+"-name"
            gold=reference[key,target]
            assert (gold["answer"],gold["proof"])==(question["gold"],question["path"])
    scores=dict(language=dict(language),cells=dict(recount(index,reference,lookup,n)),delta=delta)
    assert scores==json.loads((out/"scores.json").read_text())
    r=deepcopy(rows[0])
    p=paths[0]
    choices=p["paths"]["middle-city"]
    bad_scores=[1,1,1] if r["model"]["examples"][0]["word"] else [1,0,0]
    checks=[(r["model"]["examples"][0],"scores",bad_scores),(r["decisions"],"oracle",[None,None]),
            (p,"at",0),(choices,"proof",[]),(choices,"answer","wrong"),(choices,"visits",-1)]
    for obj,key,wrong in checks:
        old,obj[key]=obj[key],wrong
        try:
            if key in ("scores","oracle"):
                classify(r)
            else:
                histories(journal,paths)
        except AssertionError:
            pass
        else:
            raise ValueError("accepted changed "+key)
        finally:
            obj[key]=old
    print(src.name,len(rows),"wording/item inputs,",6*len(paths),"execution paths, scores and intervals matched.",
          len(checks),"corruptions rejected.")


if __name__=="__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled")
    source,output=map(Path,sys.argv[1:])
    for split,k in [("pilot",2),("run",8)]:
        audit(source/split,output/split,k)
