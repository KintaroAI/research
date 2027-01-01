"""F606. Build the reference proof directly from the chronology, never from a predicted program."""
from collections import Counter
from copy import deepcopy

from memory_execute import execute
from memory_choice_cases import literal_store
from memory_program_text import TARGETS, templates, validate, policy, OUTPUTS


def questions(items,pilot):
    bank=templates(pilot)
    for target in TARGETS:
        for i,t in enumerate(bank[target]):
            for item in items:
                yield dict(target=target,wording=i,item=item,text=t.format(item=item))


def trials(records):
    """Each scenario can be replayed under any chosen program."""
    for r in records:
        last_visit={}
        for e in r["events"]:
            if " is in " in e["text"]:
                name,_,_,city=e["text"][:-1].split()
                last_visit[name]=(city,e["stamp"])
        for q in r["questions"]:
            if q["ask"]=="city":
                continue
            time,name=q["ask"],q["gold"]
            item=q["item"]
            city,stamp=last_visit[name]
            common=dict(activity=r["activity"],item=item,at=r["at"])
            for role in ("name","city"):
                target=time+"-"+role
                yield dict(common,target=target,condition="valid",status="ok",
                           gold=name if role=="name" else city,
                           path=q["path"]+([stamp] if role=="city" else []))
                if time=="initial":
                    first=q["path"][1]+8
                    yield dict(common,at=r["at"]+4,target=target,condition="conflict",
                               status="conflict-transfer",gold=None,path=[q["path"][0],first,first+2])
                elif time=="current":
                    yield dict(common,target=target,condition="missing",status="missing-transfer",
                               gold=None,path=[q["path"][0]])


def try_program(store,case,choice):
    return execute(store,case["activity"],case["item"],case["at"],choice,
                   hide_second=case["condition"]=="missing")


def success(case,choice,observed):
    return (choice==case["target"] and observed["answer"]==case["gold"] and
            observed["proof"]==case["path"] and observed["status"]==case["status"])


def setup(records):
    store=literal_store(records)
    counts=Counter()
    for c in trials(records):
        chosen=c["target"]
        a=try_program(store,c,chosen)
        assert success(c,chosen,a)
        counts[c["target"] if c["condition"]=="valid" else c["condition"]] += 1
        if c["condition"]=="valid":
            for flip in (chosen.split("-")[0]+("-city" if chosen.endswith("-name") else "-name"),
                         ("middle" if chosen.startswith("initial") else "initial")+"-"+chosen.split("-")[1]):
                other=try_program(store,c,flip)
                assert other["answer"]!=a["answer"] and not success(c,flip,other)
                counts["negative"] += 1
            assert not success(c,chosen,dict(a,proof=[]))
    for x in questions(["demo"],True):
        for i in (0,1):
            p,q=(policy(x["text"],i,True,rev) for rev in (False,True))
            assert p!=q and sorted(p.rstrip(".").split())==sorted(q.rstrip(".").split())
            counts["order"]+=1
    for damage in ("duplicate","missing"):
        bank=deepcopy(templates(True))
        if damage=="missing":
            bank.pop(TARGETS[0])
        else:
            bank[TARGETS[0]][0]=bank[TARGETS[0]][1]
        try:
            validate(bank,2)
        except ValueError:
            counts["negative"]+=1
        else:
            raise AssertionError("accepted bad templates")
    return counts


def histories(store, records):
    """Save all legal executions by visible item and intervention, not by hidden target.

    Cache only to make scoring and audit inexpensive. Charge the policy for the
    complete path it used on each question. No result goes back to Qwen.
    """
    seen=set()
    for c in trials(records):
        key=(c["activity"],c["item"],c["condition"])
        if key in seen:
            continue
        seen.add(key)
        yield dict(activity=key[0],item=key[1],condition=key[2],at=c["at"],
                   paths={p:try_program(store,c,p) for p in TARGETS})
