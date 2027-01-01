"""F610 CPU verification. Reconstruct the exact question and its evidence without the router."""
from __future__ import annotations

from collections import defaultdict
import re

from reading_audit import lines, prediction
from reading_note_audit import encode, question, sha, wrapper


def lookup(visits, name, at, pair, swap):
    record = max((r for r in visits if r["time"] <= at and r["name"] == name), key=lambda r:r["time"])
    if swap:
        partner = next(w for w in pair if w != name)
        record = dict(record, city=lookup(visits,partner,at,pair,False)["city"])
    return record


def valid(source,expected,visit,current):
    return source == expected and visit is not None and all(visit[k]==current[k] for k in ("time","name","city"))


def damaged(source,visit):
    assert valid(source,source,visit,visit)
    assert not valid(source+1,source,visit,visit)
    for key in ("time","name","city"):
        assert not valid(source,source,dict(visit,**{key:None}),visit)


def assignment(q,r):
    choices = {"oracle":q["stamp"], "stale":q["stamp"],
               "hint":r["hint"]["picks"]["open4"], "global":r["global"]["picks"]["open4"]}
    if r["stage"] == "final":
        choices.update(wide=r["wide"]["picks"]["open4"],recent=r["recent"],wrong=r["wrong"])
        for name in ("hint","global","wide"):
            choices[name+"_all"] = r[name]["picks"]["source"]
    return choices


def fields(text, pair):
    words = re.findall(r"\w+",text)
    a,b = [words.count(w) for w in pair]
    return [a>0,b>0], (None if a==b else int(b>a))


def passage(archive,q,stamp,version):
    docs,index,notes = archive
    if stamp is None:
        return "", ""
    field = "body" if q["base"]==version or stamp!=q["stamp"] else "alt"
    body = docs[stamp-1][field]
    note = notes[index[stamp-1][field]]
    assert note["source"] == sha(body)
    return body,note["text"]


def audit_reads(tok, path, archive, queries, routes, timing):
    n = len(archive[0])
    visits = lines(path/"visits.jsonl")
    people = sorted({w for q in queries for w in q["pair"]})
    assert len(people) == 16
    assert [r["time"] for r in visits] == list(range(1,17)) + list(range(n//4+17,n//4+33))
    for block in (visits[:16], visits[16:]):
        assert sorted(r["name"] for r in block) == people
        assert all(len(encode(tok,r["city"]))==1 for r in block)
    for q in queries:
        assert len({r["city"] for r in visits if r["name"] in q["pair"]}) == 4
    reads = lines(path/"reads.jsonl")
    joins = lines(path/"joins.jsonl")
    assert len(reads)==13*len(queries) and len(joins)==(18 if n==2048 else 16)*len(queries)
    rmap = {(r["i"],r["stage"]):r for r in routes}
    by_stage = {(r["i"],r["stage"],r["arm"]):r for r in reads}
    direct = {(r["i"],r["arm"],r["view"],r["version"]):r for r in joins}
    assert len(direct)==len(joins) and len(by_stage)==len(reads)
    def through(p):
        return None if p is None else p+16+16*(p>n//4)
    counts = defaultdict(int)
    for stage, at in (("early",n//4+16),("final",n+32)):
        logs = lines(path/("logits_"+stage+".jsonl"))
        cost = timing["reader"][stage]
        assert len(logs) == cost["calls"] and sum(l["width"] for l in logs)==cost["input"]
        seen = {}
        def check(probe,text):
            assert seen.setdefault(text,probe)==probe
            log = logs[probe]
            assert log["sha"] == sha(text)
            assert log["width"] == len(encode(tok,wrapper(text)))
            first = prediction(log)
            answer = tok.decode([first]) if first is not None else ""
            assert answer == log["answer"]
            counts[stage+"_references"] += 1
            return answer
        for q in queries:
            i,pair = q["i"],q["pair"]
            gold_source = through(q["stamp"])
            trace = rmap[i,stage]
            assert through(trace["at"])==at
            choices = assignment(q,trace)
            if stage=="early":
                del choices["stale"]
            for arm, p in choices.items():
                r = by_stage[i,stage,arm]
                assert (r["passage"],r["source"],r["at"]) == (p,through(p),at)
                assert r["hit"] == (p==q["stamp"])
                stale = arm=="stale"
                last = n//4+16 if stale else at
                correct, literal, guesses = [], [], []
                names = accepted = 0
                for v,w in enumerate(pair):
                    text, memo = passage(archive,q,p,v)
                    z = r["versions"][v]
                    visible, vote = fields(text,pair)
                    assert z["present"] == visible and z["copy"] == vote
                    out = []
                    for j,options in enumerate((pair,pair[::-1])):
                        answer = check(z["probes"][j], question(text,bool(p),q["cue"],*options))
                        out.append({"A":options[0],"B":options[1]}.get(answer))
                    names += out.count(w)
                    who = out[0] if out[0] and out[0]==out[1] and visible[pair.index(out[0])] else None
                    accepted += int(who is not None)
                    for flip in range(1 if stage=="early" else 2):
                        gold = lookup(visits,w,at,pair,flip)
                        visit = lookup(visits,who,last,pair,flip and not stale) if who else None
                        base = lookup(visits,pair[vote],last,pair,flip and not stale) if vote is not None else None
                        ok = valid(through(p),gold_source,visit,gold)
                        assert r["rows"][len(correct)]==dict(version=v,flip=bool(flip),proposals=out,visit=visit,correct=ok)
                        correct.append(ok)
                        literal.append(valid(through(p),gold_source,base,gold))
                        guesses.append(visit is not None and visit["city"]==gold["city"])
                    if stage=="early" or arm not in ("hint","oracle"):
                        continue
                    names_in_source = [word for word in people if word in re.findall(r"\w+",text)]
                    cast = "Names in the passage: " + (", ".join(names_in_source) or "none") + "."
                    views = {"source":text,"note":memo,"augmented":memo+"\n"+cast,"cast":cast}
                    if n==2048 and arm=="oracle":
                        views["fixture"] = f"The person was {w}."
                    for view, body in views.items():
                        j = direct[i,arm,view,v]
                        assert (j["passage"],j["source"],j["at"]) == (p,through(p),at)
                        present,copy = fields(body,pair)
                        assert j["present"]==present and j["copy"]==copy
                        assert j["visible"]==present[v] and j["hit"]==(p==q["stamp"])
                        assert j["literal"]==(j["hit"] and copy==v)
                        wins = supported = 0
                        for k,(flip,reverse) in enumerate(((0,0),(0,1),(1,0),(1,1))):
                            order = pair[::-1] if reverse else pair
                            items = [lookup(visits,word,at,pair,flip) for word in order]
                            current = next(rec for rec in items if rec["name"]==w)
                            damaged(gold_source,current)
                            prompt = "\n".join(["Earlier passage:",body,"","Current visits:",
                                *["{name} is visiting {city}.".format(**item) for item in items],
                                "", "Which of these cities is the person mentioned in the earlier passage visiting now? "
                                "Reply with just the city name."])
                            result = check(j["probes"][k],prompt)
                            match = next((rec for rec in items if rec["city"]==result),None)
                            ok = result==current["city"]
                            assert j["rows"][k] == dict(answer=result,visit=match,correct=ok)
                            wins += ok
                            supported += valid(through(p),gold_source,match,current) and present[v]
                        assert (j["answer"],j["strict"],j["individual"])==(wins==4,supported==4,wins)
                assert (r["answer"],r["copy"],r["strict"])==(all(guesses),all(literal),all(correct))
                assert (r["cities"],r["individual"],r["accepted"])==(sum(guesses),names,accepted)
        assert len(seen)==len(logs) and sorted(seen.values())==list(range(len(logs)))
        counts[stage+"_prompts"] = len(logs)
    return reads, joins, dict(counts)
