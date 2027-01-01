"""F608. Pair earlier name edits without touching other stories or visible cues."""
from hashlib import sha256
import re

ARMS=("one","four","hint","group","source","latest","off","rotate")


def prompt(passages,cue,options):
    facts="\n".join(f"Passage {i+1}: {p}" for i,p in enumerate(passages))
    if not facts:
        facts="No earlier passage available."
    return ("I am resuming a story. Some earlier passages may belong to other stories.\n"
            +facts+"\nStory I am resuming: "+cue+"\n"
            "Which of the following two names was mentioned in the earlier passage of this story?\n"
            f"A. {options[0]}\nB. {options[1]}\nReply with just A or B.")


def mentions(text,name):
    return len(re.findall(r"\b"+re.escape(name)+r"\b",text))


def majority(passages,options):
    a,b=(sum(mentions(t,w) for t in passages) for w in options)
    return 0 if a>b else 1 if b>a else None


def policies(q,r,other):
    assert r["i"]==q["i"] and other["i"]!=q["i"] and r["at"]==other["at"]
    candidates=[h["stamp"] for h in r["trace"]["hits"]]
    return dict(one=candidates[:1],four=candidates,hint=[h["stamp"] for h in r["hint"]["hits"][:1]],
                group=sorted([*q["foils"],q["stamp"]],reverse=True),
                source=[q["stamp"]],latest=[r["at"]],off=[],
                rotate=[h["stamp"] for h in other["trace"]["hits"][:1]])


def passages(q,ids,docs,version):
    return [docs[s-1]["alt"] if s==q["stamp"] and q["base"]!=version else docs[s-1]["body"]
            for s in ids]


def fingerprint(text):
    return sha256(text.encode("utf-8")).hexdigest()


class Requests:
    def __init__(self):
        self.prompts=[]
        self._index={}

    def add(self,text):
        if text not in self._index:
            self._index[text]=len(self.prompts)
            self.prompts.append(text)
        return self._index[text]


def make_reads(docs,queries,routes,requests):
    n=len(queries)
    assert len(routes)==3*n
    for j,r in enumerate(routes):
        q=queries[j%n]
        for arm,ids in policies(q,r,routes[j-j%n+(j+1)%n]).items():
            assert len(set(ids))==len(ids) and all(1<=s<=r["at"] for s in ids)
            pair=[passages(q,ids,docs,v) for v in (0,1)]
            hit=q["stamp"] in ids
            assert [s for s,a,b in zip(ids,*pair,strict=True) if a!=b]==([q["stamp"]] if hit else [])
            probes=[requests.add(prompt(texts,q["cue"],q["pair"][::step]))
                    for texts in pair for step in (1,-1)]
            assert (probes[:2]==probes[2:])== (not hit)
            copy=all(majority(ps,q["pair"])==v for v,ps in enumerate(pair))
            yield dict(i=q["i"],at=r["at"],arm=arm,ids=ids,probes=probes,copy=copy,hit=hit)


def correct(outputs):
    return outputs==["A","B","B","A"]


def resolve(row,logs):
    answers=[logs[i]["answer"] for i in row["probes"]]
    answer=correct(answers)
    if not row["hit"]:
        assert not (row["copy"] or answer)
    return dict(row,answer=answer,strict=answer and row["hit"])
