"""F662. Every cue has one answer within an archive and sixteen across archives."""
from collections import defaultdict
import re
import unittest
import numpy as np

from .audit import require
from .mixed_cases import OLD, NEW, COLORS, grammar

SELECTORS = ("E5","Aligned","Prior","NoRole","NoColor","Reverse","Text","First")
READERS = ("Aligned","Prior","Text")
NAMES = set(OLD+NEW)
SEED = 662


def cue(name,color,role):
    """Role is the requested role, zero for the giver."""
    return f"Who gave the {color} box to {name}?" if role==0 else f"Who received the {color} box from {name}?"


def parse(text):
    match = re.fullmatch(r"Who (gave|received) the (red|white) box (to|from) ([A-Za-z]+)\?",text)
    require(match is not None,"question grammar")
    v,c,p,x = match.groups()
    require(x in NAMES and (v=="gave")== (p=="to"),"question roles")
    return x,c,int(v=="received")


def archives():
    r = np.random.default_rng(SEED)
    bits = r.integers(0,2,(2,16,16,2,2))
    pools = [[] for _ in range(64)]
    for a in range(4096):
        f,c,i,j,o,v = a//2048,(a>>10)&1,(a>>6)&15,(a>>2)&15,(a>>1)&1,a&1
        d = o^v
        flip = bits[f,i,j,c,d]^v
        pools[32*f+16*flip+(j-i-2*c-d)%16].append(a)
    for part in pools:
        r.shuffle(part)
    return dict(pools=pools,questions=sorted(cue(x,c,r) for x in NAMES for c in COLORS for r in range(2)))


def gold(events,part,questions):
    """Only the gate and scorer may see the original answers."""
    asks = {}
    for local,a in enumerate(part):
        g,t = grammar(events[a])
        c = events[a].split()[3]
        for role,x in enumerate((t,g)):
            q = cue(x,c,role)
            require(q not in asks,"ambiguous cue")
            asks[q] = (local,a,role,(g,t)[role])
    require(len(asks)==len(questions)==128,"coverage")
    return [asks[q] for q in questions]


def facts(event):
    """A malformed transcription makes no posting. Do not assume distinct people."""
    m = re.fullmatch(r"([A-Za-z]+) (gave|handed|received|took) the (red|white) box (to|from) ([A-Za-z]+)\.",event)
    if not m:
        return ()
    x,v,c,p,y = m.groups()
    if x not in NAMES or y not in NAMES or (v in ("gave","handed"))!=(p=="to"):
        return ()
    g,t = (x,y) if p=="to" else (y,x)
    return ((t,c,0),(g,c,1))


def key(name,color,role,policy):
    return name,None if policy=="NoColor" else color,None if policy=="NoRole" else role


def lookup(sentences,questions,policy):
    index = defaultdict(set)
    for local,event in enumerate(sentences):
        for triplet in facts(event):
            index[key(*triplet,policy)].add(local)
    results = []
    for q in questions:
        name,color,r = parse(q)
        k = key(name,color,r ^ (policy=="Reverse"),policy)
        results.append(sorted(index.get(k,())))
    return results


def rank(vectors,representations,questions,queries):
    """Receives local vectors and token readouts only. First local ID breaks ties."""
    dots = queries.astype(np.float64) @ vectors.astype(np.float64).T
    answers = dict(E5=np.argsort(-dots,axis=1,kind="stable")[:,:4].tolist())
    for arm in SELECTORS[1:-1]:
        source = arm if arm in READERS else "Aligned"
        answers[arm] = lookup(representations[source],questions,arm)
    answers["First"] = [[0] for _ in questions]
    return answers


class TestIndex(unittest.TestCase):
    def test_grammar(self):
        s = "Alice took the white box from Sarah."
        self.assertEqual(facts(s),facts("Sarah gave the white box to Alice."))
        self.assertFalse(facts(s.replace("from","to")))
        self.assertFalse(facts("Alice took the white box from Mars."))
        self.assertEqual(lookup([s,s],[cue("Alice","white",0)],"Aligned"),[[0,1]])
        self.assertEqual(lookup([s.replace("Sarah","Alice")],[cue("Alice","white",0)],"NoRole"),[[0]])
        self.assertEqual(lookup([s],[cue("Alice","white",0)],"Reverse"),[[]])

    def test_coverage(self):
        from .mixed_cases import events
        data = archives()
        source = events()
        self.assertEqual(sorted(i for part in data["pools"] for i in part),list(range(4096)))
        for part in data["pools"]:
            self.assertEqual(len(part),64)
            truth = gold(source,part,data["questions"])
            self.assertEqual(lookup([source[i] for i in part],data["questions"],"Text"),
                             [[i] for i,_,_,_ in truth])
