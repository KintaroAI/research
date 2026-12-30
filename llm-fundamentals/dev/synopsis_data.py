"""F275. Select disjoint natural fragments and reciprocal lexical ties without model outputs."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import re

import numpy as np
from tokenizers import Tokenizer

from audit257 import load
from story_corpus import BASE,canonical
from subword_holdout import SHARDS,exclude
from synopsis_gallery import GENERIC,HEROES,SEED,STARTERS,content,words


@dataclass
class Row:
    doc: str
    shard: str
    index: int
    group: tuple
    length: int
    q: tuple
    p: tuple
    surface: tuple
    roots: tuple

    def shared(self):
        return self.roots[0]&self.roots[1]

    def record(self):
        return dict(doc=self.doc,shard=self.shard,index=self.index,length=self.length,
                    shared=sorted(self.shared()))


def boundary(a,b):
    return not (a and b and ((a.isalnum() and (b.isalnum() or b in "'’-"))
                            or (b.isalnum() and a in "'’-")))


def visible(tokens, pieces, left, right):
    if len(tokens)<right:
        return None
    try:
        a = b''.join(pieces[i] for i in tokens[:left]).decode()
        b = b''.join(pieces[i] for i in tokens[left:right]).decode()
        c = b''.join(pieces[i] for i in tokens[right:]).decode()
    except UnicodeDecodeError:
        return None
    if boundary(a[-1:],b[:1]) and boundary(b[-1:],c[:1]):
        return b
    return None


def one_hero(text,name):
    bag = set(words(text))
    upper = set(re.findall(r'\b[A-Z][A-Za-z]*\b',text))
    return (name in upper and upper <= STARTERS|{name}
            and [h for h in HEROES if h.lower() in bag]==[name])


def candidate(tokens,pieces,name):
    a,b = tokens
    q,p = visible(a,pieces,0,16),visible(b,pieces,32,96)
    if not q or not p or not (one_hero(q,name) and one_hero(p,name)):
        return None
    query,story = words(q),words(p)
    if ' '+' '.join(query)+' ' in ' '+' '.join(story)+' ':
        return None
    (u,x),(v,y) = content(q,name),content(p,name)
    if len(x&y)<2 or not ((x&y)-GENERIC):
        return None
    return (u,v),(x,y)


def candidates(f257,setup):
    banned = exclude(setup)
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    keep = []
    for shard in SHARDS:
        raw = (BASE/shard).read_bytes()
        assert sha256(raw).hexdigest()==setup['shards'][shard]
        records = json.loads(raw)
        for i in range(0,len(records),512):
            items = []
            for j,r in enumerate(records[i:i+512],i):
                summary = (r['summary'] or '').strip()
                name = summary.partition(' ')[0]
                if name not in HEROES:
                    continue
                body = r['story'].strip()
                doc = canonical(body)
                if doc in banned:
                    continue
                banned.add(doc)
                items.append((j,r['source'],name,summary,body,doc.hex()))
            a = tok.encode_batch_fast([x[3] for x in items])
            b = tok.encode_batch_fast([x[4] for x in items])
            for (j,source,name,q,p,doc),x,y in zip(items,a,b,strict=True):
                ids = (x.ids,y.ids)
                pair = candidate(ids,pieces,name)
                if pair is None:
                    continue
                for text,seq in zip((q,p),ids,strict=True):
                    assert b''.join(pieces[t] for t in seq)==text.encode()
                n = len(ids[1])
                keep.append(Row(doc,shard,j,(source,name,n//128),n,
                                tuple(ids[0][:16]),tuple(ids[1][32:96]),*pair))
        print(shard,len(keep),'eligible before training overlap')
        del records,raw
    return keep


def grams(items):
    a = np.array([r.q for r in items],dtype='<u2').reshape(-1,16)
    b = np.array([r.p for r in items],dtype='<u2').reshape(-1,64)
    windows = np.lib.stride_tricks.sliding_window_view(b,16,axis=1)
    return np.concatenate([a.view('V32'),windows.view('V32')[...,0]],axis=1)


def bucket(rows):
    """A lossy prefilter only. Every possible hit is compared as 32 exact bytes."""
    x = rows[:,0].astype('u4')
    for j in (4,8,11,15):
        x *= np.uint32(2654435761)
        x ^= rows[:,j]
    return x >> 5


def training_hits(train,grams,chunk=1<<21):
    wanted = set(map(bytes,grams.ravel()))
    bits = np.zeros(1<<27,dtype=bool)
    bits[bucket(grams.view('<u2').reshape(-1,16))] = True
    hits = set()
    for i in range(0,len(train)-15,chunk):
        rows = np.lib.stride_tricks.sliding_window_view(train[i:i+chunk+15],16)
        possible = bits[bucket(rows)]
        hits.update(wanted.intersection(map(bytes,rows[possible])))
    return hits


def rank(kind,*group):
    s = '/'.join([str(SEED),kind,*(x.doc for x in group)])
    return sha256(s.encode()).digest()


def filter_rows(items,train,pieces):
    data = grams(items)
    seen = training_hits(train,data)
    unique,kept = set(),[]
    copied = 0
    for i in sorted(range(len(items)),key=lambda i:rank('row',items[i])):
        if any(bytes(key) in seen for key in data[i]):
            copied += 1
            continue
        r = items[i]
        a,b = [words(b''.join(pieces[t] for t in row).decode()) for row in (r.q,r.p)]
        if a in unique or b in unique:
            continue
        unique.update((a,b))
        kept.append(r)
    return kept,dict(eligible=len(items),train_grams=len(seen),train_copies=copied,
                     repeated=len(items)-copied-len(kept),distinct=len(kept))


def tied(a,b,field='roots'):
    q1,p1 = getattr(a,field)
    q2,p2 = getattr(b,field)
    return (q1&p1)==(q1&p2)==(q2&p1)==(q2&p2)


def separate(pair,other):
    bound = min(len(pair[0].shared()),len(other[0].shared()))
    return all(max(len(a.roots[0]&b.roots[1]),len(b.roots[0]&a.roots[1]))<bound
               for a in pair for b in other)


def select(rows):
    """Prefer exact-word ties when setting aside two matched rivals per episode."""
    buckets = defaultdict(list)
    for r in rows:
        buckets[r.group,r.shared()].append(r)
    twins = defaultdict(list)
    for (group,_),bucket_rows in buckets.items():
        options = [(a,b) for a,b in combinations(bucket_rows,2) if tied(a,b)]
        options.sort(key=lambda ab:(not tied(*ab,'surface'),rank('twin',*ab)))
        taken = set()
        for a,b in options:
            if a.doc in taken or b.doc in taken:
                continue
            taken.update((a.doc,b.doc))
            twins[group].append((a,b))
    hard = []
    for pairs in twins.values():
        waiting = []
        for pair in sorted(pairs,key=lambda ab:rank('pair',*ab)):
            for j,candidate in enumerate(waiting):
                if separate(pair,candidate):
                    hard.append(pair+waiting.pop(j))
                    break
            else:
                waiting.append(pair)
    h = sorted(hard,key=lambda g:rank('hard',*g))[:132]
    used = {r.doc for group in h for r in group}
    pools = defaultdict(list)
    for r in rows:
        if r.doc not in used:
            pools[r.group].append(r)
    ordinary = [v[i:i+4] for v in pools.values() for i in range(0,len(v)-3,4)]
    o = sorted(ordinary,key=lambda g:rank('random',*g))[:516]
    return dict(random=o[4:],hard=h[4:],random_pilot=o[:4],hard_pilot=h[:4]),len(hard)


def pack(groups):
    rng = np.random.default_rng(SEED)
    fields,labels,records = {},{},{}
    for name,episodes in groups.items():
        hard = name.startswith('hard')
        n = len(episodes)
        q = fields[name+'_queries'] = np.empty((n,4,16),dtype='i8')
        p = fields[name+'_passages'] = np.empty((n,4,64),dtype='i8')
        truth = labels[name+'_truth'] = np.empty((n,4),dtype='i8')
        rival = labels[name+'_rival'] = np.full((n,4),-1,dtype='i8')
        exact = labels[name+'_exact'] = np.zeros((n,4),dtype=bool)
        records[name] = []
        for i,g in enumerate(episodes):
            query,passage = rng.permutation(4),rng.permutation(4)
            q[i] = [g[j].q for j in query]
            p[i] = [g[j].p for j in passage]
            truth[i] = np.argsort(passage)[query]
            if hard:
                rival[i] = np.argsort(passage)[query^1]
                exact[i] = [tied(g[j],g[j^1],'surface') for j in query]
            source,hero,band = g[0].group
            records[name].append(dict(hero=hero,source=source,band=band,
                                      rows=[g[j].record() for j in query]))
    return fields,labels,records
